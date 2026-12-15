"""Asymmetric Actor-Critic PPO trainer for RIG-TARS 3-turn seamless backward roll (triple_roll).

Trains the two 28-128-128-3 tanh MLPs used by TARS_S_SKILL_NN:
  1. pinwheel       : 0.5322 Hz periodic continuous backward roll (zero pause between turns)
  2. pinwheel_catch : closed-loop symmetric + LPF active upright catch from real 540/900 deg crests

Usage:
  python skills/train_skill.py --skill pinwheel --out runs/skills/pinwheel
  python skills/train_skill.py --skill pinwheel_catch --out runs/skills/pinwheel_catch
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, 'sim'), os.path.join(ROOT, 'rl'), os.path.join(ROOT, 'calib')):
    if p not in sys.path:
        sys.path.insert(0, p)

from tars_env import OBS_DIM, PRIV_DIM, ACT_DIM  # noqa: E402
from vec_env import VecTars  # noqa: E402
from ppo import ActorCritic, RunningNorm  # noqa: E402
from envs import SKILL_REGISTRY  # noqa: E402


SKILL_PRESETS = {
    'pinwheel': dict(
        iters=100, horizon=80, dif0=1.0, dif_iters=1, log_std0=-2.6,
        lr=2e-5, lr_max=3e-5, ent=0.0, gamma=0.992,
        milestones=[25, 50, 75, 100],
    ),
    'pinwheel_catch': dict(
        iters=120, horizon=48, dif0=1.0, dif_iters=1, log_std0=-0.8,
        lr=3e-4, lr_max=5e-4, ent=0.001, gamma=0.99,
        milestones=[40, 80, 120],
    ),
}


def save_ckpt(path, net, onorm, pnorm, args, it, env_cfg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ck = dict(
        net=net.state_dict(),
        onorm=dict(mean=onorm.mean, var=onorm.var, count=onorm.count),
        pnorm=dict(mean=pnorm.mean, var=pnorm.var, count=pnorm.count),
        args=vars(args),
        env_cfg=env_cfg,
        skill=args.skill,
        it=it,
    )
    torch.save(ck, path)


def train(args):
    preset = SKILL_PRESETS.get(args.skill, {})
    for k, v in preset.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env_cls = SKILL_REGISTRY[args.skill]
    os.makedirs(args.out, exist_ok=True)
    ms_dir = os.path.join(args.out, 'milestones')
    os.makedirs(ms_dir, exist_ok=True)

    env_kw = dict(difficulty=args.dif0)
    if args.plant_mix is not None:
        env_kw['plant_mix'] = args.plant_mix
    if args.env_kw:
        s_kw = args.env_kw.strip()
        if s_kw.startswith('{'):
            env_kw.update(json.loads(s_kw))
        else:
            for pair in s_kw.split(','):
                if '=' not in pair:
                    continue
                k_, v_ = pair.split('=', 1)
                k_, v_ = k_.strip(), v_.strip()
                try:
                    v_ = json.loads(v_)
                except Exception:
                    pass
                env_kw[k_] = v_

    probe = env_cls(seed=args.seed, **env_kw)
    skill_meta = dict(
        skill=args.skill,
        face=getattr(env_cls, 'FACE_EMOJI', 'laughing'),
        hip_scale=float(probe.hip_scale),
        lift_scale=float(probe.lift_scale),
        action_repeat=int(probe.cfg.get('action_repeat', 1)),
        policy_dt=float(probe.dt * int(probe.cfg.get('action_repeat', 1))),
        rate_hip=float(probe.cfg.get('rate_hip', 8.0)),
        rate_lift=float(probe.cfg.get('rate_lift', 0.25)),
        time_obs=bool(probe.cfg.get('time_obs', False)),
        phase_hz=float(probe.cfg.get('phase_hz', 0.0)),
        max_steps=int(probe.max_steps),
    )
    del probe
    with open(os.path.join(args.out, 'skill_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(skill_meta, f, indent=2)

    print(f'=== Training skill [{args.skill}] -> {args.out} ===', flush=True)
    print(f'    meta: {skill_meta}', flush=True)
    print(f'    workers={args.workers} x {args.envs_per_worker} = {args.workers * args.envs_per_worker} envs, '
          f'horizon={args.horizon}, iters={args.iters}', flush=True)

    vec = VecTars(args.workers, args.envs_per_worker, env_kw, seed=args.seed, env_cls=env_cls)
    N = vec.n
    T = args.horizon

    net = ActorCritic(OBS_DIM, PRIV_DIM, ACT_DIM, tuple(args.actor_hidden), tuple(args.critic_hidden), args.log_std0)
    onorm, pnorm = RunningNorm(OBS_DIM), RunningNorm(PRIV_DIM)

    if args.init:
        ck = torch.load(args.init, weights_only=False)
        net.load_state_dict(ck['net'])
        onorm.mean, onorm.var, onorm.count = ck['onorm']['mean'], ck['onorm']['var'], ck['onorm']['count']
        if 'pnorm' in ck:
            pnorm.mean, pnorm.var, pnorm.count = ck['pnorm']['mean'], ck['pnorm']['var'], ck['pnorm']['count']
        if args.reset_std:
            with torch.no_grad():
                net.log_std.fill_(args.log_std0)
        print(f'    initialized from {args.init} (iter {ck.get("it", "?")})', flush=True)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    lr = args.lr

    obs, priv = vec.obs.copy(), vec.priv.copy()
    if not args.init:
        onorm.update(obs)
        pnorm.update(priv)

    log_f = open(os.path.join(args.out, 'log.csv'), 'w', newline='')
    logw = csv.writer(log_f)
    logw.writerow(['iter', 'decisions', 'time_s', 'mean_ret', 'mean_len', 'succ', 'succ_orig', 'succ_cal',
                   'fell', 'dif', 'lr', 'std', 'kl', 'vloss'])

    milestones = set(args.milestones or [])
    t0 = time.time()
    total_dec = 0
    recent = []
    best_score = -1e9

    try:
        for it in range(1, args.iters + 1):
            dif = min(1.0, args.dif0 + (1.0 - args.dif0) * it / max(1, args.dif_iters))
            if it == 1 or it % 5 == 0:
                vec.set_cfg(difficulty=dif)

            B_obs = np.zeros((T, N, OBS_DIM), np.float32)
            B_priv = np.zeros((T, N, PRIV_DIM), np.float32)
            B_act = np.zeros((T, N, ACT_DIM), np.float32)
            B_logp = np.zeros((T, N), np.float32)
            B_val = np.zeros((T, N), np.float32)
            B_rew = np.zeros((T, N), np.float32)
            B_done = np.zeros((T, N), np.float32)
            R_obs = np.zeros((T, N, OBS_DIM), np.float32)
            R_priv = np.zeros((T, N, PRIV_DIM), np.float32)

            for t in range(T):
                R_obs[t], R_priv[t] = obs, priv
                on = onorm(obs).astype(np.float32)
                pn = pnorm(priv).astype(np.float32)
                with torch.no_grad():
                    ot, pt = torch.from_numpy(on), torch.from_numpy(pn)
                    dist = net.dist(ot)
                    a = dist.sample()
                    logp = dist.log_prob(a).sum(-1)
                    v = net.value(ot, pt)
                B_obs[t], B_priv[t], B_act[t] = on, pn, a.numpy()
                B_logp[t], B_val[t] = logp.numpy(), v.numpy()

                obs, priv, rew, done, trunc, fobs, fpriv, stats = vec.step(a.numpy())
                if trunc.any():
                    idx = np.where(trunc)[0]
                    with torch.no_grad():
                        fv = net.value(
                            torch.from_numpy(onorm(fobs[idx]).astype(np.float32)),
                            torch.from_numpy(pnorm(fpriv[idx]).astype(np.float32)),
                        ).numpy()
                    rew = rew.copy()
                    rew[idx] += args.gamma * fv
                B_rew[t] = rew
                B_done[t] = (done | trunc).astype(np.float32)
                recent.extend(stats)
                total_dec += N

            if it <= args.freeze_norm * args.iters:
                onorm.update(R_obs.reshape(-1, OBS_DIM))
                pnorm.update(R_priv.reshape(-1, PRIV_DIM))

            with torch.no_grad():
                last_v = net.value(
                    torch.from_numpy(onorm(obs).astype(np.float32)),
                    torch.from_numpy(pnorm(priv).astype(np.float32)),
                ).numpy()

            adv = np.zeros((T, N), np.float32)
            lastgae = 0.0
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else B_val[t + 1]
                nonterm = 1.0 - B_done[t]
                delta = B_rew[t] + args.gamma * nv * nonterm - B_val[t]
                lastgae = delta + args.gamma * args.lam * nonterm * lastgae
                adv[t] = lastgae
            ret = adv + B_val

            f_obs = torch.from_numpy(B_obs.reshape(-1, OBS_DIM))
            f_priv = torch.from_numpy(B_priv.reshape(-1, PRIV_DIM))
            f_act = torch.from_numpy(B_act.reshape(-1, ACT_DIM))
            f_logp = torch.from_numpy(B_logp.reshape(-1))
            f_adv = torch.from_numpy(adv.reshape(-1))
            f_ret = torch.from_numpy(ret.reshape(-1))
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            M = f_obs.shape[0]
            kls, vls = [], []
            for _ in range(args.epochs):
                perm = torch.randperm(M)
                for mb in perm.chunk(args.minibatches):
                    v = net.value(f_obs[mb], f_priv[mb])
                    vl = ((v - f_ret[mb]) ** 2).mean()
                    d = net.dist(f_obs[mb])
                    nlogp = d.log_prob(f_act[mb]).sum(-1)
                    ratio = (nlogp - f_logp[mb]).exp()
                    s1 = ratio * f_adv[mb]
                    s2 = ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * f_adv[mb]
                    pl = -torch.min(s1, s2).mean()
                    ent = d.entropy().sum(-1).mean()
                    loss = pl + 0.5 * vl - args.ent * ent
                    kl_mb = float((f_logp[mb] - nlogp).mean().item())
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    with torch.no_grad():
                        kls.append(kl_mb)
                        vls.append(vl.item())
                kl = float(np.mean(kls))
                if args.adaptive_lr:
                    if kl > 2.0 * args.kl_target:
                        lr = max(2e-5, lr / 1.5)
                    elif kl < 0.5 * args.kl_target:
                        lr = min(args.lr_max, lr * 1.5)
                    for g in opt.param_groups:
                        g['lr'] = lr

            rs = recent[-500:]
            mean_ret = float(np.mean([s['ret'] for s in rs])) if rs else float('nan')
            mean_len = float(np.mean([s['len'] for s in rs])) if rs else float('nan')
            succ = float(np.mean([s['success'] for s in rs])) if rs else float('nan')
            s_orig = [s['success'] for s in rs if s['plant'] == 'orig']
            s_cal = [s['success'] for s in rs if s['plant'] == 'cal']
            succ_orig = float(np.mean(s_orig)) if s_orig else float('nan')
            succ_cal = float(np.mean(s_cal)) if s_cal else float('nan')
            fell = float(np.mean([s['fell'] for s in rs])) if rs else float('nan')
            std = float(net.log_std.exp().mean().item())
            dt_s = time.time() - t0

            logw.writerow([it, total_dec, round(dt_s, 1), mean_ret, mean_len, succ, succ_orig, succ_cal,
                           fell, dif, lr, std, kl, float(np.mean(vls))])
            log_f.flush()

            if it % args.print_every == 0 or it == 1:
                print(f'it {it:4d}/{args.iters} dec {total_dec/1e6:5.2f}M t {dt_s:5.0f}s | '
                      f'ret {mean_ret:8.1f} len {mean_len:5.1f} succ {succ:4.2f} (orig {succ_orig:4.2f} cal {succ_cal:4.2f}) '
                      f'fell {fell:4.2f} | dif {dif:.2f} std {std:.2f} lr {lr:.1e}', flush=True)

            if it in milestones:
                save_ckpt(os.path.join(ms_dir, f'iter_{it:04d}.pt'), net, onorm, pnorm, args, it, skill_meta)

            if it % args.save_every == 0 or it == args.iters:
                save_ckpt(os.path.join(args.out, 'last.pt'), net, onorm, pnorm, args, it, skill_meta)
                if dif >= 0.99 and not np.isnan(mean_ret):
                    score = (succ if not np.isnan(succ) else 0.0) * 1000.0 + mean_ret
                    if score >= best_score:
                        best_score = score
                        save_ckpt(os.path.join(args.out, 'best.pt'), net, onorm, pnorm, args, it, skill_meta)
    finally:
        vec.close()
        log_f.close()
    print(f'=== Finished [{args.skill}] in {time.time() - t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--skill', required=True, choices=sorted(SKILL_REGISTRY.keys()))
    ap.add_argument('--out', required=True)
    ap.add_argument('--iters', type=int, default=None)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--envs_per_worker', type=int, default=12)
    ap.add_argument('--horizon', type=int, default=None)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--minibatches', type=int, default=8)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--adaptive_lr', type=int, default=1)
    ap.add_argument('--lr_max', type=float, default=None)
    ap.add_argument('--kl_target', type=float, default=0.015)
    ap.add_argument('--gamma', type=float, default=None)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--ent', type=float, default=None)
    ap.add_argument('--log_std0', type=float, default=None)
    ap.add_argument('--reset_std', type=int, default=0)
    ap.add_argument('--actor_hidden', type=int, nargs='+', default=[128, 128])
    ap.add_argument('--critic_hidden', type=int, nargs='+', default=[256, 256])
    ap.add_argument('--dif0', type=float, default=None)
    ap.add_argument('--dif_iters', type=int, default=None)
    ap.add_argument('--plant_mix', type=float, default=None)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save_every', type=int, default=20)
    ap.add_argument('--print_every', type=int, default=10)
    ap.add_argument('--freeze_norm', type=float, default=0.65)
    ap.add_argument('--milestones', type=int, nargs='*', default=None)
    ap.add_argument('--env_kw', default='')
    ap.add_argument('--init', default='')
    train(ap.parse_args())
