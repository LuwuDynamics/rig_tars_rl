"""Crest-state collector and 1:1 firmware dual-expert evaluator for RIG-TARS 3-turn seamless backward roll.

Modes:
  1. Collect real 540/900 deg crest states from a trained pinwheel checkpoint:
       python skills/eval_triple_roll.py collect --roll runs/skills/pinwheel/best.pt --out runs/skills/pinwheel_catch/crest_bank.npz
  2. Benchmark end-to-end 3-turn backward roll + symmetric LPF catch + hydraulic GETUP2A/2B/2C -> STAND:
       python skills/eval_triple_roll.py eval --roll runs/skills/pinwheel/best.pt --catch runs/skills/pinwheel_catch_sym3/best.pt
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, 'sim'), os.path.join(ROOT, 'rl'), os.path.join(ROOT, 'calib')):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluate import load_policy  # noqa: E402
from tars_env import TarsEnv, DT  # noqa: E402
from envs import PinwheelEnv  # noqa: E402


def _slew(cur, tgt, rate, dt):
    return cur + max(-rate * dt, min(rate * dt, tgt - cur))


def collect_crest_bank(roll_ckpt, out_path, n_seeds=30):
    fn_roll, _ = load_policy(roll_ckpt)
    qpos_l, qvel_l, ctrl_l, aprev_l = [], [], [], []
    for pm in (1.0, 0.0):
        for s in range(n_seeds):
            env = PinwheelEnv(seed=s, plant_mix=pm, randomize=True)
            obs, _ = env.reset()
            saw, inv_cnt = 0, 0
            for _ in range(210):  # 8.4 s @ 25 Hz
                a = fn_roll(obs)
                obs, _, done, _ = env.step(a)
                u = env.up_ctrl()
                if saw == 0 and u[0] > 0.50:
                    saw = 1
                elif saw == 1:
                    if u[2] < -0.50:
                        saw = 2
                        if inv_cnt in (1, 2):  # 540 deg (turn 2) or 900 deg (turn 3) real spinning crest
                            qpos_l.append(env.d.qpos.copy())
                            qvel_l.append(env.d.qvel.copy())
                            ctrl_l.append(env.d.ctrl.copy())
                            aprev_l.append(env.a_prev.copy())
                    elif u[2] > 0.85 and u[0] < 0.10:
                        saw = 0
                elif saw == 2:
                    if u[0] < -0.50:
                        saw = 3
                    elif u[2] > 0.60:
                        saw = 0
                elif saw == 3 and u[2] > 0.60:
                    inv_cnt += 1
                    saw = 0
                if done or inv_cnt >= 3:
                    break
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(
        out_path,
        qpos=np.array(qpos_l),
        qvel=np.array(qvel_l),
        ctrl=np.array(ctrl_l),
        a_prev=np.array(aprev_l),
    )
    wy = np.array(qvel_l)[:, 4]
    print(f'Saved {len(qpos_l)} crest states -> {out_path} (wy in [{wy.min():.2f}, {wy.max():.2f}] rad/s)')


def run_firmware_episode(fn_roll, fn_catch, target_turns=3, seed=0, plant_mix=1.0, randomize=True, phase_hz=0.5322):
    env = PinwheelEnv(seed=seed, plant_mix=plant_mix, randomize=randomize)
    env.reset()
    st, brk, bt, saw, cnt, std, ts = 'SKILL', 0, 0.0, 0, 0, 0.0, 0.0
    sq, sa, acc, pf, hc, zc = np.zeros(3), np.zeros(3), 0.04, None, 0.0, 0.0
    sum_da, max_da, n_da, rev, prev_sgn = 0.0, 0.0, 0, 0, 0

    for _ in range(850):  # 17.0 s max @ 50 Hz
        u = env.up_ctrl()
        g = env.gyro_ctrl()
        wn = float(np.linalg.norm(g))
        ts += DT
        if st == 'SKILL':
            def _fr():
                f = np.zeros(12, np.float32)
                f[0:3] = -u
                f[3:6] = g * 0.25
                f[6:9] = [sq[0] / 2.4, sq[1] / 2.4, sq[2] / 0.014]
                f[9:12] = f[6:9]
                return f

            acc += DT
            if pf is None and 0.0195 <= acc < 0.0399:
                pf = _fr()
            if acc >= 0.0399:
                f = _fr()
                obs = np.zeros(28, np.float32)
                if brk:
                    obs[0] = min(bt / 10.0, 1.5)
                else:
                    ang = 2.0 * math.pi * ((phase_hz * env.t) % 1.0)
                    obs[1] = math.sin(ang)
                    obs[2] = math.cos(ang)
                obs[4:16] = f
                obs[16:28] = pf if pf is not None else f
                raw = np.clip((fn_catch if brk else fn_roll)(obs), -1.0, 1.0)
                if brk:
                    sym = 0.5 * (float(raw[0]) + float(raw[1]))
                    na = np.array([
                        0.40 * sa[0] + 0.60 * sym,
                        0.40 * sa[1] + 0.60 * sym,
                        0.40 * sa[2] + 0.60 * float(raw[2]),
                    ], dtype=np.float32)
                    if cnt >= target_turns:
                        dv = float(na[0] - sa[0])
                        sgn = 1 if dv > 0.03 else (-1 if dv < -0.03 else 0)
                        if sgn != 0 and prev_sgn != 0 and sgn != prev_sgn:
                            rev += 1
                        if sgn != 0:
                            prev_sgn = sgn
                        sum_da += abs(dv)
                        max_da = max(max_da, abs(dv))
                        n_da += 1
                    sa = na
                else:
                    sa = raw
                acc -= 0.04
                pf = None
            if brk:
                bt += DT
            sq[0] = _slew(sq[0], sa[0] * 2.4, 8.0, DT)
            sq[1] = _slew(sq[1], sa[1] * 2.4, 8.0, DT)
            sq[2] = _slew(sq[2], sa[2] * 0.014, 0.25, DT)
            hc = 0.5 * (sq[0] + sq[1])
            zc = sq[2]
            ai = np.array([sq[0] / 2.4, sq[1] / 2.4, sq[2] / 0.014], np.float32)

            if saw == 0 and u[0] > 0.50:
                saw = 1
            elif saw == 1:
                if u[2] < -0.50:
                    saw = 2
                    if not brk and cnt >= target_turns - 1:
                        h_avg = float(np.clip(0.5 * (sq[0] + sq[1]) / 2.4, -1.0, 1.0))
                        sa = np.array([h_avg, h_avg, float(np.clip(sq[2] / 0.014, -1.0, 1.0))], np.float32)
                        brk, bt, acc, pf = 1, 0.0, 0.02, None
                elif u[2] > 0.85 and u[0] < 0.10:
                    saw = 0
            elif saw == 2:
                if u[0] < -0.50:
                    saw = 3
                elif u[2] > 0.60 and not brk:
                    saw = 0
            elif saw == 3 and u[2] > 0.60:
                cnt += 1
                saw = 0

            if brk and cnt >= target_turns:
                std = (std + DT) if (u[2] > 0.990 and wn < 0.65) else 0.0
                if std >= 0.22:
                    st, ts = 'GETUP2A', 0.0
            if brk and bt >= 2.8:
                if u[2] >= 0.92:
                    st, ts = 'GETUP2A', 0.0
                else:
                    return False, cnt, math.degrees(-env.cum_pitch), sum_da / max(1, n_da), max_da, rev
        elif st == 'GETUP2A':
            zc = _slew(zc, 0.013, 0.05, DT)
            ai = np.array([hc / 2.4, hc / 2.4, zc / 0.014], np.float32)
            if abs(zc - 0.013) < 0.0005 and (wn < 0.8 or ts >= 0.7):
                st, ts = 'GETUP2B', 0.0
        elif st == 'GETUP2B':
            hc = _slew(hc, 0.0, 1.2, DT)
            zc = _slew(zc, 0.013, 0.05, DT)
            ai = np.array([hc / 2.4, hc / 2.4, zc / 0.014], np.float32)
            if abs(hc) < 0.02:
                st, ts = 'GETUP2C', 0.0
        elif st == 'GETUP2C':
            hc = _slew(hc, 0.0, 1.2, DT)
            zc = _slew(zc, 0.0, 0.012, DT)
            ai = np.array([hc / 2.4, hc / 2.4, zc / 0.014], np.float32)
            if abs(zc) < 0.0003:
                st, ts = 'STAND', 0.0
        else:
            hc = _slew(hc, 0.0, 1.2, DT)
            zc = _slew(zc, 0.0, 0.05, DT)
            ai = np.array([hc / 2.4, hc / 2.4, zc / 0.014], np.float32)
            if ts >= 0.5:
                return (u[2] > 0.98 and wn < 0.5), cnt, math.degrees(-env.cum_pitch), sum_da / max(1, n_da), max_da, rev
        TarsEnv.step(env, ai)
    return False, cnt, math.degrees(-env.cum_pitch), sum_da / max(1, n_da), max_da, rev


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_col = sub.add_parser('collect')
    p_col.add_argument('--roll', required=True)
    p_col.add_argument('--out', required=True)
    p_col.add_argument('--seeds', type=int, default=30)

    p_ev = sub.add_parser('eval')
    p_ev.add_argument('--roll', required=True)
    p_ev.add_argument('--catch', required=True)
    p_ev.add_argument('--turns', type=int, default=3)
    p_ev.add_argument('--seeds', type=int, default=20)
    a = ap.parse_args()

    if a.cmd == 'collect':
        collect_crest_bank(a.roll, a.out, n_seeds=a.seeds)
    else:
        fn_roll, _ = load_policy(a.roll)
        fn_catch, _ = load_policy(a.catch)
        for name, pm in (('cal', 1.0), ('orig', 0.0)):
            nom = run_firmware_episode(fn_roll, fn_catch, a.turns, seed=0, plant_mix=pm, randomize=False)
            res = [run_firmware_episode(fn_roll, fn_catch, a.turns, seed=s, plant_mix=pm, randomize=True) for s in range(a.seeds)]
            ok = sum(r[0] for r in res)
            print(f'{name:4s} {a.turns}x360: STAND={ok:2d}/{a.seeds} '
                  f'mean_da={np.mean([r[3] for r in res]):.3f} max_da={np.mean([r[4] for r in res]):.3f} '
                  f'rev={np.mean([r[5] for r in res]):.1f} | nom=(ok={nom[0]}, deg={nom[2]:.1f})')


if __name__ == '__main__':
    main()
