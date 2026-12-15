"""MuJoCo RL environments for RIG-TARS 3-turn seamless backward roll (triple_roll).

Dual-expert architecture (zero-pause rolling + zero-chatter symmetric upright catch):
  1. PinwheelEnv      : 0.5322 Hz periodic continuous backward roll (360 -> 720 -> 1080+ deg)
  2. PinwheelCatchEnv : Closed-loop active upright catch & brake from real 540/900 deg crest
                        states, with 1:1 firmware symmetric + first-order LPF action filter
                        that eliminates 12.5 Hz anti-phase arm servo chatter by construction.
"""
import math
import os
import numpy as np
import mujoco

from skill_base import SkillEnv, DT, HIP_H  # noqa: F401


# ==============================================================================
# 1. Continuous Periodic Backward Pinwheel Roll (PinwheelEnv)
# ==============================================================================
class PinwheelEnv(SkillEnv):
    SKILL_NAME = 'pinwheel'
    FACE_EMOJI = 'laughing'

    def __init__(self, seed=0, **kw):
        defaults = dict(
            hip_scale=2.4,
            lift_scale=0.014,
            max_steps=450,          # 9.0 s @ 50 Hz
            action_repeat=2,        # 25 Hz (0.04 s decision step)
            time_obs=False,         # purely periodic via phase_hz -> zero pause between turns
            phase_hz=0.5322,        # resonant continuous pinwheel frequency (~1.88 s per 360 deg revolution)
            rate_hip=8.0,
            rate_lift=0.25,
            push_prob_per_s=0.0,
            w_rate=0.008,
            vel_pen=0.010,
            act_pen=0.10,
            eval_from_stand=True,
        )
        defaults.update(kw)
        self.cum_pitch = 0.0
        self.max_pitch = 0.0
        self.R_prev = np.eye(3)
        super().__init__(seed=seed, **defaults)

    def _post_settle_hook(self):
        self.cum_pitch = 0.0
        self.max_pitch = 0.0
        self.R_prev = self.d.xmat[self.id_torso].reshape(3, 3).copy()

    def _reward(self, a, R, up_dot):
        d = self.d
        dR = self.R_prev.T @ R
        d_pitch = math.atan2(float(dR[0, 2] - dR[2, 0]), float(dR[0, 0] + dR[2, 2]))
        self.R_prev = R.copy()
        self.cum_pitch += d_pitch
        roll_rad = -self.cum_pitch
        self.max_pitch = max(self.max_pitch, roll_rad)

        roll_rate = -d_pitch / self.dt  # rad/s backward pinwheel speed
        side = abs(float(R[2, 1]))
        r_roll = 1.2 * float(np.clip(roll_rate, -2.0, 9.0))
        r_side = -3.0 * (side ** 2) - 1.2 * float((d.qpos[8] - d.qpos[9]) ** 2)
        r = r_roll + r_side + self._common_reg(a)

        done = bool(side > 0.75)
        if done:
            r -= 20.0

        turns = roll_rad / (2.0 * math.pi)
        if turns >= 3.0 and not self.succeeded:
            self.succeeded = True
            self.t_success = self.t

        info = dict(
            success=self.succeeded,
            tsucc=self.t_success if self.succeeded else -1.0,
            cum_pitch_deg=math.degrees(roll_rad),
            max_pitch_deg=math.degrees(self.max_pitch),
            turns=turns,
            roll_dps=math.degrees(roll_rad) / max(self.t, 0.1),
            side=side,
        )
        return r, done, info


# ==============================================================================
# 2. Closed-Loop Zero-Chatter Crest Catch & Brake (PinwheelCatchEnv)
# ==============================================================================
_CREST_BANK_CACHE = None


class PinwheelCatchEnv(SkillEnv):
    SKILL_NAME = 'pinwheel_catch'
    FACE_EMOJI = 'laughing'

    def __init__(self, seed=0, **kw):
        defaults = dict(
            hip_scale=2.4,
            lift_scale=0.014,
            max_steps=160,          # 3.2 s @ 50 Hz (80 decisions @ 25 Hz)
            action_repeat=2,        # 25 Hz
            time_obs=True,          # obs[0] = min(t_brake / 10, 1.5)
            phase_hz=0.0,
            rate_hip=8.0,
            rate_lift=0.25,
            push_prob_per_s=0.0,
            w_rate=0.008,
            vel_pen=0.010,
            act_pen=0.05,
            time_cost=0.015,
            success_bonus=120.0,
            continue_after_success=True,
            crest_bank='',          # optional path override for crest_bank.npz
        )
        defaults.update(kw)
        self.cum_pitch = 0.0
        self.R_prev = np.eye(3)
        self._phi_prev = 0.0
        self._init_aprev = np.zeros(3)
        self._init_delta_deg = 0.0
        self._cmd_a = np.zeros(3)
        self._cmd_a_prev = np.zeros(3)
        self._filt_a = np.zeros(3)
        super().__init__(seed=seed, **defaults)

    def step(self, action):
        raw = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        hip_sym = 0.5 * (raw[0] + raw[1])
        sym_raw = np.array([hip_sym, hip_sym, raw[2]], dtype=np.float64)
        self._cmd_a_prev = self._cmd_a.copy()
        self._cmd_a = sym_raw
        # Exact 1:1 match to main/boards/tars/tars_ctrl.c catch-phase symmetric + first-order LPF
        self._filt_a = 0.40 * self._filt_a + 0.60 * sym_raw
        return super().step(self._filt_a)

    def _load_bank(self):
        global _CREST_BANK_CACHE
        if _CREST_BANK_CACHE is None:
            bank_path = self.cfg.get('crest_bank') or os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'runs', 'skills', 'pinwheel_catch', 'crest_bank.npz',
            )
            d = np.load(bank_path)
            _CREST_BANK_CACHE = {k: d[k].copy() for k in d.files}
        return _CREST_BANK_CACHE

    def _set_initial_pose(self):
        bank = self._load_bank()
        d, rng = self.d, self.rng
        idx = int(rng.integers(0, len(bank['qpos'])))
        d.qpos[:] = bank['qpos'][idx]
        d.qvel[:] = bank['qvel'][idx]
        d.ctrl[:] = bank['ctrl'][idx]
        if self.cfg['randomize']:
            d.qvel[4] *= float(rng.uniform(0.85, 1.15))
            d.qvel[0] += float(rng.normal(0.0, 0.05))
        mujoco.mj_forward(self.m, d)
        self._init_aprev = bank['a_prev'][idx].copy()
        self.pose_kind = 'crest'
        return 0  # start directly in the live spinning crest

    def _post_settle_hook(self):
        self.a_prev = self._init_aprev.copy()
        m0 = 0.5 * (self._init_aprev[0] + self._init_aprev[1])
        init_sym = np.array([m0, m0, self._init_aprev[2]], dtype=np.float64)
        self._cmd_a = init_sym.copy()
        self._cmd_a_prev = init_sym.copy()
        self._filt_a = init_sym.copy()
        self.cum_pitch = 0.0
        self.R_prev = self.d.xmat[self.id_torso].reshape(3, 3).copy()
        u0 = self.R_prev[2, :]  # world-up in body frame
        ang = math.degrees(math.atan2(float(u0[0]), float(u0[2])))
        if ang < 0.0:
            ang += 360.0
        self._init_delta_deg = 360.0 - ang  # remaining deg to upright (~180..245 deg)
        if self.cfg['randomize']:
            if self.rng.random() < 0.35:
                self.m.actuator_forcerange[:3] *= float(self.rng.uniform(0.82, 1.04))
            if self.rng.random() < 0.30:
                self.m.geom_friction[self.g_floor, 0] = float(self.rng.uniform(0.32, 0.58))
        self._phi_prev = self._phi(self.R_prev)

    def _phi(self, R):
        roll_deg = math.degrees(-self.cum_pitch)
        tgt = max(140.0, self._init_delta_deg)
        prog = float(np.clip(roll_deg / tgt, -0.2, 1.05))
        phi = 45.0 * max(0.0, min(prog, 1.0))
        if roll_deg > tgt - 55.0:
            u = max(0.0, float(R[2, 2]))
            phi += 24.0 * (u * u)
        return phi

    def _reward(self, a, R, up_dot):
        d, cfg = self.d, self.cfg
        w = d.qvel[3:6]
        dR = self.R_prev.T @ R
        d_pitch = math.atan2(float(dR[0, 2] - dR[2, 0]), float(dR[0, 0] + dR[2, 2]))
        self.R_prev = R.copy()
        self.cum_pitch += d_pitch
        roll_deg = math.degrees(-self.cum_pitch)
        tgt = max(140.0, self._init_delta_deg)

        phi = self._phi(R)
        r_prog = phi - self._phi_prev
        self._phi_prev = phi

        over = max(0.0, roll_deg - (tgt + 22.0))
        r_over = -0.30 * over
        r_rev = -0.15 * max(0.0, math.degrees(d_pitch)) if roll_deg < tgt - 50.0 else 0.0

        side = abs(float(R[2, 1]))
        da_cmd = self._cmd_a - self._cmd_a_prev
        da_arm2 = float(da_cmd[0] ** 2 + da_cmd[1] ** 2)
        da_z2 = float(da_cmd[2] ** 2)
        arm_asym2 = float((self._cmd_a[0] - self._cmd_a[1]) ** 2)
        arm_dq2 = float(d.qvel[7] ** 2 + d.qvel[8] ** 2)
        r_side = -2.5 * (side ** 2) - 1.5 * float((d.qpos[8] - d.qpos[9]) ** 2)
        r_smooth = -0.45 * da_arm2 - 0.15 * da_z2 - 1.5 * arm_asym2 - 0.04 * arm_dq2

        wn = float(np.linalg.norm(w))
        near_upright = (tgt - 45.0 <= roll_deg <= tgt + 45.0)
        # Strict verticality (< 9.9 deg, well inside TARS 15.1 deg torso base) for safe GETUP2A leg retraction
        landed = near_upright and (up_dot > 0.985) and (wn < 1.05) and (d.qpos[2] > 0.062)
        self.stand_time = (self.stand_time + self.dt) if landed else 0.0

        r = r_prog + r_over + r_rev + r_side + r_smooth - cfg['time_cost'] + self._common_reg(a)
        if near_upright and up_dot > 0.75:
            vert_peak = math.exp(-((1.0 - float(up_dot)) / 0.015))
            arm_lever = 0.5 * (math.sin(float(d.qpos[8])) ** 2 + math.sin(float(d.qpos[9])) ** 2)
            still_gate = (
                math.exp(-1.4 * float(w @ w))
                * math.exp(-0.35 * arm_dq2)
                * math.exp(-2.0 * da_arm2)
                * math.exp(-1.2 * arm_lever)
            )
            r += vert_peak * (6.0 + 22.0 * still_gate)
            r -= 0.55 * float(w @ w)
        if landed:
            r += 12.0 * math.exp(-0.8 * float(w @ w)) * math.exp(-0.25 * arm_dq2)

        if self.stand_time >= 0.24 and not self.succeeded:
            self.succeeded = True
            self.t_success = self.t
            r += cfg['success_bonus']

        done = bool((self.succeeded and not cfg['continue_after_success']) or side > 0.74)
        if side > 0.74:
            r -= 20.0

        info = dict(
            success=self.succeeded,
            tsucc=self.t_success if self.succeeded else -1.0,
            cum_pitch_deg=roll_deg,
            side=side,
        )
        return r, done, info


SKILL_REGISTRY = {
    'pinwheel': PinwheelEnv,
    'pinwheel_catch': PinwheelCatchEnv,
}
