"""Firmware-compatible RL skill base environment for RIG-TARS.

Every skill environment inherits from SkillEnv so that:
  1. Observations are strictly 28-D float32 and match main/boards/tars/tars_ctrl.c (TARS_S_SKILL_NN) bit-for-bit:
       obs[0]     : t_norm = min(t / 10.0, 1.5) if time_obs else 0.0
       obs[1..3]  : [cmd0, cmd1, 0.0] (task command / mode parameter, default zeros)
       obs[4..15] : current 12-D frame = [-up(3), gyro/4(3), q_cmd/hip_scale(2), z_cmd/lift_scale(1), a_prev(3)]
       obs[16..27]: previous 12-D frame (20 ms earlier)
  2. Actions are 3-D in [-1, 1], mapped to (hip_l [rad], hip_r [rad], lift [m]) via (hip_scale, lift_scale),
     rate-limited at each 20 ms base step by (rate_hip, rate_lift).
  3. Domain randomization mixes both the nominal MuJoCo model and the real-robot calibrated plant
     (calib/servo_fit_v1.json: servo PD/inertia/friction fit, 15.7 ms command delay, IMU lag, QMI8658 saturation,
     2S Li-ion voltage sag, mass/CoM/friction perturbation).
"""
import math
import os
import sys
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ('sim', 'rl', 'calib'):
    sp = os.path.join(ROOT, p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from tars_env import TarsEnv, DT, G, HIP_H, DEFAULT_CFG, OBS_DIM, PRIV_DIM, ACT_DIM  # noqa: E402
from eval_cal import calibrated_kwargs  # noqa: E402

_PLANT_KEYS = ('servo_cal', 'cmd_delay_ms', 'cmd_delay_jitter_ms', 'imu_lag_samples', 'imu_lag_jitter', 'tau_range')

_CAL_CACHE = None


def get_calibrated_plant():
    global _CAL_CACHE
    if _CAL_CACHE is None:
        kw = calibrated_kwargs(lag=1, lag_jitter=1)
        kw.pop('ctrl_dt', None)
        _CAL_CACHE = kw
    return dict(_CAL_CACHE)


SKILL_DEFAULTS = dict(
    task='skill',
    hip_scale=2.4,
    lift_scale=0.014,
    max_steps=400,           # base 20 ms steps (400 = 8 s)
    randomize=True,
    difficulty=1.0,
    push_prob_per_s=0.0,
    push_impulse=(0.0, 0.12),
    action_repeat=1,         # 1 = 50 Hz, 2 = 25 Hz, 5 = 10 Hz
    time_obs=False,
    phase_hz=0.0,            # >0: obs[1..2] = [sin(2*pi*phase_hz*t), cos(2*pi*phase_hz*t)] (infinite periodic clock)
    rate_hip=8.0,            # rad/s
    rate_lift=0.25,          # m/s
    plant_mix=0.65,          # probability of using calibrated real-robot plant per episode
    plant_cal=None,          # auto-populated from servo_fit_v1.json if None
    obs_q_mode='cmd',        # firmware uses commanded targets (no bus read-back jitter)
    imu_clip=True,           # real QMI8658 saturates at +-2g, +-1000 dps
    act_pen=0.15,            # penalize raw policy mean outside [-1, 1]
    vel_cap=7.5,             # rad/s (calibrated range of SCS0009)
    vel_pen=0.02,
    w_rate=0.04,
    p_weak=0.20,             # 20% episodes simulate weak/low-battery servos
    cmd0=0.0,
    cmd1=0.0,
)


def world_box_z_range(m, d, geom_id):
    """Exact world-frame min/max Z of a box geom across all 8 corners."""
    pos = d.geom_xpos[geom_id]
    R = d.geom_xmat[geom_id].reshape(3, 3)
    sz = m.geom_size[geom_id]
    # Extreme z projection of box = pos_z +- sum_k |R[2,k]| * sz[k]
    half_span = abs(R[2, 0]) * sz[0] + abs(R[2, 1]) * sz[1] + abs(R[2, 2]) * sz[2]
    return float(pos[2] - half_span), float(pos[2] + half_span)


def geom_floor_contact(d, geom_id, floor_id):
    """Return True if geom_id is currently in contact with floor_id."""
    ncon = d.ncon
    if ncon == 0:
        return False
    g1 = d.contact.geom1[:ncon]
    g2 = d.contact.geom2[:ncon]
    return bool(np.any(((g1 == geom_id) & (g2 == floor_id)) | ((g2 == geom_id) & (g1 == floor_id))))


def torso_pitch_rad(R):
    """Pitch angle of torso in radians: >0 means nose (+X) pitched DOWN / leaning FORWARD."""
    # R[:, 2] is torso +Z in world; R[0, 2] = sin(pitch) for pure Y rotation, R[2, 2] = cos(pitch)
    # Wait: for Ry(theta), col2 = [sin(theta), 0, cos(theta)], col0 = [cos(theta), 0, -sin(theta)].
    # Check: when pitch=+30 deg (nose down, head forward), up_body = R.T @ [0,0,1] = [-sin(30), 0, cos(30)].
    # Indeed R[2, 0] = -sin(pitch), R[2, 2] = cos(pitch).
    return math.atan2(-float(R[2, 0]), float(R[2, 2]))


def body_pitch_from_mat(R):
    """Pitch angle about body Y in [-pi, pi]: >0 means leaning forward (+X side down, +Z head forward)."""
    return math.atan2(-float(R[2, 0]), float(R[2, 2]))


class SkillEnv(TarsEnv):
    """Base class for all new RIG-TARS RL skills with exact C99 firmware alignment."""

    SKILL_NAME = 'base'
    FACE_EMOJI = 'cool'

    def __init__(self, seed=0, **kw):
        cfg = dict(SKILL_DEFAULTS)
        if kw.get('plant_cal') is None and 'plant_cal' not in kw:
            cfg['plant_cal'] = get_calibrated_plant()
        cfg.update(kw)
        self.plant_name = 'orig'
        self.succeeded = False
        self.t_success = None
        self.skill_cmd = np.array([float(cfg.get('cmd0', 0.0)), float(cfg.get('cmd1', 0.0))], dtype=np.float64)
        super().__init__(seed=seed, **cfg)
        self.gid_torso = self.m.geom('torso_box').id
        self.gid_arm_l = self.m.geom('arm_l_box').id
        self.gid_arm_r = self.m.geom('arm_r_box').id
        self.id_foot_l = self.m.site('foot_l').id
        self.id_foot_r = self.m.site('foot_r').id

    def _pick_plant(self):
        cal = self.cfg.get('plant_cal')
        mix = float(self.cfg.get('plant_mix', 0.5))
        use = cal is not None and (mix >= 1.0 or (mix > 0.0 and self.rng.random() < mix))
        for k in _PLANT_KEYS:
            self.cfg[k] = DEFAULT_CFG[k]
        if use:
            for k in _PLANT_KEYS:
                if k in cal:
                    self.cfg[k] = cal[k]
        self.plant_name = 'cal' if use else 'orig'
        if use and self.cfg.get('p_weak', 0.0) > 0.0 and self.rng.random() < self.cfg['p_weak']:
            self.cfg['tau_range'] = (0.82, 1.05)

    def _set_initial_pose(self):
        """Override in subclasses to set custom starting qpos/pose_kind."""
        d, rng = self.d, self.rng
        self.pose_kind = 'stand'
        d.qpos[2] = HIP_H + 0.0005
        tilt = rng.normal(0.0, math.radians(1.5), 2) if self.cfg['randomize'] else np.zeros(2)
        yaw = rng.uniform(-math.pi, math.pi) if self.cfg['randomize'] else 0.0
        d.qpos[3:7] = self._quat_rpy(tilt[0], tilt[1], yaw)
        d.qpos[self.qadr['hip_l']] = rng.uniform(-0.05, 0.05) if self.cfg['randomize'] else 0.0
        d.qpos[self.qadr['hip_r']] = rng.uniform(-0.05, 0.05) if self.cfg['randomize'] else 0.0
        d.qpos[self.qadr['lift']] = rng.uniform(-0.003, 0.003) if self.cfg['randomize'] else 0.0
        return 120  # settle steps

    def _post_settle_hook(self):
        """Override in subclasses for episode-specific state initialization after settling."""
        pass

    def _ensure_geom_ids(self):
        if not hasattr(self, 'gid_torso'):
            self.gid_torso = self.m.geom('torso_box').id
            self.gid_arm_l = self.m.geom('arm_l_box').id
            self.gid_arm_r = self.m.geom('arm_r_box').id
            self.id_foot_l = self.m.site('foot_l').id
            self.id_foot_r = self.m.site('foot_r').id

    def _init_state(self):
        self._ensure_geom_ids()
        self._pick_plant()
        self.succeeded = False
        self.t_success = None
        self._randomize()
        m, d, rng = self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)
        self.pose_kind = 'stand'
        settle_steps = self._set_initial_pose()
        d.ctrl[0] = d.qpos[self.qadr['hip_l']]
        d.ctrl[1] = d.qpos[self.qadr['hip_r']]
        d.ctrl[2] = d.qpos[self.qadr['lift']]
        mujoco.mj_forward(m, d)
        for _ in range(settle_steps):
            mujoco.mj_step(m, d)
        if settle_steps > 0:
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
        self.steps = 0
        self.ctrl_applied = d.ctrl.copy()
        self.tgt_applied = d.ctrl.copy()
        a0 = np.array([
            d.ctrl[0] / self.hip_scale,
            d.ctrl[1] / self.hip_scale,
            d.ctrl[2] / self.lift_scale,
        ], dtype=np.float64)
        self.a_prev = np.clip(a0, -1.0, 1.0)
        self.a_pol_prev = self.a_prev.copy()
        self.rate_vec = np.array([
            self.cfg['rate_hip'] * DT / self.hip_scale,
            self.cfg['rate_hip'] * DT / self.hip_scale,
            self.cfg['rate_lift'] * DT / self.lift_scale,
        ], dtype=np.float64)
        self.phase = 0.0
        self.t = 0.0
        self.cmd = np.zeros(2)
        self.push_force = np.zeros(3)
        self.push_until = -1.0
        self.last_push_t = -1e9
        self.next_push = 1.0 + rng.exponential(1.0 / max(self.cfg['push_prob_per_s'], 1e-3))
        self.stand_time = 0.0
        self.max_tilt_seen = 0.0
        self.skill_cmd = np.array([float(self.cfg.get('cmd0', 0.0)), float(self.cfg.get('cmd1', 0.0))], dtype=np.float64)
        self._post_settle_hook()
        # Boot-like IMU init (average 5 samples at rest)
        accs, gyrs = [], []
        for _ in range(5):
            mujoco.mj_step(m, d)
            a_, g_ = self._read_imu()
            accs.append(a_)
            gyrs.append(g_)
        self.filter.init_from_acc(np.mean(accs, axis=0))
        self.imu_gyro = gyrs[-1]
        self._imu_hist = [(self.filter.up_body().copy(), np.array(gyrs[-1]).copy())] * 64
        self._tgt_hist = [self.tgt_applied.copy()] * 32
        if self.imu_hook is not None:
            for a_, g_ in zip(accs, gyrs):
                self.imu_hook(a_, g_)
        frame = self._frame()
        self.prev_frame = frame.copy()

    def _read_imu(self):
        acc, gyr = super()._read_imu()
        if self.cfg.get('imu_clip', True):
            acc = np.clip(acc, -19.62, 19.62)
            gyr = np.clip(gyr, -17.45, 17.45)
        return acc, gyr

    def _frame(self):
        """Exact match to tars_ctrl.c skill_frame_(): [-up(3), gyro/4(3), q_cmd/scale(3), a_prev(3)]."""
        up = self.up_ctrl()
        gyr = self.gyro_ctrl()
        qn = self.a_prev * np.array([self.hip_scale, self.hip_scale, self.lift_scale])
        self.q_meas = qn
        return np.concatenate([
            -up,
            gyr * 0.25,
            [qn[0] / self.hip_scale, qn[1] / self.hip_scale, qn[2] / self.lift_scale],
            self.a_prev,
        ])

    def _obs(self):
        frame = self._frame()
        t_feat = min(self.t / 10.0, 1.5) if self.cfg.get('time_obs', False) else 0.0
        phase_hz = float(self.cfg.get('phase_hz', 0.0))
        if phase_hz > 0.0:
            ph = 2.0 * math.pi * ((phase_hz * self.t) % 1.0)
            c0, c1 = math.sin(ph), math.cos(ph)
        else:
            c0, c1 = self.skill_cmd[0], self.skill_cmd[1]
        head = np.array([t_feat, c0, c1, 0.0], dtype=np.float64)
        obs = np.concatenate([head, frame, self.prev_frame]).astype(np.float32)
        self.prev_frame = frame
        return obs

    def _before_substep(self):
        """Hook called right before each 20 ms base physics step (e.g., to update dynamic surfboard slope)."""
        pass

    def step(self, action):
        raw_a = np.asarray(action, dtype=np.float64)
        a = np.clip(raw_a, -1.0, 1.0)
        tot = 0.0
        rep = int(self.cfg.get('action_repeat', 1))
        for _ in range(rep):
            self._before_substep()
            ai = np.clip(a, self.a_prev - self.rate_vec, self.a_prev + self.rate_vec)
            obs, r, done, info = super().step(ai)
            tot += r
            if done or info['truncated']:
                break
        if self.cfg.get('act_pen', 0.0) > 0.0:
            tot -= self.cfg['act_pen'] * float(np.sum(np.maximum(np.abs(raw_a) - 1.0, 0.0) ** 2))
        return obs, tot, done, info

    def _common_reg(self, a):
        """Common hardware-safe regularization: smoothness, torque, and servo speed cap."""
        d, cfg = self.d, self.cfg
        qf = d.actuator_force[:3] / self.tau_nom
        da = a - self.a_pol_prev
        reg = -cfg['w_rate'] * float(da @ da) - 0.01 * float(qf @ qf)
        if cfg.get('vel_pen', 0.0) > 0.0:
            reg -= cfg['vel_pen'] * float(np.sum(np.maximum(np.abs(d.qvel[7:9]) - cfg['vel_cap'], 0.0) ** 2))
        return reg

    def get_extra_deco(self):
        """Optional visualization decorations for fun_render / render_skills."""
        return None
