# RIG-TARS 端侧强化学习：丝滑连转 3 圈后滚翻立定 (`triple_roll`)

本分支在 `origin/main` 基础上，为 RIG-TARS 新增了一套**零停顿 3 圈连续后滚翻（1080°）并零发颤液压立定**的端侧闭环 RL 双专家技能（仅占用 ~161 KiB Flash，运行于 ESP32-S3 25 Hz 推理 + 500 Hz 监督器）。

## 1. 核心架构（Zero-Loss Dual-Expert）

1. **连续滚翻专家（`tars_rl_skill_triple_roll_weights.h`，80.5 KiB）**：
   - `28-128-128-3` tanh MLP + `0.5322 Hz` 周期相位时钟（`obs[1..2] = [sin, cos]`），第 1→2→3 圈之间零停顿、无归零卡顿。
2. **零发颤对称刹车专家（`tars_rl_skill_triple_roll_catch_weights.h`，80.5 KiB）**：
   - 在真实 540°/900° 高速过顶状态库（`crest_bank.npz`）上从零训练的闭环 PPO 接住策略；
   - 训练环境（`PinwheelCatchEnv`）与固件（`main/boards/tars/tars_ctrl.c`）1:1 同构内置 **双臂强制对称 + `0.40/0.60` 一阶低通滤波**，从架构上消除 12.5 Hz 双臂反相舵机发颤（`asym = 0.0000`，`mean_da ≈ 0.021`，换向次数 `≈ 0.9`）。
3. **四象限防回摆计数 & 三段液压立定（`TARS_S_SKILL_NN`）**：
   - 严格按 `90° (up[0]>+0.5) → 180° (up[2]<-0.5) → 270° (up[0]<-0.5) → 360° (up[2]>+0.6)` 四象限计数，免疫中途回摆误触发；
   - 第 3 圈 900° 过顶瞬间锁存切入 `catch_mlp`；落地静稳（`up[2] > 0.990 && wnorm < 0.65` 持续 `0.22 s`）后自动移交 `GETUP2A → GETUP2B → GETUP2C → STAND`；若 `2.8 s` 超时则自动兜底回 `GETUP2A` 或 `FALLEN → GETUP_NN → STAND`。

## 2. 固件触发方式

- **语音 / MCP**：调用 `self.tars.rl_skill(name="triple_roll")`（中文别名：「翻三圈」「三连后滚翻」「连转三圈」「1080度后滚翻」等），停止用 `name="stop"`。
- **串口调试壳**：
  ```text
  learn skill triple_roll       # 默认连转 3 圈 (1080°) 并自动站好
  learn skill triple_roll 2     # 可选覆盖圈数 (2..5 圈)
  learn skill stop              # 立即停止并恢复站姿
  ```

## 3. 训练、导出与 C99 验真流程

在 `tars_rl/` 目录下运行：

```bash
# 1. 采集真实 540°/900° 过顶状态库（基于已训好的 pinwheel/best.pt）
python skills/eval_triple_roll.py collect --roll runs/skills/pinwheel/best.pt --out runs/skills/pinwheel_catch/crest_bank.npz

# 2. 训练零发颤对称刹车专家
python skills/train_skill.py --skill pinwheel_catch --out runs/skills/pinwheel_catch_sym3 --iters 120 --workers 12 --envs_per_worker 12 --plant_mix 0.65

# 3. 端到端 1:1 固件流程评测
python skills/eval_triple_roll.py eval --roll runs/skills/pinwheel/best.pt --catch runs/skills/pinwheel_catch_sym3/best.pt --turns 3 --seeds 20

# 4. 导出双专家 C99 权重头文件到固件目录
python skills/export_skill_c.py --out runs/skills/export --board ../main/boards/tars \
    triple_roll=runs/skills/pinwheel/best.pt+runs/skills/pinwheel_catch_sym3/best.pt

# 5. 编译真实固件 tars_ctrl.c + tars_rl_core.c 做浮点一致性与 500Hz 三圈状态机校验
python skills/verify_c_parity.py --export runs/skills/export
```
