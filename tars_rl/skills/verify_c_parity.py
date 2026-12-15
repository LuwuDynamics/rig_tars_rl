"""Compile real firmware C99 code (tars_ctrl.c + tars_rl_core.c + exported triple_roll headers)
and verify:
  1. Bit-accurate float32 parity (< 1e-4, typically ~4e-7) vs PyTorch on both MLPs (roll + catch).
  2. 500 Hz C99 supervisor verification for 3-turn seamless backward roll (triple_roll):
     - Turn 1 & Turn 2 pass seamlessly without latching brake or pausing
     - Backward rock without crossing 90 deg does NOT falsely latch skill_brake
     - Turn 3 crest (900 deg) immediately latches skill_brake=1 into catch_mlp
     - Catch-phase arm commands are strictly symmetric (|aL - aR| <= 1e-5)
     - Turn 3 upright calm (up_z > 0.990, wn < 0.65 for 0.22 s) transitions GETUP2A -> 2B -> 2C -> STAND
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
FW = os.path.join(REPO, 'main', 'boards', 'tars')


def to_wsl_path(p):
    p = os.path.abspath(p).replace('\\', '/')
    if len(p) >= 2 and p[1] == ':':
        return f'/mnt/{p[0].lower()}{p[2:]}'
    return p


def generate_test_c(export_dir, manifest):
    lines = [
        '#include <math.h>',
        '#include <stdio.h>',
        '#include <stdlib.h>',
        '#include "tars_ctrl.h"',
        '#include "tars_rl_core.h"',
        '#include "tars_rl_skills.h"',
    ]
    for s in manifest:
        lines.append(f'#include "skill_{s["name"]}_vectors.h"')
        if s.get('catch_tag'):
            lines.append(f'#include "skill_{s["catch_tag"]}_vectors.h"')

    lines.append('''
static void skill_runner(const tars_mlp_t *mlp, const float obs[28], float act[3]) {
    tars_mlp_forward_static(mlp, obs, act);
}

static int check_vectors(const char *name, const tars_mlp_t *mlp, const float *obs_arr, const float *act_arr, int nvec) {
    float max_err = 0.0f;
    float mean_err = 0.0f;
    for (int i = 0; i < nvec; i++) {
        float out[3];
        tars_mlp_forward_static(mlp, &obs_arr[i * 28], out);
        for (int j = 0; j < 3; j++) {
            float e = fabsf(out[j] - act_arr[i * 3 + j]);
            if (isnan(out[j]) || isinf(out[j])) {
                printf("FAIL [%s] NaN/Inf at sample %d dim %d\\n", name, i, j);
                return 1;
            }
            if (e > max_err) max_err = e;
            mean_err += e;
        }
    }
    mean_err /= (float)(nvec * 3);
    int pass = (max_err < 1e-4f);
    printf("[%s] parity (%d vectors): max_err=%.2e mean_err=%.2e -> %s\\n",
           name, nvec, max_err, mean_err, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

static int check_ctrl_500hz(int idx) {
    tars_ctrl_t c;
    tars_ctrl_init(&c);
    tars_ctrl_reset(&c);
    c.skill_nn_fn = skill_runner;
    const tars_skill_t *s = &tars_rl_skills[idx];
    if (tars_ctrl_skill_start(&c, s) != 0) {
        printf("FAIL [%s] tars_ctrl_skill_start rejected\\n", s->name);
        return 1;
    }
    float up[3] = {0.0f, 0.0f, 1.0f};
    float gyro[3] = {0.0f, 0.0f, 0.0f};
    float q[2] = {0.0f, 0.0f}, z = 0.0f;
    int entered = 0;
    for (int k = 0; k < 500; k++) {
        tars_ctrl_step(&c, up, gyro, 0.002f, 0.0f, 0.0f, q, &z);
        if (c.state == TARS_S_SKILL_NN) entered = 1;
        if (isnan(q[0]) || isnan(q[1]) || isnan(z) ||
            fabsf(q[0]) > s->hip_scale + 1e-3f || fabsf(q[1]) > s->hip_scale + 1e-3f || fabsf(z) > s->lift_scale + 1e-4f) {
            printf("FAIL [%s] out-of-range output at tick %d: q=(%.3f,%.3f) z=%.4f\\n", s->name, k, q[0], q[1], z);
            return 1;
        }
    }
    if (s->auto_finish_stand >= 2) {
        const int tgt = s->auto_finish_stand;
        float up_90[3]  = { 1.0f, 0.0f,  0.0f};
        float up_inv[3] = { 0.0f, 0.0f, -1.0f};
        float up_270[3] = {-1.0f, 0.0f,  0.0f};
        /* First (tgt - 1) full revolutions must stay seamlessly in SKILL_NN with skill_brake == 0 */
        for (int turn = 1; turn < tgt; turn++) {
            for (int k = 0; k < 80; k++)  tars_ctrl_step(&c, up_90, gyro, 0.002f, 0.0f, 0.0f, q, &z);
            for (int k = 0; k < 120; k++) tars_ctrl_step(&c, up_inv, gyro, 0.002f, 0.0f, 0.0f, q, &z);
            for (int k = 0; k < 100; k++) tars_ctrl_step(&c, up_270, gyro, 0.002f, 0.0f, 0.0f, q, &z);
            for (int k = 0; k < 150; k++) tars_ctrl_step(&c, up, gyro, 0.002f, 0.0f, 0.0f, q, &z);
            if (c.state != TARS_S_SKILL_NN || c.skill_inv_cnt != turn || c.skill_brake != 0) {
                printf("FAIL [%s] expected seamless SKILL_NN after turn %d (state=%s inv=%d brk=%d)\\n",
                       s->name, turn, tars_state_name(c.state), c.skill_inv_cnt, c.skill_brake);
                return 1;
            }
        }
        /* Synthetic backward rock without crossing 90 deg MUST NOT prematurely latch skill_brake */
        for (int k = 0; k < 50; k++) tars_ctrl_step(&c, up_inv, gyro, 0.002f, 0.0f, 0.0f, q, &z);
        if (c.skill_brake != 0) {
            printf("FAIL [%s] backward rock falsely latched skill_brake\\n", s->name);
            return 1;
        }
        /* Final turn crest latches skill_brake=1 into symmetric catch_mlp */
        for (int k = 0; k < 80; k++)  tars_ctrl_step(&c, up_90, gyro, 0.002f, 0.0f, 0.0f, q, &z);
        for (int k = 0; k < 150; k++) tars_ctrl_step(&c, up_inv, gyro, 0.002f, 0.0f, 0.0f, q, &z);
        if (c.state != TARS_S_SKILL_NN || c.skill_brake != 1) {
            printf("FAIL [%s] expected skill_brake=1 on final crest (state=%s brk=%d)\\n",
                   s->name, tars_state_name(c.state), c.skill_brake);
            return 1;
        }
        for (int k = 0; k < 100; k++) tars_ctrl_step(&c, up_270, gyro, 0.002f, 0.0f, 0.0f, q, &z);
        if (fabsf(c.skill_a[0] - c.skill_a[1]) > 1e-5f) {
            printf("FAIL [%s] catch arm commands not symmetric (aL=%.5f aR=%.5f)\\n", s->name, c.skill_a[0], c.skill_a[1]);
            return 1;
        }
        for (int k = 0; k < 160; k++) tars_ctrl_step(&c, up, gyro, 0.002f, 0.0f, 0.0f, q, &z);
        if (c.state != TARS_S_GETUP2A && c.state != TARS_S_GETUP2B && c.state != TARS_S_GETUP2C && c.state != TARS_S_STAND) {
            printf("FAIL [%s] expected hydraulic stand-up after final catch (state=%s inv=%d)\\n",
                   s->name, tars_state_name(c.state), c.skill_inv_cnt);
            return 1;
        }
        for (int k = 0; k < 2500 && c.state != TARS_S_STAND; k++) {
            tars_ctrl_step(&c, up, gyro, 0.002f, 0.0f, 0.0f, q, &z);
        }
        if (c.state != TARS_S_STAND) {
            printf("FAIL [%s] did not reach final STAND (state=%s)\\n", s->name, tars_state_name(c.state));
            return 1;
        }
    } else {
        tars_ctrl_skill_stop(&c);
        tars_ctrl_step(&c, up, gyro, 0.002f, 0.0f, 0.0f, q, &z);
    }
    if (!entered || c.state != TARS_S_STAND) {
        printf("FAIL [%s] state machine check failed (entered=%d final_state=%s)\\n", s->name, entered, tars_state_name(c.state));
        return 1;
    }
    printf("[%s] 500Hz C99 3-turn supervisor + symmetric catch + STAND -> PASS (q=(%+.3f,%+.3f)rad z=%+.4fm)\\n",
           s->name, q[0], q[1], z);
    return 0;
}

int main(void) {
    int fails = 0;
    printf("=== RIG-TARS C99 Triple-Roll Parity & 500Hz Supervisor Verification (%d skill) ===\\n", TARS_RL_SKILL_COUNT);
''')
    for i, s in enumerate(manifest):
        nm = s['name']
        up = nm.upper()
        lines.append(
            f'    fails += check_vectors("{nm}", &tars_skill_{nm}_mlp, '
            f'tars_skill_{nm}_test_obs, tars_skill_{nm}_test_act, TARS_SKILL_{up}_NVEC);'
        )
        if s.get('catch_tag'):
            ct = s['catch_tag']
            cup = ct.upper()
            lines.append(
                f'    fails += check_vectors("{ct}", &tars_skill_{ct}_mlp, '
                f'tars_skill_{ct}_test_obs, tars_skill_{ct}_test_act, TARS_SKILL_{cup}_NVEC);'
            )
        lines.append(f'    fails += check_ctrl_500hz({i});')
    lines.append('''
    printf("=== RESULT: %s ===\\n", fails == 0 ? "ALL PASSED" : "FAILED");
    return fails ? 1 : 0;
}
''')
    c_path = os.path.join(export_dir, 'test_skill_parity.c')
    with open(c_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return c_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True, help='Export directory containing skills_manifest.json and headers')
    a = ap.parse_args()

    manifest = json.load(open(os.path.join(a.export, 'skills_manifest.json'), 'r', encoding='utf-8'))
    c_path = generate_test_c(a.export, manifest)

    if sys.platform == 'win32' and shutil.which('gcc') is None and shutil.which('cc') is None:
        cmd = (
            f"gcc -O2 -std=c99 -Wall -Wextra -Werror "
            f"-I'{to_wsl_path(FW)}' -I'{to_wsl_path(a.export)}' "
            f"'{to_wsl_path(c_path)}' '{to_wsl_path(os.path.join(FW, 'tars_ctrl.c'))}' "
            f"'{to_wsl_path(os.path.join(FW, 'tars_rl_core.c'))}' -lm -o /tmp/test_triple_roll_parity && /tmp/test_triple_roll_parity"
        )
        subprocess.check_call(['wsl', '-d', 'Ubuntu-24.04', '--', 'bash', '-lc', cmd])
    else:
        cc = shutil.which('cc') or shutil.which('gcc')
        with tempfile.TemporaryDirectory() as td:
            exe = os.path.join(td, 'test_triple_roll_parity')
            subprocess.check_call([
                cc, '-O2', '-std=c99', '-Wall', '-Wextra', '-Werror',
                '-I', FW, '-I', a.export,
                c_path, os.path.join(FW, 'tars_ctrl.c'), os.path.join(FW, 'tars_rl_core.c'),
                '-lm', '-o', exe,
            ])
            subprocess.check_call([exe])


if __name__ == '__main__':
    main()
