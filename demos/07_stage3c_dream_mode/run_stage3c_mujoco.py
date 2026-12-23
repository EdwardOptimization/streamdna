"""Stage-3C Blind Zero-Shot Real 3D MuJoCo Audit: Counterfactual Dream Mode (512 B DNA).

Transfers 3 independently evolved 512 B Dream Mode genomes (evolved 100% on synthetic random
bodies — ZERO MuJoCo during evolution!) directly to REAL 3D MuJoCo (puppy_quad.xml) under
strictly sparse/delayed 5 Hz feedback (50 physics ticks = 0.20 s per macro-decision):
  1. Phase 1 (Self-Supervised Nursery Babbling, ZERO caregiver / NO Scheme A):
     Each blind life randomly permutes all 6 motor channels and runs 60 exploratory 5 Hz
     steps on open ground, learning its forward physical world model W_world[4][6] strictly
     locally via our conserved 160 B zero-crutch SiLU synaptic cell L_phi (ZERO NLMS!).
  2. Phase 2 (Blind Sealed Asymmetric Canyon Cul-de-Sac in Real 3D MuJoCo, |y| < 0.66 m):
     Hazard 0 splits the canyon dead ahead; Hazard 1 completely SEALS either the Left or Right
     flank against the canyon cliff wall (creating a lethal delayed cul-de-sac invisible to
     myopic / H=0 local reflexes!). Feedback is strictly sparse/delayed (+1 goal, -1 cliff/fall).
  3. Audits ALL required Stage-3C falsification gates:
     - Zero-Retrain Dream Horizon Scaling: H = 1 -> 2 -> 4 -> 8 on exact same frozen 512 B DNA
     - Exact Zero-Torque Dreaming: max|u_think| === 0.000e+00 N*m
     - Fair Evolved No-Dream / Reactive 5 Hz Ablation (H = 0, same 512 B budget, W_world, & sensor!)
     - No-World-Model Ablation (W_world plasticity disabled -> W_world === 0 at H = 8)
     - Unseen 2.5x Heavier (7.22 kg) 3D Puppy Mass-Transfer Stress Test (zero re-evolution!)
"""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import subprocess
import time
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"
RES_DIR = ROOT / "results" / "07_stage3c_dream_mode"
RES_DIR.mkdir(parents=True, exist_ok=True)

Q_STAND = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)
Y_WALL = 0.66  # Lethal canyon cliff edges at |y| > 0.66 m

# 6 rock-solid real 3D MuJoCo 5 Hz (0.20 s = 50 ticks) quadruped synergies (randomly permuted per life!)
PRIMS = [
    ("fwd",      0.34,  0.34, 0.44, [0.0, math.pi, math.pi, 0.0], True),
    ("curve_L",  0.04,  0.40, 0.46, [math.pi, 0.0, 0.0, math.pi], False),
    ("curve_R",  0.40,  0.04, 0.46, [0.0, math.pi, math.pi, 0.0], False),
    ("sharp_L", -0.18,  0.38, 0.44, [math.pi, 0.0, 0.0, math.pi], False),
    ("sharp_R",  0.38, -0.18, 0.44, [0.0, math.pi, math.pi, 0.0], False),
    ("back",    -0.24, -0.24, 0.36, [0.0, math.pi, math.pi, 0.0], True),
]


def build_bridge() -> ctypes.CDLL:
    so = HERE / "libdream_bridge.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
         str(HERE / "dream_bridge.cpp"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    lib.dream_create.argtypes = [fp]
    lib.dream_create.restype = ctypes.c_void_p
    lib.dream_destroy.argtypes = [ctypes.c_void_p]
    lib.dream_reset_blank.argtypes = [ctypes.c_void_p]
    lib.dream_learn_transition.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ]
    lib.dream_get_world_model.argtypes = [ctypes.c_void_p, dp]
    lib.dream_choose_action.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        dp, ctypes.c_int, ctypes.c_double, ctypes.c_int, dp, dp,
    ]
    lib.dream_choose_action.restype = ctypes.c_int
    lib.dream_inspect_all_plans.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        dp, ctypes.c_int, ctypes.c_double, ctypes.c_int, dp, dp,
    ]
    lib.dream_max_u_think.argtypes = [ctypes.c_void_p]
    lib.dream_max_u_think.restype = ctypes.c_double
    lib.dream_total_steps.argtypes = [ctypes.c_void_p]
    lib.dream_total_steps.restype = ctypes.c_int
    return lib


def yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def r22_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return 1.0 - 2.0 * (x * x + y * y)


def reset_stand(m: mujoco.MjModel, d: mujoco.MjData, yaw0: float = 0.0) -> None:
    mujoco.mj_resetData(m, d)
    d.qpos[3] = math.cos(0.5 * yaw0)
    d.qpos[6] = math.sin(0.5 * yaw0)
    d.qpos[7:15] = Q_STAND
    d.ctrl[:] = Q_STAND
    for _ in range(30):
        mujoco.mj_step(m, d)


def step_5hz(m: mujoco.MjModel, d: mujoco.MjData, prim_idx: int, parity: int = 0) -> tuple[float, float, float, float]:
    _, aL, aR, lift, offs, alt_parity = PRIMS[prim_idx]
    if alt_parity and (parity % 2 == 1):
        offs = [math.pi - o for o in offs]
    x0, y0 = float(d.qpos[0]), float(d.qpos[1])
    yaw0 = yaw_from_quat(d.qpos[3:7])
    min_r22 = 1.0
    for k in range(50):  # 50 * 0.004s = 0.20s = EXACT 5 Hz!
        u = Q_STAND.copy()
        if k < 40:
            tau = k / 40.0
            ph = 4.0 * math.pi * tau
            env = math.sin(math.pi * tau) ** 0.5
            for leg in range(4):
                amp = aL if leg in (0, 2) else aR
                sw = max(0.0, -math.cos(ph + offs[leg]))
                u[2 * leg] += env * amp * math.sin(ph + offs[leg])
                u[2 * leg + 1] += env * lift * sw
        d.ctrl[:] = 0.65 * d.ctrl[:] + 0.35 * np.clip(u, -1.3, 1.8)
        mujoco.mj_step(m, d)
        r22 = r22_from_quat(d.qpos[3:7])
        if r22 < min_r22:
            min_r22 = r22
    dxw, dyw = float(d.qpos[0]) - x0, float(d.qpos[1]) - y0
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    dx_b = c0 * dxw + s0 * dyw
    dy_b = -s0 * dxw + c0 * dyw
    dyaw = math.atan2(
        math.sin(yaw_from_quat(d.qpos[3:7]) - yaw0),
        math.cos(yaw_from_quat(d.qpos[3:7]) - yaw0),
    )
    return dx_b, dy_b, dyaw, min_r22


def nursery_babble_mujoco(lib: ctypes.CDLL, ctx: ctypes.c_void_p,
                          m: mujoco.MjModel, d: mujoco.MjData,
                          perm: np.ndarray, plasticity_enabled: bool = True) -> float:
    """Phase 1: 60 self-supervised 5 Hz nursery steps (10-step sustained bouts per channel, ZERO caregiver!)."""
    lib.dream_reset_blank(ctx)
    obs_per_a = [[] for _ in range(6)]
    for a in range(6):
        reset_stand(m, d, 0.0)
        for rep in range(10):
            dx, dy, dyaw, r22 = step_5hz(m, d, int(perm[a]), parity=rep)
            obs_per_a[a].append([dx / 0.20, dy / 0.20, dyaw / 0.60, r22 - 0.50])
            lib.dream_learn_transition(ctx, a, dx, dy, dyaw, r22, 1 if plasticity_enabled else 0)

    W = np.zeros(24, dtype=np.float64)
    lib.dream_get_world_model(ctx, W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    W = W.reshape(4, 6)
    truth = np.stack([np.mean(obs_per_a[a], axis=0) for a in range(6)], axis=1)
    ss_res = float(np.sum((W - truth) ** 2))
    ss_tot = float(np.sum((truth - truth.mean(axis=1, keepdims=True)) ** 2))
    return float(1.0 - ss_res / (ss_tot + 1e-9))


def eval_arm_mujoco(lib: ctypes.CDLL, dna_path: Path, horizon: int,
                    n_lives: int = 16, mass_scale: float = 1.0,
                    plasticity_enabled: bool = True,
                    base_seed: int = 80000,
                    record_demo: bool = False) -> dict:
    dna = np.ascontiguousarray(np.fromfile(dna_path, dtype=np.float32))
    assert dna.size == 128, f"Expected 128 floats, got {dna.size}"

    m = mujoco.MjModel.from_xml_path(str(XML_PATH))
    m.body_mass[1] *= mass_scale
    d = mujoco.MjData(m)

    ctx = lib.dream_create(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    rng = np.random.default_rng(base_seed)

    wins = 0
    cliffs = 0
    falls = 0
    timeouts = 0
    r2_list = []
    steps_win = []
    max_u_think = 0.0
    total_dream_steps = 0
    demo_trace = None

    for life in range(n_lives):
        perm = rng.permutation(6)
        r2 = nursery_babble_mujoco(lib, ctx, m, d, perm, plasticity_enabled=plasticity_enabled)
        r2_list.append(r2)

        # Blind Sealed Asymmetric Canyon Cul-de-Sac (|y| < 0.66 m)
        side = 1.0 if (life % 2 == 0) else -1.0
        yaw0 = float(rng.uniform(-0.14, 0.14))
        gx = float(rng.uniform(0.94, 1.12))
        gy = float(rng.uniform(-0.08, 0.08))
        h1x = float(rng.uniform(0.41, 0.47))
        h1y = float(rng.uniform(-0.02, 0.02))
        h1r = 0.17
        h2x = h1x + float(rng.uniform(0.11, 0.16))
        h2y = side * float(rng.uniform(0.39, 0.43))
        h2r = 0.27
        haz_arr = np.array([h1x, h1y, h1r, h2x, h2y, h2r], dtype=np.float64)
        haz_ptr = haz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        reset_stand(m, d, yaw0)
        traj = [(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]))]
        dream_snapshot = None

        won = False
        for t in range(32):
            px, py = float(d.qpos[0]), float(d.qpos[1])
            pyaw = yaw_from_quat(d.qpos[3:7])
            r22_cur = r22_from_quat(d.qpos[3:7])

            best_score = ctypes.c_double(0.0)
            best_traj = np.zeros(2 * (max(1, horizon) + 1), dtype=np.float64)
            a = lib.dream_choose_action(
                ctx, px, py, pyaw, r22_cur, gx, gy, haz_ptr, 2, Y_WALL, horizon,
                ctypes.byref(best_score),
                best_traj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )

            # Capture counterfactual dream snapshot at t = 0 (decision before committing to a flank!)
            if record_demo and demo_trace is None and horizon == 8 and t == 1:
                sc36 = np.zeros(36, dtype=np.float64)
                tr36 = np.zeros(36 * 2 * (horizon + 1), dtype=np.float64)
                lib.dream_inspect_all_plans(
                    ctx, px, py, pyaw, gx, gy, haz_ptr, 2, Y_WALL, horizon,
                    sc36.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tr36.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                dream_snapshot = dict(
                    step=t, pose=[px, py, pyaw],
                    scores=sc36.tolist(),
                    trajs=tr36.reshape(36, horizon + 1, 2).tolist(),
                    best_traj=best_traj.reshape(horizon + 1, 2).tolist(),
                )

            _, _, _, min_r22 = step_5hz(m, d, int(perm[a]), parity=t)
            px, py = float(d.qpos[0]), float(d.qpos[1])
            traj.append((px, py, yaw_from_quat(d.qpos[3:7])))

            if min_r22 < 0.55:
                falls += 1
                break
            if (abs(py) > Y_WALL or
                math.hypot(px - h1x, py - h1y) < h1r or
                math.hypot(px - h2x, py - h2y) < h2r):
                cliffs += 1
                break
            if math.hypot(px - gx, py - gy) < 0.25:
                wins += 1
                steps_win.append(t + 1)
                won = True
                break
        else:
            timeouts += 1

        if record_demo and demo_trace is None and won and dream_snapshot is not None:
            demo_trace = dict(
                goal=[gx, gy],
                y_wall=Y_WALL,
                hazards=[[h1x, h1y, h1r], [h2x, h2y, h2r]],
                real_traj=traj,
                dream_snapshot=dream_snapshot,
                wm_r2=r2,
                steps=len(traj) - 1,
            )

        max_u_think = max(max_u_think, float(lib.dream_max_u_think(ctx)))
        total_dream_steps = int(lib.dream_total_steps(ctx))

    lib.dream_destroy(ctx)
    out = dict(
        n_lives=n_lives,
        pass_rate=wins / float(n_lives),
        cliff_rate=cliffs / float(n_lives),
        fall_rate=falls / float(n_lives),
        timeout_rate=timeouts / float(n_lives),
        mean_wm_r2=float(np.mean(r2_list)),
        mean_steps_win=float(np.mean(steps_win)) if steps_win else None,
        max_u_think=max_u_think,
        total_dream_steps=total_dream_steps,
    )
    if record_demo and demo_trace is not None:
        out["demo_trace"] = demo_trace
    return out


def main() -> None:
    t0 = time.time()
    lib = build_bridge()
    seeds = [101, 202, 303]
    horizons = [1, 2, 4, 8]

    print("==========================================================================")
    print(" Stage-3C Blind Zero-Shot Real 3D MuJoCo Audit (5 Hz Sealed Canyon Trap)")
    print(" Zero MuJoCo during evolution | Zero Scheme A | Zero NLMS | 512 B DNA")
    print("==========================================================================", flush=True)

    dream_by_h = {h: [] for h in horizons}
    nodream_res = []
    nowm_res = []
    heavy_res = []
    saved_demo = None

    for sd in seeds:
        dp = RES_DIR / f"champ_s3c_dream_seed{sd}.bin"
        np_path = RES_DIR / f"champ_s3c_nodream_seed{sd}.bin"
        print(f"\n--- Evo Seed {sd} ---", flush=True)

        # 1. Zero-Retrain Horizon Scaling (H = 1 -> 2 -> 4 -> 8) on REAL 3D MuJoCo
        for h in horizons:
            rec = (sd == 101 and h == 8 and saved_demo is None)
            r = eval_arm_mujoco(lib, dp, horizon=h, n_lives=16, mass_scale=1.0,
                                plasticity_enabled=True, base_seed=81000 + sd * 10 + h,
                                record_demo=rec)
            if "demo_trace" in r:
                saved_demo = r.pop("demo_trace")
            r["seed"] = sd
            dream_by_h[h].append(r)
            print(f"  Dream H={h} ({0.2*h:.1f}s) | pass={100*r['pass_rate']:5.1f}% "
                  f"cliff={100*r['cliff_rate']:4.1f}% fall={100*r['fall_rate']:4.1f}% "
                  f"WM_R2={r['mean_wm_r2']:.3f} max|u_think|={r['max_u_think']:.1e}", flush=True)

        # 2. Fair Evolved No-Dream / Reactive 5 Hz (H = 0)
        rn = eval_arm_mujoco(lib, np_path, horizon=0, n_lives=16, mass_scale=1.0,
                             plasticity_enabled=True, base_seed=82000 + sd * 10)
        rn["seed"] = sd
        nodream_res.append(rn)
        print(f"  No-Dream H=0    | pass={100*rn['pass_rate']:5.1f}% "
              f"cliff={100*rn['cliff_rate']:4.1f}% fall={100*rn['fall_rate']:4.1f}% "
              f"WM_R2={rn['mean_wm_r2']:.3f}", flush=True)

        # 3. No-World-Model Ablation (W_world === 0 at H = 8)
        rw = eval_arm_mujoco(lib, dp, horizon=8, n_lives=16, mass_scale=1.0,
                             plasticity_enabled=False, base_seed=83000 + sd * 10)
        rw["seed"] = sd
        nowm_res.append(rw)
        print(f"  No-World-Model  | pass={100*rw['pass_rate']:5.1f}% "
              f"cliff={100*rw['cliff_rate']:4.1f}% fall={100*rw['fall_rate']:4.1f}%", flush=True)

        # 4. Unseen 2.5x Heavier 7.22 kg 3D Puppy Mass-Transfer Stress Test (zero re-evolution!)
        rh = eval_arm_mujoco(lib, dp, horizon=8, n_lives=12, mass_scale=2.5,
                             plasticity_enabled=True, base_seed=84000 + sd * 10)
        rh["seed"] = sd
        heavy_res.append(rh)
        print(f"  Heavy 2.5x 7.2kg| pass={100*rh['pass_rate']:5.1f}% "
              f"cliff={100*rh['cliff_rate']:4.1f}% fall={100*rh['fall_rate']:4.1f}% "
              f"WM_R2={rh['mean_wm_r2']:.3f}", flush=True)

    def agg(lst: list[dict]) -> dict:
        pr = [x["pass_rate"] for x in lst]
        cr = [x["cliff_rate"] for x in lst]
        fr = [x["fall_rate"] for x in lst]
        r2 = [x["mean_wm_r2"] for x in lst]
        return dict(
            pass_mean=float(np.mean(pr)), pass_std=float(np.std(pr)),
            cliff_mean=float(np.mean(cr)), fall_mean=float(np.mean(fr)),
            wm_r2_mean=float(np.mean(r2)),
            max_u_think=float(max(x["max_u_think"] for x in lst)),
            per_seed=lst,
        )

    summary = dict(
        dna_bytes=512,
        dna_floats=128,
        mujoco_model="demos/02_voice_embodied_puppy/puppy_quad.xml",
        control_hz=5.0,
        y_wall_m=Y_WALL,
        lives_per_seed=16,
        total_seeds=3,
        horizon_scaling={str(h): agg(dream_by_h[h]) for h in horizons},
        dream_h8=agg(dream_by_h[8]),
        ablation_no_dream_h0=agg(nodream_res),
        ablation_no_world_model=agg(nowm_res),
        stress_heavy_2p5x_7p2kg=agg(heavy_res),
        demo_trace=saved_demo,
        elapsed_s=round(time.time() - t0, 1),
    )

    out_json = RES_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2))

    d8 = summary["dream_h8"]
    nd = summary["ablation_no_dream_h0"]
    nw = summary["ablation_no_world_model"]
    hv = summary["stress_heavy_2p5x_7p2kg"]
    print("\n================ STAGE-3C REAL 3D MUJOCO SUMMARY ================")
    print("Zero-Retrain Dream Horizon Scaling (3 seeds x 16 lives = 48 lives each):")
    for h in horizons:
        a = summary["horizon_scaling"][str(h)]
        print(f"  H={h} ({0.2*h:.1f}s): pass = {100*a['pass_mean']:5.1f}% +/- {100*a['pass_std']:4.1f}% | cliff = {100*a['cliff_mean']:4.1f}% | fall = {100*a['fall_mean']:4.1f}%")
    print(f"Fair No-Dream (H=0)   : pass = {100*nd['pass_mean']:5.1f}% +/- {100*nd['pass_std']:4.1f}% (gap: {100*(d8['pass_mean']-nd['pass_mean']):+5.1f} pp)")
    print(f"No-World-Model (W=0)  : pass = {100*nw['pass_mean']:5.1f}% +/- {100*nw['pass_std']:4.1f}% (gap: {100*(d8['pass_mean']-nw['pass_mean']):+5.1f} pp)")
    print(f"Unseen 2.5x 7.2kg Body: pass = {100*hv['pass_mean']:5.1f}% +/- {100*hv['pass_std']:4.1f}% | WM R^2 = {hv['wm_r2_mean']:.3f}")
    print(f"Exact Zero-Torque Audit: max|u_think| = {d8['max_u_think']:.3e} N*m")
    print(f"Saved -> {out_json} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
