"""Stage-5 Blind FP64 + Real 3D MuJoCo 3-Axis Positive Scaling Law Audit (ZERO re-evolution!).
Audits the 3 independently evolved 896 B Stage-5 DNAs (L_phi3 + Evolved Local Nonlinear Latent
Cell F_theta, evolved 100% on synthetic worlds with ZERO MuJoCo!) across:
  - Axis 1: Experience Scaling (Play = 288 -> 640 -> 1200)
  - Axis 2: Think Compute Scaling (K = 16 -> 64 -> 128)
  - Axis 3: Horizon Scaling (H = 0 -> 2 -> 4 -> 6)
  - Axis 4: Cortex Sheet Resolution Scaling (9x9 -> 13x13, exact same frozen 896 B DNA!)
  - Combined ALL-3 Scale Up (13x13 + Play = 1200 + K = 64, H = 4 & H = 6!)
  - Unseen 2.5x Heavier (12.02 kg) Real 3D MuJoCo Puppy Transfer!
"""
from __future__ import annotations
import ctypes, json, math, subprocess, time
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"
RES_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"

SEEDS = [101, 202, 303]
N_LIVES = 12  # 3 seeds x 12 lives = 36 paired real 3D MuJoCo lives per row!
Y_WALL = 0.66
Q_STAND = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)


def build_lib(grid: int) -> ctypes.CDLL:
    so = HERE / f"libstage5_{grid}.so"
    defs = [] if grid == 9 else ["-DS5_H=13", "-DS5_W=13", "-DS5_R=3", "-DS5_SELF_R=9", "-DS5_SELF_C=6"]
    subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", *defs,
         str(HERE / "stage5_bridge.cpp"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    lib.s5_create.argtypes = [fp, ctypes.c_uint64]; lib.s5_create.restype = ctypes.c_void_p
    lib.s5_destroy.argtypes = [ctypes.c_void_p]
    lib.s5_learn.argtypes = [ctypes.c_void_p, dp, dp, dp, ctypes.c_double, ctypes.c_double]
    lib.s5_encode_init.argtypes = [ctypes.c_void_p, dp, dp]
    lib.s5_imagine.argtypes = [ctypes.c_void_p, dp, dp, dp]
    lib.s5_dream.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, dp, ctypes.c_int]
    lib.s5_inspect.argtypes = [ctypes.c_void_p, dp]
    return lib


def yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def r22_from_quat(q: np.ndarray) -> float:
    return 1.0 - 2.0 * (float(q[1]) ** 2 + float(q[2]) ** 2)


def reset_stand(m: mujoco.MjModel, d: mujoco.MjData, x0=0.0, y0=0.0, yaw0=0.0) -> None:
    mujoco.mj_resetData(m, d)
    d.qpos[0], d.qpos[1] = x0, y0
    d.qpos[3], d.qpos[6] = math.cos(0.5 * yaw0), math.sin(0.5 * yaw0)
    d.qpos[7:15] = Q_STAND
    d.ctrl[:] = Q_STAND
    for _ in range(30):
        mujoco.mj_step(m, d)


def step_trot(m: mujoco.MjModel, d: mujoco.MjData, Q_u: np.ndarray, u_vec: np.ndarray) -> float:
    mp = Q_u @ u_vec
    fwd = 0.14 + 0.12 * float(np.clip(mp[0], -1.0, 1.0))
    trn = 0.22 * float(np.clip(mp[1], -1.0, 1.0))
    aL = float(np.clip(fwd - trn, -0.22, 0.28))
    aR = float(np.clip(fwd + trn, -0.22, 0.28))
    lift = 0.34
    min_r22 = 1.0
    for cyc in range(3):
        offs = [0.0, math.pi, math.pi, 0.0] if (cyc % 2 == 0) else [math.pi, 0.0, 0.0, math.pi]
        for k in range(55):
            u = Q_STAND.copy()
            if k < 48:
                tau = k / 48.0; ph = 2.0 * math.pi * tau; env = math.sin(math.pi * tau) ** 0.5
                for leg in range(4):
                    amp = aL if leg in (0, 2) else aR
                    u[2 * leg] += env * amp * math.sin(ph + offs[leg])
                    u[2 * leg + 1] += env * lift * max(0.0, -math.cos(ph + offs[leg]))
            d.ctrl[:] = 0.72 * d.ctrl[:] + 0.28 * np.clip(u, -1.3, 1.8)
            mujoco.mj_step(m, d)
            min_r22 = min(min_r22, r22_from_quat(d.qpos[3:7]))
    return min_r22


def render_view(px: float, py: float, pyaw: float, gx: float, gy: float,
                haz: list[tuple[float, float, float]], y_wall: float, grid: int) -> np.ndarray:
    sr, sc, cell = (6, 4, 0.20) if grid == 9 else (9, 6, 0.14)
    view = np.zeros((grid, grid, 2), dtype=np.float64)
    c, s = math.cos(pyaw), math.sin(pyaw)
    for r in range(grid):
        fwd = (sr - r) * cell
        for col in range(grid):
            lat = (sc - col) * cell
            wx = px + c * fwd - s * lat
            wy = py + s * fwd + c * lat
            dh = min(y_wall - wy, y_wall + wy)
            for hx, hy, hr in haz:
                dh = min(dh, math.hypot(wx - hx, wy - hy) - hr)
            view[r, col, 0] = 1.0 / (1.0 + math.exp(max(-16.0, min(16.0, 10.0 * dh))))
            view[r, col, 1] = max(0.0, min(1.0, 1.0 - math.hypot(wx - gx, wy - gy) / 2.6))
    return np.ascontiguousarray(view.reshape(-1), dtype=np.float64)


def eval_row(lib: ctypes.CDLL, m: mujoco.MjModel, d: mujoco.MjData, dnas: dict[int, np.ndarray],
             name: str, grid: int, n_ep: int, st_ep: int, tier: int, H: int, use_wm: int = 1) -> dict:
    t0 = time.time()
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    sr, sc = (6, 4) if grid == 9 else (9, 6)
    passes, cliffs, tos, falls, pL, pR = [], [], [], [], [], []
    r1s, r4s, r6s, wv0s, wfms = [], [], [], [], []
    per_seed = []

    for sd in SEEDS:
        dna_c = np.ascontiguousarray(dnas[sd], dtype=np.float32)
        sp_seed = []
        for life in range(N_LIVES):
            rng = np.random.default_rng(85000 + sd * 100 + life)
            ang = 2.0 * math.pi * float(rng.uniform())
            Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
            side = 1.0 if (life % 2 == 0) else -1.0
            yaw0 = float(0.05 * rng.standard_normal())
            ctx = lib.s5_create(dna_c.ctypes.data_as(fp), 88000 + sd * 100 + life)
            try:
                if use_wm:
                    for _ in range(n_ep):
                        nhaz = [(0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22),
                                (0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22)]
                        gx, gy = 1.60, -0.35 + 0.70 * float(rng.uniform())
                        reset_stand(m, d, 0.0, -0.25 + 0.50 * float(rng.uniform()), 0.5 * float(rng.standard_normal()))
                        for _ in range(st_ep):
                            vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                            u = np.ascontiguousarray(np.clip(0.80 * rng.standard_normal(2), -1.0, 1.0), dtype=np.float64)
                            r22 = step_trot(m, d, Q_u, u)
                            vtp1 = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                            sp = vtp1.reshape(grid, grid, 2)[sr, sc]
                            lib.s5_learn(ctx, vt.ctypes.data_as(dp), u.ctypes.data_as(dp), vtp1.ctypes.data_as(dp),
                                         -2.5 * float(sp[0]) - (1.5 if r22 < 0.5 else 0.0), 2.0 * float(sp[1]))
                            if r22 < 0.4:
                                break
                out4 = np.zeros(4, dtype=np.float64)
                lib.s5_inspect(ctx, out4.ctypes.data_as(dp))
                wv0s.append(out4[0]); wfms.append(out4[2])

                if use_wm and life % 6 == 0:
                    thaz = [(0.72, -0.02, 0.25), (0.96, 0.42, 0.28)]
                    s1r = s4r = s6r = 0.0; s1t = s4t = s6t = 1e-12
                    zc = np.zeros(grid * grid * 6); zn = np.zeros(grid * grid * 6)
                    for _ in range(5):
                        reset_stand(m, d, 0.2 * float(rng.uniform()), -0.2 + 0.4 * float(rng.uniform()), 0.3 * float(rng.standard_normal()))
                        v0 = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, thaz, Y_WALL, grid)
                        lib.s5_encode_init(ctx, v0.ctypes.data_as(dp), zc.ctypes.data_as(dp))
                        for k in range(6):
                            u = np.ascontiguousarray(np.clip(0.70 * rng.standard_normal(2), -1.0, 1.0), dtype=np.float64)
                            step_trot(m, d, Q_u, u)
                            gt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, thaz, Y_WALL, grid)
                            lib.s5_imagine(ctx, zc.ctypes.data_as(dp), u.ctypes.data_as(dp), zn.ctypes.data_as(dp))
                            zc[:] = zn
                            gi = gt.reshape(grid, grid, 2)[1:-1, 1:-1]
                            pi = zn.reshape(grid, grid, 6)[1:-1, 1:-1, :2]
                            er = float(np.sum((gi - pi) ** 2)); tot = float(np.sum(gi ** 2))
                            if k == 0: s1r += er; s1t += tot
                            elif k == 3: s4r += er; s4t += tot
                            elif k == 5: s6r += er; s6t += tot
                    r1s.append(1.0 - s1r / s1t); r4s.append(1.0 - s4r / s4t); r6s.append(1.0 - s6r / s6t)

                chaz = [(0.72, -0.02 * side, 0.25), (0.96, 0.42 * side, 0.28)]
                reset_stand(m, d, 0.0, 0.0, yaw0)
                u_out = np.zeros(2, dtype=np.float64)
                ok = clf = fell = False
                for _ in range(60):
                    vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, chaz, Y_WALL, grid)
                    lib.s5_dream(ctx, vt.ctypes.data_as(dp), H, tier, u_out.ctypes.data_as(dp), use_wm)
                    r22 = step_trot(m, d, Q_u, u_out)
                    px2, py2 = float(d.qpos[0]), float(d.qpos[1])
                    if r22 < 0.35: fell = True; break
                    if abs(py2) > Y_WALL or any(math.hypot(px2 - hx, py2 - hy) < hr for hx, hy, hr in chaz):
                        clf = True; break
                    if math.hypot(1.65 - px2, -py2) < 0.28:
                        ok = True; break
                passes.append(1.0 if ok else 0.0); cliffs.append(1.0 if clf else 0.0)
                falls.append(1.0 if fell else 0.0); tos.append(1.0 if (not ok and not clf and not fell) else 0.0)
                sp_seed.append(1.0 if ok else 0.0)
                (pR if side > 0 else pL).append(1.0 if ok else 0.0)
            finally:
                lib.s5_destroy(ctx)
        per_seed.append(float(np.mean(sp_seed)))

    row = {
        "name": name, "pass": float(np.mean(passes)), "per_seed": per_seed,
        "pass_L": float(np.mean(pL)), "pass_R": float(np.mean(pR)),
        "cliff": float(np.mean(cliffs)), "timeout": float(np.mean(tos)), "fall": float(np.mean(falls)),
        "r2_1s": float(np.mean(r1s)) if r1s else 0.0,
        "r2_4s": float(np.mean(r4s)) if r4s else 0.0,
        "r2_6s": float(np.mean(r6s)) if r6s else 0.0,
        "wv0": float(np.mean(wv0s)), "wfm": float(np.mean(wfms)),
    }
    print(
        f"{name:36s} | Pass={100*row['pass']:5.1f}% [{100*per_seed[0]:4.1f}/{100*per_seed[1]:4.1f}/{100*per_seed[2]:4.1f}] "
        f"(L:{100*row['pass_L']:4.1f}% R:{100*row['pass_R']:4.1f}%) | Clf={100*row['cliff']:4.1f}% TO={100*row['timeout']:4.1f}% "
        f"| R2(1/4/6s)={row['r2_1s']:+.3f}/{row['r2_4s']:+.3f}/{row['r2_6s']:+.3f} | Wv0={row['wv0']:+.2f} Wfm={row['wfm']:.3f} | {time.time()-t0:4.1f}s",
        flush=True,
    )
    return row


def main() -> None:
    lib9 = build_lib(9)
    lib13 = build_lib(13)
    m_std = mujoco.MjModel.from_xml_path(str(XML_PATH)); d_std = mujoco.MjData(m_std)
    m_hvy = mujoco.MjModel.from_xml_path(str(XML_PATH))
    m_hvy.body_mass[:] *= 2.5; m_hvy.body_inertia[:] *= 2.5
    d_hvy = mujoco.MjData(m_hvy)
    dnas = {s: np.fromfile(RES_DIR / f"champ_stage5_896b_seed{s}.bin", dtype=np.float32) for s in SEEDS}

    print("=== STAGE-5 EVOLVED LATENT CELL (896 B DNA) — REAL 3D MUJOCO 3-AXIS SCALING AUDIT (36 LIVES/ROW) ===", flush=True)
    rows = []
    # Baseline & Reactive control
    rows.append(eval_row(lib9, m_std, d_std, dnas, "0. No-Dream (H=0, Reactive)",          9, 40, 16, 0, 0, use_wm=1))
    # Axis 1: Experience Scale (Play: 288 -> 640 -> 1200)
    rows.append(eval_row(lib9, m_std, d_std, dnas, "A1. Play=288  (9x9, K=32, H=4)",       9, 24, 12, 1, 4))
    rows.append(eval_row(lib9, m_std, d_std, dnas, "A2. Play=640  (9x9, K=32, H=4)",       9, 40, 16, 1, 4))
    rows.append(eval_row(lib9, m_std, d_std, dnas, "A3. Play=1200 (9x9, K=32, H=4)",       9, 75, 16, 1, 4))
    # Axis 2: Think Compute Scale (K: 16 -> 32 -> 64 -> 128) at Play=1200, H=6
    rows.append(eval_row(lib9, m_std, d_std, dnas, "B1. Think K=16  (9x9, P=1200, H=6)",   9, 75, 16, 0, 6))
    rows.append(eval_row(lib9, m_std, d_std, dnas, "B2. Think K=64  (9x9, P=1200, H=6)",   9, 75, 16, 2, 6))
    rows.append(eval_row(lib9, m_std, d_std, dnas, "B3. Think K=128 (9x9, P=1200, H=6)",   9, 75, 16, 3, 6))
    # Axis 3: Cortex Sheet Resolution Scale + ALL-3 COMBINED (13x13 + Play=1200 + K=64 + H=6!)
    rows.append(eval_row(lib13, m_std, d_std, dnas,"C1. ALL-3 ScaleUp (13x13,P=1200,K64,H4)", 13, 75, 16, 2, 4))
    rows.append(eval_row(lib13, m_std, d_std, dnas,"C2. ALL-3 ScaleUp (13x13,P=1200,K64,H6)", 13, 75, 16, 2, 6))
    # Unseen 2.5x Heavy 3D Puppy Mass Transfer!
    rows.append(eval_row(lib9, m_hvy, d_hvy, dnas, f"D1. Heavy 2.5x ({np.sum(m_hvy.body_mass):.1f}kg, P=1200,K64,H6)", 9, 75, 16, 2, 6))

    (RES_DIR / "stage5_scaling_audit.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[SAVED] {RES_DIR / 'stage5_scaling_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
