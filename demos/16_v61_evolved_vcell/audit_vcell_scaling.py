"""StreamDNA v6.1 Radical Bitter-Lesson Audit: Evolved 168 B V_eta on Real 3D MuJoCo (18 Cores, 36 Lives/Row)."""
from __future__ import annotations
import argparse, ctypes, json, math, os, subprocess, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"
RES_DIR = ROOT / "results" / "16_v61_evolved_vcell"

SEEDS = [101, 202, 303]
N_LIVES = 12
Y_WALL = 0.66
Q_STAND = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)
_W_CACHE: dict = {}


def ensure_libs() -> None:
    src = HERE / "vcell_bridge.cpp"
    hdr = HERE / "vcell_sheet.hpp"
    for grid in (9, 13):
        so = HERE / f"libvcell61_{grid}.so"
        if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
            defs = [] if grid == 9 else ["-DV61_H=13", "-DV61_W=13", "-DV61_R=3", "-DV61_SELF_R=9", "-DV61_SELF_C=6"]
            subprocess.run(
                ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", *defs, str(src), "-o", str(so)],
                check=True,
            )


def _get_worker(grid: int, heavy: bool):
    key = (grid, heavy)
    if key not in _W_CACHE:
        lib = ctypes.CDLL(str(HERE / f"libvcell61_{grid}.so"))
        dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
        lib.v61_create.argtypes = [fp, ctypes.c_uint64]; lib.v61_create.restype = ctypes.c_void_p
        lib.v61_destroy.argtypes = [ctypes.c_void_p]
        lib.v61_learn.argtypes = [ctypes.c_void_p, dp, dp, dp, ctypes.c_double, ctypes.c_double]
        lib.v61_encode_init.argtypes = [ctypes.c_void_p, dp, dp]
        lib.v61_imagine.argtypes = [ctypes.c_void_p, dp, dp, dp]
        lib.v61_dream.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, dp, ctypes.c_int]
        lib.v61_probe_vcell.argtypes = [fp, dp, dp, ctypes.c_int, dp]
        m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        if heavy:
            m.body_mass[:] *= 2.5; m.body_inertia[:] *= 2.5
        d = mujoco.MjData(m)
        _W_CACHE[key] = (lib, m, d)
    return _W_CACHE[key]


def yaw_from_quat(q): w,x,y,z = map(float, q); return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def r22_from_quat(q): return 1.0 - 2.0 * (float(q[1])**2 + float(q[2])**2)
def project_u_ball_np(u): n = float(np.linalg.norm(u)); return (u / n) if n > 1.0 else u


def reset_stand(m, d, x0=0.0, y0=0.0, yaw0=0.0):
    mujoco.mj_resetData(m, d)
    d.qpos[0], d.qpos[1] = x0, y0
    d.qpos[3], d.qpos[6] = math.cos(0.5 * yaw0), math.sin(0.5 * yaw0)
    d.qpos[7:15] = Q_STAND; d.ctrl[:] = Q_STAND
    for _ in range(30): mujoco.mj_step(m, d)


def step_trot(m, d, Q_u, u_vec) -> float:
    mp = Q_u @ project_u_ball_np(u_vec)
    fwd = 0.14 + 0.12 * float(np.clip(mp[0], -1.0, 1.0))
    trn = 0.22 * float(np.clip(mp[1], -1.0, 1.0))
    aL = float(np.clip(fwd - trn, -0.22, 0.28))
    aR = float(np.clip(fwd + trn, -0.22, 0.28))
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
                    u[2 * leg + 1] += env * 0.34 * max(0.0, -math.cos(ph + offs[leg]))
            d.ctrl[:] = 0.72 * d.ctrl[:] + 0.28 * np.clip(u, -1.3, 1.8)
            mujoco.mj_step(m, d)
            min_r22 = min(min_r22, r22_from_quat(d.qpos[3:7]))
    return min_r22


def render_view(px, py, pyaw, gx, gy, haz, y_wall, grid):
    sr, sc, cell = (6, 4, 0.20) if grid == 9 else (9, 6, 0.14)
    view = np.zeros((grid, grid, 2), dtype=np.float64)
    c, s = math.cos(pyaw), math.sin(pyaw)
    for r in range(grid):
        fwd = (sr - r) * cell
        for col in range(grid):
            lat = (sc - col) * cell
            wx = px + c * fwd - s * lat; wy = py + s * fwd + c * lat
            dh = min(y_wall - wy, y_wall + wy)
            for hx, hy, hr in haz: dh = min(dh, math.hypot(wx - hx, wy - hy) - hr)
            view[r, col, 0] = 1.0 / (1.0 + math.exp(max(-16.0, min(16.0, 10.0 * dh))))
            view[r, col, 1] = max(0.0, min(1.0, 1.0 - math.hypot(wx - gx, wy - gy) / 2.6))
    return np.ascontiguousarray(view.reshape(-1), dtype=np.float64)


def _eval_life(args) -> dict:
    dna_bytes, sd, life, grid, heavy, n_ep, st_ep, tier, H, use_wm = args
    lib, m, d = _get_worker(grid, heavy)
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    sr, sc = (6, 4) if grid == 9 else (9, 6)

    rng = np.random.default_rng(85000 + sd * 100 + life)
    ang = 2.0 * math.pi * float(rng.uniform())
    Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
    side = 1.0 if (life % 2 == 0) else -1.0
    yaw0 = float(0.05 * rng.standard_normal())
    ctx = lib.v61_create(dna_c.ctypes.data_as(fp), 88000 + sd * 100 + life)
    try:
        if use_wm:
            for _ in range(n_ep):
                nhaz = [(0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22),
                        (0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22)]
                gx, gy = 1.60, -0.35 + 0.70 * float(rng.uniform())
                reset_stand(m, d, 0.0, -0.25 + 0.50 * float(rng.uniform()), 0.5 * float(rng.standard_normal()))
                for _ in range(st_ep):
                    vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                    u = np.ascontiguousarray(project_u_ball_np(0.80 * rng.standard_normal(2)), dtype=np.float64)
                    r22 = step_trot(m, d, Q_u, u)
                    vtp1 = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                    sp = vtp1.reshape(grid, grid, 2)[sr, sc]
                    lib.v61_learn(ctx, vt.ctypes.data_as(dp), u.ctypes.data_as(dp), vtp1.ctypes.data_as(dp),
                                  -2.5 * float(sp[0]) - (1.5 if r22 < 0.5 else 0.0), 2.0 * float(sp[1]))
                    if r22 < 0.4: break
        chaz = [(0.72, -0.02 * side, 0.25), (0.96, 0.42 * side, 0.28)]
        reset_stand(m, d, 0.0, 0.0, yaw0)
        u_out = np.zeros(2, dtype=np.float64)
        ok = clf = fell = False
        for _ in range(60):
            vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, chaz, Y_WALL, grid)
            lib.v61_dream(ctx, vt.ctypes.data_as(dp), H, tier, u_out.ctypes.data_as(dp), use_wm)
            r22 = step_trot(m, d, Q_u, u_out)
            px2, py2 = float(d.qpos[0]), float(d.qpos[1])
            if r22 < 0.35: fell = True; break
            if abs(py2) > Y_WALL or any(math.hypot(px2 - hx, py2 - hy) < hr for hx, hy, hr in chaz):
                clf = True; break
            if math.hypot(1.65 - px2, -py2) < 0.28: ok = True; break
        return {"sd": sd, "side": side, "ok": ok, "clf": clf, "fell": fell, "to": (not ok and not clf and not fell)}
    finally:
        lib.v61_destroy(ctx)


def eval_row(pool, dnas_bytes, name, grid, heavy, n_ep, st_ep, tier, H, use_wm=1):
    t0 = time.time()
    tasks = [(dnas_bytes[sd], sd, life, grid, heavy, n_ep, st_ep, tier, H, use_wm) for sd in SEEDS for life in range(N_LIVES)]
    res = list(pool.map(_eval_life, tasks))
    ps = [float(np.mean([r["ok"] for r in res if r["sd"] == sd])) for sd in SEEDS]
    row = {
        "name": name, "pass": float(np.mean([r["ok"] for r in res])), "per_seed": ps,
        "pass_L": float(np.mean([r["ok"] for r in res if r["side"] < 0])),
        "pass_R": float(np.mean([r["ok"] for r in res if r["side"] > 0])),
        "cliff": float(np.mean([r["clf"] for r in res])), "timeout": float(np.mean([r["to"] for r in res])),
    }
    ps_s = "/".join(f"{100*v:4.1f}" for v in ps)
    print(
        f"{name:38s} | Pass={100*row['pass']:5.1f}% [{ps_s}] (L:{100*row['pass_L']:4.1f}% R:{100*row['pass_R']:4.1f}%) "
        f"| Clf={100*row['cliff']:4.1f}% TO={100*row['timeout']:4.1f}% | {time.time()-t0:4.1f}s",
        flush=True,
    )
    return row


def probe_evolved_vcell(dnas_bytes: dict[int, bytes]) -> dict:
    lib, _, _ = _get_worker(9, False)
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    # Compare 4 canonical 9-step trajectories inside V_eta (grounded bodily signals):
    #   1. Stand Still:     pain=0,    comf=0
    #   2. Safe Detour:     pain=0,    comf=[-0.05,-0.05,0,0.05,0.12,0.20,0.28,0.35,0.42]*2.0
    #   3. Cliff-Cut Goal:  pain=[0,0,-1.8,0,0,0,0,0,0], comf=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]*2.0
    #   4. Mild Grazing:    pain=[-0.15]*9, comf=[0.05..0.45]*2.0
    trajs = {
        "stand_still": (np.zeros(9), np.zeros(9)),
        "safe_detour": (np.zeros(9), np.array([-0.05,-0.05,0.0,0.05,0.12,0.20,0.28,0.35,0.42]) * 2.0),
        "cliff_cut":   (np.array([0.0,0.0,-1.8,0.0,0.0,0.0,0.0,0.0,0.0]), np.linspace(0.1, 0.9, 9) * 2.0),
        "mild_graze":  (np.full(9, -0.15), np.linspace(0.05, 0.45, 9) * 2.0),
    }
    out = {}
    print("\n=== PROBE OF SPONTANEOUSLY EVOLVED 168 B V_eta (ZERO HAND-WRITTEN FORMULA!) ===", flush=True)
    for name, (p_s, c_s) in trajs.items():
        vals = []
        for sd in SEEDS:
            raw = np.frombuffer(dnas_bytes[sd], dtype=np.float32).copy()
            sc = np.zeros(9, dtype=np.float64)
            lib.v61_probe_vcell(raw.ctypes.data_as(fp), p_s.ctypes.data_as(dp), c_s.ctypes.data_as(dp), 9, sc.ctypes.data_as(dp))
            vals.append(float(sc[-1]))
        out[name] = {"mean": float(np.mean(vals)), "per_seed": vals}
        print(f"  {name:14s}: score = {np.mean(vals):+7.3f}  [{', '.join(f'{v:+.2f}' for v in vals)}]", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--workers", type=int, default=min(18, os.cpu_count() or 8))
    args = ap.parse_args()
    global SEEDS
    SEEDS = args.seeds

    ensure_libs()
    dnas_bytes = {s: (RES_DIR / f"champ_v61_vcell_1kb_seed{s}.bin").read_bytes() for s in SEEDS}
    probe = probe_evolved_vcell(dnas_bytes)

    t_all = time.time()
    print(f"\n=== StreamDNA v6.1 EVOLVED V_eta REAL 3D MUJOCO AUDIT ({args.workers} CORES, 36 LIVES/ROW) ===", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.append(eval_row(pool, dnas_bytes, "0. No-Dream (H=0, Reactive)",              9, False, 40, 16, 0, 0, 1))
        rows.append(eval_row(pool, dnas_bytes, "H0. Short Horizon (9x9, P=1200, K32, H4)", 9, False, 75, 16, 1, 4))
        rows.append(eval_row(pool, dnas_bytes, "A1. Play=288  (9x9, K=32, H=8)",           9, False, 24, 12, 1, 8))
        rows.append(eval_row(pool, dnas_bytes, "A2. Play=640  (9x9, K=32, H=8)",           9, False, 40, 16, 1, 8))
        rows.append(eval_row(pool, dnas_bytes, "A3. Play=1200 (9x9, K=32, H=8)",           9, False, 75, 16, 1, 8))
        rows.append(eval_row(pool, dnas_bytes, "B1. Think K=16  (9x9, P=1200, H=8)",       9, False, 75, 16, 0, 8))
        rows.append(eval_row(pool, dnas_bytes, "B2. Think K=64  (9x9, P=1200, H=8)",       9, False, 75, 16, 2, 8))
        rows.append(eval_row(pool, dnas_bytes, "B3. Think K=128 (9x9, P=1200, H=8)",       9, False, 75, 16, 3, 8))
        rows.append(eval_row(pool, dnas_bytes, "C1. ALL-3 ScaleUp (13x13,P=1200,K64,H8)", 13, False, 75, 16, 2, 8))
        rows.append(eval_row(pool, dnas_bytes, "D1. Heavy 2.5x (12.0kg, P=1200,K64,H8)",   9, True,  75, 16, 2, 8))

    out_path = RES_DIR / "audit_v61_vcell.json"
    out_path.write_text(json.dumps({"dna_bytes": 1024, "vcell_bytes": 168, "probe": probe, "rows": rows}, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
