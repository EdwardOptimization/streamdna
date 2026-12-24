"""StreamDNA v7.1 Gate-2 Blind IEEE FP64 Real 3D MuJoCo Quadruped Audit (36 Lives/Row, ZERO CEM!)."""
from __future__ import annotations
import argparse, ctypes, json, math, os, subprocess, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"
RES_DIR  = ROOT / "results" / "20_streamdna_v7_gate2"

SEEDS = [101, 202, 303]
N_LIVES = 12
Y_WALL = 0.66
Q_STAND = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)
_W_CACHE: dict = {}


def ensure_lib() -> Path:
    so  = HERE / "libv7_gate2_fp64.so"
    src = HERE / "v7_gate2_bridge.cpp"
    hdr = ROOT / "core" / "streamdna_v7.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run(
            ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(so)],
            check=True,
        )
    return so


def _get_worker(heavy: bool):
    if heavy not in _W_CACHE:
        lib = ctypes.CDLL(str(HERE / "libv7_gate2_fp64.so"))
        dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
        lib.v7g2_create.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
        lib.v7g2_create.restype  = ctypes.c_void_p
        lib.v7g2_destroy.argtypes   = [ctypes.c_void_p]
        lib.v7g2_play_step.argtypes = [ctypes.c_void_p, dp, dp, ctypes.c_double]
        lib.v7g2_decide.argtypes    = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, dp, ip]
        lib.v7g2_stats.argtypes     = [ctypes.c_void_p, dp]
        m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        if heavy:
            m.body_mass[:] *= 2.5
            m.body_inertia[:] *= 2.5
        d = mujoco.MjData(m)
        _W_CACHE[heavy] = (lib, m, d)
    return _W_CACHE[heavy]


def yaw_from_quat(q): w, x, y, z = map(float, q); return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def r22_from_quat(q): return 1.0 - 2.0 * (float(q[1])**2 + float(q[2])**2)
def project_u_ball_np(u): n = float(np.linalg.norm(u)); return (u / n) if n > 1.0 else u


def reset_stand(m, d, x0=0.0, y0=0.0, yaw0=0.0):
    mujoco.mj_resetData(m, d)
    d.qpos[0], d.qpos[1] = x0, y0
    d.qpos[3], d.qpos[6] = math.cos(0.5 * yaw0), math.sin(0.5 * yaw0)
    d.qpos[7:15] = Q_STAND; d.ctrl[:] = Q_STAND
    for _ in range(30): mujoco.mj_step(m, d)


def step_trot(m, d, Q_u, u_vec) -> float:
    if float(np.linalg.norm(u_vec)) < 1e-3:
        min_r22 = 1.0
        for _ in range(30):
            d.ctrl[:] = 0.72 * d.ctrl[:] + 0.28 * Q_STAND
            mujoco.mj_step(m, d)
            min_r22 = min(min_r22, r22_from_quat(d.qpos[3:7]))
        return min_r22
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
    dna_bytes, sd, life, grid, heavy, n_ep, st_ep, H_dream, K_cycles, hidden_w, n_layers = args
    lib, m, d = _get_worker(heavy)
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    sr, sc = (6, 4) if grid == 9 else (9, 6)

    rng = np.random.default_rng(85000 + sd * 100 + life)
    ang = 2.0 * math.pi * float(rng.uniform())
    Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
    side = 1.0 if (life % 2 == 0) else -1.0
    yaw0 = float(0.05 * rng.standard_normal())

    ctx = lib.v7g2_create(dna_c.ctypes.data_as(fp), grid, hidden_w, n_layers, 16, 88000 + sd * 100 + life)
    try:
        for _ in range(n_ep):
            nhaz = [(0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22),
                    (0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22)]
            gx, gy = 1.60, -0.35 + 0.70 * float(rng.uniform())
            reset_stand(m, d, 0.0, -0.25 + 0.50 * float(rng.uniform()), 0.5 * float(rng.standard_normal()))
            u_cur = np.zeros(2, dtype=np.float64)
            vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
            prev_comf = float(vt.reshape(grid, grid, 2)[sr, sc, 1])
            prev_r22 = 1.0
            for _ in range(st_ep):
                u_cur = project_u_ball_np(0.65 * u_cur + 0.65 * rng.standard_normal(2))
                u_c = np.ascontiguousarray(u_cur, dtype=np.float64)
                sp = vt.reshape(grid, grid, 2)[sr, sc]
                val = -2.5 * float(sp[0]) - (1.5 if prev_r22 < 0.5 else 0.0) + 2.0 * float(sp[1]) + 2.5 * (float(sp[1]) - prev_comf)
                prev_comf = float(sp[1])
                lib.v7g2_play_step(ctx, vt.ctypes.data_as(dp), u_c.ctypes.data_as(dp), val)
                prev_r22 = step_trot(m, d, Q_u, u_c)
                vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                if prev_r22 < 0.4:
                    break

        chaz = [(0.72, -0.02 * side, 0.25), (0.96, 0.42 * side, 0.28)]
        reset_stand(m, d, 0.0, 0.0, yaw0)
        u_out = np.zeros(2, dtype=np.float64)
        cy_out = ctypes.c_int(0)
        ok = clf = fell = False
        cy_list = []
        for _ in range(60):
            vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, chaz, Y_WALL, grid)
            lib.v7g2_decide(ctx, vt.ctypes.data_as(dp), H_dream, K_cycles, u_out.ctypes.data_as(dp), ctypes.byref(cy_out))
            cy_list.append(cy_out.value)
            r22 = step_trot(m, d, Q_u, u_out)
            px2, py2 = float(d.qpos[0]), float(d.qpos[1])
            if r22 < 0.35: fell = True; break
            if abs(py2) > Y_WALL or any(math.hypot(px2 - hx, py2 - hy) < hr for hx, hy, hr in chaz):
                clf = True; break
            if math.hypot(1.65 - px2, -py2) < 0.28: ok = True; break
        st = np.zeros(5, dtype=np.float64)
        lib.v7g2_stats(ctx, st.ctypes.data_as(dp))
        return {
            "sd": sd, "side": side, "ok": ok, "clf": clf, "fell": fell,
            "to": (not ok and not clf and not fell),
            "avg_cy": float(np.mean(cy_list)) if cy_list else 0.0,
            "act": float(st[1]), "max_u_sil": float(st[2]),
        }
    finally:
        lib.v7g2_destroy(ctx)


def eval_row(pool, dnas_bytes, name, grid, heavy, n_ep, st_ep, H_dream, K_cycles, hidden_w=256, n_layers=2):
    t0 = time.time()
    tasks = [(dnas_bytes[sd], sd, life, grid, heavy, n_ep, st_ep, H_dream, K_cycles, hidden_w, n_layers)
             for sd in SEEDS for life in range(N_LIVES)]
    res = list(pool.map(_eval_life, tasks))
    ps = [float(np.mean([r["ok"] for r in res if r["sd"] == sd])) for sd in SEEDS]
    row = {
        "name": name, "pass": float(np.mean([r["ok"] for r in res])), "per_seed": ps,
        "pass_L": float(np.mean([r["ok"] for r in res if r["side"] < 0])),
        "pass_R": float(np.mean([r["ok"] for r in res if r["side"] > 0])),
        "cliff": float(np.mean([r["clf"] for r in res])), "timeout": float(np.mean([r["to"] for r in res])),
        "avg_cycles": float(np.mean([r["avg_cy"] for r in res])),
        "act": float(np.mean([r["act"] for r in res])),
        "max_u_sil": float(max(r["max_u_sil"] for r in res)),
    }
    ps_s = "/".join(f"{100*v:4.1f}" for v in ps)
    print(
        f"{name:38s} | Pass={100*row['pass']:5.1f}% [{ps_s}] (L:{100*row['pass_L']:4.1f}% R:{100*row['pass_R']:4.1f}%) "
        f"| Clf={100*row['cliff']:4.1f}% TO={100*row['timeout']:4.1f}% | Cy={row['avg_cycles']:4.1f} Act={100*row['act']:4.1f}% uSil={row['max_u_sil']:.1e} | {time.time()-t0:4.1f}s",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--lives", type=int, default=12)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--workers", type=int, default=min(18, os.cpu_count() or 8))
    args = ap.parse_args()
    global SEEDS, N_LIVES
    SEEDS = args.seeds
    N_LIVES = args.lives

    ensure_lib()
    dnas_bytes = {s: (RES_DIR / f"champ_streamdna_v71_gate2_2560b_seed{s}.bin").read_bytes() for s in SEEDS}

    t_all = time.time()
    print(f"\n=== StreamDNA v7.1 GATE-2 ZERO-CEM REAL 3D MUJOCO AUDIT (L={args.layers} W={args.hidden}, {args.workers} CORES, {len(SEEDS)*N_LIVES} LIVES/ROW) ===", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.append(eval_row(pool, dnas_bytes, "0. No-Dream (H=0, Reactive)",          9, False, 40, 16, 0,  1, args.hidden, args.layers))
        rows.append(eval_row(pool, dnas_bytes, "A1. Play=288  (9x9, H=6, K=16)",       9, False, 24, 12, 6, 16, args.hidden, args.layers))
        rows.append(eval_row(pool, dnas_bytes, "A2. Play=640  (9x9, H=6, K=16)",       9, False, 40, 16, 6, 16, args.hidden, args.layers))
        rows.append(eval_row(pool, dnas_bytes, "A3. Play=1200 (9x9, H=6, K=16)",       9, False, 75, 16, 6, 16, args.hidden, args.layers))
        rows.append(eval_row(pool, dnas_bytes, "B1. Think K=4  (9x9, P=1200, H=6)",    9, False, 75, 16, 6,  4, args.hidden, args.layers))
        rows.append(eval_row(pool, dnas_bytes, "B2. Think K=24 (9x9, P=1200, H=6)",    9, False, 75, 16, 6, 24, args.hidden, args.layers))
        rows.append(eval_row(pool, dnas_bytes, "B3. Think K=48 (9x9, P=1200, H=8)",    9, False, 75, 16, 8, 48, args.hidden, args.layers))
        rows.append(eval_row(pool, dnas_bytes, "C1. Unseen 13x13 (D0=340, P=1200)",   13, False, 75, 16, 6, 24, max(args.hidden, 256), args.layers))
        rows.append(eval_row(pool, dnas_bytes, "D1. Unseen Heavy 2.5x (12kg, P=1200)", 9, True,  75, 16, 6, 24, args.hidden, args.layers))

    out_path = RES_DIR / "audit_v71_gate2.json"
    out_path.write_text(json.dumps({"dna_bytes": 2560, "layers": args.layers, "hidden": args.hidden, "rows": rows}, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
