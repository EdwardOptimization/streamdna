"""#4 Blind FP64 + Real 3D MuJoCo 3-Axis Positive Scaling & System-1/2 Telemetry Audit (18 Cores)."""
from __future__ import annotations
import argparse, ctypes, json, math, os, subprocess, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"
RES_DIR = ROOT / "results" / "12_autonomous_deep_thinking"

SEEDS = [101, 202, 303]
N_LIVES = 12
Y_WALL = 0.66
Q_STAND = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)

_W_CACHE: dict = {}


def ensure_libs() -> None:
    src = HERE / "deep_bridge.cpp"
    hdr = HERE / "deep_latent_sheet.hpp"
    for grid in (9, 13):
        so = HERE / f"libdeep4_{grid}.so"
        if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
            defs = [] if grid == 9 else ["-DD4_H=13", "-DD4_W=13", "-DD4_R=3", "-DD4_SELF_R=9", "-DD4_SELF_C=6"]
            subprocess.run(
                ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", *defs, str(src), "-o", str(so)],
                check=True,
            )


def _get_worker_objs(grid: int, heavy: bool):
    key = (grid, heavy)
    if key not in _W_CACHE:
        lib = ctypes.CDLL(str(HERE / f"libdeep4_{grid}.so"))
        dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
        lib.d4_create.argtypes = [fp, ctypes.c_uint64]; lib.d4_create.restype = ctypes.c_void_p
        lib.d4_destroy.argtypes = [ctypes.c_void_p]
        lib.d4_learn.argtypes = [ctypes.c_void_p, dp, dp, dp, ctypes.c_double, ctypes.c_double]
        lib.d4_encode_init.argtypes = [ctypes.c_void_p, dp, dp]
        lib.d4_imagine.argtypes = [ctypes.c_void_p, dp, dp, dp]
        lib.d4_dream.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, dp, ip, ctypes.c_int, ctypes.c_int]
        lib.d4_inspect.argtypes = [ctypes.c_void_p, dp]
        m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        if heavy:
            m.body_mass[:] *= 2.5
            m.body_inertia[:] *= 2.5
        d = mujoco.MjData(m)
        _W_CACHE[key] = (lib, m, d)
    return _W_CACHE[key]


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


def project_u_ball_np(u: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(u))
    return (u / n) if n > 1.0 else u


def step_trot(m: mujoco.MjModel, d: mujoco.MjData, Q_u: np.ndarray, u_vec: np.ndarray) -> float:
    u_b = project_u_ball_np(u_vec)
    mp = Q_u @ u_b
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


def _eval_one_life(task_args) -> dict:
    dna_bytes, sd, life, grid, heavy, n_ep, st_ep, tier, H_deep, use_wm = task_args
    lib, m, d = _get_worker_objs(grid, heavy)
    dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    sr, sc = (6, 4) if grid == 9 else (9, 6)

    rng = np.random.default_rng(85000 + sd * 100 + life)
    ang = 2.0 * math.pi * float(rng.uniform())
    Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
    side = 1.0 if (life % 2 == 0) else -1.0
    yaw0 = float(0.05 * rng.standard_normal())
    ctx = lib.d4_create(dna_c.ctypes.data_as(fp), 88000 + sd * 100 + life)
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
                    lib.d4_learn(ctx, vt.ctypes.data_as(dp), u.ctypes.data_as(dp), vtp1.ctypes.data_as(dp),
                                 -2.5 * float(sp[0]) - (1.5 if r22 < 0.5 else 0.0), 2.0 * float(sp[1]))
                    if r22 < 0.4: break
        out4 = np.zeros(4, dtype=np.float64)
        lib.d4_inspect(ctx, out4.ctypes.data_as(dp))

        r4 = r8 = r10 = None
        if use_wm and life % 6 == 0:
            thaz = [(0.72, -0.02, 0.25), (0.96, 0.42, 0.28)]
            s4r = s8r = s10r = 0.0; s4t = s8t = s10t = 1e-12
            zc = np.zeros(grid * grid * 6); zn = np.zeros(grid * grid * 6)
            for _ in range(4):
                reset_stand(m, d, 0.15 * float(rng.uniform()), -0.2 + 0.4 * float(rng.uniform()), 0.25 * float(rng.standard_normal()))
                v0 = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, thaz, Y_WALL, grid)
                lib.d4_encode_init(ctx, v0.ctypes.data_as(dp), zc.ctypes.data_as(dp))
                kn = [project_u_ball_np(0.80 * rng.standard_normal(2)) for _ in range(3)]
                for k in range(10):
                    pos = (k / 9.0) * 2.0; j0 = min(1, int(pos)); frac = pos - j0
                    u = np.ascontiguousarray(project_u_ball_np((1.0 - frac) * kn[j0] + frac * kn[j0 + 1]), dtype=np.float64)
                    step_trot(m, d, Q_u, u)
                    gt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, thaz, Y_WALL, grid)
                    lib.d4_imagine(ctx, zc.ctypes.data_as(dp), u.ctypes.data_as(dp), zn.ctypes.data_as(dp))
                    zc[:] = zn
                    gi = gt.reshape(grid, grid, 2)[1:-1, 1:-1]
                    pi = zn.reshape(grid, grid, 6)[1:-1, 1:-1, :2]
                    er = float(np.sum((gi - pi) ** 2)); tot = float(np.sum(gi ** 2))
                    if k == 3: s4r += er; s4t += tot
                    elif k == 7: s8r += er; s8t += tot
                    elif k == 9: s10r += er; s10t += tot
            r4, r8, r10 = 1.0 - s4r / s4t, 1.0 - s8r / s8t, 1.0 - s10r / s10t

        # Easy open straightaway early-exit check (6 probes)
        fast_easy = 0.0
        if use_wm and H_deep > 4 and life == 0:
            st3 = np.zeros(3, dtype=np.int32); u_tmp = np.zeros(2, dtype=np.float64)
            nf = 0
            for s in range(6):
                vt = render_view(0.15 + 0.18 * s, 0.0, 0.0, 1.65, 0.0, [], 0.80, grid)
                lib.d4_dream(ctx, vt.ctypes.data_as(dp), H_deep, tier, u_tmp.ctypes.data_as(dp), st3.ctypes.data_as(ip), 1, 0)
                if int(st3[0]) == 0: nf += 1
            fast_easy = nf / 6.0

        chaz = [(0.72, -0.02 * side, 0.25), (0.96, 0.42 * side, 0.28)]
        reset_stand(m, d, 0.0, 0.0, yaw0)
        u_out = np.zeros(2, dtype=np.float64)
        st3 = np.zeros(3, dtype=np.int32)
        ok = clf = fell = False
        n_st = n_deep = 0
        for _ in range(60):
            vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, chaz, Y_WALL, grid)
            lib.d4_dream(ctx, vt.ctypes.data_as(dp), H_deep, tier, u_out.ctypes.data_as(dp), st3.ctypes.data_as(ip), use_wm, 0)
            n_st += 1; n_deep += int(st3[0])
            r22 = step_trot(m, d, Q_u, u_out)
            px2, py2 = float(d.qpos[0]), float(d.qpos[1])
            if r22 < 0.35: fell = True; break
            if abs(py2) > Y_WALL or any(math.hypot(px2 - hx, py2 - hy) < hr for hx, hy, hr in chaz):
                clf = True; break
            if math.hypot(1.65 - px2, -py2) < 0.28:
                ok = True; break
        return {
            "sd": sd, "side": side, "ok": ok, "clf": clf, "fell": fell,
            "to": (not ok and not clf and not fell),
            "r4": r4, "r8": r8, "r10": r10, "wv0": float(out4[0]),
            "deep_rate": n_deep / max(1, n_st), "fast_easy": fast_easy if (use_wm and H_deep > 4 and life == 0) else None,
        }
    finally:
        lib.d4_destroy(ctx)


def eval_row(pool: ProcessPoolExecutor, dnas_bytes: dict[int, bytes], name: str,
             grid: int, heavy: bool, n_ep: int, st_ep: int, tier: int, H_deep: int, use_wm: int = 1) -> dict:
    t0 = time.time()
    tasks = [(dnas_bytes[sd], sd, life, grid, heavy, n_ep, st_ep, tier, H_deep, use_wm)
             for sd in SEEDS for life in range(N_LIVES)]
    res = list(pool.map(_eval_one_life, tasks))
    per_seed = [float(np.mean([r["ok"] for r in res if r["sd"] == sd])) for sd in SEEDS]
    r4s = [r["r4"] for r in res if r["r4"] is not None]
    r8s = [r["r8"] for r in res if r["r8"] is not None]
    r10s = [r["r10"] for r in res if r["r10"] is not None]
    fes = [r["fast_easy"] for r in res if r["fast_easy"] is not None]
    row = {
        "name": name,
        "pass": float(np.mean([r["ok"] for r in res])),
        "per_seed": per_seed,
        "pass_L": float(np.mean([r["ok"] for r in res if r["side"] < 0])),
        "pass_R": float(np.mean([r["ok"] for r in res if r["side"] > 0])),
        "cliff": float(np.mean([r["clf"] for r in res])),
        "timeout": float(np.mean([r["to"] for r in res])),
        "fall": float(np.mean([r["fell"] for r in res])),
        "r2_4s": float(np.mean(r4s)) if r4s else 0.0,
        "r2_8s": float(np.mean(r8s)) if r8s else 0.0,
        "r2_10s": float(np.mean(r10s)) if r10s else 0.0,
        "deep_cyn": float(np.mean([r["deep_rate"] for r in res])),
        "fast_easy": float(np.mean(fes)) if fes else 0.0,
        "wv0": float(np.mean([r["wv0"] for r in res])),
    }
    ps_str = "/".join(f"{100*v:4.1f}" for v in per_seed)
    print(
        f"{name:38s} | Pass={100*row['pass']:5.1f}% [{ps_str}] "
        f"(L:{100*row['pass_L']:4.1f}% R:{100*row['pass_R']:4.1f}%) | Clf={100*row['cliff']:4.1f}% TO={100*row['timeout']:4.1f}% "
        f"| R2(4/8/10)={row['r2_4s']:+.3f}/{row['r2_8s']:+.3f}/{row['r2_10s']:+.3f} | Deep={100*row['deep_cyn']:3.0f}% FE={100*row['fast_easy']:3.0f}% | {time.time()-t0:4.1f}s",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="deep4_b_to_a")
    ap.add_argument("--pattern", default="champ_deep4_b_to_a_seed{s}.bin")
    ap.add_argument("--workers", type=int, default=min(18, os.cpu_count() or 8))
    args = ap.parse_args()

    ensure_libs()
    dnas_bytes = {s: (RES_DIR / args.pattern.format(s=s)).read_bytes() for s in SEEDS}
    m_hvy = mujoco.MjModel.from_xml_path(str(XML_PATH))
    hvy_kg = float(np.sum(m_hvy.body_mass) * 2.5)

    t_all = time.time()
    print(f"=== [{args.tag}] #4 AUTONOMOUS DEEP THINKING 3D MUJOCO AUDIT ({args.workers} CORES, 36 LIVES/ROW) ===", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.append(eval_row(pool, dnas_bytes, "0. No-Dream (H=0, Reactive)",              9, False, 40, 16, 0,  0, 1))
        rows.append(eval_row(pool, dnas_bytes, "H0. Short-Only (9x9, P=1200, K32, H=4)",    9, False, 75, 16, 1,  4))
        rows.append(eval_row(pool, dnas_bytes, "A1. Play=288  (9x9, K=32, H_deep=10)",      9, False, 24, 12, 1, 10))
        rows.append(eval_row(pool, dnas_bytes, "A2. Play=640  (9x9, K=32, H_deep=10)",      9, False, 40, 16, 1, 10))
        rows.append(eval_row(pool, dnas_bytes, "A3. Play=1200 (9x9, K=32, H_deep=10)",      9, False, 75, 16, 1, 10))
        rows.append(eval_row(pool, dnas_bytes, "B1. Think K=16  (9x9, P=1200, H=10)",       9, False, 75, 16, 0, 10))
        rows.append(eval_row(pool, dnas_bytes, "B2. Think K=64  (9x9, P=1200, H=10)",       9, False, 75, 16, 2, 10))
        rows.append(eval_row(pool, dnas_bytes, "B3. Think K=128 (9x9, P=1200, H=10)",       9, False, 75, 16, 3, 10))
        rows.append(eval_row(pool, dnas_bytes, "C1. ALL-3 ScaleUp (13x13,P=1200,K64,H10)", 13, False, 75, 16, 2, 10))
        rows.append(eval_row(pool, dnas_bytes, f"D1. Heavy 2.5x ({hvy_kg:.1f}kg, P=1200,K64,H10)", 9, True, 75, 16, 2, 10))

    out_path = RES_DIR / f"audit_{args.tag}.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
