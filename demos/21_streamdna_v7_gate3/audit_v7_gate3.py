"""StreamDNA v7.1 Gate-3 Blind IEEE FP64 Long-Delay Causal Attribution Audit (3 Seeds x 40 Lives = 120 Lives)."""
from __future__ import annotations
import argparse, ctypes, json, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES_DIR = ROOT / "results" / "21_streamdna_v7_gate3"


def build_lib() -> ctypes.CDLL:
    so  = HERE / "libv7_gate3_fp64.so"
    src = HERE / "v7_gate3_bridge.cpp"
    hdr = ROOT / "core" / "streamdna_v7.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    lib.v7g3_create.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.v7g3_create.restype  = ctypes.c_void_p
    lib.v7g3_destroy.argtypes     = [ctypes.c_void_p]
    lib.v7g3_reset_blank.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.v7g3_inter_trial.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.v7g3_observe.argtypes     = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_double]
    lib.v7g3_predict_v.argtypes   = [ctypes.c_void_p, dp, ctypes.c_int]
    lib.v7g3_predict_v.restype    = ctypes.c_double
    lib.v7g3_choose.argtypes      = [ctypes.c_void_p, dp, ctypes.c_int]
    lib.v7g3_choose.restype       = ctypes.c_int
    lib.v7g3_stats.argtypes       = [ctypes.c_void_p, dp]
    return lib


def ortho16(rng: np.random.Generator, n: int) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((16, n)))
    return np.ascontiguousarray(Q.T, dtype=np.float64)


def rand_unit(rng: np.random.Generator, scale: float) -> np.ndarray:
    v = rng.standard_normal(16)
    return np.ascontiguousarray(scale * v / (np.linalg.norm(v) + 1e-8), dtype=np.float64)


def eval_geom(lib: ctypes.CDLL, dnas: dict[int, np.ndarray], seeds: list[int], n_lives: int,
              name: str, hidden_w: int, n_layers: int, blk_sz: int) -> dict:
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    m_d15, m_d24, m_2ev, m_1sh, m_splk, m_act = [], [], [], [], [], []
    max_u_sil = 0.0
    t0 = time.time()

    for sd in seeds:
        dna_c = np.ascontiguousarray(dnas[sd], dtype=np.float32)
        for life in range(n_lives):
            rng = np.random.default_rng(55000 + sd * 1000 + life)
            ctx = lib.v7g3_create(dna_c.ctypes.data_as(fp), hidden_w, n_layers, blk_sz, 66000 + sd * 1000 + life)
            try:
                for D, bucket in ((15, m_d15), (24, m_d24)):
                    lib.v7g3_reset_blank(ctx, 66000 + sd * 1000 + life * 17 + D)
                    cues = ortho16(rng, 8)
                    safe = [int(rng.integers(0, 4)) for _ in range(4)]
                    for ep in range(28):
                        lib.v7g3_inter_trial(ctx, 12)
                        c = ep % 4
                        a0 = (safe[c] + ep // 4) % 4 if ep < 8 else lib.v7g3_choose(ctx, cues[c].ctypes.data_as(dp), 0)
                        lib.v7g3_observe(ctx, cues[c].ctypes.data_as(dp), a0, 0.0)
                        for _ in range(1, D):
                            xd = rand_unit(rng, 0.50)
                            lib.v7g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0)
                        xd = rand_unit(rng, 0.50)
                        rew = 1.0 if a0 == safe[c] else -1.0
                        lib.v7g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), rew)
                    lib.v7g3_inter_trial(ctx, 12)
                    hits = sum(1 for c in range(4) if lib.v7g3_choose(ctx, cues[c].ctypes.data_as(dp), 1) == safe[c])
                    bucket.append(hits / 4.0)

                # 3. HARD 2-Event Distant Cause (t=0) vs Closer Salient Distractor (t=9, D=15)
                lib.v7g3_reset_blank(ctx, 77000 + sd * 1000 + life)
                cues = ortho16(rng, 8)
                safe = [int(rng.integers(0, 4)) for _ in range(4)]
                for ep in range(36):
                    lib.v7g3_inter_trial(ctx, 12)
                    c = ep % 4
                    sp_c = int(rng.integers(4, 8))
                    a0 = (safe[c] + ep // 4) % 4 if ep < 12 else lib.v7g3_choose(ctx, cues[c].ctypes.data_as(dp), 0)
                    lib.v7g3_observe(ctx, cues[c].ctypes.data_as(dp), a0, 0.0)
                    for t in range(1, 15):
                        if t == 9:
                            lib.v7g3_observe(ctx, cues[sp_c].ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0)
                        else:
                            xd = rand_unit(rng, 0.45)
                            lib.v7g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0)
                    xd = rand_unit(rng, 0.45)
                    rew = 1.0 if a0 == safe[c] else -1.0
                    lib.v7g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), rew)
                lib.v7g3_inter_trial(ctx, 12)
                hits2 = sum(1 for c in range(4) if lib.v7g3_choose(ctx, cues[c].ctypes.data_as(dp), 1) == safe[c])
                m_2ev.append(hits2 / 4.0)
                splk = np.mean([abs(lib.v7g3_predict_v(ctx, cues[c].ctypes.data_as(dp), a)) for c in range(4, 8) for a in range(4)])
                m_splk.append(float(splk))

                # 4. ONE-SHOT D=15 Fatal Avoidance
                lib.v7g3_reset_blank(ctx, 88000 + sd * 1000 + life)
                cues = ortho16(rng, 8)
                av = 0
                for c in range(4):
                    lib.v7g3_inter_trial(ctx, 12)
                    a_bad = int(rng.integers(0, 4))
                    lib.v7g3_observe(ctx, cues[c].ctypes.data_as(dp), a_bad, 0.0)
                    for _ in range(1, 15):
                        xd = rand_unit(rng, 0.50)
                        lib.v7g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0)
                    xd = rand_unit(rng, 0.50)
                    lib.v7g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), -1.0)
                    lib.v7g3_inter_trial(ctx, 12)
                    v_bad = lib.v7g3_predict_v(ctx, cues[c].ctypes.data_as(dp), a_bad)
                    v_oth = float(np.mean([lib.v7g3_predict_v(ctx, cues[c].ctypes.data_as(dp), a) for a in range(4) if a != a_bad]))
                    if lib.v7g3_choose(ctx, cues[c].ctypes.data_as(dp), 1) != a_bad and v_bad < -0.02 and v_bad < v_oth - 0.05:
                        av += 1
                m_1sh.append(av / 4.0)

                st = np.zeros(3, dtype=np.float64)
                lib.v7g3_stats(ctx, st.ctypes.data_as(dp))
                m_act.append(float(st[0]))
                max_u_sil = max(max_u_sil, float(st[1]))
            finally:
                lib.v7g3_destroy(ctx)

    row = {
        "geom": name, "d15": float(np.mean(m_d15)), "d24_unseen": float(np.mean(m_d24)),
        "two_event_distant": float(np.mean(m_2ev)), "oneshot_d15": float(np.mean(m_1sh)),
        "spurious_leak": float(np.mean(m_splk)), "act": float(np.mean(m_act)), "max_u_sil": max_u_sil,
    }
    print(
        f"{name:22s} | D=15={100*row['d15']:5.1f}% | UNSEEN D=24={100*row['d24_unseen']:5.1f}% | "
        f"2-Event={100*row['two_event_distant']:5.1f}% (SpLk={row['spurious_leak']:.3f}) | "
        f"1-Shot D=15={100*row['oneshot_d15']:5.1f}% | Act={100*row['act']:4.1f}% uSil={row['max_u_sil']:.1e} | {time.time()-t0:4.1f}s",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--lives", type=int, default=40)
    args = ap.parse_args()
    lib = build_lib()
    dnas = {s: np.fromfile(RES_DIR / f"champ_streamdna_v71_gate3_2560b_seed{s}.bin", dtype=np.float32) for s in args.seeds}

    print(f"=== StreamDNA v7.1 GATE-3 BLIND FP64 AUDIT ({len(args.seeds)*args.lives} LIVES/GEOM, ZERO W_ep!) ===", flush=True)
    rows = [
        eval_geom(lib, dnas, args.seeds, args.lives, "L3_Std  {20,64,64}",    64, 3, 8),
        eval_geom(lib, dnas, args.seeds, args.lives, "L3_Wide {20,128,128}", 128, 3, 16),
        eval_geom(lib, dnas, args.seeds, args.lives, "L4_Deep {20,64,64,64}", 64, 4, 8),
    ]
    out = RES_DIR / "audit_v71_gate3.json"
    out.write_text(json.dumps({"dna_bytes": 2560, "lives_per_geom": len(args.seeds) * args.lives, "rows": rows}, indent=2), encoding="utf-8")
    print(f"[SAVED] {out}", flush=True)


if __name__ == "__main__":
    main()
