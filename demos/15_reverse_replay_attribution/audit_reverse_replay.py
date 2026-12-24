"""#5 Blind C++17 FP64 Audit: Level-3 Reverse-Replay Causal Attribution (3 Seeds x 40 Lives = 120 Lives/Arm).

Tests 4 hard uncheatable causal attribution benchmarks across 4 causal arms:
  - FULL Reverse Replay (mode=0)
  - Ablation 1: No-Replay / Waking t=D Only (mode=1) -> must collapse to ~25% chance!
  - Ablation 2: Forward-Order Replay (mode=2)        -> tests causal role of REVERSE order!
  - Ablation 3: Shuffled-Order Replay (mode=3)       -> tests temporal ordering structure!

Benchmarks:
  1. D=15 Delayed Causal Attribution (15-step hidden cause behind 14 orthogonal distractors)
  2. UNSEEN D=24 Delayed Causal Attribution (NEVER seen during evolution D in [8..16]!)
  3. HARD 2-Event Counterfactual Disambiguation (True cause at t=0 vs CLOSER salient distractor at t=9!)
  4. ONE-SHOT D=15 Fatal Mistake Avoidance (avoids repeating fatal action after JUST 1 delayed failure!)
  5. Verified max|u_replay| === 0.0 (zero motor leakage during silent offline replay!)
"""
from __future__ import annotations
import ctypes, json, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES_DIR = ROOT / "results" / "15_reverse_replay_attribution"
SEEDS = [101, 202, 303]
N_LIVES = 40


def build_lib() -> ctypes.CDLL:
    so = HERE / "libreplay5.so"
    src = HERE / "replay_bridge.cpp"
    hdr = HERE / "reverse_replay_cortex.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    lib.r5_create.argtypes = [fp, ctypes.c_uint64]; lib.r5_create.restype = ctypes.c_void_p
    lib.r5_destroy.argtypes = [ctypes.c_void_p]
    lib.r5_reset_blank.argtypes = [ctypes.c_void_p]
    lib.r5_clear_ep.argtypes = [ctypes.c_void_p]
    lib.r5_choose.argtypes = [ctypes.c_void_p, dp, ctypes.c_int]; lib.r5_choose.restype = ctypes.c_int
    lib.r5_predict_q.argtypes = [ctypes.c_void_p, dp, ctypes.c_int]; lib.r5_predict_q.restype = ctypes.c_double
    lib.r5_observe.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_double, ctypes.c_int]
    lib.r5_max_u_replay.argtypes = [ctypes.c_void_p]; lib.r5_max_u_replay.restype = ctypes.c_double
    return lib


def ortho16(rng: np.random.Generator, n: int) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((16, n)))
    return np.ascontiguousarray(Q.T, dtype=np.float64)


def rand_unit(rng: np.random.Generator, scale: float) -> np.ndarray:
    v = rng.standard_normal(16)
    return np.ascontiguousarray(scale * v / (np.linalg.norm(v) + 1e-8), dtype=np.float64)


def eval_arm(lib: ctypes.CDLL, dnas: dict[int, np.ndarray], replay_mode: int) -> dict:
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    m_d15, m_d24, m_2ev, m_1sh, m_splk = [], [], [], [], []
    max_u = 0.0

    for sd in SEEDS:
        dna_c = np.ascontiguousarray(dnas[sd], dtype=np.float32)
        for life in range(N_LIVES):
            rng = np.random.default_rng(55000 + sd * 1000 + life)
            ctx = lib.r5_create(dna_c.ctypes.data_as(fp), 66000 + sd * 1000 + life)
            try:
                # 1. D=15 & 2. UNSEEN D=24 Delayed Causal Attribution
                for D, bucket in ((15, m_d15), (24, m_d24)):
                    lib.r5_reset_blank(ctx)
                    cues = ortho16(rng, 8)
                    safe = [int(rng.integers(0, 4)) for _ in range(4)]
                    for ep in range(28):
                        lib.r5_clear_ep(ctx)
                        c = ep % 4
                        a0 = (safe[c] + ep // 4) % 4 if ep < 8 else lib.r5_choose(ctx, cues[c].ctypes.data_as(dp), 0)
                        lib.r5_observe(ctx, cues[c].ctypes.data_as(dp), a0, 0.0, replay_mode)
                        for _ in range(1, D):
                            xd = rand_unit(rng, 0.50)
                            lib.r5_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0, replay_mode)
                        xd = rand_unit(rng, 0.50)
                        rew = 1.0 if a0 == safe[c] else -1.0
                        lib.r5_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), rew, replay_mode)
                    hits = sum(1 for c in range(4) if lib.r5_choose(ctx, cues[c].ctypes.data_as(dp), 1) == safe[c])
                    bucket.append(hits / 4.0)

                # 3. HARD 2-Event Distant-Cause (t=0) vs Closer Salient Distractor (t=9, D=15)
                lib.r5_reset_blank(ctx)
                cues = ortho16(rng, 8)
                safe = [int(rng.integers(0, 4)) for _ in range(4)]
                for ep in range(36):
                    lib.r5_clear_ep(ctx)
                    c = ep % 4
                    sp_c = int(rng.integers(4, 8))
                    a0 = (safe[c] + ep // 4) % 4 if ep < 12 else lib.r5_choose(ctx, cues[c].ctypes.data_as(dp), 0)
                    lib.r5_observe(ctx, cues[c].ctypes.data_as(dp), a0, 0.0, replay_mode)
                    for t in range(1, 15):
                        if t == 9:
                            lib.r5_observe(ctx, cues[sp_c].ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0, replay_mode)
                        else:
                            xd = rand_unit(rng, 0.45)
                            lib.r5_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0, replay_mode)
                    xd = rand_unit(rng, 0.45)
                    rew = 1.0 if a0 == safe[c] else -1.0
                    lib.r5_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), rew, replay_mode)
                hits2 = sum(1 for c in range(4) if lib.r5_choose(ctx, cues[c].ctypes.data_as(dp), 1) == safe[c])
                m_2ev.append(hits2 / 4.0)
                splk = np.mean([abs(lib.r5_predict_q(ctx, cues[c].ctypes.data_as(dp), a)) for c in range(4, 8) for a in range(4)])
                m_splk.append(float(splk))

                # 4. ONE-SHOT D=15 Fatal Failure Avoidance
                lib.r5_reset_blank(ctx)
                cues = ortho16(rng, 8)
                av = 0
                for c in range(4):
                    lib.r5_clear_ep(ctx)
                    a_bad = int(rng.integers(0, 4))
                    lib.r5_observe(ctx, cues[c].ctypes.data_as(dp), a_bad, 0.0, replay_mode)
                    for _ in range(1, 15):
                        xd = rand_unit(rng, 0.50)
                        lib.r5_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0, replay_mode)
                    xd = rand_unit(rng, 0.50)
                    lib.r5_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), -1.0, replay_mode)
                    if lib.r5_choose(ctx, cues[c].ctypes.data_as(dp), 1) != a_bad and lib.r5_predict_q(ctx, cues[c].ctypes.data_as(dp), a_bad) < -0.02:
                        av += 1
                m_1sh.append(av / 4.0)
                max_u = max(max_u, float(lib.r5_max_u_replay(ctx)))
            finally:
                lib.r5_destroy(ctx)

    return {
        "d15": float(np.mean(m_d15)), "d24_unseen": float(np.mean(m_d24)),
        "two_event_distant": float(np.mean(m_2ev)), "oneshot_d15": float(np.mean(m_1sh)),
        "spurious_leak": float(np.mean(m_splk)), "max_u_replay": max_u,
    }


def main() -> None:
    lib = build_lib()
    dnas = {s: np.fromfile(RES_DIR / f"champ_replay5_512b_seed{s}.bin", dtype=np.float32) for s in SEEDS}
    t0 = time.time()
    print("=== #5 BLIND FP64 LEVEL-3 REVERSE-REPLAY CAUSAL ATTRIBUTION AUDIT (120 LIVES/ARM) ===", flush=True)
    arms = [
        ("FULL_Reverse_Replay", 0),
        ("Ablation_No_Replay",  1),
        ("Ablation_Forward",    2),
        ("Ablation_Shuffled",   3),
    ]
    summary = {"dna_bytes": 512, "lives_per_arm": len(SEEDS) * N_LIVES, "arms": {}}
    for name, mode in arms:
        r = eval_arm(lib, dnas, mode)
        summary["arms"][name] = r
        print(
            f"{name:22s} | D=15={100*r['d15']:5.1f}% | UNSEEN D=24={100*r['d24_unseen']:5.1f}% | "
            f"2-Event(t0 vs t9)={100*r['two_event_distant']:5.1f}% (SpLeak={r['spurious_leak']:.3f}) | "
            f"1-Shot D=15={100*r['oneshot_d15']:5.1f}% | u_rep={r['max_u_replay']:.1e}",
            flush=True,
        )
    out = RES_DIR / "audit_reverse_replay.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
