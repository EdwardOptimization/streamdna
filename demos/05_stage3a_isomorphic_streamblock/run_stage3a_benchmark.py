"""Stage-3A Native C++17 FP64 Blind Auditor & Width-Scaling Benchmark.

Evaluates all 3 independent 512 B (128-float) evolutionary seeds for:
  1. Stage-3A Isomorphic StreamBlock (evolved continuous morphogen tau(c) gradient + silent self-critique)
  2. Fair Ablation 1: FlatTau (identical 512 B budget, morphogen gradient slopes clamped to 0.0)
  3. Fair Ablation 2: System-1 Open-Loop (same Isomorphic DNA, silent self-critique loop disabled)
  4. Zero-Retrain Width Scaling (frozen 512 B DNA scaled across N = 32 -> 64 -> 128 dot-product neurons!)

Across 32 blind randomly orthogonally rotated 24D worlds (ZERO fixed modality coordinates,
ZERO RBF, ZERO octant hash, ZERO SlowIsoSheet, ZERO NLMS!).
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES_DIR = ROOT / "results" / "05_stage3a_isomorphic_streamblock"
RES_DIR.mkdir(parents=True, exist_ok=True)


def build_fp64_lib() -> ctypes.CDLL:
    so = HERE / "libstage3a_fp64.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-DSB_USE_DOUBLE", "-fopenmp", "-shared", "-fPIC",
         "-x", "c++", str(HERE / "evolve_stage3a.cu"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.eval_stage3a_fp64.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def eval_bin(lib: ctypes.CDLL, bin_path: Path, width: int = 64, flat_tau: int = 0,
             use_loop: int = 1, n_blind: int = 32, base_seed: int = 910001) -> dict:
    assert bin_path.exists() and bin_path.stat().st_size == 512, f"Expected 512 B genome: {bin_path}"
    dna = np.frombuffer(bin_path.read_bytes(), dtype=np.float32).copy()
    out = np.zeros(8, dtype=np.float64)
    lib.eval_stage3a_fp64(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        base_seed, n_blind, width, flat_tau, use_loop,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    # Also compute exact evolved alpha(c) profile across coordinates c in [0, 1]
    def sym(x, sc): return sc * np.tanh(float(x))
    a0 = sym(dna[0], 8.5)
    a1 = 0.0 if flat_tau else sym(dna[1], 20.0)
    a2 = 0.0 if flat_tau else sym(dna[2], 4.0)
    cs = np.linspace(0.0, 1.0, width)
    alphas = np.clip(1.0 / (1.0 + np.exp(-np.clip(a0 + a1 * cs + a2 * cs * cs, -16, 16))), 0.0015, 0.98)
    taus_ms = 20.0 / alphas  # at 50 Hz (20 ms/tick)
    return {
        "acc_3s": float(out[0]),
        "acc_45s": float(out[1]),
        "acc_unseen_comp": float(out[2]),
        "ood_silence": float(out[3]),
        "mean_hops": float(out[4]),
        "max_silent_u": float(out[5]),
        "tau_ratio": float(out[6]),
        "pred_r2": float(out[7]),
        "tau_min_ms": float(np.min(taus_ms)),
        "tau_max_ms": float(np.max(taus_ms)),
        "taus_ms_profile": taus_ms.tolist(),
    }


def main() -> int:
    t0 = time.time()
    print("====================================================================")
    print("  Stage-3A Hard Gate: Isomorphic StreamBlock FP64 Blind Audit")
    print("====================================================================")
    lib = build_fp64_lib()

    iso_seeds, flat_seeds, sys1_seeds = {}, {}, {}
    for sd in (101, 202, 303):
        iso_p = RES_DIR / f"champ_s3a_isomorphic_seed{sd}.bin"
        flat_p = RES_DIR / f"champ_s3a_flattau_seed{sd}.bin"
        ri = eval_bin(lib, iso_p, width=64, flat_tau=0, use_loop=1, n_blind=32)
        rf = eval_bin(lib, flat_p, width=64, flat_tau=1, use_loop=1, n_blind=32)
        rs = eval_bin(lib, iso_p, width=64, flat_tau=0, use_loop=0, n_blind=32)
        iso_seeds[str(sd)] = ri
        flat_seeds[str(sd)] = rf
        sys1_seeds[str(sd)] = rs
        print(
            f"[seed={sd}]\n"
            f"  Isomorphic (512B) : 3.0s={100*ri['acc_3s']:5.1f}% | 4.5s={100*ri['acc_45s']:5.1f}% | "
            f"UnseenComp={100*ri['acc_unseen_comp']:5.1f}% | OOD={100*ri['ood_silence']:5.1f}% | "
            f"hops={ri['mean_hops']:.2f} | u_think={ri['max_silent_u']:.1e} | tau={ri['tau_min_ms']:.0f}->{ri['tau_max_ms']:.0f}ms ({ri['tau_ratio']:.1f}x) | predR2={ri['pred_r2']:.3f}\n"
            f"  FlatTau Ablation  : 3.0s={100*rf['acc_3s']:5.1f}% | 4.5s={100*rf['acc_45s']:5.1f}% | "
            f"UnseenComp={100*rf['acc_unseen_comp']:5.1f}% | OOD={100*rf['ood_silence']:5.1f}% | tau_ratio={rf['tau_ratio']:.1f}x\n"
            f"  System-1 OpenLoop : 3.0s={100*rs['acc_3s']:5.1f}% | 4.5s={100*rs['acc_45s']:5.1f}% | "
            f"UnseenComp={100*rs['acc_unseen_comp']:5.1f}% | hops={rs['mean_hops']:.2f}",
            flush=True,
        )

    def mean_arm(d: dict) -> dict:
        keys = ["acc_3s", "acc_45s", "acc_unseen_comp", "ood_silence", "mean_hops", "tau_ratio", "pred_r2"]
        res = {k: float(np.mean([d[s][k] for s in d])) for k in keys}
        res["max_silent_u"] = float(max(d[s]["max_silent_u"] for s in d))
        return res

    m_iso = mean_arm(iso_seeds)
    m_flat = mean_arm(flat_seeds)
    m_sys1 = mean_arm(sys1_seeds)
    print(
        f"\n[3-SEED MEAN (3 x 32 = 96 Blind Randomly-Rotated 24D Worlds)]\n"
        f"  Isomorphic StreamBlock : 3.0s={100*m_iso['acc_3s']:.1f}% | 4.5s={100*m_iso['acc_45s']:.1f}% | "
        f"UnseenComp={100*m_iso['acc_unseen_comp']:.1f}% | OOD={100*m_iso['ood_silence']:.1f}% | "
        f"hops={m_iso['mean_hops']:.2f} | tau_ratio={m_iso['tau_ratio']:.1f}x | max|u_think|={m_iso['max_silent_u']:.1e}\n"
        f"  FlatTau Ablation       : 3.0s={100*m_flat['acc_3s']:.1f}% | 4.5s={100*m_flat['acc_45s']:.1f}% | "
        f"UnseenComp={100*m_flat['acc_unseen_comp']:.1f}% | OOD={100*m_flat['ood_silence']:.1f}%\n"
        f"  System-1 Open-Loop     : 3.0s={100*m_sys1['acc_3s']:.1f}% | 4.5s={100*m_sys1['acc_45s']:.1f}% | "
        f"UnseenComp={100*m_sys1['acc_unseen_comp']:.1f}%"
    )

    # Zero-Retrain Width Scaling Check (frozen 512 B DNA scaled N = 32 -> 64 -> 128!)
    best_sd = max((101, 202, 303), key=lambda s: iso_seeds[str(s)]["acc_3s"] + iso_seeds[str(s)]["acc_unseen_comp"])
    width_scaling = {}
    print(f"\n[Zero-Retrain Width Scaling on Frozen 512 B DNA (seed={best_sd})]")
    for w in (32, 64, 128):
        rw = eval_bin(lib, RES_DIR / f"champ_s3a_isomorphic_seed{best_sd}.bin", width=w, flat_tau=0, use_loop=1, n_blind=32)
        width_scaling[str(w)] = {k: rw[k] for k in ("acc_3s", "acc_45s", "acc_unseen_comp", "ood_silence", "pred_r2", "tau_ratio")}
        print(f"  N={w:3d}: 3.0s={100*rw['acc_3s']:5.1f}% | 4.5s={100*rw['acc_45s']:5.1f}% | UnseenComp={100*rw['acc_unseen_comp']:5.1f}% | predR2={rw['pred_r2']:.3f}")

    summary = {
        "dna_bytes": 512,
        "dna_floats": 128,
        "n_blind_worlds": 32,
        "evo_seeds": [101, 202, 303],
        "best_seed": best_sd,
        "mean_isomorphic": m_iso,
        "mean_flattau": m_flat,
        "mean_system1": m_sys1,
        "seeds_isomorphic": iso_seeds,
        "seeds_flattau": flat_seeds,
        "seeds_system1": sys1_seeds,
        "width_scaling_frozen_dna": width_scaling,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {RES_DIR / 'summary.json'} ({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
