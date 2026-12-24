"""Stage-4 Phylogeny Driver: Evolve 3 Independent 256 B Option-A Hierarchical Plasticity Genomes.

Zero frozen task weights, zero spatial weight sharing (Option A), zero weight transport,
zero backpropagation, zero NLMS, zero sign priors on depth morphogens!
Two-stage biological phylogeny:
  - Stage 1 (Gen 1..120): Conserve our 160 B zero-crutch SiLU cell L_phi (indices 0..39)
    while all 24 depth-morphogen & Rao-Ballard predictive-coding genes (40..63) emerge from mu = 0.0.
  - Stage 2 (Gen 121..220): Unfreeze ALL 64 floats (256 B) for joint co-adaptation of L_phi
    and the multi-layer predictive coding hierarchy.
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "08_stage4_hierarchical_plasticity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIM = 64


def build_lib() -> ctypes.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    so = HERE / "libevo_s4_cuda.so"
    subprocess.run(
        [nvcc, "-O3", "-std=c++17", "-arch=sm_89", "--maxrregcount=80",
         "--shared", "-Xcompiler", "-fPIC",
         str(HERE / "evolve_stage4.cu"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_pop_s4_cuda.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int,
        dp, dp, dp, dp, dp,
    ]
    return lib


def evolve_one(lib: ctypes.CDLL, seed: int, phi_init: np.ndarray,
               pop_n: int = 96, n_worlds: int = 6, gen_s1: int = 80, gen_s2: int = 60) -> np.ndarray:
    rng = np.random.default_rng(seed * 131 + 29)
    mu = np.zeros(DIM, dtype=np.float64)
    mu[:40] = phi_init.astype(np.float64)
    sigma = np.full(DIM, 0.55, dtype=np.float64)
    sigma[:40] = 0.0  # frozen in Stage 1

    half = pop_n // 2
    elite_k = pop_n // 4
    w_rank = np.log(elite_k + 0.5) - np.log(np.arange(1, elite_k + 1))
    w_rank /= w_rank.sum()

    fit, ab, an, aq, ar = [np.zeros(pop_n, dtype=np.float64) for _ in range(5)]
    best_val = -1e9
    best_g = mu.astype(np.float32).copy()
    t0 = time.time()
    total_gens = gen_s1 + gen_s2

    for gen in range(1, total_gens + 1):
        if gen == gen_s1 + 1:
            # Stage 2: Unfreeze ALL 64 floats (256 B) for joint co-adaptation!
            sigma[:40] = 0.08
            sigma[40:] = np.maximum(sigma[40:], 0.22)

        z = rng.standard_normal((half, DIM))
        eps = np.concatenate([z, -z], axis=0)
        pop = np.ascontiguousarray((mu[None, :] + eps * sigma[None, :]).astype(np.float32))

        base_seed = int(seed * 10_000_000 + gen * 197)
        lib.eval_pop_s4_cuda(
            pop.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pop_n, base_seed, n_worlds,
            fit.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ab.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            an.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            aq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ar.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

        order = np.argsort(fit)[::-1]
        elites = order[:elite_k]
        z_el = eps[elites]
        mu += 0.35 * sigma * (w_rank[:, None] * z_el).sum(axis=0)
        z2 = (w_rank[:, None] * (z_el ** 2 - 1.0)).sum(axis=0)
        if gen <= gen_s1:
            sigma[40:] *= np.exp(0.10 * np.clip(z2[40:], -1.0, 1.0))
            sigma[40:] = np.clip(sigma[40:], 0.04, 0.90)
            sigma[:40] = 0.0
        else:
            sigma *= np.exp(0.08 * np.clip(z2, -1.0, 1.0))
            sigma[:40] = np.clip(sigma[:40], 0.015, 0.25)
            sigma[40:] = np.clip(sigma[40:], 0.03, 0.70)

        if gen == 1 or gen % 20 == 0 or gen == gen_s1 or gen == total_gens:
            cand = np.ascontiguousarray(np.stack([mu.astype(np.float32), pop[order[0]]]), dtype=np.float32)
            vf, vb, vn, vq, vr = [np.zeros(2, dtype=np.float64) for _ in range(5)]
            lib.eval_pop_s4_cuda(
                cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                2, int(8_888_001 + seed * 41), 32,
                vf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vn.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            bi = int(np.argmax(vf))
            if vf[bi] > best_val:
                best_val = float(vf[bi])
                best_g = cand[bi].copy()
            stg = "S1" if gen <= gen_s1 else "S2"
            print(
                f"  [S4 seed={seed} {stg}] gen {gen:3d}/{total_gens} | "
                f"tr_max={fit[order[0]]:+6.2f} | val32 fit={vf[bi]:+6.2f} "
                f"Base={100*vb[bi]:5.1f}% 2ShotNov={100*vn[bi]:5.1f}% "
                f"QuadOcc={100*vq[bi]:5.1f}% OccR2={vr[bi]:+.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    out_path = OUT_DIR / f"champ_s4_hier_seed{seed}.bin"
    best_g.tofile(out_path)
    print(f"  ==> SAVED {out_path.name} ({out_path.stat().st_size} B)\n", flush=True)
    return best_g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--gen-s1", type=int, default=80)
    ap.add_argument("--gen-s2", type=int, default=60)
    args = ap.parse_args()

    phi_path = ROOT / "results" / "04_stage25_evolved_mirror" / "champ_mirror_pure_seed101.bin"
    phi_init = np.fromfile(phi_path, dtype=np.float32)
    assert phi_init.size == 40

    lib = build_lib()
    t_all = time.time()
    print("\n================ Stage-4 Option-A Evolution (256 B DNA) ================", flush=True)
    for sd in args.seeds:
        evolve_one(lib, sd, phi_init, gen_s1=args.gen_s1, gen_s2=args.gen_s2)
    print(f"[DONE] All Stage-4 evolutions finished in {time.time()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
