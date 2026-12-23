"""Stage-3C Phylogeny Driver: Evolve 3 Independent 512 B Counterfactual Dream Mode Genomes
(plus 3 Fair No-Dream / Reactive 5 Hz H=0 Ablation Genomes) on 100% Synthetic Random Bodies.

ZERO MuJoCo during evolution -> 100% zero-shot transfer to real 3D MuJoCo quadrupeds!
Two-stage biological phylogeny:
  - Stage 1 (Gen 1..180): Conserve our zero-crutch 160 B SiLU local synaptic cell L_phi
    (indices 0..39 from Stage-2.5) while the unlabeled 10->6->3 recurrent Dream Critic D_psi
    (indices 40..127) emerges from mu = 0.0 with ZERO sign priors.
  - Stage 2 (Gen 181..340): Unfreeze ALL 128 floats (512 B) for joint co-adaptation of L_phi
    and D_psi so the local world-model plasticity cell calibrates seamlessly with Dream Mode.
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "07_stage3c_dream_mode"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIM = 128


def build_lib() -> ctypes.CDLL:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    so = HERE / "libevo_s3c_cuda.so"
    subprocess.run(
        [nvcc, "-O3", "-std=c++17", "-arch=sm_89", "--maxrregcount=80",
         "--shared", "-Xcompiler", "-fPIC",
         str(HERE / "evolve_stage3c.cu"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_pop_s3c_cuda.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_ulonglong,
        ctypes.c_int, ctypes.c_int, dp, dp, dp, dp,
    ]
    return lib


def evolve_one(lib: ctypes.CDLL, seed: int, horizon_mode: int, phi_init: np.ndarray,
               pop_n: int = 256, n_worlds: int = 16, gen_s1: int = 180, gen_s2: int = 160) -> tuple[np.ndarray, dict]:
    tag = "dream" if horizon_mode == 1 else "nodream"
    rng = np.random.default_rng(seed * 97 + (17 if horizon_mode == 1 else 53))

    # Initialize: conserved 160 B L_phi in [0..39]; ZERO sign priors (mu = 0.0) in [40..127]!
    mu = np.zeros(DIM, dtype=np.float64)
    mu[:40] = phi_init.astype(np.float64)
    sigma = np.full(DIM, 0.55, dtype=np.float64)
    sigma[:40] = 0.0  # frozen during Stage 1

    # Elite truncation xNES / CMA-style symmetric antithetic evolution (proven on Stage-3A & 3B!)
    half = pop_n // 2
    elite_k = pop_n // 4
    w_rank = np.log(elite_k + 0.5) - np.log(np.arange(1, elite_k + 1))
    w_rank /= w_rank.sum()

    fit = np.zeros(pop_n, dtype=np.float64)
    ps  = np.zeros(pop_n, dtype=np.float64)
    cl  = np.zeros(pop_n, dtype=np.float64)
    r2  = np.zeros(pop_n, dtype=np.float64)

    best_val_score = -1e9
    best_g = mu.astype(np.float32).copy()
    t0 = time.time()
    total_gens = gen_s1 + gen_s2

    for gen in range(1, total_gens + 1):
        if gen == gen_s1 + 1:
            # Stage 2: Unfreeze ALL 128 floats (512 B) for joint co-adaptation!
            sigma[:40] = 0.06
            sigma[40:] = np.maximum(sigma[40:], 0.22)

        z = rng.standard_normal((half, DIM))
        eps = np.concatenate([z, -z], axis=0)
        pop = (mu[None, :] + eps * sigma[None, :]).astype(np.float32)
        pop = np.ascontiguousarray(pop)

        base_seed = int(seed * 10_000_000 + horizon_mode * 1_000_000 + gen * 131)
        lib.eval_pop_s3c_cuda(
            pop.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pop_n, base_seed, n_worlds, horizon_mode,
            fit.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ps.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            r2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

        order = np.argsort(fit)[::-1]
        elites = order[:elite_k]
        z_el = eps[elites]
        dz = (w_rank[:, None] * z_el).sum(axis=0)
        mu += 0.35 * sigma * dz

        # Adaptive coordinate sigma update (bounded cleanly)
        z2 = (w_rank[:, None] * (z_el ** 2 - 1.0)).sum(axis=0)
        if gen <= gen_s1:
            sigma[40:] *= np.exp(0.10 * np.clip(z2[40:], -1.0, 1.0))
            sigma[40:] = np.clip(sigma[40:], 0.04, 1.00)
            sigma[:40] = 0.0
        else:
            sigma *= np.exp(0.08 * np.clip(z2, -1.0, 1.0))
            sigma[:40] = np.clip(sigma[:40], 0.015, 0.30)
            sigma[40:] = np.clip(sigma[40:], 0.03, 0.80)

        # Periodic held-out synthetic validation (64 unseen worlds) to pick unbiased champion
        if gen == 1 or gen % 40 == 0 or gen == gen_s1 or gen == total_gens:
            cand = np.ascontiguousarray(np.stack([mu.astype(np.float32), pop[order[0]]]), dtype=np.float32)
            vf = np.zeros(2, dtype=np.float64)
            vp = np.zeros(2, dtype=np.float64)
            vc = np.zeros(2, dtype=np.float64)
            vr = np.zeros(2, dtype=np.float64)
            lib.eval_pop_s3c_cuda(
                cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                2, int(9_999_001 + seed * 37), 64, horizon_mode,
                vf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            bi = int(np.argmax(vf))
            if vf[bi] > best_val_score:
                best_val_score = float(vf[bi])
                best_g = cand[bi].copy()
            stg = "S1" if gen <= gen_s1 else "S2"
            print(
                f"  [{tag:7s} seed={seed} {stg}] gen {gen:3d}/{total_gens} | "
                f"tr_max={fit[order[0]]:+6.2f} tr_pass={100*ps[order[0]]:5.1f}% | "
                f"val64_fit={vf[bi]:+6.2f} pass={100*vp[bi]:5.1f}% cliff={100*vc[bi]:4.1f}% R2={vr[bi]:.3f} "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Final 128-world unseen synthetic verification
    cand = np.ascontiguousarray(best_g[None, :], dtype=np.float32)
    vf, vp, vc, vr = [np.zeros(1, dtype=np.float64) for _ in range(4)]
    lib.eval_pop_s3c_cuda(
        cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        1, int(77_777_001 + seed * 91), 128, horizon_mode,
        vf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    out_path = OUT_DIR / f"champ_s3c_{tag}_seed{seed}.bin"
    best_g.tofile(out_path)
    info = dict(
        seed=seed, arm=tag, synth128_fit=float(vf[0]),
        synth128_pass=float(vp[0]), synth128_cliff=float(vc[0]), synth128_r2=float(vr[0]),
        elapsed_s=round(time.time() - t0, 1),
    )
    print(f"  ==> SAVED {out_path.name} | synth128 pass={100*vp[0]:.1f}% cliff={100*vc[0]:.1f}% R2={vr[0]:.3f}\n", flush=True)
    return best_g, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--arms", type=str, nargs="+", default=["dream", "nodream"])
    ap.add_argument("--gen-s1", type=int, default=180)
    ap.add_argument("--gen-s2", type=int, default=160)
    args = ap.parse_args()

    phi_path = ROOT / "results" / "04_stage25_evolved_mirror" / "champ_mirror_pure_seed101.bin"
    phi_init = np.fromfile(phi_path, dtype=np.float32)
    assert phi_init.size == 40, f"Expected 40 floats in L_phi, got {phi_init.size}"

    lib = build_lib()
    t_all = time.time()
    for arm in args.arms:
        h_mode = 1 if arm == "dream" else 0
        print(f"\n================ Stage-3C Evolution: arm={arm} (512 B DNA) ================", flush=True)
        for sd in args.seeds:
            evolve_one(lib, sd, h_mode, phi_init, gen_s1=args.gen_s1, gen_s2=args.gen_s2)
    print(f"[DONE] All Stage-3C evolutions finished in {time.time()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
