"""2-Stage Phylogenetic PGPE-ClipUp Evolution of Zero-Crutch StreamDNA v5.0 (384 B DNA).

ZERO MuJoCo during evolution! ZERO sign priors! ZERO hand-written myelin formula!
ZERO cos/sin, ZERO sense_local_cliff, ZERO A*A enum, ZERO frozen D_psi, ZERO if(r_ood)!
  - Stage 1 (35 gens): Conserve our freshly evolved 224 B 2-output L_phi2 (0..55),
    evolve ALL 40 brain/morphogen/thalamus/dream scalars (56..95) from EXACT mu = 0.0!
  - Stage 2 (25 gens): UNFREEZE ALL 96 floats (384 B) for gentle joint co-adaptation
    across ALL 5 pillars simultaneously in ONE continuous lifetime!
Runs 3 independent seeds (101, 202, 303) on RTX 5090.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "10_streamdna_v5_zero_crutch"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FLOATS = 96
N_POP = 48
N_WORLDS = 8
GENS_S1 = 30
GENS_S2 = 20
SEEDS = [101, 202, 303]


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_v5.so"
    cu = DEMO_DIR / "evolve_v5.cu"
    cmd = ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
           str(cu), "-o", str(so)]
    print("[BUILD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.sdv5_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.sdv5_gpu_eval.restype = None
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gseed: int) -> tuple[np.ndarray, np.ndarray]:
    pc = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pc.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 10), dtype=np.float32)
    lib.sdv5_gpu_eval(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gseed),
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def load_lphi2(seed: int) -> np.ndarray:
    p = OUT_DIR / f"champ_lphi2_224b_seed{seed}.bin"
    arr = np.fromfile(p, dtype=np.float32)
    assert arr.shape == (56,), f"Expected 56 floats in {p}, got {arr.shape}"
    return arr.copy()


def evolve_seed(lib: ctypes.CDLL, seed: int, lphi2: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mu = np.zeros(N_FLOATS, dtype=np.float32)
    mu[:56] = lphi2
    sigma = np.full(N_FLOATS, 0.45, dtype=np.float32)
    sigma[:56] = 0.0
    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    total_gens = GENS_S1 + GENS_S2
    t0 = time.time()

    print(f"\n================ v5.0 SEED {seed} (384 B Zero-Crutch DNA) ================", flush=True)
    for g in range(total_gens):
        if g == GENS_S1:
            mu = best_mu.copy()
            vel[:] = 0.0
            sigma[:56] = 0.03
            sigma[56:] = np.clip(sigma[56:], 0.06, 0.22)
            print(f"  [S{seed}] ---> Stage 2: ALL 96 floats (384 B) UNFROZEN (best={best_fit:.2f})", flush=True)

        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        gseed = (seed * 1_000_003 + g * 9176 + 777) & 0xFFFFFFFFFFFFFFFF
        fits, mets = eval_pop(lib, pop, gseed)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi])
            best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, N_POP, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]
        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)

        if g < GENS_S1:
            grad_mu[:56] = 0.0; grad_sig[:56] = 0.0
            prog = g / float(GENS_S1)
            lr = 0.16 * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            max_st = 0.28
        else:
            prog = (g - GENS_S1) / float(GENS_S2)
            lr = 0.055 * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            max_st = 0.09
            grad_mu[:56] *= 0.25

        gn = float(np.linalg.norm(grad_mu)) + 1e-8
        vel = 0.75 * vel + lr * (grad_mu / gn)
        vn = float(np.linalg.norm(vel))
        if vn > max_st:
            vel *= (max_st / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)

        sgn = float(np.linalg.norm(grad_sig)) + 1e-8
        sigma = sigma * np.exp(np.clip(0.045 * (grad_sig / sgn), -0.15, 0.15))
        if g < GENS_S1:
            sigma[:56] = 0.0
            sigma[56:] = np.clip(sigma[56:], 0.06, 0.65)
        else:
            sigma[:56] = np.clip(sigma[:56], 0.01, 0.05)
            sigma[56:] = np.clip(sigma[56:], 0.04, 0.25)

        if g % 5 == 0 or g == total_gens - 1:
            m = mets[bi]
            print(
                f"  [S{seed} g={g:02d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"Vis={100*m[0]:3.0f}/{100*m[1]:3.0f}/{100*m[2]:3.0f}% R2={m[3]:+.2f} | "
                f"Voi={100*m[4]:3.0f}% Rd2={100*m[5]:3.0f}% OOD={100*m[6]:3.0f}% | "
                f"WM={100*m[7]:3.0f}% | FlwR2={m[8]:+.3f} Drm={100*m[9]:3.0f}% | a1={pop[bi,71]:+.2f}",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 888888 + 999)
    wi = 0 if fc[0] >= fc[1] else 1
    win = chk[wi]
    m = mc[wi]
    print(
        f"  [DONE S{seed}] fresh={fc[wi]:.2f} | Vis={100*m[0]:.0f}/{100*m[1]:.0f}/{100*m[2]:.0f}% R2={m[3]:+.2f} | "
        f"Voi={100*m[4]:.0f}% Rd2={100*m[5]:.0f}% OOD={100*m[6]:.0f}% | WM={100*m[7]:.0f}% | "
        f"FlwR2={m[8]:+.3f} Drm={100*m[9]:.0f}% | a1={win[71]:+.2f}",
        flush=True,
    )
    out = OUT_DIR / f"champ_streamdna_v5_384b_seed{seed}.bin"
    win.astype(np.float32).tofile(out)
    print(f"  [SAVED] {out} ({out.stat().st_size} bytes)", flush=True)
    return win


def main() -> None:
    t0 = time.time()
    lib = compile_cuda()
    for sd in SEEDS:
        lphi2 = load_lphi2(sd)
        evolve_seed(lib, sd, lphi2)
    print(f"\n[ALL 3 STREAMDNA v5.1 SEEDS COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
