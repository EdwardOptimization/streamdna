"""Evolve Pure Zero-Crutch 2-Output Synaptic Cell L_phi2(x, y, yh, w, m) -> (dw, dm) [224 B].

Evolved from EXACT mu = 0.0 across 3 independent seeds (101, 202, 303) on RTX 5090.
Zero hand-written myelin/EWC formula — evolution invents BOTH the Delta Rule AND
synapse-local structural spine consolidation (m_ij) from scratch!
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

N_FLOATS = 56
N_POP = 128
N_WORLDS = 32
N_GENS = 1500
SEEDS = [101, 202, 303]


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_lphi2.so"
    cu = DEMO_DIR / "evolve_lphi2.cu"
    subprocess.run(
        ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
         str(cu), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.lphi2_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.lphi2_gpu_eval.restype = None
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gseed: int) -> tuple[np.ndarray, np.ndarray]:
    pc = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pc.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 6), dtype=np.float32)
    lib.lphi2_gpu_eval(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gseed),
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def evolve_seed(lib: ctypes.CDLL, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mu = np.zeros(N_FLOATS, dtype=np.float32)
    sigma = np.full(N_FLOATS, 0.50, dtype=np.float32)
    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    t0 = time.time()

    for g in range(N_GENS):
        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        gseed = (seed * 1_000_003 + g * 7919 + 42) & 0xFFFFFFFFFFFFFFFF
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

        prog = g / float(N_GENS)
        lr = 0.22 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        gn = float(np.linalg.norm(grad_mu)) + 1e-8
        vel = 0.80 * vel + lr * (grad_mu / gn)
        vn = float(np.linalg.norm(vel))
        if vn > 0.35:
            vel *= (0.35 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)

        sgn = float(np.linalg.norm(grad_sig)) + 1e-8
        sigma = np.clip(sigma * np.exp(np.clip(0.05 * (grad_sig / sgn), -0.15, 0.15)), 0.04, 0.70)

        if g % 250 == 0 or g == N_GENS - 1:
            m = mets[bi]
            print(
                f"  [Lphi2 S{seed} g={g:03d} {time.time()-t0:4.1f}s] fit={fits[bi]:+5.2f} (ctr={fits[0]:+5.2f}) | "
                f"Clean={m[0]:+.2f} Spike={m[1]:+.2f} RetA={m[2]:+.2f} FrshC={m[3]:+.2f} Lng400={m[4]:+.2f} | m_sep={m[5]:+.2f}",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 999999 + 12345)
    wi = 0 if fc[0] >= fc[1] else 1
    win = chk[wi]
    m = mc[wi]
    print(
        f"  [DONE Lphi2 S{seed}] fresh={fc[wi]:+.2f} | Clean={m[0]:+.3f} Spike={m[1]:+.3f} "
        f"RetA={m[2]:+.3f} FrshC={m[3]:+.3f} Lng400={m[4]:+.3f} | m_sep={m[5]:+.3f}",
        flush=True,
    )
    out = OUT_DIR / f"champ_lphi2_224b_seed{seed}.bin"
    win.astype(np.float32).tofile(out)
    return win


def main() -> None:
    t0 = time.time()
    lib = compile_cuda()
    for sd in SEEDS:
        evolve_seed(lib, sd)
    print(f"[ALL 3 L_phi2 SEEDS COMPLETE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
