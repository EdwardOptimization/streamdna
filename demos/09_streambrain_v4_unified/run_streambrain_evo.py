"""3-Stage Biological Phylogeny PGPE-ClipUp Evolution of Grand-Unified StreamBrain v4.0 (512 B DNA).

ZERO MuJoCo during evolution! ZERO sign priors on ALL 88 brain/morphogen/dream genes!
  - Stage 1 (40 gens, mode=0): Conserve 160 B L_phi (0..39), evolve cortical PC + temporal
    morphogen tau(c_k) + OOD gate (40..71, 32 floats) from EXACT mu = 0.0!
  - Stage 2 (65 gens, mode=1): Conserve L1-L2-L3 cortex (0..71), evolve 56-float Dream Valence
    Critic D_psi (72..127) from EXACT mu = 0.0 on 6 blind Sealed Asymmetric Canyons/world
    (48 canyons/genome) using StreamBrain's OWN top-down predicted physics!
  - Stage 3 (30 gens, mode=2): UNFREEZE ALL 128 floats (512 B) for end-to-end joint co-adaptation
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
OUT_DIR = ROOT / "results" / "09_streambrain_v4_unified"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FLOATS = 128
N_POP = 64
N_WORLDS = 8
GENS_S1 = 30
GENS_S2 = 75
GENS_S3 = 25
SEEDS = [101, 202, 303]


def compile_cuda() -> ctypes.CDLL:
    so_path = DEMO_DIR / "libevolve_sb4.so"
    cu_path = DEMO_DIR / "evolve_streambrain.cu"
    cmd = [
        "nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC",
        "-std=c++17", "--use_fast_math", "-arch=native",
        str(cu_path), "-o", str(so_path),
    ]
    print("[BUILD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.sb4_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ]
    lib.sb4_gpu_eval.restype = None
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gen_seed: int, mode: int) -> tuple[np.ndarray, np.ndarray]:
    pop_c = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pop_c.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 10), dtype=np.float32)
    lib.sb4_gpu_eval(
        pop_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gen_seed), mode,
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def load_conserved_lphi() -> np.ndarray:
    p = ROOT / "results" / "04_stage25_evolved_mirror" / "champ_mirror_pure_seed303.bin"
    arr = np.fromfile(p, dtype=np.float32)
    assert arr.shape == (40,), f"Expected 40 floats in {p}, got {arr.shape}"
    return arr.copy()


def run_stage(lib: ctypes.CDLL, rng: np.random.Generator,
              mu: np.ndarray, active_mask: np.ndarray,
              n_gens: int, mode: int, lr_init: float, max_step: float,
              sig_init: float, sig_lo: float, sig_hi: float,
              seed_tag: str, seed_base: int, lphi_scale: float = 1.0) -> np.ndarray:
    sigma = np.where(active_mask, sig_init, 0.0).astype(np.float32)
    if lphi_scale < 1.0:
        sigma[:40] = np.where(active_mask[:40], 0.03, 0.0)
    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu = mu.copy()
    best_fit = -1e9
    t0 = time.time()

    for g in range(n_gens):
        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        gseed = (seed_base + g * 9176 + 1337) & 0xFFFFFFFFFFFFFFFF
        fits, mets = eval_pop(lib, pop, gseed, mode)

        c_fit = float(fits[0])
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi])
            best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        order = np.argsort(fits)
        ranks[order] = np.linspace(-0.5, 0.5, N_POP, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]

        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)
        grad_mu = np.where(active_mask, grad_mu, 0.0)
        grad_sig = np.where(active_mask, grad_sig, 0.0)
        if lphi_scale < 1.0:
            grad_mu[:40] *= lphi_scale

        prog = g / float(max(1, n_gens))
        lr_mu = lr_init * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        gn = float(np.linalg.norm(grad_mu)) + 1e-8
        vel = 0.75 * vel + lr_mu * (grad_mu / gn)
        vn = float(np.linalg.norm(vel))
        if vn > max_step:
            vel *= (max_step / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)

        sgn = float(np.linalg.norm(grad_sig)) + 1e-8
        sigma = sigma * np.exp(np.clip(0.045 * (grad_sig / sgn), -0.15, 0.15))
        sigma = np.where(active_mask, np.clip(sigma, sig_lo, sig_hi), 0.0).astype(np.float32)
        if lphi_scale < 1.0:
            sigma[:40] = np.clip(sigma[:40], 0.01, 0.05)

        if g % 5 == 0 or g == n_gens - 1:
            m = mets[bi]
            dt = time.time() - t0
            if mode == 1:
                print(
                    f"  [{seed_tag} g={g:03d} {dt:5.1f}s] fit={fits[bi]:5.2f} (ctr={c_fit:5.2f}) | "
                    f"PhysR2={m[8]:+.3f} | CanyonDream={100*m[9]:5.1f}%",
                    flush=True,
                )
            else:
                print(
                    f"  [{seed_tag} g={g:03d} {dt:5.1f}s] fit={fits[bi]:6.2f} (ctr={c_fit:6.2f}) | "
                    f"Vis={100*m[0]:3.0f}/{100*m[1]:3.0f}/{100*m[2]:3.0f}% R2={m[3]:+.2f} | "
                    f"Voi={100*m[4]:3.0f}% Rd2={100*m[5]:3.0f}% OOD={100*m[6]:3.0f}% | "
                    f"WM={100*m[7]:3.0f}% | PhysR2={m[8]:+.2f} Drm={100*m[9]:3.0f}% | a1={pop[bi,65]:+.2f}",
                    flush=True,
                )

    chk = np.stack([mu, best_mu], axis=0)
    f_chk, _ = eval_pop(lib, chk, (seed_base + 555555) & 0xFFFFFFFFFFFFFFFF, mode)
    return mu if f_chk[0] >= f_chk[1] else best_mu


def evolve_seed(lib: ctypes.CDLL, seed: int, lphi: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mu = np.zeros(N_FLOATS, dtype=np.float32)
    mu[:40] = lphi
    print(f"\n================ SEED {seed} (3-Stage Phylogeny, 512 B DNA) ================", flush=True)

    # Stage 1: Cortical PC + Temporal Morphogen tau(c) + OOD gate (32 floats from mu=0.0!)
    m1 = np.zeros(N_FLOATS, dtype=bool); m1[40:72] = True
    mu = run_stage(lib, rng, mu, m1, GENS_S1, mode=0, lr_init=0.16, max_step=0.28,
                   sig_init=0.45, sig_lo=0.06, sig_hi=0.65,
                   seed_tag=f"S{seed}-P1", seed_base=seed * 1_000_003)

    # Stage 2: Dream Valence Critic D_psi (56 floats from mu=0.0 on 6 blind canyons/world!)
    m2 = np.zeros(N_FLOATS, dtype=bool); m2[72:128] = True
    mu = run_stage(lib, rng, mu, m2, GENS_S2, mode=1, lr_init=0.18, max_step=0.30,
                   sig_init=0.45, sig_lo=0.06, sig_hi=0.65,
                   seed_tag=f"S{seed}-P2", seed_base=seed * 2_000_003)

    # Stage 3: ALL 128 floats (512 B) COMPLETELY UNFROZEN across ALL 5 pillars simultaneously!
    m3 = np.ones(N_FLOATS, dtype=bool)
    mu = run_stage(lib, rng, mu, m3, GENS_S3, mode=2, lr_init=0.055, max_step=0.09,
                   sig_init=0.10, sig_lo=0.03, sig_hi=0.20,
                   seed_tag=f"S{seed}-P3", seed_base=seed * 3_000_003, lphi_scale=0.25)

    out_bin = OUT_DIR / f"champ_streambrain_v4_seed{seed}.bin"
    mu.astype(np.float32).tofile(out_bin)
    print(f"  [SAVED] {out_bin} ({out_bin.stat().st_size} bytes, wm_a1={mu[65]:+.2f})", flush=True)
    return mu


def main() -> None:
    t_all = time.time()
    lib = compile_cuda()
    lphi = load_conserved_lphi()
    for sd in SEEDS:
        evolve_seed(lib, sd, lphi)
    print(f"\n[ALL 3 SEEDS COMPLETE in {time.time() - t_all:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
