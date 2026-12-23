"""Evolve Stage-5 Bitter-Lesson Local Nonlinear Latent Cell F_theta (896 B DNA) on RTX 5090.
ZERO MuJoCo during evolution! Conserves freshly evolved 256 B L_phi3, evolves 12->8->6 F_theta
+ 16 scalars from EXACT mu = 0.0 across 3 independent seeds (101, 202, 303).
"""
from __future__ import annotations
import ctypes, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FLOATS = 224
N_POP = 48
N_WORLDS = 8
GENS_S1 = 45
GENS_S2 = 15
SEEDS = [101, 202, 303]


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_stage5.so"
    cmd = ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
           str(DEMO_DIR / "evolve_stage5.cu"), "-o", str(so)]
    print("[BUILD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so))
    lib.stage5_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gseed: int):
    pc = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pc.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 6), dtype=np.float32)
    lib.stage5_gpu_eval(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gseed),
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def evolve_seed(lib: ctypes.CDLL, seed: int) -> None:
    lphi3 = np.fromfile(OUT_DIR / f"champ_lphi3_256b_seed{seed}.bin", dtype=np.float32)
    assert lphi3.shape == (64,)
    rng = np.random.default_rng(seed)
    mu = np.zeros(N_FLOATS, dtype=np.float32)
    mu[:64] = lphi3
    sigma = np.full(N_FLOATS, 0.14, dtype=np.float32)
    sigma[:64] = 0.0
    sigma[208:] = 0.35
    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    total_gens = GENS_S1 + GENS_S2
    t0 = time.time()

    print(f"\n================ STAGE-5 SEED {seed} (896 B Evolved Latent Cell DNA) ================", flush=True)
    for g in range(total_gens):
        if g == GENS_S1:
            mu = best_mu.copy(); vel[:] = 0.0
            sigma[:64] = 0.025
            sigma[64:] = np.clip(sigma[64:], 0.05, 0.20)
            print(f"  [S{seed}] ---> Stage 2: ALL 224 floats UNFROZEN (best={best_fit:.2f})", flush=True)

        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        fits, mets = eval_pop(lib, pop, (seed * 1_000_003 + g * 9176 + 777) & 0xFFFFFFFFFFFFFFFF)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi]); best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, N_POP, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]
        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)

        if g < GENS_S1:
            grad_mu[:64] = 0.0; grad_sig[:64] = 0.0
            prog = g / float(GENS_S1)
            lr = 0.16 * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            max_st = 0.25
        else:
            prog = (g - GENS_S1) / float(GENS_S2)
            lr = 0.05 * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            max_st = 0.08
            grad_mu[:64] *= 0.25

        vel = 0.75 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > max_st: vel *= (max_st / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        sigma = sigma * np.exp(np.clip(0.045 * (grad_sig / (float(np.linalg.norm(grad_sig)) + 1e-8)), -0.15, 0.15))
        if g < GENS_S1:
            sigma[:64] = 0.0; sigma[64:] = np.clip(sigma[64:], 0.05, 0.55)
        else:
            sigma[:64] = np.clip(sigma[:64], 0.01, 0.04); sigma[64:] = np.clip(sigma[64:], 0.03, 0.20)

        if g % 10 == 0 or g == total_gens - 1:
            m = mets[bi]
            print(
                f"  [S{seed} g={g:02d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"R2(1/4/6s)={m[0]:+.3f}/{m[1]:+.3f}/{m[2]:+.3f} | Pass(H4/H6)={100*m[3]:3.0f}%/{100*m[4]:3.0f}% | Prog={100*m[5]:3.0f}%",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 888888 + 999)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    print(
        f"  [DONE S{seed}] fresh={fc[wi]:.2f} | R2(1/4/6s)={m[0]:+.3f}/{m[1]:+.3f}/{m[2]:+.3f} | "
        f"Pass(H4/H6)={100*m[3]:.0f}%/{100*m[4]:.0f}% | Prog={100*m[5]:.0f}%",
        flush=True,
    )
    out = OUT_DIR / f"champ_stage5_896b_seed{seed}.bin"
    chk[wi].astype(np.float32).tofile(out)


if __name__ == "__main__":
    t0 = time.time()
    lib = compile_cuda()
    for sd in SEEDS:
        evolve_seed(lib, sd)
    print(f"\n[ALL 3 STAGE-5 SEEDS COMPLETE in {time.time()-t0:.1f}s]", flush=True)
