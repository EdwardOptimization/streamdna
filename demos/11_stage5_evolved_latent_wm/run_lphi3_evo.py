"""Evolve 256 B Homeostatic NMDA Synaptic Cell L_phi3 (1,500-step scaling stability) on RTX 5090."""
from __future__ import annotations
import ctypes, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FLOATS = 64
N_POP = 128
N_WORLDS = 24
N_GENS = 1200
SEEDS = [101, 202, 303]


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_lphi3.so"
    subprocess.run(
        ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
         str(DEMO_DIR / "evolve_lphi3.cu"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.lphi3_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gseed: int):
    pc = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pc.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 7), dtype=np.float32)
    lib.lphi3_gpu_eval(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gseed),
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def evolve_seed(lib: ctypes.CDLL, seed: int) -> None:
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

        fits, mets = eval_pop(lib, pop, (seed * 1_000_003 + g * 7919 + 42) & 0xFFFFFFFFFFFFFFFF)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi]); best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, N_POP, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]
        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)

        prog = g / float(N_GENS)
        lr = 0.22 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        vel = 0.80 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > 0.35: vel *= (0.35 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        sigma = np.clip(sigma * np.exp(np.clip(0.05 * (grad_sig / (float(np.linalg.norm(grad_sig)) + 1e-8)), -0.15, 0.15)), 0.04, 0.70)

        if g % 300 == 0 or g == N_GENS - 1:
            m = mets[bi]
            print(f"  [Lphi3 S{seed} g={g:04d} {time.time()-t0:4.1f}s] fit={fits[bi]:+5.2f} | Cln={m[0]:+.2f} Spk={m[1]:+.2f} RetA={m[2]:+.2f} FrshC={m[3]:+.2f} | 300={m[4]:+.2f}->1500={m[5]:+.2f} Val={m[6]:+.3f}", flush=True)

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 999999 + 12345)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    print(f"  [DONE Lphi3 S{seed}] fresh={fc[wi]:+.2f} | Cln={m[0]:+.3f} Spk={m[1]:+.3f} RetA={m[2]:+.3f} FrshC={m[3]:+.3f} | 300={m[4]:+.3f}->1500={m[5]:+.3f} Val={m[6]:+.3f}", flush=True)
    chk[wi].astype(np.float32).tofile(OUT_DIR / f"champ_lphi3_256b_seed{seed}.bin")


if __name__ == "__main__":
    t0 = time.time()
    lib = compile_cuda()
    for sd in SEEDS:
        evolve_seed(lib, sd)
    print(f"[ALL 3 L_phi3 SEEDS COMPLETE in {time.time()-t0:.1f}s]")
