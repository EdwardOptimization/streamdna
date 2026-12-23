"""#5 Outer Evolution Driver (PGPE on RTX 5090): Level-3 Reverse-Replay Causal Attribution (512 B DNA)."""
from __future__ import annotations
import argparse, ctypes, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "15_reverse_replay_attribution"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FLOATS = 128
N_POP = 96
N_WORLDS = 16


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_replay5.so"
    src = DEMO_DIR / "evolve_replay.cu"
    hdr = DEMO_DIR / "reverse_replay_cortex.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run(
            ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
             str(src), "-o", str(so)],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    lib.replay5_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gseed: int):
    pc = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pc.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 6), dtype=np.float32)
    lib.replay5_gpu_eval(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gseed),
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def evolve_seed(lib: ctypes.CDLL, seed: int, gens: int) -> None:
    rng = np.random.default_rng(seed + 5050)
    # Pure zero-prior initialization (mu = 0.0!)
    mu = np.zeros(N_FLOATS, dtype=np.float32)
    sigma = np.full(N_FLOATS, 0.40, dtype=np.float32)
    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    t0 = time.time()

    print(f"\n================ #5 REVERSE-REPLAY ATTRIBUTION (512 B) SEED {seed} (gens={gens}) ================", flush=True)
    for g in range(gens):
        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        fits, mets = eval_pop(lib, pop, (seed * 5_000_011 + g * 9176 + 505) & 0xFFFFFFFFFFFFFFFF)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi]); best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, N_POP, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]
        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)

        prog = g / float(gens)
        lr = 0.20 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        vel = 0.78 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > 0.30: vel *= (0.30 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        sigma = np.clip(sigma * np.exp(np.clip(0.05 * (grad_sig / (float(np.linalg.norm(grad_sig)) + 1e-8)), -0.15, 0.15)), 0.05, 0.65)

        if g % 25 == 0 or g == gens - 1:
            m = mets[bi]
            print(
                f"  [#5 S{seed} g={g:03d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"VarD={100*m[0]:5.1f}% (m={m[1]:+.2f}) | 2Ev={100*m[2]:5.1f}% | 1Shot={100*m[3]:5.1f}% | SpLk={m[4]:.3f} | uRep={m[5]:.1e}",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 777781 + 505)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    print(
        f"  [DONE #5 S{seed}] fresh={fc[wi]:.2f} | VarD={100*m[0]:.1f}% 2Ev={100*m[2]:.1f}% 1Shot={100*m[3]:.1f}% SpLk={m[4]:.3f}",
        flush=True,
    )
    out = OUT_DIR / f"champ_replay5_512b_seed{seed}.bin"
    chk[wi].astype(np.float32).tofile(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--gens", type=int, default=200)
    args = ap.parse_args()
    lib = compile_cuda()
    for sd in args.seeds:
        evolve_seed(lib, sd, args.gens)


if __name__ == "__main__":
    main()
