"""#4 Route A (B -> A): Closed-loop PGPE survival alignment around Route-B's 10-step F_theta."""
from __future__ import annotations
import argparse, ctypes, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "12_autonomous_deep_thinking"

N_FLOATS = 224
N_POP = 48
N_WORLDS = 8


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_deep4.so"
    src = DEMO_DIR / "evolve_deep_pgpe.cu"
    hdr = DEMO_DIR / "deep_latent_sheet.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run(
            ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
             str(src), "-o", str(so)],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    lib.deep4_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gseed: int):
    pc = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pc.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 8), dtype=np.float32)
    lib.deep4_gpu_eval(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gseed),
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def align_seed(lib: ctypes.CDLL, seed: int, gens: int) -> None:
    src = OUT_DIR / f"champ_deep4_route_b_seed{seed}.bin"
    mu = np.fromfile(src, dtype=np.float32).copy()
    assert mu.shape == (N_FLOATS,)
    rng = np.random.default_rng(seed + 5555)

    # STRICTLY freeze conserved Stage-1 L_phi3 (sigma[:64] = 0.0) so universal synaptic generality is 100% preserved!
    sigma = np.full(N_FLOATS, 0.05, dtype=np.float32)
    sigma[:64] = 0.0
    sigma[208:] = 0.30
    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    t0 = time.time()

    print(f"\n================ #4 (B -> A) SEED {seed} (gens={gens}) ================", flush=True)
    for g in range(gens):
        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        eps[:, :64] = 0.0
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        fits, mets = eval_pop(lib, pop, (seed * 3_000_007 + g * 9176 + 777) & 0xFFFFFFFFFFFFFFFF)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi]); best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, N_POP, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]
        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)
        grad_mu[:64] = 0.0
        grad_sig[:64] = 0.0

        prog = g / float(gens)
        lr = 0.10 * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        vel = 0.75 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > 0.18: vel *= (0.18 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        sigma[64:] = sigma[64:] * np.exp(np.clip(0.04 * (grad_sig[64:] / (float(np.linalg.norm(grad_sig[64:])) + 1e-8)), -0.15, 0.15))
        sigma[64:208] = np.clip(sigma[64:208], 0.015, 0.10)
        sigma[208:] = np.clip(sigma[208:], 0.05, 0.45)

        if g % 5 == 0 or g == gens - 1:
            m = mets[bi]
            print(
                f"  [#4 S{seed} g={g:02d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"R2(4/10s)={m[0]:+.3f}/{m[1]:+.3f} | Pass(K16/K48)={100*m[2]:3.0f}%/{100*m[3]:3.0f}% | "
                f"Clf={100*m[5]:3.0f}% DeepCyn={100*m[6]:3.0f}% FastEasy={100*m[7]:3.0f}%",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 888887 + 444)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    print(
        f"  [DONE #4 S{seed}] fresh={fc[wi]:.2f} | R2(4/10s)={m[0]:+.3f}/{m[1]:+.3f} | "
        f"Pass(K16/K48)={100*m[2]:.0f}%/{100*m[3]:.0f}% | Clf={100*m[5]:.0f}% DeepCyn={100*m[6]:.0f}% FastEasy={100*m[7]:.0f}%",
        flush=True,
    )
    out = OUT_DIR / f"champ_deep4_b_to_a_seed{seed}.bin"
    chk[wi].astype(np.float32).tofile(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--gens", type=int, default=25)
    args = ap.parse_args()
    lib = compile_cuda()
    for sd in args.seeds:
        align_seed(lib, sd, args.gens)


if __name__ == "__main__":
    main()
