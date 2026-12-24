"""Arm 4 (Hybrid B -> A): Fine-tune Route-B 2-Stage DNA on non-differentiable 60-step canyon survival via PGPE."""
from __future__ import annotations
import argparse, ctypes, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"

N_FLOATS = 224
N_POP = 48
N_WORLDS = 8


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_stage5.so"
    if not so.exists():
        subprocess.run(
            ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
             str(DEMO_DIR / "evolve_stage5.cu"), "-o", str(so)],
            check=True,
        )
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


def finetune_seed(lib: ctypes.CDLL, seed: int, gens: int) -> None:
    src = OUT_DIR / f"champ_stage5_arm3_2stage_b_seed{seed}.bin"
    mu = np.fromfile(src, dtype=np.float32).copy()
    assert mu.shape == (N_FLOATS,)
    rng = np.random.default_rng(seed + 4444)
    # Gentle local survival fine-tuning around Route-B's razor-sharp microcircuit!
    sigma = np.full(N_FLOATS, 0.06, dtype=np.float32)
    sigma[:64] = 0.015    # keep L_phi3 steady
    sigma[208:] = 0.22    # let planning/value scalars adapt aggressively to true non-diff survival!
    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    t0 = time.time()

    print(f"\n================ ARM 4 (B -> A) SEED {seed} (gens={gens}) ================", flush=True)
    for g in range(gens):
        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        fits, mets = eval_pop(lib, pop, (seed * 2_000_003 + g * 9176 + 555) & 0xFFFFFFFFFFFFFFFF)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi]); best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, N_POP, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]
        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)
        grad_mu[:64] *= 0.20

        prog = g / float(gens)
        lr = 0.08 * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        vel = 0.75 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > 0.14: vel *= (0.14 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        sigma = sigma * np.exp(np.clip(0.04 * (grad_sig / (float(np.linalg.norm(grad_sig)) + 1e-8)), -0.15, 0.15))
        sigma[:64] = np.clip(sigma[:64], 0.005, 0.03)
        sigma[64:208] = np.clip(sigma[64:208], 0.02, 0.12)
        sigma[208:] = np.clip(sigma[208:], 0.04, 0.35)

        if g % 5 == 0 or g == gens - 1:
            m = mets[bi]
            print(
                f"  [Arm4 S{seed} g={g:02d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"R2(1/4/6s)={m[0]:+.3f}/{m[1]:+.3f}/{m[2]:+.3f} | Pass(H4/H6)={100*m[3]:3.0f}%/{100*m[4]:3.0f}% | Prog={100*m[5]:3.0f}%",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 777777 + 333)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    print(
        f"  [DONE Arm4 S{seed}] fresh={fc[wi]:.2f} | R2(1/4/6s)={m[0]:+.3f}/{m[1]:+.3f}/{m[2]:+.3f} | "
        f"Pass(H4/H6)={100*m[3]:.0f}%/{100*m[4]:.0f}% | Prog={100*m[5]:.0f}%",
        flush=True,
    )
    out = OUT_DIR / f"champ_stage5_arm4_b_to_a_seed{seed}.bin"
    chk[wi].astype(np.float32).tofile(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--gens", type=int, default=25)
    args = ap.parse_args()
    lib = compile_cuda()
    for sd in args.seeds:
        finetune_seed(lib, sd, args.gens)


if __name__ == "__main__":
    main()
