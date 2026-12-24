"""StreamDNA v7.0 Gate-1 GPU Outer Evolution Driver (RTX 5090, 1,152 B DNA, Pure Zero-Prior)."""
from __future__ import annotations
import argparse, ctypes, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "19_streamdna_v7_gate1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DNA_FLOATS = 640


def compile_cuda() -> ctypes.CDLL:
    so = HERE / "libevolve_v7_gate1_gpu.so"
    src = HERE / "evolve_v7_gate1.cu"
    hdr = ROOT / "core" / "streamdna_v7.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run(
            ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
             str(src), "-o", str(so)],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v7_gate1_gpu_eval.argtypes = [fp, fp, fp, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    return lib


def evolve_seed(lib, seed: int, gens: int, n_pop: int, n_worlds: int) -> None:
    fp = ctypes.POINTER(ctypes.c_float)

    def eval_pop(pop_arr, gseed):
        pc = np.ascontiguousarray(pop_arr, dtype=np.float32)
        n = pc.shape[0]
        fits = np.zeros((n, n_worlds), dtype=np.float32)
        mets = np.zeros((n, n_worlds, 11), dtype=np.float32)
        lib.v7_gate1_gpu_eval(
            pc.ctypes.data_as(fp), fits.ctypes.data_as(fp), mets.ctypes.data_as(fp),
            n, n_worlds, ctypes.c_uint64(gseed),
        )
        return fits.mean(axis=1), mets.mean(axis=1)

    rng = np.random.default_rng(seed + 7000)
    mu = np.zeros(DNA_FLOATS, dtype=np.float32)       # 100% ZERO-PRIOR!
    sigma = np.full(DNA_FLOATS, 0.55, dtype=np.float32)
    vel = np.zeros(DNA_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    t0 = time.time()

    print(f"\n================ StreamDNA v7.1 GATE-1 GPU (2,560 B, ZERO-PRIOR) SEED {seed} (gens={gens}, pop={n_pop}, worlds={n_worlds}) ================", flush=True)
    for g in range(gens):
        half = n_pop // 2
        eps = rng.standard_normal((half, DNA_FLOATS)).astype(np.float32)
        pop = np.zeros((n_pop, DNA_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        fits, mets = eval_pop(pop, (seed * 7_000_011 + g * 9176 + 70) & 0xFFFFFFFFFFFFFFFF)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi]); best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, n_pop, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]
        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)

        prog = g / float(gens)
        lr = 0.35 * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        vel = 0.80 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > 0.55: vel *= (0.55 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        sigma = np.clip(sigma * np.exp(np.clip(0.05 * (grad_sig / (float(np.linalg.norm(grad_sig)) + 1e-8)), -0.15, 0.15)), 0.08, 0.75)

        if g % 40 == 0 or g == gens - 1:
            m = mets[bi]
            print(
                f"  [v7-GPU S{seed} g={g:03d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"Vis={100*m[0]:4.0f}% OccR2={m[1]:+.2f} | CM={100*m[2]:4.0f}% Rd={100*m[3]:4.0f}% OOD={100*m[4]:4.0f}% Ret={100*m[5]:4.0f}% | "
                f"Seq={100*m[6]:4.0f}% WMs={100*m[7]:4.0f}% WMd={100*m[8]:4.0f}% | Used={100*m[9]:4.0f}% Act={100*m[10]:4.0f}%",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(chk, seed * 999971 + 70)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    out = OUT_DIR / f"champ_streamdna_v71_2560b_seed{seed}.bin"
    chk[wi].astype(np.float32).tofile(out)
    print(
        f"  [SAVED v7-GPU S{seed}] {out.name} ({out.stat().st_size} B) | fresh={fc[wi]:.2f} | "
        f"Vis={100*m[0]:.0f}% OccR2={m[1]:+.2f} CM={100*m[2]:.0f}% Rd={100*m[3]:.0f}% OOD={100*m[4]:.0f}% "
        f"Ret={100*m[5]:.0f}% Seq={100*m[6]:.0f}% WMs={100*m[7]:.0f}% WMd={100*m[8]:.0f}% | Used={100*m[9]:.0f}% Act={100*m[10]:.0f}%",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--pop", type=int, default=128)
    ap.add_argument("--worlds", type=int, default=4)
    args = ap.parse_args()
    lib = compile_cuda()
    for sd in args.seeds:
        evolve_seed(lib, sd, args.gens, args.pop, args.worlds)


if __name__ == "__main__":
    main()
