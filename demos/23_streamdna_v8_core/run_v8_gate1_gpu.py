"""StreamDNA v8.0 Gate-1 GPU Outer Evolution Driver (RTX 5090, 4,096 B, Pure Zero-Prior).

Supports BOTH Default 3-Cell (`--pure-2cell` off) AND Scaffold-Removal Pure 2-Cell Control (`--pure-2cell`).
Writes verified `.bin + .meta.json` (SHA-256 + schema + arm identity) for `audit_v8_gate1.py`.
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, math, subprocess, time
from pathlib import Path
import numpy as np

from v8_torch_twin import SD8_DNA_FLOATS, SD8_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "23_streamdna_v8_gate1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compile_cuda(pure_2cell: bool) -> ctypes.CDLL:
    tag = "2cell" if pure_2cell else "3cell"
    so = Path(f"/tmp/libevolve_v8_{tag}_gate1_gpu.so")
    src = HERE / "evolve_v8_gate1.cu"
    hdr = ROOT / "core" / "streamdna_v8.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run([
            "nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math",
            "-arch=sm_120", f"-DSD8_PURE_2CELL={1 if pure_2cell else 0}", str(src), "-o", str(so),
        ], check=True)
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v8_gate1_gpu_eval.argtypes = [fp, fp, fp, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    return lib


def evolve_seed(lib, seed: int, gens: int, n_pop: int, n_worlds: int, pure_2cell: bool) -> None:
    fp = ctypes.POINTER(ctypes.c_float)
    N_ACTIVE = 1000

    def eval_pop(pop_arr, gseed):
        pc = np.ascontiguousarray(pop_arr, dtype=np.float32)
        pc[:, N_ACTIVE:] = 0.0
        n = pc.shape[0]
        fits = np.zeros((n, n_worlds), dtype=np.float32)
        mets = np.zeros((n, n_worlds, 11), dtype=np.float32)
        lib.v8_gate1_gpu_eval(
            pc.ctypes.data_as(fp), fits.ctypes.data_as(fp), mets.ctypes.data_as(fp),
            n, n_worlds, ctypes.c_uint64(gseed),
        )
        return fits.mean(axis=1), mets.mean(axis=1)

    rng = np.random.default_rng(seed + 8000)
    mu = np.zeros(SD8_DNA_FLOATS, dtype=np.float32)
    sigma = np.full(SD8_DNA_FLOATS, 0.55, dtype=np.float32)
    sigma[N_ACTIVE:] = 0.0
    vel = np.zeros(SD8_DNA_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    t0 = time.time()
    tag = "2CELL" if pure_2cell else "3CELL"

    print(f"\n================ StreamDNA v8.0 ({tag}) GATE-1 GPU (4,096 B, ZERO-PRIOR) SEED {seed} (gens={gens}, pop={n_pop}, worlds={n_worlds}) ================", flush=True)
    for g in range(gens):
        half = n_pop // 2
        eps = rng.standard_normal((half, SD8_DNA_FLOATS)).astype(np.float32)
        eps[:, N_ACTIVE:] = 0.0
        pop = np.zeros((n_pop, SD8_DNA_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        fits, mets = eval_pop(pop, (seed * 8_000_011 + g * 9176 + 80) & 0xFFFFFFFFFFFFFFFF)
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
        if vn > 0.55:
            vel *= (0.55 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0); mu[N_ACTIVE:] = 0.0
        sigma = np.clip(sigma * np.exp(np.clip(0.05 * (grad_sig / (float(np.linalg.norm(grad_sig)) + 1e-8)), -0.15, 0.15)), 0.08, 0.75)
        sigma[N_ACTIVE:] = 0.0

        if g % 40 == 0 or g == gens - 1:
            m = mets[bi]
            print(
                f"  [v8-{tag}-G1 S{seed} g={g:03d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"Vis={100*m[0]:4.0f}% OccR2={m[1]:+.2f} | CM={100*m[2]:4.0f}% Rd={100*m[3]:4.0f}% OOD={100*m[4]:4.0f}% Ret={100*m[5]:4.0f}% | "
                f"Seq={100*m[6]:4.0f}% WMs={100*m[7]:4.0f}% WMd={100*m[8]:4.0f}% | Used={100*m[9]:4.0f}% Act={100*m[10]:4.0f}%",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(chk, seed * 999971 + 80)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    suffix = "_2cell" if pure_2cell else ""
    out = OUT_DIR / f"champ_streamdna_v8{suffix}_gate1_4096b_seed{seed}.bin"
    raw = chk[wi].astype(np.float32); raw[N_ACTIVE:] = 0.0
    raw.tofile(out)
    meta = {
        "dna_bytes": int(out.stat().st_size),
        "schema": SD8_SCHEMA,
        "arm": "PURE-2CELL" if pure_2cell else "3-CELL",
        "pure_2cell": bool(pure_2cell),
        "seed": int(seed),
        "stage": "gate1_zero_prior_cuda_pgpe",
        "fresh_fit": float(fc[wi]),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  [SAVED v8-{tag}-G1 S{seed}] {out.name} + .meta.json ({out.stat().st_size} B) | fresh={fc[wi]:.2f} | "
        f"Vis={100*m[0]:.0f}% OccR2={m[1]:+.2f} CM={100*m[2]:.0f}% Rd={100*m[3]:.0f}% OOD={100*m[4]:.0f}% "
        f"Ret={100*m[5]:.0f}% Seq={100*m[6]:.0f}% WMs={100*m[7]:.0f}% WMd={100*m[8]:.0f}% | Act={100*m[10]:.0f}%",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--pop", type=int, default=128)
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--pure-2cell", action="store_true")
    args = ap.parse_args()
    lib = compile_cuda(args.pure_2cell)
    for sd in args.seeds:
        evolve_seed(lib, sd, args.gens, args.pop, args.worlds, args.pure_2cell)


if __name__ == "__main__":
    main()
