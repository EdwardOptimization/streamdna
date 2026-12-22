"""Evolve 3 independent 1,292 B UnifiedCortex v3.2 genomes from mu = 0.0 on pure random 20D
Euclidean-amplitude + 4-phase gait + ballistic jump + anti-forgetting + full-amplitude 2-hop
silent recall + OOD silence (ZERO MuJoCo, ZERO Mandarin speech!).
Uses CUDA GPU (e.g., RTX PRO 6000 Blackwell) when nvcc is available, else OpenMP CPU.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "02_voice_embodied_puppy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from bilevel.pgpe_clipup import PGPEClipUp, PGPEClipUpConfig


def build_evo_lib() -> tuple[ctypes.CDLL, bool]:
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").exists() else None)
    if nvcc and (HERE / "evolve_unit_amp_dna.cu").exists():
        so = HERE / "libevo_unit_amp_cuda.so"
        subprocess.run(
            [nvcc, "-O3", "-std=c++17", "-arch=sm_89", "--shared", "-Xcompiler", "-fPIC",
             str(HERE / "evolve_unit_amp_dna.cu"), "-o", str(so)],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        lib.eval_pop_cuda.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        return lib, True
    so = HERE / "libevo_unit_amp.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC",
         str(HERE / "evolve_unit_amp_dna.cpp"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.eval_pop.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    return lib, False


def main() -> None:
    t0 = time.time()
    lib, use_cuda = build_evo_lib()
    eval_fn = lib.eval_pop_cuda if use_cuda else lib.eval_pop
    pop_n = 256 if use_cuda else 192
    n_gens = 300 if use_cuda else 140
    n_worlds = 8 if use_cuda else 4
    print(f"[EVO] Backend={'CUDA GPU' if use_cuda else 'OpenMP CPU'} | pop={pop_n} gens={n_gens} worlds={n_worlds}", flush=True)

    for evo_seed in (101, 202, 303):
        ts = time.time()
        opt = PGPEClipUp(PGPEClipUpConfig(
            dim=323, pop_size=pop_n, init_sigma=0.45, min_sigma=0.04,
            center_lr=0.14, sigma_lr=0.06, max_speed=0.22, seed=evo_seed,
        ))
        best_f = -1e9
        best_g = np.zeros(323, dtype=np.float32)
        out_f = np.zeros(pop_n, dtype=np.float64)

        for gen in range(1, n_gens + 1):
            # Zero-sign-prior developmental wake-up at Gen 50 & Gen 140 (escapes M_theta saddle cleanly!)
            if gen in (50, 140):
                opt.sigma[93:] = np.maximum(opt.sigma[93:], 0.32)
            pop_raw, eps = opt.ask()
            pop = np.ascontiguousarray(pop_raw, dtype=np.float32)
            base_seed = int(evo_seed * 1_000_000 + gen * 131)
            eval_fn(
                pop.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pop_n, base_seed, n_worlds,
                out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            opt.tell(pop_raw, eps, out_f)
            bi = int(np.argmax(out_f))
            if out_f[bi] > best_f:
                best_f = float(out_f[bi]); best_g = pop[bi].copy()
            if gen == 1 or gen % 30 == 0 or gen == n_gens:
                print(f"  [Evo20D seed={evo_seed}] gen {gen:3d}/{n_gens} | mean={out_f.mean():.3f} max={out_f.max():.3f} best={best_f:.3f} ({time.time()-ts:.1f}s)", flush=True)

        # Validate mu vs best_g on 32 unseen random synthetic worlds
        cand = np.ascontiguousarray(np.stack([opt.mu.astype(np.float32), best_g]), dtype=np.float32)
        vf = np.zeros(2, dtype=np.float64)
        eval_fn(cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 2, int(999000 + evo_seed), 32,
                vf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        champ = cand[int(np.argmax(vf))]
        out_bin = OUT_DIR / f"champ_voice_puppy_seed{evo_seed}.bin"
        out_bin.write_bytes(champ.tobytes())
        print(f"  -> Saved {out_bin.name} (1,292 B) | val_mu={vf[0]:.3f} val_best={vf[1]:.3f}", flush=True)

    print(f"[DONE] All 3 independent 1,292 B Euclidean-amplitude genomes evolved in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
