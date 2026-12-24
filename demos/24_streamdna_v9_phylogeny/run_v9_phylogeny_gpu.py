#!/usr/bin/env python3
"""StreamDNA v9.0 — GPU-Resident PGPE Evolution & Demand-Driven Neutral Duplication Runner.

Uses demos/24_streamdna_v9_phylogeny/evolve_v9_gpu.cu (zero per-tick Python/CPU sync,
pop * worlds >= 2,048 simultaneous GPU-resident lives, shared-memory DNA broadcast,
strictly immutable physical survival fitness).

Supports:
  * Backward-inclusive ecological biomes (--stage 1..6)
  * Demand-driven neutral gene duplication (--duplicate-from <ckpt.bin>, H -> 2H, 0.00e+00 jump)
  * Antithetic PGPE with adaptive Adam updates & fresh-seed champion verification
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import pathlib
import subprocess
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CU_SRC = ROOT / "demos/24_streamdna_v9_phylogeny/evolve_v9_gpu.cu"
SO_OUT = pathlib.Path("/tmp/libevolve_v9_gpu.so")


class GpuLifeResult(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float),
        ("ticks_alive", ctypes.c_int),
        ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int),
        ("toxin_eaten", ctypes.c_int),
        ("awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
    ]


def compile_gpu_lib(arch: str = "native") -> ctypes.CDLL:
    cmd = [
        "nvcc", "-O3", "--use_fast_math", "-std=c++17",
        "-Xcompiler", "-fPIC", "-shared",
        f"-I{ROOT}", str(CU_SRC), "-o", str(SO_OUT),
    ]
    if arch != "native":
        cmd.insert(1, f"-arch={arch}")
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_OUT))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v9_gpu_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.v9_gpu_create.restype = ctypes.c_void_p
    lib.v9_gpu_destroy.argtypes = [ctypes.c_void_p]
    lib.v9_gpu_eval_generation.argtypes = [
        ctypes.c_void_p, fp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.POINTER(GpuLifeResult),
    ]
    lib.v9_gpu_eval_generation.restype = ctypes.c_int
    lib.v9_gpu_duplicate_dna_2x.argtypes = [fp, ctypes.c_int, ctypes.c_int, fp, ctypes.c_float, ctypes.c_uint64]
    return lib


def dna_float_count(hc: int, hl: int) -> int:
    return hc * 14 + hl * 12


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=range(1, 7))
    ap.add_argument("--hc", type=int, default=10)
    ap.add_argument("--hl", type=int, default=10)
    ap.add_argument("--n-max", type=int, default=64)
    ap.add_argument("--n-init-hid", type=int, default=8)
    ap.add_argument("--pop", type=int, default=256)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--gens", type=int, default=400)
    ap.add_argument("--max-ticks", type=int, default=600)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--sigma", type=float, default=0.18)
    ap.add_argument("--init-from", type=str, default="")
    ap.add_argument("--duplicate-from", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "results/24_streamdna_v9_phylogeny"))
    ap.add_argument("--arch", type=str, default="native")
    args = ap.parse_args()

    if args.pop % 2 != 0:
        raise ValueError("--pop must be even for antithetic PGPE")
    num_agents = 3 if args.stage >= 5 else 1
    lib = compile_gpu_lib(args.arch)
    fp = ctypes.POINTER(ctypes.c_float)

    hc, hl = args.hc, args.hl
    if args.duplicate_from:
        src_bin = pathlib.Path(args.duplicate_from)
        src_meta = json.loads(src_bin.with_suffix(".meta.json").read_text(encoding="utf-8"))
        shc, shl = int(src_meta["hc"]), int(src_meta["hl"])
        src_dna = np.fromfile(src_bin, dtype=np.float32)
        hc, hl = shc * 2, shl * 2
        mu = np.zeros(dna_float_count(hc, hl), dtype=np.float32)
        lib.v9_gpu_duplicate_dna_2x(src_dna.ctypes.data_as(fp), shc, shl, mu.ctypes.data_as(fp), 0.02, args.seed)
        print(f"[v9] Neutral gene duplication {shc}x{shl} -> {hc}x{hl} ({mu.nbytes} B) from {src_bin.name}")
    elif args.init_from:
        mu = np.fromfile(args.init_from, dtype=np.float32).copy()
        if mu.size != dna_float_count(hc, hl):
            raise ValueError(f"init-from size mismatch: {mu.size} != {dna_float_count(hc, hl)}")
    else:
        mu = np.zeros(dna_float_count(hc, hl), dtype=np.float32)

    n_f = mu.size
    sigma = np.full(n_f, args.sigma, dtype=np.float32)
    m_adam = np.zeros(n_f, dtype=np.float32)
    v_adam = np.zeros(n_f, dtype=np.float32)

    rng = np.random.default_rng(args.seed)
    ws = lib.v9_gpu_create(args.pop, args.worlds, n_f, args.n_max, num_agents)
    res_buf = (GpuLifeResult * (args.pop * args.worlds))()
    pop_buf = np.zeros((args.pop, n_f), dtype=np.float32)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"champ_v9_s{args.stage}_{hc}x{hl}_{n_f*4}b_seed{args.seed}"

    best_fit = -1e18
    best_dna = mu.copy()
    t0 = time.perf_counter()

    try:
        for gen in range(1, args.gens + 1):
            half = args.pop // 2
            eps = rng.standard_normal((half, n_f)).astype(np.float32)
            eps[0] = 0.0  # Slot 0 & half evaluate exact unperturbed mu (preserves antithetic symmetry!)
            pop_buf[0:half] = mu[None, :] + sigma[None, :] * eps
            pop_buf[half:] = mu[None, :] - sigma[None, :] * eps

            gen_seed = int(args.seed) * 1000003 + gen * 9176
            rc = lib.v9_gpu_eval_generation(
                ws, pop_buf.ctypes.data_as(fp),
                args.pop, args.worlds, n_f, hc, hl,
                args.n_max, args.n_init_hid, args.stage, args.max_ticks, num_agents,
                gen_seed, res_buf,
            )
            if rc != 0:
                raise RuntimeError(f"v9_gpu_eval_generation failed with rc={rc}")

            fits = np.array([res_buf[i].fitness for i in range(args.pop * args.worlds)], dtype=np.float64)
            fits = fits.reshape(args.pop, args.worlds).mean(axis=1)

            # Antithetic PGPE adaptive-step updates on true perturbed pairs [1..half-1]
            r_pos = fits[1:half]
            r_neg = fits[half + 1:]
            eps_p = eps[1:half]
            adv = r_pos - r_neg
            std_adv = float(np.std(adv)) + 1e-6
            grad_mu = ((adv / std_adv)[:, None] * eps_p).mean(axis=0).astype(np.float32)

            pair_avg = 0.5 * (r_pos + r_neg)
            base_r = float(np.mean(pair_avg))
            std_r = float(np.std(pair_avg)) + 1e-6
            grad_sig = (((pair_avg - base_r) / std_r)[:, None] * (eps_p * eps_p - 1.0)).mean(axis=0).astype(np.float32)

            b1, b2 = 0.9, 0.999
            m_adam = b1 * m_adam + (1.0 - b1) * grad_mu
            v_adam = b2 * v_adam + (1.0 - b2) * (grad_mu * grad_mu)
            m_hat = m_adam / (1.0 - b1 ** gen)
            v_hat = v_adam / (1.0 - b2 ** gen)
            mu = np.clip(mu + args.lr * m_hat / (np.sqrt(v_hat) + 1e-8), -6.0, 6.0)
            sigma = np.clip(sigma * np.exp(0.05 * np.clip(grad_sig, -1.0, 1.0)), 0.02, 0.40).astype(np.float32)

            top_i = int(np.argmax(fits))
            if float(fits[top_i]) > best_fit:
                best_fit = float(fits[top_i])
                best_dna = pop_buf[top_i].copy()

            if gen == 1 or gen % 20 == 0 or gen == args.gens:
                el = time.perf_counter() - t0
                tot_ticks = sum(res_buf[i].ticks_alive for i in range(args.pop * args.worlds))
                mean_food = float(np.mean([res_buf[i].food_eaten for i in range(args.pop * args.worlds)]))
                mean_tox = float(np.mean([res_buf[i].toxin_eaten for i in range(args.pop * args.worlds)]))
                mean_rep = float(np.mean([res_buf[i].repro_count for i in range(args.pop * args.worlds)]))
                mean_aw = float(np.mean([res_buf[i].awake_final for i in range(args.pop * args.worlds)]))
                print(
                    f"[S{args.stage} G{gen:4d}/{args.gens}] fit(mu={fits[0]:+6.2f} best={fits[top_i]:+6.2f}) "
                    f"food={mean_food:.2f} tox={mean_tox:.2f} repro={mean_rep:.2f} awake={mean_aw:.1f} "
                    f"sig={float(np.mean(sigma)):.3f} gen_ticks={tot_ticks:,d} ({el:.1f}s)"
                )

        # Fresh-seed selection between final mu and best_dna (avoids single-gen noise winner)
        pop_buf[:] = 0.0
        pop_buf[0] = mu
        pop_buf[1] = best_dna
        rc = lib.v9_gpu_eval_generation(
            ws, pop_buf.ctypes.data_as(fp),
            args.pop, args.worlds, n_f, hc, hl,
            args.n_max, args.n_init_hid, args.stage, args.max_ticks, num_agents,
            int(args.seed) * 7777777 + 99991, res_buf,
        )
        if rc != 0:
            raise RuntimeError(f"fresh eval failed with rc={rc}")
        fresh = np.array([res_buf[i].fitness for i in range(2 * args.worlds)], dtype=np.float64).reshape(2, args.worlds).mean(axis=1)
        if fresh[0] >= fresh[1]:
            best_dna = mu.copy()
            best_fit = float(fresh[0])
        else:
            best_fit = float(fresh[1])
        print(f"[S{args.stage} FRESH] mu={fresh[0]:+6.2f} vs best={fresh[1]:+6.2f} -> selected={best_fit:+6.2f}")
    finally:
        lib.v9_gpu_destroy(ws)

    bin_path = out_dir / f"{stem}.bin"
    best_dna.astype(np.float32).tofile(bin_path)
    meta = {
        "schema": "streamdna_v9_pure2cell_phylogeny",
        "stage": args.stage,
        "hc": hc,
        "hl": hl,
        "dna_bytes": int(n_f * 4),
        "n_max": args.n_max,
        "n_init_hid": args.n_init_hid,
        "seed": args.seed,
        "gens": args.gens,
        "pop": args.pop,
        "worlds": args.worlds,
        "best_train_fit": best_fit,
        "sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
    }
    bin_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SAVED] {bin_path} ({meta['dna_bytes']} B, best_fit={best_fit:+.2f})")


if __name__ == "__main__":
    main()
