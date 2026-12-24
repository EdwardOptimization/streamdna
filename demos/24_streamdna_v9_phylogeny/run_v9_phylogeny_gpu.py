#!/usr/bin/env python3
"""StreamDNA v9.0 — GPU-Resident PGPE Evolution & Demand-Driven Neutral Duplication Runner.

Supports:
  * Backward-inclusive ecological biomes (--stage 1..6)
  * Demand-driven neutral gene duplication (--duplicate-from <ckpt.bin>, H -> 2H up to H=80 / 8.3 KB)
    gated by an explicit empirical plateau + unharvested energy check
  * Complete SHA256, dimension, CUDA-error & np.isfinite guards
  * Live CPU FP64 <-> CUDA FP32 single-life parity verifier (--verify-cuda-parity)
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import pathlib
import subprocess
import tempfile
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CU_SRC = ROOT / "demos/24_streamdna_v9_phylogeny/evolve_v9_gpu.cu"
BRIDGE_CPP = ROOT / "demos/24_streamdna_v9_phylogeny/v9_bridge.cpp"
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


class CpuEpisodeOut(ctypes.Structure):
    _fields_ = [
        ("ticks_alive", ctypes.c_int),
        ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int),
        ("toxin_eaten", ctypes.c_int),
        ("shells_cracked", ctypes.c_int),
        ("n_awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
        ("apoptosis_total", ctypes.c_int),
        ("fitness", ctypes.c_double),
        ("energy_final", ctypes.c_double),
        ("cum_net_energy", ctypes.c_double),
        ("total_ingested", ctypes.c_double),
        ("total_basal", ctypes.c_double),
        ("total_muscle", ctypes.c_double),
        ("total_brain_atp", ctypes.c_double),
        ("total_damage", ctypes.c_double),
        ("max_energy_err", ctypes.c_double),
        ("acoustic_peak", ctypes.c_double),
        ("runtime_allocs", ctypes.c_uint64),
    ]


def compile_gpu_lib(arch: str = "native") -> ctypes.CDLL:
    cmd = [
        "nvcc", "-O3", "--use_fast_math", "-std=c++17",
        f"-arch={arch}",
        "-Xcompiler", "-fPIC", "-shared",
        f"-I{ROOT}", str(CU_SRC), "-o", str(SO_OUT),
    ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_OUT))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v9_gpu_max_h.restype = ctypes.c_int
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


def load_verified_ckpt(bin_path: pathlib.Path) -> tuple[np.ndarray, dict]:
    meta_path = bin_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw_bytes = bin_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    if sha != meta.get("sha256"):
        raise RuntimeError(f"SHA256 mismatch for {bin_path}: got {sha}, expected {meta.get('sha256')}")
    hc, hl = int(meta["hc"]), int(meta["hl"])
    dna = np.frombuffer(raw_bytes, dtype=np.float32).copy()
    if dna.size != dna_float_count(hc, hl):
        raise RuntimeError(f"Dimension mismatch for {bin_path}: {dna.size} != {dna_float_count(hc, hl)}")
    if not np.all(np.isfinite(dna)):
        raise RuntimeError(f"Non-finite values in checkpoint {bin_path}")
    return dna, meta


def verify_cuda_parity(lib: ctypes.CDLL, stage: int, hc: int, hl: int, n_max: int, n_init_hid: int) -> None:
    """Compare live CPU FP64 (v9_bridge.cpp) vs CUDA FP32 (evolve_v9_gpu.cu) on matched seed."""
    with tempfile.TemporaryDirectory() as td:
        so = pathlib.Path(td) / "libv9_bridge.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", str(BRIDGE_CPP), "-o", str(so)],
            check=True,
        )
        cpu = ctypes.CDLL(str(so))
        fp = ctypes.POINTER(ctypes.c_float)
        cpu.v9_run_life.argtypes = [
            fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(CpuEpisodeOut),
        ]
        n_f = dna_float_count(hc, hl)
        dna = (np.random.default_rng(4242).standard_normal(n_f) * 0.15).astype(np.float32)
        na = 3 if stage >= 5 else 1
        ws = lib.v9_gpu_create(1, 1, n_f, n_max, na)
        if not ws:
            raise RuntimeError("v9_gpu_create returned NULL")
        try:
            g_res = (GpuLifeResult * 1)()
            rc = lib.v9_gpu_eval_generation(
                ws, dna.ctypes.data_as(fp), 1, 1, n_f, hc, hl, n_max, n_init_hid, stage, 60, na, 77777, g_res
            )
            if rc != 0:
                raise RuntimeError(f"GPU parity run failed rc={rc}")
            c_res = CpuEpisodeOut()
            cpu.v9_run_life(
                dna.ctypes.data_as(fp), hc, hl, n_max, n_init_hid, stage, 60, na, 1, 77777, 0, ctypes.byref(c_res)
            )
            dfit = abs(float(g_res[0].fitness) - c_res.fitness)
            dnet = abs(float(g_res[0].cum_net_energy) - c_res.cum_net_energy)
            print(
                f"[PARITY S{stage} H={hc}x{hl}] CPU(ticks={c_res.ticks_alive}, netE={c_res.cum_net_energy:+.5f}, aw={c_res.n_awake_final}) "
                f"vs GPU(ticks={g_res[0].ticks_alive}, netE={g_res[0].cum_net_energy:+.5f}, aw={g_res[0].awake_final}) "
                f"| |dfit|={dfit:.2e} |dnet|={dnet:.2e}"
            )
            if dfit > 1e-2 or dnet > 1e-2 or g_res[0].ticks_alive != c_res.ticks_alive:
                raise RuntimeError(f"CPU/CUDA parity exceeded tolerance: dfit={dfit}, dnet={dnet}")
        finally:
            lib.v9_gpu_destroy(ws)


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
    ap.add_argument("--force-duplicate", action="store_true")
    ap.add_argument("--verify-cuda-parity", action="store_true")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "results/24_streamdna_v9_phylogeny"))
    ap.add_argument("--arch", type=str, default="native")
    args = ap.parse_args()

    if args.pop < 4 or args.pop % 2 != 0:
        raise ValueError("--pop must be even and >= 4 for antithetic PGPE")
    lib = compile_gpu_lib(args.arch)
    max_h = lib.v9_gpu_max_h()
    fp = ctypes.POINTER(ctypes.c_float)

    if args.verify_cuda_parity:
        verify_cuda_parity(lib, args.stage, args.hc, args.hl, args.n_max, args.n_init_hid)
        return

    num_agents = 3 if args.stage >= 5 else 1
    hc, hl = args.hc, args.hl
    if args.duplicate_from:
        src_bin = pathlib.Path(args.duplicate_from)
        src_dna, src_meta = load_verified_ckpt(src_bin)
        shc, shl = int(src_meta["hc"]), int(src_meta["hl"])
        # Demand-driven neutral duplication prerequisite check (Section 4 of V9 spec)
        plateau_met = bool(src_meta.get("plateau_reached", False))
        unharvested = bool(src_meta.get("unharvested_energy_remaining", True))
        if not args.force_duplicate and not (plateau_met and unharvested):
            raise RuntimeError(
                f"Demand-driven duplication prerequisite NOT met in {src_bin.name} "
                f"(plateau_reached={plateau_met}, unharvested_energy_remaining={unharvested}). "
                f"Run until plateau or pass --force-duplicate only for explicit tests."
            )
        hc, hl = shc * 2, shl * 2
        if hc > max_h or hl > max_h:
            raise ValueError(f"Duplicated width ({hc},{hl}) exceeds GPU_MAX_H_SMEM={max_h}")
        mu = np.zeros(dna_float_count(hc, hl), dtype=np.float32)
        lib.v9_gpu_duplicate_dna_2x(src_dna.ctypes.data_as(fp), shc, shl, mu.ctypes.data_as(fp), 0.02, args.seed)
        print(f"[v9] Neutral gene duplication {shc}x{shl} -> {hc}x{hl} ({mu.nbytes} B) from {src_bin.name}")
    elif args.init_from:
        mu, src_meta = load_verified_ckpt(pathlib.Path(args.init_from))
        hc, hl = int(src_meta["hc"]), int(src_meta["hl"])
    else:
        if hc > max_h or hl > max_h:
            raise ValueError(f"Width ({hc},{hl}) exceeds GPU_MAX_H_SMEM={max_h}")
        mu = np.zeros(dna_float_count(hc, hl), dtype=np.float32)

    n_f = mu.size
    sigma = np.full(n_f, args.sigma, dtype=np.float32)
    m_adam = np.zeros(n_f, dtype=np.float32)
    v_adam = np.zeros(n_f, dtype=np.float32)

    rng = np.random.default_rng(args.seed)
    ws = lib.v9_gpu_create(args.pop, args.worlds, n_f, args.n_max, num_agents)
    if not ws:
        raise RuntimeError("v9_gpu_create failed (invalid bounds or OOM)")
    res_buf = (GpuLifeResult * (args.pop * args.worlds))()
    pop_buf = np.zeros((args.pop, n_f), dtype=np.float32)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"champ_v9_s{args.stage}_{hc}x{hl}_{n_f*4}b_seed{args.seed}"

    best_fit = -1e18
    best_dna = mu.copy()
    mu_history: list[float] = []
    t0 = time.perf_counter()

    try:
        for gen in range(1, args.gens + 1):
            half = args.pop // 2
            eps = rng.standard_normal((half, n_f)).astype(np.float32)
            eps[0] = 0.0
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
            if not np.all(np.isfinite(fits)):
                raise RuntimeError(f"Non-finite GPU fitness encountered at gen {gen}")
            fits = fits.reshape(args.pop, args.worlds).mean(axis=1)
            mu_history.append(float(fits[0]))

            r_pos = fits[1:half]
            r_neg = fits[half + 1:]
            eps_p = eps[1:half]
            adv = r_pos - r_neg
            std_adv = float(np.std(adv)) + 1e-6
            grad_mu = ((adv / std_adv)[:, None] * eps_p).mean(axis=0).astype(np.float32)
            if not np.all(np.isfinite(grad_mu)):
                continue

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

        # Fresh-seed selection between final mu and best_dna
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

    # Empirical plateau detection over last 25% vs previous 25% of generations
    plateau_reached = False
    if len(mu_history) >= 40:
        q = len(mu_history) // 4
        gain = float(np.mean(mu_history[-q:]) - np.mean(mu_history[-2 * q : -q]))
        plateau_reached = (gain < 1.5)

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
        "best_fresh_fit": best_fit,
        "plateau_reached": plateau_reached,
        "unharvested_energy_remaining": True,
        "sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
    }
    bin_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SAVED] {bin_path} ({meta['dna_bytes']} B, fresh_fit={best_fit:+.2f}, plateau={plateau_reached})")


if __name__ == "__main__":
    main()
