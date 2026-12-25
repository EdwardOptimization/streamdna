#!/usr/bin/env python3
"""StreamDNA v9.0 — GPU-Resident PGPE Evolution & Demand-Driven Neutral Duplication Runner.

Supports:
  * Backward-inclusive ecological biomes (--stage 1..6)
  * Demand-driven neutral gene duplication (--duplicate-from <ckpt.bin>, H -> 2H up to H=80 / 8.3 KB)
    strictly gated by measured empirical non-declining plateau + real measured unharvested energy
    (missing evidence defaults to False!)
  * Independent host-side physical fitness recomputation assertion before PGPE ranking
  * Complete SHA256, backend dimension, CUDA-error & np.isfinite guards
  * Non-vacuous live CPU FP64 <-> CUDA FP32 active parity verifier (--verify-cuda-parity)
    covering firing, plasticity, mitosis, apoptosis & motor work across H=10 & H=80 and Stages 1, 5, 6
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import pathlib
import subprocess
import tempfile
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CU_SRC = ROOT / "demos/24_streamdna_v9_phylogeny/evolve_v9_gpu.cu"
BRIDGE_CPP = ROOT / "demos/24_streamdna_v9_phylogeny/v9_bridge.cpp"
SO_OUT = pathlib.Path(f"/tmp/libevolve_v9_gpu_{os.getpid()}.so")
W9_N_BND = 40
SD9_TILE = 16
UNHARVESTED_ENERGY_THRESHOLD = 40.0


class GpuLifeResult(ctypes.Structure):
    _fields_ = [
        ("fitness", ctypes.c_float),
        ("cum_net_energy", ctypes.c_float),
        ("energy_final", ctypes.c_float),
        ("total_brain_atp", ctypes.c_float),
        ("total_ingested", ctypes.c_float),
        ("spawned_food_energy", ctypes.c_float),
        ("remaining_edible_energy", ctypes.c_float),
        ("weight_l1_delta", ctypes.c_float),
        ("ticks_alive", ctypes.c_int),
        ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int),
        ("toxin_eaten", ctypes.c_int),
        ("awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
        ("apoptosis_total", ctypes.c_int),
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
        ("spawned_food_energy", ctypes.c_double),
        ("remaining_edible_energy", ctypes.c_double),
        ("weight_l1_delta", ctypes.c_double),
        ("elders_alive_at_birth", ctypes.c_int),
        ("elders_alive_at_end", ctypes.c_int),
        ("runtime_allocs", ctypes.c_uint64),
    ]


def compile_gpu_lib(arch: str = "native") -> ctypes.CDLL:
    h = hashlib.sha256(arch.encode("utf-8"))
    for src in (ROOT / "core/streamdna_v9.hpp", ROOT / "core/world2d_v9.hpp", CU_SRC):
        h.update(src.read_bytes())
    cached_so = pathlib.Path(f"/tmp/libevolve_v9_gpu_{arch}_{h.hexdigest()[:12]}.so")
    if not cached_so.exists():
        tmp_so = pathlib.Path(f"/tmp/libevolve_v9_gpu_{arch}_{os.getpid()}.so")
        cmd = [
            "nvcc", "-O3", "-std=c++17",
            f"-arch={arch}",
            "-Xcompiler", "-fPIC", "-shared",
            f"-I{ROOT}", str(CU_SRC), "-o", str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, cached_so)
    lib = ctypes.CDLL(str(cached_so))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v9_gpu_max_h.restype = ctypes.c_int
    lib.v9_gpu_max_n.restype = ctypes.c_int
    lib.v9_gpu_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.v9_gpu_create.restype = ctypes.c_void_p
    lib.v9_gpu_destroy.argtypes = [ctypes.c_void_p]
    lib.v9_gpu_eval_generation.argtypes = [
        ctypes.c_void_p, fp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(GpuLifeResult),
    ]
    lib.v9_gpu_eval_generation.restype = ctypes.c_int
    lib.v9_gpu_duplicate_dna_2x.argtypes = [fp, ctypes.c_int, ctypes.c_int, fp, ctypes.c_float, ctypes.c_uint64]
    return lib


def dna_float_count(hc: int, hl: int) -> int:
    return hc * 14 + hl * 12


def validate_gpu_dims(hc: int, hl: int, n_max: int, n_init_hid: int, max_h: int, max_n: int) -> None:
    if not (1 <= hc <= max_h and 1 <= hl <= max_h):
        raise ValueError(f"Invalid DNA width (hc={hc}, hl={hl}); must be in [1, {max_h}]")
    if not (W9_N_BND <= n_max <= max_n and n_max % SD9_TILE == 0):
        raise ValueError(f"Invalid n_max={n_max}; must be in [{W9_N_BND}, {max_n}] and multiple of {SD9_TILE}")
    if not (0 <= n_init_hid <= n_max - W9_N_BND):
        raise ValueError(f"Invalid n_init_hid={n_init_hid}; must be in [0, {n_max - W9_N_BND}]")


def verify_and_extract_fitness(res_buf, count: int, context: str) -> np.ndarray:
    """Independently recompute physical fitness on host, assert <1e-4 match, and RETURN host recomp for ranking!"""
    gpu_fits = np.empty(count, dtype=np.float64)
    recomp = np.empty(count, dtype=np.float64)
    for i in range(count):
        r = res_buf[i]
        gpu_fits[i] = float(r.fitness)
        recomp[i] = float(r.cum_net_energy) + 25.0 * float(r.repro_count) + 0.005 * float(r.ticks_alive)
    if not (np.all(np.isfinite(gpu_fits)) and np.all(np.isfinite(recomp))):
        raise RuntimeError(f"Non-finite GPU fitness or physical fields during {context}")
    tol = 1e-4 + 1e-6 * np.abs(recomp)
    max_diff = float(np.max(np.abs(gpu_fits - recomp)))
    if bool(np.any(np.abs(gpu_fits - recomp) > tol)):
        raise RuntimeError(
            f"Host physical-fitness recomputation mismatch during {context}: max|gpu-recomp|={max_diff:.3e}"
        )
    return recomp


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


def _make_parity_dna(
    hc: int, hl: int, trophic_blood_e_w: float, trophic_bias: float, thresh_bias: float, seed: int
) -> np.ndarray:
    """Controlled active DNA fixture surviving >= 50 ticks with live firing, plasticity, motor work & growth/pruning."""
    rng = np.random.default_rng(seed)
    n_f = dna_float_count(hc, hl)
    scale = float(0.06 / np.sqrt(max(hc, hl) / 10.0))
    dna = (rng.standard_normal(n_f) * scale).astype(np.float32)
    cw1 = dna[0 : hc * 8].reshape(hc, 8)
    cw2 = dna[hc * 8 : hc * 14].reshape(6, hc)
    lw1 = dna[hc * 14 : hc * 14 + hl * 9].reshape(hl, 9)
    lw2 = dna[hc * 14 + hl * 9 :].reshape(3, hl)
    # Active sensory/recurrent drive -> sustained firing & motor expenditure
    cw1[0, 1] = 1.0; cw1[0, 2] = 1.4; cw2[1, 0] = 1.2
    # Constant bias unit for firing threshold, baseline drive & baseline trophic tone
    cw1[1, 7] = 1.6; cw2[1, 1] = 0.45; cw2[2, 1] = thresh_bias; cw2[5, 1] = trophic_bias
    # Blood-energy gated trophic unit (grows 1..4 cells near birth E=e_ref, then self-limits as E drops & survives!)
    cw1[2, :] = 0.0; cw1[2, 6] = 3.0; cw1[2, 7] = 1.0; cw2[5, 2] = trophic_blood_e_w
    # Active synaptic plasticity
    lw1[0, 0] = 0.8; lw1[0, 1] = 0.8; lw1[0, 7] = 0.5
    lw2[0, 0] = 0.25; lw2[1, 0] = 0.5; lw2[2, 0] = -0.4
    return dna


def verify_cuda_parity(lib: ctypes.CDLL, n_max: int, n_init_hid: int) -> None:
    """Non-vacuous live CPU FP64 <-> CUDA FP32 parity suite across H=10 & H=80 and Stages 1, 5, 6."""
    max_h = lib.v9_gpu_max_h()
    max_n = lib.v9_gpu_max_n()
    with tempfile.TemporaryDirectory() as td:
        so = pathlib.Path(td) / "libv9_bridge.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", str(BRIDGE_CPP), "-o", str(so)],
            check=True,
        )
        cpu = ctypes.CDLL(str(so))
        fp = ctypes.POINTER(ctypes.c_float)
        cpu.v9_run_life_ex.argtypes = [
            fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(CpuEpisodeOut),
        ]
        cpu.v9_run_life_ex.restype = ctypes.c_int

        cases = [
            ("S1_H10_mitosis",   1, 10, 10,  2.6, -0.35, 0.25, 77005, "mitosis"),
            ("S1_H10_apoptosis", 1, 10, 10,  0.0, -2.40, 0.10, 77005, "apoptosis"),
            ("S1_H80_mitosis",   1, 80, 80,  1.5,  0.05, 0.25, 77003, "mitosis"),
            ("S5_H10_social",    5, 10, 10,  0.0, -0.60, 0.25, 77002, "active"),
            ("S6_H80_coop",      6, 80, 80,  0.0, -0.60, 0.25, 77027, "active"),
        ]
        for tag, stage, hc, hl, t_be_w, t_bias, th_bias, seed, expect_mode in cases:
            validate_gpu_dims(hc, hl, n_max, n_init_hid, max_h, max_n)
            n_f = dna_float_count(hc, hl)
            dna = _make_parity_dna(hc, hl, t_be_w, t_bias, th_bias, seed)
            na = 3 if stage >= 5 else 1
            ws = lib.v9_gpu_create(1, 1, n_f, n_max, na)
            if not ws:
                raise RuntimeError(f"v9_gpu_create returned NULL for {tag}")
            try:
                g_res = (GpuLifeResult * 1)()
                rc_g = lib.v9_gpu_eval_generation(
                    ws, dna.ctypes.data_as(fp), 1, 1, n_f, hc, hl, n_max, n_init_hid, stage, 80, na, 0, seed, g_res
                )
                if rc_g != 0:
                    raise RuntimeError(f"GPU parity run {tag} failed rc={rc_g}")
                verify_and_extract_fitness(g_res, 1, f"parity_{tag}")
                c_res = CpuEpisodeOut()
                rc_c = cpu.v9_run_life_ex(
                    dna.ctypes.data_as(fp), hc, hl, n_max, n_init_hid, stage, 80, na, 1, 1, -1, 0,
                    seed, 0, ctypes.byref(c_res),
                )
                if rc_c != 0:
                    raise RuntimeError(f"CPU parity run {tag} failed rc={rc_c}")

                # Non-vacuous checks: sustained life >= 50 ticks, active firing ATP, motor work, plasticity & growth/pruning
                if c_res.ticks_alive < 50 or c_res.total_brain_atp < 0.5 or c_res.total_muscle < 0.05 or c_res.weight_l1_delta < 0.1:
                    raise RuntimeError(
                        f"Vacuous parity fixture {tag}: ticks={c_res.ticks_alive}, atp={c_res.total_brain_atp:.3f}, "
                        f"mus={c_res.total_muscle:.3f}, w_l1_delta={c_res.weight_l1_delta:.3f}"
                    )
                if expect_mode == "mitosis" and c_res.mitosis_total <= 0:
                    raise RuntimeError(f"Parity fixture {tag} failed to trigger mitosis (mit={c_res.mitosis_total})")
                if expect_mode == "apoptosis" and c_res.apoptosis_total <= 0:
                    raise RuntimeError(f"Parity fixture {tag} failed to trigger apoptosis (apo={c_res.apoptosis_total})")

                dfit = abs(float(g_res[0].fitness) - c_res.fitness)
                dnet = abs(float(g_res[0].cum_net_energy) - c_res.cum_net_energy)
                datp = abs(float(g_res[0].total_brain_atp) - c_res.total_brain_atp)
                de   = abs(float(g_res[0].energy_final) - c_res.energy_final)
                dw_rel = abs(float(g_res[0].weight_l1_delta) - c_res.weight_l1_delta) / max(1.0, abs(c_res.weight_l1_delta))
                if not np.all(np.isfinite([dfit, dnet, datp, de, dw_rel, float(g_res[0].weight_l1_delta), c_res.weight_l1_delta])):
                    raise RuntimeError(
                        f"Non-finite CPU/CUDA parity metric on {tag}: "
                        f"dfit={dfit} dnet={dnet} datp={datp} de={de} dw_rel={dw_rel}"
                    )
                print(
                    f"[PARITY {tag:16s}] ticks={c_res.ticks_alive}/{g_res[0].ticks_alive} "
                    f"aw={c_res.n_awake_final}/{g_res[0].awake_final} "
                    f"mit={c_res.mitosis_total}/{g_res[0].mitosis_total} "
                    f"apo={c_res.apoptosis_total}/{g_res[0].apoptosis_total} "
                    f"wL1={c_res.weight_l1_delta:.2f} (rel={dw_rel:.2e}) "
                    f"|dfit|={dfit:.2e} |dnet|={dnet:.2e} |datp|={datp:.2e} |dE|={de:.2e}"
                )
                if (dfit > 1e-3 or dnet > 1e-3 or datp > 1e-3 or de > 1e-3 or dw_rel > 1e-3
                        or g_res[0].ticks_alive != c_res.ticks_alive
                        or g_res[0].awake_final != c_res.n_awake_final
                        or g_res[0].mitosis_total != c_res.mitosis_total
                        or g_res[0].apoptosis_total != c_res.apoptosis_total):
                    raise RuntimeError(
                        f"CPU/CUDA parity exceeded strict 1e-3 tolerance on {tag}: "
                        f"dfit={dfit:.2e} dnet={dnet:.2e} datp={datp:.2e} de={de:.2e} dw_rel={dw_rel:.2e}"
                    )
            finally:
                lib.v9_gpu_destroy(ws)

        # Fixture 6: Live backward-inclusive multi-stage (5/8 target + 3/8 rotating ALL prior Stages 1..5) CPU<->CUDA parity!
        # First verify mathematical uniform coverage across Stages 1..5 over 5 consecutive generations (gen_seed step = 9173).
        prior_counts = {st: 0 for st in range(1, 6)}
        for g in range(5):
            gs = 101 * 1000003 + g * 9173
            po = gs % 5
            for wi in range(5, 8):
                prior_counts[1 + ((po + (wi - 5)) % 5)] += 1
        if list(prior_counts.values()) != [3, 3, 3, 3, 3]:
            raise RuntimeError(f"Non-uniform Stage-6 prior rotation across 5 gens: {prior_counts}")

        hc_m, hl_m = 10, 10
        n_fm = dna_float_count(hc_m, hl_m)
        mix_seed = 77968
        dna_m = _make_parity_dna(hc_m, hl_m, 0.0, -0.60, 0.25, mix_seed)
        ws_m = lib.v9_gpu_create(1, 8, n_fm, n_max, 3)
        if not ws_m:
            raise RuntimeError("v9_gpu_create returned NULL for S6_H10_bwdmix8")
        try:
            gm_res = (GpuLifeResult * 8)()
            rc_m = lib.v9_gpu_eval_generation(
                ws_m, dna_m.ctypes.data_as(fp), 1, 8, n_fm, hc_m, hl_m, n_max, n_init_hid, 6, 80, 3, 1, mix_seed, gm_res
            )
            if rc_m != 0:
                raise RuntimeError(f"GPU backward-mix parity run failed rc={rc_m}")
            verify_and_extract_fitness(gm_res, 8, "parity_S6_H10_bwdmix8")
            max_df, max_dw, min_t = 0.0, 0.0, 999
            prior_off = mix_seed % 5
            prior_stages = []
            for wi in range(8):
                w_st = (1 + ((prior_off + (wi // 8) * 3 + ((wi & 7) - 5)) % 5)) if (wi & 7) >= 5 else 6
                if (wi & 7) >= 5:
                    prior_stages.append(w_st)
                w_na = 3 if w_st >= 5 else 1
                cm = CpuEpisodeOut()
                rc_cm = cpu.v9_run_life_ex(
                    dna_m.ctypes.data_as(fp), hc_m, hl_m, n_max, n_init_hid, w_st, 80, w_na, 1, 1, -1, 0,
                    mix_seed, wi, ctypes.byref(cm),
                )
                if rc_cm != 0:
                    raise RuntimeError(f"CPU backward-mix parity w={wi} (st={w_st}) failed rc={rc_cm}")
                if cm.ticks_alive < 50 or cm.total_brain_atp < 0.5 or cm.total_muscle < 0.05 or cm.weight_l1_delta < 0.1:
                    raise RuntimeError(f"Vacuous backward-mix parity fixture w={wi} (st={w_st}): t={cm.ticks_alive}")
                df = abs(float(gm_res[wi].fitness) - cm.fitness)
                dw = abs(float(gm_res[wi].weight_l1_delta) - cm.weight_l1_delta) / max(1.0, abs(cm.weight_l1_delta))
                if not np.all(np.isfinite([df, dw])) or df > 1e-3 or dw > 1e-3 or gm_res[wi].ticks_alive != cm.ticks_alive:
                    raise RuntimeError(f"Backward-mix parity mismatch on w={wi} (st={w_st}): df={df:.2e} dw={dw:.2e}")
                max_df = max(max_df, df); max_dw = max(max_dw, dw); min_t = min(min_t, cm.ticks_alive)
            print(
                f"[PARITY S6_H10_bwdmix8  ] 8 mixed worlds (5xS6 + S{prior_stages}, 5-gen rot=3x each S1..S5) "
                f"min_ticks={min_t} max|dfit|={max_df:.2e} max_wL1_rel={max_dw:.2e}"
            )
        finally:
            lib.v9_gpu_destroy(ws_m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=range(1, 7))
    ap.add_argument("--hc", type=int, default=10)
    ap.add_argument("--hl", type=int, default=10)
    ap.add_argument("--n-max", type=int, default=64)
    ap.add_argument("--n-init-hid", type=int, default=8)
    ap.add_argument("--pop", type=int, default=512)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--confirm-k", type=int, default=32, help="Top-K finalists confirmed on fresh worlds each gen")
    ap.add_argument("--confirm-worlds", type=int, default=32, help="Fresh worlds per finalist in Stage-2 confirmation")
    ap.add_argument("--gens", type=int, default=400)
    ap.add_argument("--max-ticks", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=0.45, help="Sep-CMA mean update rate c_m")
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--init-screen", type=int, default=8, help="Gen-0 wide multi-scale screening batches on cold start")
    ap.add_argument("--init-from", type=str, default="")
    ap.add_argument("--duplicate-from", type=str, default="")
    ap.add_argument("--force-duplicate", action="store_true")
    ap.add_argument("--no-backward-mix", action="store_true", help="Disable 5/8 target + 3/8 prior-stage backward replay")
    ap.add_argument("--verify-cuda-parity", action="store_true")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "results/24_streamdna_v9_phylogeny"))
    ap.add_argument("--arch", type=str, default="native")
    args = ap.parse_args()

    if args.pop < 4 or args.pop % 2 != 0:
        raise ValueError("--pop must be even and >= 4 for antithetic PGPE")
    lib = compile_gpu_lib(args.arch)
    max_h = lib.v9_gpu_max_h()
    max_n = lib.v9_gpu_max_n()
    fp = ctypes.POINTER(ctypes.c_float)

    if args.verify_cuda_parity:
        verify_cuda_parity(lib, args.n_max, args.n_init_hid)
        return

    num_agents = 3 if args.stage >= 5 else 1
    backward_mix = 1 if (args.stage >= 2 and not args.no_backward_mix) else 0
    hc, hl = args.hc, args.hl
    if args.duplicate_from:
        src_bin = pathlib.Path(args.duplicate_from)
        src_dna, src_meta = load_verified_ckpt(src_bin)
        shc, shl = int(src_meta["hc"]), int(src_meta["hl"])
        # Demand-driven neutral duplication prerequisite check: missing evidence STRICTLY defaults to False!
        plateau_met = bool(src_meta.get("plateau_reached", False))
        unharvested = bool(src_meta.get("unharvested_energy_remaining", False))
        if not args.force_duplicate and not (plateau_met and unharvested):
            raise RuntimeError(
                f"Demand-driven duplication prerequisite NOT met in {src_bin.name} "
                f"(plateau_reached={plateau_met}, unharvested_energy_remaining={unharvested}, "
                f"unharvested_energy_mean={src_meta.get('unharvested_energy_mean')}). "
                f"Run until non-declining plateau with real unharvested energy, or pass --force-duplicate only for tests."
            )
        hc, hl = shc * 2, shl * 2
        validate_gpu_dims(hc, hl, args.n_max, args.n_init_hid, max_h, max_n)
        mu = np.zeros(dna_float_count(hc, hl), dtype=np.float32)
        lib.v9_gpu_duplicate_dna_2x(src_dna.ctypes.data_as(fp), shc, shl, mu.ctypes.data_as(fp), 0.02, args.seed)
        print(f"[v9] Neutral gene duplication {shc}x{shl} -> {hc}x{hl} ({mu.nbytes} B) from {src_bin.name}")
    elif args.init_from:
        mu, src_meta = load_verified_ckpt(pathlib.Path(args.init_from))
        hc, hl = int(src_meta["hc"]), int(src_meta["hl"])
        validate_gpu_dims(hc, hl, args.n_max, args.n_init_hid, max_h, max_n)
    else:
        validate_gpu_dims(hc, hl, args.n_max, args.n_init_hid, max_h, max_n)
        mu = np.zeros(dna_float_count(hc, hl), dtype=np.float32)

    n_f = mu.size
    sigma = np.full(n_f, args.sigma, dtype=np.float32)
    n_elite = 8
    confirm_k = min(max(n_elite * 2, args.confirm_k), args.pop)
    confirm_w = max(args.worlds, args.confirm_worlds)

    # Pure log-linear truncation weights for Top-mu (Sep-CMA-ES / (mu, lambda)-ES, ZERO stone majority vote!)
    raw_w = np.log(n_elite + 0.5) - np.log(np.arange(1, n_elite + 1, dtype=np.float64))
    cma_w = (raw_w / np.sum(raw_w)).astype(np.float32)

    rng = np.random.default_rng(args.seed)
    ws = lib.v9_gpu_create(args.pop, args.worlds, n_f, args.n_max, num_agents)
    ws_conf = lib.v9_gpu_create(confirm_k, confirm_w, n_f, args.n_max, num_agents)
    if not ws or not ws_conf:
        if ws:
            lib.v9_gpu_destroy(ws)
        if ws_conf:
            lib.v9_gpu_destroy(ws_conf)
        raise RuntimeError("v9_gpu_create failed (invalid bounds or OOM)")
    res_buf = (GpuLifeResult * (args.pop * args.worlds))()
    conf_res = (GpuLifeResult * (confirm_k * confirm_w))()
    pop_buf = np.zeros((args.pop, n_f), dtype=np.float32)
    conf_buf = np.zeros((confirm_k, n_f), dtype=np.float32)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"champ_v9_s{args.stage}_{hc}x{hl}_{n_f*4}b_seed{args.seed}"

    elites = np.repeat(mu[None, :], n_elite, axis=0).astype(np.float32)
    best_fit = -1e18
    best_dna = mu.copy()
    # Rolling Hall-of-Fame (keeps up to 16 distinct historical high-confirmed genomes so basin breakthroughs are never lost!)
    hof_k = 16
    hof: list[tuple[float, np.ndarray]] = [(best_fit, mu.copy())]
    mu_history: list[float] = []
    t0 = time.perf_counter()

    try:
        # Pure black-box Gen-0 wide multi-scale screening + 32-world confirmation (strictly physical fitness!)
        if not args.init_from and not args.duplicate_from and args.init_screen > 0:
            screen_scales = [0.25, 0.40, 0.55, 0.75, 0.95, 1.20, 1.50, 1.90]
            pool_cands: list[tuple[float, np.ndarray]] = []
            per_batch_keep = max(4, confirm_k // max(1, args.init_screen) + 2)
            for bi in range(args.init_screen):
                sc = screen_scales[bi % len(screen_scales)]
                pop_buf[:] = (rng.standard_normal((args.pop, n_f)) * sc).astype(np.float32)
                rc = lib.v9_gpu_eval_generation(
                    ws, pop_buf.ctypes.data_as(fp),
                    args.pop, args.worlds, n_f, hc, hl,
                    args.n_max, args.n_init_hid, args.stage, args.max_ticks, num_agents,
                    backward_mix, int(args.seed) * 1000003 + 700001 + bi * 131, res_buf,
                )
                if rc != 0:
                    raise RuntimeError(f"Gen-0 screen failed with rc={rc}")
                s_fits = verify_and_extract_fitness(res_buf, args.pop * args.worlds, f"screen_{bi}")
                s_fits = s_fits.reshape(args.pop, args.worlds).mean(axis=1)
                top_idx = np.argsort(s_fits)[-per_batch_keep:]
                for ti in top_idx:
                    pool_cands.append((float(s_fits[ti]), pop_buf[int(ti)].copy()))
            pool_cands.sort(key=lambda x: x[0], reverse=True)
            for ci in range(confirm_k):
                conf_buf[ci] = pool_cands[ci % len(pool_cands)][1]
            rc = lib.v9_gpu_eval_generation(
                ws_conf, conf_buf.ctypes.data_as(fp),
                confirm_k, confirm_w, n_f, hc, hl,
                args.n_max, args.n_init_hid, args.stage, args.max_ticks, num_agents,
                backward_mix, int(args.seed) * 1000003 + 799999, conf_res,
            )
            if rc != 0:
                raise RuntimeError(f"Gen-0 confirm failed with rc={rc}")
            c_fits = verify_and_extract_fitness(conf_res, confirm_k * confirm_w, "screen_confirm")
            c_fits = c_fits.reshape(confirm_k, confirm_w).mean(axis=1)
            c_ord = np.argsort(c_fits)[::-1]
            elites[:] = conf_buf[c_ord[:n_elite]]
            mu = np.clip((cma_w[:, None] * elites).sum(axis=0), -6.0, 6.0).astype(np.float32)
            best_dna = elites[0].copy()
            best_fit = float(c_fits[c_ord[0]])
            s_fd = float(np.mean([conf_res[int(c_ord[0]) * confirm_w + w].food_eaten for w in range(confirm_w)]))
            s_tx = float(np.mean([conf_res[int(c_ord[0]) * confirm_w + w].toxin_eaten for w in range(confirm_w)]))
            print(
                f"[S{args.stage} SCREEN] {args.init_screen * args.pop} wide -> top-{confirm_k} confirmed({confirm_w}w): "
                f"best={best_fit:+.2f} top{n_elite}={float(np.mean(c_fits[c_ord[:n_elite]])):+.2f} (fd={s_fd:.2f} tx={s_tx:.2f})"
            )

        c_m = float(np.clip(args.lr, 0.10, 0.85))
        c_s = 0.12
        for gen in range(1, args.gens + 1):
            # 1. Stable antithetic + elite-local population (zero 1.85*sigma variance-explosion feedback!)
            pop_buf[0] = mu
            pop_buf[1 : 1 + n_elite] = elites
            rem = args.pop - (1 + n_elite)
            n_ant = int(rem * 0.72) // 2  # antithetic pairs around mu
            n_elmut = rem - 2 * n_ant

            pos = 1 + n_elite
            eps_a = rng.standard_normal((n_ant, n_f)).astype(np.float32)
            pop_buf[pos : pos + n_ant] = np.clip(mu[None, :] + sigma[None, :] * eps_a, -6.0, 6.0)
            pos += n_ant
            pop_buf[pos : pos + n_ant] = np.clip(mu[None, :] - sigma[None, :] * eps_a, -6.0, 6.0)
            pos += n_ant
            e_pick = rng.integers(0, n_elite, size=n_elmut)
            e_scales = np.where(rng.random(n_elmut) < 0.65, 0.45, 0.85).astype(np.float32)[:, None]
            eps_e = rng.standard_normal((n_elmut, n_f)).astype(np.float32)
            pop_buf[pos : pos + n_elmut] = np.clip(elites[e_pick] + (e_scales * sigma[None, :]) * eps_e, -6.0, 6.0)

            gen_seed = int(args.seed) * 1000003 + gen * 9173
            rc = lib.v9_gpu_eval_generation(
                ws, pop_buf.ctypes.data_as(fp),
                args.pop, args.worlds, n_f, hc, hl,
                args.n_max, args.n_init_hid, args.stage, args.max_ticks, num_agents,
                backward_mix, gen_seed, res_buf,
            )
            if rc != 0:
                raise RuntimeError(f"v9_gpu_eval_generation failed with rc={rc}")

            raw_fits = verify_and_extract_fitness(res_buf, args.pop * args.worlds, f"gen_{gen}")
            fits = raw_fits.reshape(args.pop, args.worlds).mean(axis=1)
            fit_std = float(np.std(fits))

            # 2. Stage-2 Physical Confirmation: confirm mu + elites + top new mutants on confirm_w FRESH worlds!
            conf_buf[0] = mu
            conf_buf[1 : 1 + n_elite] = elites
            new_ord = np.argsort(fits[1 + n_elite :])[::-1] + (1 + n_elite)
            n_new = confirm_k - (1 + n_elite)
            conf_buf[1 + n_elite : confirm_k] = pop_buf[new_ord[:n_new]]

            conf_seed = int(args.seed) * 1000003 + gen * 9173 + 500009
            rc = lib.v9_gpu_eval_generation(
                ws_conf, conf_buf.ctypes.data_as(fp),
                confirm_k, confirm_w, n_f, hc, hl,
                args.n_max, args.n_init_hid, args.stage, args.max_ticks, num_agents,
                backward_mix, conf_seed, conf_res,
            )
            if rc != 0:
                raise RuntimeError(f"v9_gpu_eval_generation (confirm) failed with rc={rc}")

            c_raw = verify_and_extract_fitness(conf_res, confirm_k * confirm_w, f"gen_{gen}_confirm")
            c_fits = c_raw.reshape(confirm_k, confirm_w).mean(axis=1)
            c_ord = np.argsort(c_fits)[::-1]

            # Update Top-8 confirmed elites & Sep-CMA (mu, sigma) STRICTLY from top-8 confirmed winners!
            top_elites = conf_buf[c_ord[:n_elite]].copy()
            elites[:] = top_elites
            top_fit_mean = float(np.mean(c_fits[c_ord[:n_elite]]))
            best_gen_fit = float(c_fits[c_ord[0]])
            mu_history.append(top_fit_mean)

            if best_gen_fit > best_fit:
                best_fit = best_gen_fit
                best_dna = elites[0].copy()

            # Maintain distinct Hall-of-Fame entries (elites[0] + mu snapshot)
            for cand_f, cand_v in ((best_gen_fit, elites[0]), (float(c_fits[0]), mu)):
                if len(hof) < hof_k or cand_f > hof[-1][0]:
                    if all(float(np.linalg.norm(cand_v - hv)) > 0.08 for _, hv in hof):
                        hof.append((cand_f, cand_v.copy()))
                        hof.sort(key=lambda x: x[0], reverse=True)
                        if len(hof) > hof_k:
                            hof.pop()

            old_mu = mu.copy()
            elite_mean = (cma_w[:, None] * elites).sum(axis=0).astype(np.float32)
            mu = np.clip((1.0 - c_m) * old_mu + c_m * elite_mean, -6.0, 6.0).astype(np.float32)

            # Compute empirical spread around elite_mean (prevents drift inflation!) + tight per-gen damping
            diff_e = elites - elite_mean[None, :]
            emp_var = (cma_w[:, None] * (diff_e * diff_e)).sum(axis=0).astype(np.float32)
            if float(np.std(c_fits[c_ord[:n_elite]])) < 1e-3 and best_gen_fit <= -52.0:
                # Zero-variance dead-zone escape if confirmed elites collapse into flat stone
                sigma = np.clip(sigma * 1.18, 0.05, 0.55).astype(np.float32)
            else:
                target_sig = np.sqrt(np.maximum(emp_var, 1e-6))
                new_var = (1.0 - c_s) * (sigma * sigma) + c_s * (target_sig * target_sig)
                # Clamp per-gen sigma growth to <=1.04x and cap at 0.30 once active basin is found
                sig_cap = 0.30 if top_fit_mean > -50.0 else 0.45
                sigma = np.clip(np.sqrt(np.maximum(new_var, 1e-6)), 0.03, np.minimum(sigma * 1.04, sig_cap)).astype(np.float32)

            if gen == 1 or gen % 20 == 0 or gen == args.gens:
                el = time.perf_counter() - t0
                tot_ticks = (
                    sum(res_buf[i].ticks_alive for i in range(args.pop * args.worlds))
                    + sum(conf_res[i].ticks_alive for i in range(confirm_k * confirm_w))
                )
                b0 = int(c_ord[0]) * confirm_w
                b_food = float(np.mean([conf_res[b0 + w].food_eaten for w in range(confirm_w)]))
                b_tox = float(np.mean([conf_res[b0 + w].toxin_eaten for w in range(confirm_w)]))
                b_rep = float(np.mean([conf_res[b0 + w].repro_count for w in range(confirm_w)]))
                b_aw = float(np.mean([conf_res[b0 + w].awake_final for w in range(confirm_w)]))
                print(
                    f"[S{args.stage} G{gen:4d}/{args.gens}] conf({confirm_w}w) best={best_gen_fit:+6.2f} top{n_elite}={top_fit_mean:+6.2f} "
                    f"(pop_std={fit_std:5.2f}) | best: fd={b_food:.2f} tx={b_tox:.2f} f/t={b_food/(b_tox+1e-6):.2f} "
                    f"repro={b_rep:.2f} aw={b_aw:.1f} | sig={float(np.mean(sigma)):.3f} ticks={tot_ticks:,d} ({el:.1f}s)"
                )

        # Fresh-seed 2*confirm_w (64-world) low-variance selection among mu, best_dna, elites, and Hall-of-Fame!
        conf_buf[:] = 0.0
        cand_list = [mu, best_dna] + [elites[i] for i in range(n_elite)] + [hv for _, hv in hof]
        n_cand_f = min(confirm_k, len(cand_list))
        for ci in range(n_cand_f):
            conf_buf[ci] = cand_list[ci]
        fresh_acc = np.zeros(n_cand_f, dtype=np.float64)
        all_slices: list[list[tuple[float, float, float]]] = [[] for _ in range(n_cand_f)]
        for fpass in range(2):
            rc = lib.v9_gpu_eval_generation(
                ws_conf, conf_buf.ctypes.data_as(fp),
                confirm_k, confirm_w, n_f, hc, hl,
                args.n_max, args.n_init_hid, args.stage, args.max_ticks, num_agents,
                backward_mix, int(args.seed) * 7777777 + 99991 + fpass * 100003, conf_res,
            )
            if rc != 0:
                raise RuntimeError(f"fresh eval pass {fpass} failed with rc={rc}")
            f_raw = verify_and_extract_fitness(conf_res, n_cand_f * confirm_w, f"fresh_select_{fpass}")
            fresh_acc += f_raw.reshape(n_cand_f, confirm_w).mean(axis=1) * 0.5
            for ci in range(n_cand_f):
                for w in range(confirm_w):
                    rr = conf_res[ci * confirm_w + w]
                    all_slices[ci].append((float(rr.spawned_food_energy), float(rr.total_ingested), float(rr.remaining_edible_energy)))
        fresh = fresh_acc
        sel_idx = int(np.argmax(fresh))
        best_dna = conf_buf[sel_idx].copy()
        best_fit = float(fresh[sel_idx])

        # Measure real ecological unharvested energy directly as remaining active positive edible energy!
        mean_spawned_food = float(np.mean([x[0] for x in all_slices[sel_idx]]))
        mean_digested = float(np.mean([x[1] for x in all_slices[sel_idx]]))
        unharvested_mean = float(np.mean([x[2] for x in all_slices[sel_idx]]))
        unharvested_remaining = bool(unharvested_mean > UNHARVESTED_ENERGY_THRESHOLD)
        print(
            f"[S{args.stage} FRESH({2*confirm_w}w)] mu={fresh[0]:+6.2f} best={fresh[1]:+6.2f} -> selected[{sel_idx}]={best_fit:+6.2f} "
            f"| remaining_edible={unharvested_mean:.1f} (spawned={mean_spawned_food:.1f}, focal_ing={mean_digested:+.1f})"
        )
    finally:
        lib.v9_gpu_destroy(ws)
        lib.v9_gpu_destroy(ws_conf)

    # Strict non-negative plateau check over last 25% vs previous 25% of generations (rejects negative drift!)
    plateau_gain = None
    plateau_reached = False
    if len(mu_history) >= 40:
        q = len(mu_history) // 4
        plateau_gain = float(np.mean(mu_history[-q:]) - np.mean(mu_history[-2 * q : -q]))
        plateau_reached = bool(0.0 <= plateau_gain <= 1.5)

    bin_path = out_dir / f"{stem}.bin"
    best_dna.astype(np.float32).tofile(bin_path)
    meta = {
        "schema": "streamdna_v9_pure2cell_phylogeny",
        "stage": args.stage,
        "backward_mix": bool(backward_mix),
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
        "plateau_gain": plateau_gain,
        "plateau_reached": plateau_reached,
        "mean_spawned_food_energy": mean_spawned_food,
        "mean_digested_energy": mean_digested,
        "unharvested_energy_mean": unharvested_mean,
        "unharvested_threshold": UNHARVESTED_ENERGY_THRESHOLD,
        "unharvested_energy_remaining": unharvested_remaining,
        "sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
    }
    bin_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[SAVED] {bin_path} ({meta['dna_bytes']} B, fresh_fit={best_fit:+.2f}, "
        f"plateau={plateau_reached}, unharvested={unharvested_remaining})"
    )


if __name__ == "__main__":
    main()
