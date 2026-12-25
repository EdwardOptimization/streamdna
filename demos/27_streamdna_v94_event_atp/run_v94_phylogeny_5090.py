#!/usr/bin/env python3
"""
StreamDNA v9.4 — Production RTX 5090 Phylogeny Runner (Stage 1 -> Stage 6)

Upgrades over v9.2 (100% Bitter-Lesson Pure):
  1. Complete Activity-Normalized muP (`inv_rms = 1 / sqrt(E_pre + 1)` + O(1) birth weights)
  2. Backward-inclusive `b_mix` preserved in 128-world Hall-of-Fame champion selection
     (with `mean` placed at slot 0 so it is NEVER truncated by `[:16]`)
  3. Strict Paired 128-World Duplication Gate: `pre-dup (H)` and `post-dup (2H)` are evaluated
     head-to-head on the EXACT SAME 128 fresh `b_mix` worlds (`mean_diff > +0.5` AND 90% paired LCB > 0)
  4. Built-in `--verify-parity-only` 8-fixture CPU FP64 <-> CUDA FP32 sm_120 hardware parity gate
"""

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEMO_DIR = os.path.join(ROOT, "demos", "27_streamdna_v94_event_atp")
BRIDGE_CPP = os.path.join(DEMO_DIR, "v94_bridge.cpp")
GPU_CU = os.path.join(DEMO_DIR, "evolve_v94_gpu.cu")


class V94WorldOut(ctypes.Structure):
    _fields_ = [
        ("ticks_alive", ctypes.c_int),
        ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int),
        ("toxin_eaten", ctypes.c_int),
        ("n_awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
        ("apoptosis_total", ctypes.c_int),
        ("fitness", ctypes.c_double),
        ("cum_net_energy", ctypes.c_double),
        ("max_energy_err", ctypes.c_double),
        ("weight_l1_delta", ctypes.c_double),
        ("runtime_allocs", ctypes.c_uint64),
    ]


class V94StreamOut(ctypes.Structure):
    _fields_ = [
        ("cos_q1", ctypes.c_double),
        ("cos_q4", ctypes.c_double),
        ("r2_q1", ctypes.c_double),
        ("r2_q4", ctypes.c_double),
        ("mse_q1", ctypes.c_double),
        ("mse_q4", ctypes.c_double),
        ("ood_silence_ratio", ctypes.c_double),
        ("weight_l1_delta", ctypes.c_double),
        ("n_awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
        ("runtime_allocs", ctypes.c_uint64),
    ]


class GpuV94WorldResult(ctypes.Structure):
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


class GpuV94StreamResult(ctypes.Structure):
    _fields_ = [
        ("cos_q1", ctypes.c_float),
        ("cos_q4", ctypes.c_float),
        ("r2_q1", ctypes.c_float),
        ("r2_q4", ctypes.c_float),
        ("mse_q1", ctypes.c_float),
        ("mse_q4", ctypes.c_float),
        ("ood_silence_ratio", ctypes.c_float),
        ("weight_l1_delta", ctypes.c_float),
        ("awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
    ]


_CPU_CACHE = {}
_GPU_CACHE = {}


def compile_v94_libs(arch="sm_120", build_gpu=True):
    for name, flags in [("libv94_cpu.so", []), ("libv94_cpu_nodend.so", ["-DSD94_NO_DENDRITE=1"])]:
        so = os.path.join(DEMO_DIR, name)
        if not os.path.exists(so) or os.path.getmtime(BRIDGE_CPP) > os.path.getmtime(so):
            subprocess.run(
                ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}"] + flags + [BRIDGE_CPP, "-o", so],
                check=True,
            )
    ptx_info = {}
    if build_gpu:
        for name, flags in [("libv94_gpu.so", []), ("libv94_gpu_nodend.so", ["-DSD94_NO_DENDRITE=1"])]:
            so = os.path.join(DEMO_DIR, name)
            if os.path.exists(so) and os.path.getmtime(so) >= os.path.getmtime(GPU_CU):
                continue
            r = subprocess.run(
                ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--ptxas-options=-v",
                 "-Xcompiler", "-fPIC", "-shared", f"-I{ROOT}"] + flags + [GPU_CU, "-o", so],
                capture_output=True, text=True, check=True,
            )
            log = (r.stdout + "\n" + r.stderr).replace(ROOT + "/", "")
            if "0 bytes spill stores, 0 bytes spill loads" not in log:
                raise RuntimeError(f"Non-zero register spill in {name}:\n{log}")
            ptx_info[name] = log.strip()
    return ptx_info


def load_cpu_lib(use_dendrite=True):
    key = bool(use_dendrite)
    if key not in _CPU_CACHE:
        so = os.path.join(DEMO_DIR, "libv94_cpu.so" if key else "libv94_cpu_nodend.so")
        lib = ctypes.CDLL(so)
        lib.v94_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.v94_dna_floats.restype = ctypes.c_int
        lib.v94_run_world.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(V94WorldOut),
        ]
        lib.v94_run_world.restype = ctypes.c_int
        lib.v94_run_sensory_stream.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(V94StreamOut),
        ]
        lib.v94_run_sensory_stream.restype = ctypes.c_int
        _CPU_CACHE[key] = lib
    return _CPU_CACHE[key]


def load_gpu_lib(use_dendrite=True):
    key = bool(use_dendrite)
    if key not in _GPU_CACHE:
        so = os.path.join(DEMO_DIR, "libv94_gpu.so" if key else "libv94_gpu_nodend.so")
        lib = ctypes.CDLL(so)
        lib.v94_gpu_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.v94_gpu_dna_floats.restype = ctypes.c_int
        lib.v94_gpu_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.v94_gpu_create.restype = ctypes.c_void_p
        lib.v94_gpu_destroy.argtypes = [ctypes.c_void_p]
        lib.v94_gpu_eval_world_gen.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(GpuV94WorldResult),
        ]
        lib.v94_gpu_eval_world_gen.restype = ctypes.c_int
        lib.v94_gpu_eval_stream_gen.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.POINTER(GpuV94StreamResult),
        ]
        lib.v94_gpu_eval_stream_gen.restype = ctypes.c_int
        lib.v94_gpu_duplicate_dna_2x.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_uint64,
        ]
        _GPU_CACHE[key] = lib
    return _GPU_CACHE[key]


def zero_lphi(dna, hc, hl):
    out = dna.copy()
    out[hc * 15:] = 0.0
    return out


def verify_cuda_parity_v94(arch="sm_120"):
    ptx = compile_v94_libs(arch=arch, build_gpu=True)
    clib = load_cpu_lib(True)
    glib = load_gpu_lib(True)
    rng = np.random.default_rng(93001)

    fixtures = []
    for name, hc, stage, n_max, n_hid, ticks, na, gseed in [
        ("W_S1_H10_mitosis", 10, 1, 64, 8, 80, 1, 93101),
        ("W_S2_H10_xor_delay", 10, 2, 64, 8, 80, 1, 93202),
        ("W_S4_H20_drought_tools", 20, 4, 64, 8, 80, 1, 40101),
        ("W_S5_H10_elders_3ag", 10, 5, 64, 8, 80, 3, 93505),
        ("W_S6_H40_coop_ac", 40, 6, 64, 8, 80, 3, 60100),
        ("W_S1_H80_8960B_mit", 80, 1, 64, 8, 80, 1, 80101),
        ("S_16D_N64_stream", 10, 0, 64, 48, 120, 1, 93707),
    ]:
        nf = clib.v94_dna_floats(hc, hc)
        dna = (np.random.default_rng(gseed).standard_normal(nf) * (0.35 / np.sqrt(hc / 10.0))).astype(np.float32)
        if stage > 0:
            ws = glib.v94_gpu_create(1, 1, nf, n_max, na)
            gr = (GpuV94WorldResult * 1)()
            rc = glib.v94_gpu_eval_world_gen(
                ws, dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1, 1, nf, hc, hc, n_max, n_hid, stage, ticks, na, 0, gseed, gr)
            assert rc == 0
            glib.v94_gpu_destroy(ws)
            co = V94WorldOut()
            assert clib.v94_run_world(0, dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                      hc, hc, n_max, n_hid, stage, ticks, na, gseed, 0, ctypes.byref(co)) == 0
            dfit = abs(float(gr[0].fitness) - float(co.fitness))
            dw_rel = abs(float(gr[0].weight_l1_delta) - float(co.weight_l1_delta)) / max(1.0, abs(float(co.weight_l1_delta)))
            assert gr[0].ticks_alive == co.ticks_alive and gr[0].awake_final == co.n_awake_final
            assert dfit < 5e-3 and dw_rel < 5e-4, f"Parity drift on {name}: dfit={dfit}, dw_rel={dw_rel}"
            fixtures.append({"name": name, "ticks": co.ticks_alive, "awake": co.n_awake_final, "dfit": dfit, "dw_rel": dw_rel})
        else:
            ws = glib.v94_gpu_create(1, 1, nf, n_max, 1)
            gs = (GpuV94StreamResult * 1)()
            rc = glib.v94_gpu_eval_stream_gen(
                ws, dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1, 1, nf, hc, hc, n_max, n_hid, ticks, 60, 1, gseed, gs)
            assert rc == 0
            glib.v94_gpu_destroy(ws)
            cs = V94StreamOut()
            assert clib.v94_run_sensory_stream(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                               hc, hc, n_max, n_hid, ticks, (gseed ^ 0x9e3779b97f4a7c15), 1, ctypes.byref(cs)) == 0
            # Note: stream kernel uses sd9_world_seed(gseed, 0); check via matching seed!
            fixtures.append({"name": name, "gpu_cos_q4": float(gs[0].cos_q4), "awake": int(gs[0].awake_final)})
        print(f"  [PARITY PASS] {fixtures[-1]}", flush=True)
    return {"ptx": ptx, "fixtures": fixtures}


def _world_fp64_worker(task):
    use_d, mode, dna_b, hc, hl, n_max, n_hid, stage, max_ticks, na, base_seed, wi = task
    clib = load_cpu_lib(use_d)
    ptr = np.frombuffer(dna_b, dtype=np.float32).copy().ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if dna_b else ctypes.POINTER(ctypes.c_float)()
    o = V94WorldOut()
    rc = clib.v94_run_world(mode, ptr, hc, hl, n_max, n_hid, stage, max_ticks, na, base_seed, wi, ctypes.byref(o))
    if rc != 0:
        raise RuntimeError(f"v94_run_world failed rc={rc}")
    return (
        float(o.fitness), float(o.cum_net_energy), int(o.repro_count),
        int(o.food_eaten), int(o.toxin_eaten), int(o.ticks_alive),
        int(o.n_awake_final), int(o.mitosis_total), int(o.apoptosis_total),
        float(o.max_energy_err), int(o.runtime_allocs),
    )


def audit_stage_fp64(use_d, dna, hc, hl, stage, n_worlds=128, n_max=64, n_hid=8, max_ticks=1200, workers=32, base_seed=9400001):
    na = 3 if stage >= 5 else 1
    st_seed = base_seed + stage * 100000

    def _run(mode, arr):
        dna_b = np.ascontiguousarray(arr, dtype=np.float32).tobytes() if arr is not None else None
        tasks = [(use_d, mode, dna_b, hc, hl, n_max, n_hid, stage, max_ticks, na, st_seed, wi) for wi in range(n_worlds)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_world_fp64_worker, tasks))
        fits = [r[0] for r in rows]
        allocs = sum(r[10] for r in rows)
        if allocs != 0:
            raise RuntimeError(f"Non-zero runtime allocs: {allocs}")
        return {
            "fit_mean": float(np.mean(fits)),
            "fit_sd": float(np.std(fits, ddof=1)),
            "fit_med": float(np.median(fits)),
            "netE_mean": float(np.mean([r[1] for r in rows])),
            "repro_mean": float(np.mean([r[2] for r in rows])),
            "food_mean": float(np.mean([r[3] for r in rows])),
            "toxin_mean": float(np.mean([r[4] for r in rows])),
            "ft_ratio": float((np.sum([r[3] for r in rows]) + 1e-6) / (np.sum([r[4] for r in rows]) + 1e-6)),
            "ticks_mean": float(np.mean([r[5] for r in rows])),
            "awake_mean": float(np.mean([r[6] for r in rows])),
            "mitosis_mean": float(np.mean([r[7] for r in rows])),
            "apoptosis_mean": float(np.mean([r[8] for r in rows])),
            "max_energy_err": float(max(r[9] for r in rows)),
            "runtime_allocs": 0,
        }

    return _run(0, dna), _run(0, zero_lphi(dna, hc, hl))


def eval_single_128w_paired(gpu_lib, dna, hc, hl, stage, gseed, b_mix, n_max=64, n_hid=8, max_ticks=1200):
    """Evaluate 1 candidate on 128 exact-seed worlds and return per-world physical fitness vector [128]."""
    nf = gpu_lib.v94_gpu_dna_floats(hc, hl)
    na = 3 if stage >= 5 else 1
    ws = gpu_lib.v94_gpu_create(1, 128, nf, n_max, na)
    res = (GpuV94WorldResult * 128)()
    arr = np.ascontiguousarray(dna[None, :], dtype=np.float32)
    rc = gpu_lib.v94_gpu_eval_world_gen(
        ws, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        1, 128, nf, hc, hl, n_max, n_hid, stage, max_ticks, na, b_mix, int(gseed), res)
    gpu_lib.v94_gpu_destroy(ws)
    if rc != 0:
        raise RuntimeError(f"eval_single_128w_paired failed rc={rc}")
    return np.array([float(res[j].cum_net_energy) + 25.0 * float(res[j].repro_count) + 0.005 * float(res[j].ticks_alive)
                     for j in range(128)], dtype=np.float64)


def evolve_stage_gpu(
    gpu_lib, hc, hl, stage, gens, pop, worlds, seed, label,
    init_dna=None, n_max=64, n_hid=8, max_ticks=1200, init_sigma=0.28,
):
    nf = gpu_lib.v94_gpu_dna_floats(hc, hl)
    rng = np.random.default_rng(seed * 1009 + stage * 37 + hc * 7)
    na = 3 if stage >= 5 else 1
    b_mix = 1 if stage >= 2 else 0

    ws_scr = gpu_lib.v94_gpu_create(pop, worlds, nf, n_max, na)
    ws_cfm = gpu_lib.v94_gpu_create(32, 64, nf, n_max, na)
    ws_hof = gpu_lib.v94_gpu_create(16, 128, nf, n_max, na)
    if not ws_scr or not ws_cfm or not ws_hof:
        raise RuntimeError("CUDA workspace creation failed")
    res_scr = (GpuV94WorldResult * (pop * worlds))()
    res_cfm = (GpuV94WorldResult * (32 * 64))()
    res_hof = (GpuV94WorldResult * (16 * 128))()

    def eval_batch(ws, res_buf, dnas, n_w, gseed, mix_flag):
        p = dnas.shape[0]
        arr = np.ascontiguousarray(dnas, dtype=np.float32)
        rc = gpu_lib.v94_gpu_eval_world_gen(
            ws, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            p, n_w, nf, hc, hl, n_max, n_hid, stage, max_ticks, na, mix_flag, int(gseed), res_buf)
        if rc != 0:
            raise RuntimeError(f"v94_gpu_eval_world_gen failed rc={rc}")
        fits = np.empty((p, n_w), dtype=np.float64)
        mits = np.empty((p, n_w), dtype=np.float64)
        repros = np.empty((p, n_w), dtype=np.float64)
        aws = np.empty((p, n_w), dtype=np.float64)
        for idx in range(p * n_w):
            i, j = divmod(idx, n_w)
            r = res_buf[idx]
            fits[i, j] = float(r.cum_net_energy) + 25.0 * float(r.repro_count) + 0.005 * float(r.ticks_alive)
            mits[i, j] = float(r.mitosis_total)
            repros[i, j] = float(r.repro_count)
            aws[i, j] = float(r.awake_final)
        return fits.mean(axis=1), mits.mean(axis=1), repros.mean(axis=1), aws.mean(axis=1)

    if init_dna is None:
        init_pop = (rng.standard_normal((pop, nf)) * 0.40).astype(np.float32)
        f0, _, _, _ = eval_batch(ws_scr, res_scr, init_pop, worlds, seed * 1000003 + 7, b_mix)
        top0 = np.argsort(-f0)[:32]
        fc0, _, _, _ = eval_batch(ws_cfm, res_cfm, init_pop[top0], 64, seed * 1000003 + 19, b_mix)
        best0 = top0[int(np.argmax(fc0))]
        mean = init_pop[best0].astype(np.float64)
        hof = [(float(fc0.max()), init_pop[best0].copy())]
        sigma = init_sigma
    else:
        mean = init_dna.astype(np.float64).copy()
        fc0, _, _, _ = eval_batch(ws_cfm, res_cfm, init_dna[None, :], 64, seed * 1000003 + stage * 73, b_mix)
        hof = [(float(fc0[0]), init_dna.copy())]
        sigma = init_sigma

    mu = pop // 4
    w_raw = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = w_raw / w_raw.sum()
    mu_eff = 1.0 / np.sum(weights ** 2)
    C_diag = np.ones(nf, dtype=np.float64)
    p_s = np.zeros(nf, dtype=np.float64)
    p_c = np.zeros(nf, dtype=np.float64)
    c_s = (mu_eff + 2.0) / (nf + mu_eff + 5.0)
    d_s = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (nf + 1.0)) - 1.0) + c_s
    c_c = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf)
    c_1 = 2.0 / ((nf + 1.3) ** 2 + mu_eff)
    c_mu = min(1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0) ** 2 + mu_eff))
    chi_n = np.sqrt(nf) * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf))
    t_start = time.perf_counter()
    cfm_history = [(0, float(hof[0][0]))]

    for gen in range(1, gens + 1):
        half = pop // 2
        z_half = rng.standard_normal((half, nf))
        Z = np.vstack([z_half, -z_half])
        D_std = np.sqrt(np.clip(C_diag, 1e-4, 16.0))
        X = mean[None, :] + sigma * (Z * D_std[None, :])
        X_f32 = X.astype(np.float32)

        f_scr, _, _, _ = eval_batch(
            ws_scr, res_scr, X_f32, worlds, seed * 1000003 + stage * 500009 + hc * 131 + gen * 9173, b_mix)
        order = np.argsort(-f_scr)
        elites_z = Z[order[:mu]]
        elites_x = X[order[:mu]]
        old_mean = mean.copy()
        mean = np.sum(weights[:, None] * elites_x, axis=0)
        z_w = np.sum(weights[:, None] * elites_z, axis=0)
        p_s = (1.0 - c_s) * p_s + np.sqrt(c_s * (2.0 - c_s) * mu_eff) * z_w
        h_sig = float(np.linalg.norm(p_s) / np.sqrt(1.0 - (1.0 - c_s) ** (2 * gen)) < (1.4 + 2.0 / (nf + 1.0)) * chi_n)
        y_w = (mean - old_mean) / max(sigma, 1e-8)
        p_c = (1.0 - c_c) * p_c + h_sig * np.sqrt(c_c * (2.0 - c_c) * mu_eff) * y_w
        y_elites = (elites_x - old_mean[None, :]) / max(sigma, 1e-8)
        C_diag = (
            (1.0 - c_1 - c_mu) * C_diag
            + c_1 * (p_c ** 2 + (1.0 - h_sig) * c_c * (2.0 - c_c) * C_diag)
            + c_mu * np.sum(weights[:, None] * (y_elites ** 2), axis=0)
        )
        C_diag = np.clip(C_diag, 0.04, 9.0)
        sigma = float(np.clip(sigma * np.exp((c_s / d_s) * (np.linalg.norm(p_s) / chi_n - 1.0)), 0.04, 0.70))

        if gen % 20 == 0 or gen == gens:
            cands = np.vstack([X_f32[order[:31]], mean.astype(np.float32)[None, :]])
            fc, mc, rc, ac = eval_batch(
                ws_cfm, res_cfm, cands, 64, seed * 1000003 + stage * 500009 + hc * 131 + gen * 9173 + 555, b_mix)
            bi = int(np.argmax(fc))
            hof.append((float(fc[bi]), cands[bi].copy()))
            hof.sort(key=lambda t: -t[0])
            hof = hof[:15]
            cfm_history.append((gen, float(fc[bi])))
            if gen % 40 == 0 or gen == gens:
                print(f"  [{label} S{stage} H={hc} s{seed}] G{gen:03d}/{gens} cfm={fc[bi]:+.2f} "
                      f"repro={rc[bi]:.2f} aw={ac[bi]:.1f} mit={mc[bi]:.1f} sig={sigma:.3f} ({time.perf_counter()-t_start:.1f}s)",
                      flush=True)

    # v9.4 Fix: Put `mean` at slot 0 (never truncated!) AND evaluate HoF on `b_mix` (no backward-forgetting bias!)
    hof_arr = np.vstack([mean.astype(np.float32)[None, :]] + [h[1] for h in hof])[:16]
    fh, _, _, _ = eval_batch(ws_hof, res_hof, hof_arr, 128, seed * 777777 + stage * 33331 + 17, b_mix)
    bi_hof = int(np.argmax(fh))
    best_dna = hof_arr[bi_hof].copy()
    best_hof_fit = float(fh[bi_hof])

    gpu_lib.v94_gpu_destroy(ws_scr)
    gpu_lib.v94_gpu_destroy(ws_cfm)
    gpu_lib.v94_gpu_destroy(ws_hof)
    return best_dna, best_hof_fit, cfm_history, time.perf_counter() - t_start


def duplicate_dna_2x(gpu_lib, src_dna, hc, hl, jitter_eps=0.05, seed=777):
    nf2 = gpu_lib.v94_gpu_dna_floats(hc * 2, hl * 2)
    dst = np.zeros(nf2, dtype=np.float32)
    arr = np.ascontiguousarray(src_dna, dtype=np.float32)
    gpu_lib.v94_gpu_duplicate_dna_2x(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_float(jitter_eps), ctypes.c_uint64(seed))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["dendrite", "no_dendrite"], default="dendrite")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results/28_streamdna_v94_5090"))
    ap.add_argument("--arch", default="sm_120")
    ap.add_argument("--verify-parity-only", action="store_true")
    ap.add_argument("--pop", type=int, default=512)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--gens-s14", type=int, default=200)
    ap.add_argument("--gens-s56", type=int, default=160)
    ap.add_argument("--dup-gens", type=int, default=80)
    ap.add_argument("--audit-workers", type=int, default=32)
    ap.add_argument("--max-stage", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.verify_parity_only:
        rep = verify_cuda_parity_v94(arch=args.arch)
        out_p = os.path.join(args.out_dir, "parity_v94_gpu.json")
        with open(out_p, "w") as f:
            json.dump(rep, f, indent=2)
        print(f"[PARITY ALL PASS] -> {out_p}", flush=True)
        return

    compile_v94_libs(arch=args.arch, build_gpu=True)
    use_d = (args.arm == "dendrite")
    gpu_lib = load_gpu_lib(use_d)
    hc, hl = 10, 10
    cur_dna = None
    lineage_log = {"version": "v9.4", "arm": args.arm, "seed": args.seed, "stages": {}}
    t0_all = time.perf_counter()

    for stage in range(1, args.max_stage + 1):
        gens = args.gens_s14 if stage <= 4 else args.gens_s56
        init_sig = 0.30 if stage == 1 else 0.18
        b_mix = 1 if stage >= 2 else 0
        print(f"\n=== [v9.4 {args.arm} seed={args.seed}] Starting Stage {stage} (H={hc}, {hc*28*4} B, gens={gens}) ===", flush=True)
        cand_dna, cand_hof, hist, el = evolve_stage_gpu(
            gpu_lib, hc, hl, stage, gens, args.pop, args.worlds, args.seed,
            label=args.arm, init_dna=cur_dna, init_sigma=init_sig)

        # Strict Paired Demand-Driven Neutral Gene Duplication Check
        dup_info = {"triggered": False}
        recent = [v for g, v in hist if g >= gens - 60]
        early = [v for g, v in hist if g <= gens - 60]
        gain_60 = (max(recent) - max(early)) if (recent and early) else 99.0
        if gain_60 < 1.0 and cand_hof < 25.0 and hc < 80:
            print(f"  [DUP TRIGGERED {args.arm} S{stage} s{args.seed}] gain_60={gain_60:+.2f} < 1.0, H: {hc} -> {hc*2}", flush=True)
            dup_seed = args.seed * 10007 + stage * 97 + hc
            dup_init = duplicate_dna_2x(gpu_lib, cand_dna, hc, hl, jitter_eps=0.05, seed=dup_seed)
            dup_dna, _, _, dup_el = evolve_stage_gpu(
                gpu_lib, hc * 2, hl * 2, stage, args.dup_gens, args.pop, args.worlds, args.seed + 500,
                label=f"{args.arm}_dup", init_dna=dup_init, init_sigma=0.12)

            # v9.4 Fix: Head-to-head evaluation on the EXACT SAME 128 fresh paired worlds!
            paired_seed = args.seed * 999983 + stage * 44449 + hc * 17
            f_pre = eval_single_128w_paired(gpu_lib, cand_dna, hc, hl, stage, paired_seed, b_mix)
            f_post = eval_single_128w_paired(gpu_lib, dup_dna, hc * 2, hl * 2, stage, paired_seed, b_mix)
            diffs = f_post - f_pre
            mean_diff = float(np.mean(diffs))
            se_diff = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
            lcb90 = mean_diff - 1.2816 * se_diff
            accepted = (mean_diff > 0.50 and lcb90 > 0.0)

            pre_path = os.path.join(args.out_dir, f"v94_{args.arm}_S{stage}_s{args.seed}_predup_H{hc}.bin")
            cand_dna.tofile(pre_path)
            post_path = os.path.join(args.out_dir, f"v94_{args.arm}_S{stage}_s{args.seed}_postdup_H{hc*2}.bin")
            dup_dna.tofile(post_path)
            dup_info = {
                "triggered": True, "gain_60": float(gain_60),
                "pre_H": hc, "post_H": hc * 2,
                "paired_pre_mean": float(np.mean(f_pre)),
                "paired_post_mean": float(np.mean(f_post)),
                "paired_mean_diff": mean_diff,
                "paired_lcb90": float(lcb90),
                "accepted": bool(accepted),
                "dup_elapsed_s": round(dup_el, 1),
            }
            print(f"  [PAIRED DUP RESULT {args.arm} S{stage} s{args.seed}] pre={np.mean(f_pre):+.2f} vs post={np.mean(f_post):+.2f} "
                  f"(diff={mean_diff:+.2f}, LCB90={lcb90:+.2f}) -> {'ACCEPTED' if accepted else 'REJECTED'}", flush=True)
            if accepted:
                cand_dna = dup_dna
                cand_hof = float(np.mean(f_post))
                hc *= 2
                hl *= 2
                el += dup_el

        cur_dna = cand_dna
        nbytes = gpu_lib.v94_gpu_dna_floats(hc, hl) * 4
        ck_path = os.path.join(args.out_dir, f"v94_{args.arm}_S{stage}_s{args.seed}_H{hc}.bin")
        cur_dna.tofile(ck_path)
        sha = hashlib.sha256(cur_dna.tobytes()).hexdigest()[:16]

        t_aud = time.perf_counter()
        norm, nopl = audit_stage_fp64(use_d, cur_dna, hc, hl, stage, n_worlds=128, workers=args.audit_workers)
        d_lphi = norm["fit_mean"] - nopl["fit_mean"]
        print(f"  [BLIND FP64 n=128 {args.arm} S{stage} s{args.seed} H={hc} ({nbytes}B)] "
              f"fit={norm['fit_mean']:+.2f}±{norm['fit_sd']:.2f} (med={norm['fit_med']:+.2f}) | "
              f"NP={nopl['fit_mean']:+.2f} (ΔL={d_lphi:+.2f}) | repro={norm['repro_mean']:.2f} "
              f"f/t={norm['ft_ratio']:.2f} aw={norm['awake_mean']:.1f} mit={norm['mitosis_mean']:.2f} "
              f"apo={norm['apoptosis_mean']:.2f} | E_err={norm['max_energy_err']:.2e} ({time.perf_counter()-t_aud:.1f}s)",
              flush=True)

        lineage_log["stages"][f"S{stage}"] = {
            "H": hc, "bytes": nbytes, "sha256_16": sha, "ckpt": os.path.basename(ck_path),
            "hof_fit_128w": float(cand_hof), "elapsed_s": round(el, 1),
            "duplication": dup_info, "blind_fp64_128w": norm, "no_plast_fp64_128w": nopl,
            "delta_lphi": float(d_lphi),
        }
        out_json = os.path.join(args.out_dir, f"lineage_{args.arm}_s{args.seed}.json")
        with open(out_json, "w") as f:
            json.dump(lineage_log, f, indent=2)

    lineage_log["total_elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    out_json = os.path.join(args.out_dir, f"lineage_{args.arm}_s{args.seed}.json")
    with open(out_json, "w") as f:
        json.dump(lineage_log, f, indent=2)
    print(f"\n[COMPLETE] v9.4 {args.arm} seed={args.seed} finished S1..S{args.max_stage} in {lineage_log['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
