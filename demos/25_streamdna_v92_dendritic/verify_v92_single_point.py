#!/usr/bin/env python3
"""
StreamDNA v9.2 — Local RTX 5080 Single-Point Verification Suite (Parity + H2 + H3)

Strictly verifies BEFORE any RTX 5090 cloud rental:
  1. Hardware Parity (`--parity-only`):
       Exact IEEE-754 FP32 (RTX 5080 sm_120, zero --use_fast_math, zero spills) <-> CPU FP64
       across World2DV92 (S1/S3/S5/H80) and 16-D Causal Sensory Stream (with & without delta_i).
  2. Hypothesis H2 (`--run-h2`):
       Does 1 unlabeled dendritic scalar delta_i = tanh(o_6) break v9.1's 0.000 cosine wall on
       16-D permuted continuous sensory streams (blood_dE = 0, zero global teacher loss) vs
       exact parameter-matched 1,120 B `-DSD92_NO_DENDRITE` control, and scale zero-retrain
       across graph widths N_max in {16, 32, 48, 64, 128, 256}?
  3. Hypothesis H3 (`--run-h3`):
       Does v9.2 beat stone, true_spin, AND true_ballistic across World2DV92 S1 -> S2 -> S3
       (with stomach-death settlement + blinking prey) and trigger controlled amortized mitosis > 0?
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
DEMO_DIR = os.path.join(ROOT, "demos", "25_streamdna_v92_dendritic")
OUT_DIR = os.path.join(ROOT, "results", "26_streamdna_v92_dendritic")
os.makedirs(OUT_DIR, exist_ok=True)


class V92WorldOut(ctypes.Structure):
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


class V92StreamOut(ctypes.Structure):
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


class GpuV92WorldResult(ctypes.Structure):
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


class GpuV92StreamResult(ctypes.Structure):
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


def compile_libs(arch="sm_120"):
    specs = [
        (
            os.path.join(DEMO_DIR, "libv92_bridge.so"),
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}",
             os.path.join(DEMO_DIR, "v92_bridge.cpp"), "-o", os.path.join(DEMO_DIR, "libv92_bridge.so")],
        ),
        (
            os.path.join(DEMO_DIR, "libv92_bridge_nodend.so"),
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-DSD92_NO_DENDRITE=1", f"-I{ROOT}",
             os.path.join(DEMO_DIR, "v92_bridge.cpp"), "-o", os.path.join(DEMO_DIR, "libv92_bridge_nodend.so")],
        ),
        (
            os.path.join(DEMO_DIR, "libv92_gpu.so"),
            ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--ptxas-options=-v",
             "--shared", "-Xcompiler", "-fPIC", f"-I{ROOT}",
             os.path.join(DEMO_DIR, "evolve_v92_gpu.cu"), "-o", os.path.join(DEMO_DIR, "libv92_gpu.so")],
        ),
        (
            os.path.join(DEMO_DIR, "libv92_gpu_nodend.so"),
            ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--ptxas-options=-v",
             "-DSD92_NO_DENDRITE=1", "--shared", "-Xcompiler", "-fPIC", f"-I{ROOT}",
             os.path.join(DEMO_DIR, "evolve_v92_gpu.cu"), "-o", os.path.join(DEMO_DIR, "libv92_gpu_nodend.so")],
        ),
    ]
    ptxas_logs = {}
    for path, cmd in specs:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[BUILD FAIL] {' '.join(cmd)}\n{res.stderr}", file=sys.stderr)
            sys.exit(1)
        if "nvcc" in cmd[0]:
            ptxas_logs[os.path.basename(path)] = res.stderr.strip()
            if "spill" in res.stderr.lower():
                for ln in res.stderr.splitlines():
                    if "spill" in ln.lower() and not ("0 bytes spill stores, 0 bytes spill loads" in ln.lower()):
                        print(f"[WARN] Non-zero spill in {os.path.basename(path)}: {ln}")
    return ptxas_logs


def load_cpu_lib(dendrite=True):
    name = "libv92_bridge.so" if dendrite else "libv92_bridge_nodend.so"
    lib = ctypes.CDLL(os.path.join(DEMO_DIR, name))
    lib.v92_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.v92_dna_floats.restype = ctypes.c_int
    lib.v92_dna_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.v92_dna_bytes.restype = ctypes.c_int
    lib.v92_run_world.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(V92WorldOut),
    ]
    lib.v92_run_world.restype = ctypes.c_int
    lib.v92_run_sensory_stream.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(V92StreamOut),
    ]
    lib.v92_run_sensory_stream.restype = ctypes.c_int
    return lib


def load_gpu_lib(dendrite=True):
    name = "libv92_gpu.so" if dendrite else "libv92_gpu_nodend.so"
    lib = ctypes.CDLL(os.path.join(DEMO_DIR, name))
    lib.v92_gpu_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.v92_gpu_dna_floats.restype = ctypes.c_int
    lib.v92_gpu_has_dendrite.argtypes = []
    lib.v92_gpu_has_dendrite.restype = ctypes.c_int
    lib.v92_gpu_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.v92_gpu_create.restype = ctypes.c_void_p
    lib.v92_gpu_destroy.argtypes = [ctypes.c_void_p]
    lib.v92_gpu_eval_world_gen.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(GpuV92WorldResult),
    ]
    lib.v92_gpu_eval_world_gen.restype = ctypes.c_int
    lib.v92_gpu_eval_stream_gen.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(GpuV92StreamResult),
    ]
    lib.v92_gpu_eval_stream_gen.restype = ctypes.c_int
    return lib


def zero_lphi(dna, hc, hl):
    out = dna.copy()
    off_l = hc * (8 + 7)
    out[off_l:] = 0.0
    return out


def verify_hardware_parity():
    print("=== [PARITY] Exact Local RTX 5080 FP32 <-> CPU FP64 Verification ===")
    cpu_d = load_cpu_lib(True)
    cpu_n = load_cpu_lib(False)
    gpu_d = load_gpu_lib(True)
    gpu_n = load_gpu_lib(False)
    assert gpu_d.v92_gpu_has_dendrite() == 1 and gpu_n.v92_gpu_has_dendrite() == 0

    report = {"world_fixtures": [], "stream_fixtures": [], "throughput": {}}

    # 1. World2DV92 Parity Fixtures (80 ticks, matching v9.1 Codex Gate-0 standard)
    world_cases = [
        ("W_S1_H10_dend",   True,  10, 10, 64, 8, 1, 80, 1, 10001),
        ("W_S3_H10_dend",   True,  10, 10, 64, 8, 3, 80, 1, 20012),
        ("W_S5_H10_social", True,  10, 10, 64, 8, 5, 80, 3, 30003),
        ("W_S1_H80_8960B",  True,  80, 80, 64, 8, 1, 80, 1, 40004),
        ("W_S1_H10_nodend", False, 10, 10, 64, 8, 1, 80, 1, 50005),
    ]
    for name, use_d, hc, hl, n_max, n_hid, stage, ticks, na, seed in world_cases:
        clib = cpu_d if use_d else cpu_n
        glib = gpu_d if use_d else gpu_n
        nf = clib.v92_dna_floats(hc, hl)
        rng = np.random.default_rng(seed)
        dna = (rng.standard_normal(nf) * 0.45).astype(np.float32)
        c_out = V92WorldOut()
        rc = clib.v92_run_world(0, dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                hc, hl, n_max, n_hid, stage, ticks, na, seed, 0, ctypes.byref(c_out))
        if rc != 0 or c_out.runtime_allocs != 0:
            raise RuntimeError(f"CPU world run failed on {name}")
        ws = glib.v92_gpu_create(1, 1, nf, n_max, na)
        if not ws:
            raise RuntimeError("GPU ws alloc failed")
        g_out = (GpuV92WorldResult * 1)()
        rcg = glib.v92_gpu_eval_world_gen(ws, dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                          1, 1, nf, hc, hl, n_max, n_hid, stage, ticks, na, 0, seed, g_out)
        glib.v92_gpu_destroy(ws)
        if rcg != 0:
            raise RuntimeError(f"GPU world eval failed on {name}")
        g = g_out[0]
        dfit = abs(float(c_out.fitness) - float(g.fitness))
        dw_rel = abs(float(c_out.weight_l1_delta) - float(g.weight_l1_delta)) / (abs(float(c_out.weight_l1_delta)) + 1e-8)
        ok = (
            c_out.ticks_alive == g.ticks_alive
            and c_out.n_awake_final == g.awake_final
            and c_out.mitosis_total == g.mitosis_total
            and np.isfinite(dfit) and np.isfinite(dw_rel)
            and dfit < 1e-2 and dw_rel < 1e-3
        )
        print(f"  {name:18s}: ticks={c_out.ticks_alive}/{g.ticks_alive} aw={c_out.n_awake_final}/{g.awake_final} "
              f"mit={c_out.mitosis_total}/{g.mitosis_total} |dfit|={dfit:.2e} dw_rel={dw_rel:.2e} -> {'PASS' if ok else 'FAIL'}")
        report["world_fixtures"].append({
            "name": name, "ticks_cpu": c_out.ticks_alive, "ticks_gpu": g.ticks_alive,
            "awake_cpu": c_out.n_awake_final, "awake_gpu": g.awake_final,
            "mitosis_cpu": c_out.mitosis_total, "mitosis_gpu": g.mitosis_total,
            "dfit": dfit, "dw_rel": dw_rel, "pass": bool(ok),
        })
        if not ok:
            raise RuntimeError(f"World parity failed on {name}")

    # 2. 16-D Sensory Stream Parity Fixtures
    stream_cases = [
        ("S16_N48_dend",   True,  10, 10, 48, 16, 320, 60, 77001),
        ("S16_N48_nodend", False, 10, 10, 48, 16, 320, 60, 77002),
        ("S16_N128_dend",  True,  10, 10, 128, 112, 200, 60, 77003),
    ]
    for name, use_d, hc, hl, n_max, n_hid, ticks, sil, seed in stream_cases:
        clib = cpu_d if use_d else cpu_n
        glib = gpu_d if use_d else gpu_n
        nf = clib.v92_dna_floats(hc, hl)
        rng = np.random.default_rng(seed)
        dna = (rng.standard_normal(nf) * 0.40).astype(np.float32)
        c_out = V92StreamOut()
        def mix64(z):
            z &= 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & 0xFFFFFFFFFFFFFFFF
            return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
        s0 = mix64(seed ^ 0x9e3779b97f4a7c15)
        rc = clib.v92_run_sensory_stream(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                         hc, hl, n_max, n_hid, ticks, s0, 1, ctypes.byref(c_out))
        if rc != 0 or c_out.runtime_allocs != 0:
            raise RuntimeError(f"CPU stream run failed on {name}")
        ws = glib.v92_gpu_create(1, 1, nf, n_max, 1)
        if not ws:
            raise RuntimeError("GPU ws alloc failed")
        g_out = (GpuV92StreamResult * 1)()
        rcg = glib.v92_gpu_eval_stream_gen(ws, dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                           1, 1, nf, hc, hl, n_max, n_hid, ticks, sil, 1, seed, g_out)
        glib.v92_gpu_destroy(ws)
        if rcg != 0:
            raise RuntimeError(f"GPU stream eval failed on {name}")
        g = g_out[0]
        dcos = abs(float(c_out.cos_q4) - float(g.cos_q4))
        dr2_rel = abs(float(c_out.r2_q4) - float(g.r2_q4)) / (abs(float(c_out.r2_q4)) + 1.0)
        dw_rel = abs(float(c_out.weight_l1_delta) - float(g.weight_l1_delta)) / (abs(float(c_out.weight_l1_delta)) + 1e-8)
        ok = (
            c_out.n_awake_final == g.awake_final
            and np.isfinite(dcos) and np.isfinite(dr2_rel) and np.isfinite(dw_rel)
            and dcos < 1e-4 and dr2_rel < 1e-4 and dw_rel < 1e-4
        )
        print(f"  {name:18s}: aw={c_out.n_awake_final}/{g.awake_final} |dcos|={dcos:.2e} dr2_rel={dr2_rel:.2e} dw_rel={dw_rel:.2e} -> {'PASS' if ok else 'FAIL'}")
        report["stream_fixtures"].append({
            "name": name, "awake_cpu": c_out.n_awake_final, "awake_gpu": g.awake_final,
            "dcos": dcos, "dr2_rel": dr2_rel, "dw_rel": dw_rel, "pass": bool(ok),
        })
        if not ok:
            raise RuntimeError(f"Stream parity failed on {name}")

    # 3. RTX 5080 Throughput Benchmark
    nf = gpu_d.v92_gpu_dna_floats(10, 10)
    rng = np.random.default_rng(123)
    pop_dna = (rng.standard_normal((256, nf)) * 0.35).astype(np.float32)

    ws_s = gpu_d.v92_gpu_create(256, 8, nf, 48, 1)
    sres = (GpuV92StreamResult * (256 * 8))()
    gpu_d.v92_gpu_eval_stream_gen(ws_s, pop_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                  256, 8, nf, 10, 10, 48, 16, 320, 0, 1, 9001, sres)
    t0 = time.perf_counter()
    for g in range(5):
        gpu_d.v92_gpu_eval_stream_gen(ws_s, pop_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                      256, 8, nf, 10, 10, 48, 16, 320, 0, 1, 9002 + g, sres)
    dt_s = (time.perf_counter() - t0) / 5.0
    gpu_d.v92_gpu_destroy(ws_s)
    stream_ltps = (256 * 8 * 320) / dt_s

    ws_w = gpu_d.v92_gpu_create(256, 8, nf, 64, 1)
    wres = (GpuV92WorldResult * (256 * 8))()
    gpu_d.v92_gpu_eval_world_gen(ws_w, pop_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                 256, 8, nf, 10, 10, 64, 8, 1, 1200, 1, 0, 9101, wres)
    t0 = time.perf_counter()
    tot_t = 0
    for g in range(3):
        gpu_d.v92_gpu_eval_world_gen(ws_w, pop_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                     256, 8, nf, 10, 10, 64, 8, 1, 1200, 1, 0, 9102 + g, wres)
        tot_t += sum(wres[i].ticks_alive for i in range(256 * 8))
    dt_w = (time.perf_counter() - t0) / 3.0
    world_ltps = (tot_t / 3.0) / dt_w
    gpu_d.v92_gpu_destroy(ws_w)

    report["throughput"] = {
        "stream_256x8_s_per_gen": round(dt_s, 4),
        "stream_life_ticks_per_s": round(stream_ltps, 1),
        "world_s1_256x8_s_per_gen": round(dt_w, 4),
        "world_s1_life_ticks_per_s": round(world_ltps, 1),
    }
    print(f"  [THROUGHPUT RTX 5080] Stream 256x8 (320t): {dt_s:.3f} s/gen ({stream_ltps/1e6:.2f}M life-ticks/s)")
    print(f"  [THROUGHPUT RTX 5080] World S1 256x8 (1200t): {dt_w:.3f} s/gen ({world_ltps/1e6:.2f}M life-ticks/s)")
    return report


def sep_cma_evolve_stream(gpu_lib, hc, hl, n_max, n_hid, n_ticks, gens, pop, streams, seed, label):
    """2-stage confirmed (mu, lambda)-Sep-CMA-ES maximizing pure r2_q4 (blood_dE = 0)."""
    nf = gpu_lib.v92_gpu_dna_floats(hc, hl)
    rng = np.random.default_rng(seed)

    ws_scr = gpu_lib.v92_gpu_create(pop, streams, nf, n_max, 1)
    ws_cfm = gpu_lib.v92_gpu_create(24, 32, nf, n_max, 1)
    ws_hof = gpu_lib.v92_gpu_create(12, 64, nf, n_max, 1)
    res_scr = (GpuV92StreamResult * (pop * streams))()
    res_cfm = (GpuV92StreamResult * (24 * 32))()
    res_hof = (GpuV92StreamResult * (12 * 64))()

    def eval_batch(ws, res_buf, dnas, n_st, gseed):
        p = dnas.shape[0]
        arr = np.ascontiguousarray(dnas, dtype=np.float32)
        rc = gpu_lib.v92_gpu_eval_stream_gen(
            ws, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            p, n_st, nf, hc, hl, n_max, n_hid, n_ticks, 0, 1, int(gseed), res_buf)
        assert rc == 0
        r2 = np.empty((p, n_st), dtype=np.float64)
        c4 = np.empty((p, n_st), dtype=np.float64)
        for idx in range(p * n_st):
            i, j = divmod(idx, n_st)
            r2[i, j] = np.clip(float(res_buf[idx].r2_q4), -5.0, 1.0)
            c4[i, j] = float(res_buf[idx].cos_q4)
        return r2.mean(axis=1), c4.mean(axis=1)

    # Gen-0 screen to start in an active basin
    init_pop = (rng.standard_normal((pop, nf)) * 0.40).astype(np.float32)
    f0, c0 = eval_batch(ws_scr, res_scr, init_pop, streams, seed * 1000003 + 7)
    top0 = np.argsort(-f0)[:24]
    fc0, cc0 = eval_batch(ws_cfm, res_cfm, init_pop[top0], 32, seed * 1000003 + 19)
    best0 = top0[int(np.argmax(fc0))]
    mean = init_pop[best0].astype(np.float64)

    mu = pop // 4
    w_raw = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = w_raw / w_raw.sum()
    mu_eff = 1.0 / np.sum(weights ** 2)
    sigma = 0.28
    C_diag = np.ones(nf, dtype=np.float64)
    p_s = np.zeros(nf, dtype=np.float64)
    p_c = np.zeros(nf, dtype=np.float64)
    c_s = (mu_eff + 2.0) / (nf + mu_eff + 5.0)
    d_s = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (nf + 1.0)) - 1.0) + c_s
    c_c = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf)
    c_1 = 2.0 / ((nf + 1.3) ** 2 + mu_eff)
    c_mu = min(1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0) ** 2 + mu_eff))
    chi_n = np.sqrt(nf) * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf))

    hof = [(float(fc0.max()), init_pop[best0].copy())]
    t_start = time.perf_counter()

    for gen in range(1, gens + 1):
        half = pop // 2
        z_half = rng.standard_normal((half, nf))
        Z = np.vstack([z_half, -z_half])
        D_std = np.sqrt(np.clip(C_diag, 1e-4, 16.0))
        X = mean[None, :] + sigma * (Z * D_std[None, :])
        X_f32 = X.astype(np.float32)

        f_scr, c_scr = eval_batch(ws_scr, res_scr, X_f32, streams, seed * 1000003 + gen * 9173)
        order = np.argsort(-f_scr)

        # Sep-CMA update using top-mu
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
        sigma = float(np.clip(sigma * np.exp((c_s / d_s) * (np.linalg.norm(p_s) / chi_n - 1.0)), 0.03, 0.70))

        # Every 10 gens or final gen, confirm top-23 + mean on 32 fresh streams
        if gen % 10 == 0 or gen == gens:
            cands = np.vstack([X_f32[order[:23]], mean.astype(np.float32)[None, :]])
            fc, cc = eval_batch(ws_cfm, res_cfm, cands, 32, seed * 1000003 + gen * 9173 + 555)
            bi = int(np.argmax(fc))
            hof.append((float(fc[bi]), cands[bi].copy()))
            hof.sort(key=lambda t: -t[0])
            hof = hof[:12]
            if gen % 40 == 0 or gen == gens:
                print(f"    [{label} S{seed}] G{gen:03d}/{gens} cfm_R2={fc[bi]:+.4f} cfm_Cos={cc[bi]:+.4f} "
                      f"sig={sigma:.3f} ({time.perf_counter()-t_start:.1f}s)")

    # Final HoF selection on 64 fresh GPU streams
    hof_arr = np.vstack([h[1] for h in hof] + [mean.astype(np.float32)])[:12]
    fh, ch = eval_batch(ws_hof, res_hof, hof_arr, 64, seed * 777777 + 88881)
    best_dna = hof_arr[int(np.argmax(fh))].copy()
    gpu_lib.v92_gpu_destroy(ws_scr)
    gpu_lib.v92_gpu_destroy(ws_cfm)
    gpu_lib.v92_gpu_destroy(ws_hof)
    return best_dna, time.perf_counter() - t_start


def _stream_proc_worker(args):
    use_d, dna_bytes, hc, hl, n_max, n_hid, n_ticks, seed = args
    clib = load_cpu_lib(use_d)
    arr = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    o = V92StreamOut()
    rc = clib.v92_run_sensory_stream(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, n_max, n_hid, n_ticks, seed, 1, ctypes.byref(o))
    if rc != 0:
        raise RuntimeError(f"v92_run_sensory_stream failed rc={rc}")
    return (o.cos_q1, o.cos_q4, o.r2_q1, o.r2_q4, o.ood_silence_ratio, o.weight_l1_delta, int(o.runtime_allocs))


def audit_stream_fp64(cpu_lib, dna, hc, hl, n_max, n_hid, n_ticks=320, n_streams=64, base_seed=9100001, use_d=True):
    def mix64(z):
        z &= 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    arr = np.ascontiguousarray(dna, dtype=np.float32)
    seeds = [mix64(base_seed ^ ((i + 1) * 0x9e3779b97f4a7c15)) for i in range(n_streams)]
    if n_max <= 64:
        rows = []
        for s in seeds:
            o = V92StreamOut()
            rc = cpu_lib.v92_run_sensory_stream(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hc, hl, n_max, n_hid, n_ticks, s, 1, ctypes.byref(o))
            if rc != 0:
                raise RuntimeError(f"v92_run_sensory_stream failed rc={rc}")
            rows.append((o.cos_q1, o.cos_q4, o.r2_q1, o.r2_q4, o.ood_silence_ratio, o.weight_l1_delta, int(o.runtime_allocs)))
    else:
        dna_b = arr.tobytes()
        tasks = [(use_d, dna_b, hc, hl, n_max, n_hid, n_ticks, s) for s in seeds]
        with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
            rows = list(ex.map(_stream_proc_worker, tasks))
    c1 = [r[0] for r in rows]; c4 = [r[1] for r in rows]
    r1 = [r[2] for r in rows]; r4 = [r[3] for r in rows]
    sil = [r[4] for r in rows]; dw = [r[5] for r in rows]
    allocs = sum(r[6] for r in rows)
    return {
        "cos_q1": float(np.mean(c1)), "cos_q4": float(np.mean(c4)),
        "r2_q1": float(np.mean(r1)),  "r2_q4": float(np.mean(r4)),
        "ood_silence_ratio": float(np.mean(sil)), "weight_l1_delta": float(np.mean(dw)),
        "runtime_allocs": allocs,
    }


def run_h2_experiment(gens=160):
    print(f"\n=== [H2] Decisive Unlabeled Dendritic Messenger Test (16-D Continuous Stream, {gens} gens, n=3 seeds) ===")
    seeds = [101, 202, 303]
    hc, hl = 10, 10
    results = {"arms": {}, "width_scaling": {}}

    for arm_name, use_d in [("v92_dendrite", True), ("v92_no_dendrite", False)]:
        glib = load_gpu_lib(use_d)
        clib = load_cpu_lib(use_d)
        arm_rows = []
        champs = []
        for s in seeds:
            dna, elapsed = sep_cma_evolve_stream(
                glib, hc, hl, n_max=48, n_hid=16, n_ticks=320,
                gens=gens, pop=256, streams=8, seed=s, label=arm_name)
            ck_path = os.path.join(OUT_DIR, f"h2_{arm_name}_s{s}.bin")
            dna.tofile(ck_path)
            sha = hashlib.sha256(dna.tobytes()).hexdigest()[:16]
            norm = audit_stream_fp64(clib, dna, hc, hl, n_max=48, n_hid=16)
            nopl = audit_stream_fp64(clib, zero_lphi(dna, hc, hl), hc, hl, n_max=48, n_hid=16)
            assert norm["runtime_allocs"] == 0 and nopl["runtime_allocs"] == 0
            row = {
                "seed": s, "sha256_16": sha, "elapsed_s": round(elapsed, 1),
                "normal": norm, "no_plast": nopl,
                "delta_cos_lphi": norm["cos_q4"] - nopl["cos_q4"],
                "delta_r2_lphi": norm["r2_q4"] - nopl["r2_q4"],
                "online_gain_cos": norm["cos_q4"] - norm["cos_q1"],
            }
            arm_rows.append(row)
            champs.append((s, dna))
            print(f"  [BLIND FP64 {arm_name} S{s}] Q1->{norm['cos_q1']:+.3f} Q4_Cos={norm['cos_q4']:+.4f} "
                  f"(NP={nopl['cos_q4']:+.4f}, dL={row['delta_cos_lphi']:+.4f}) | "
                  f"Q4_R2={norm['r2_q4']:+.4f} (NP={nopl['r2_q4']:+.4f}) | OOD_sil={norm['ood_silence_ratio']:.3f}")

        c4s = [r["normal"]["cos_q4"] for r in arm_rows]
        r4s = [r["normal"]["r2_q4"] for r in arm_rows]
        dls = [r["delta_cos_lphi"] for r in arm_rows]
        sils = [r["normal"]["ood_silence_ratio"] for r in arm_rows]
        results["arms"][arm_name] = {
            "seeds": arm_rows,
            "mean_cos_q4": float(np.mean(c4s)), "sd_cos_q4": float(np.std(c4s, ddof=1)),
            "mean_r2_q4": float(np.mean(r4s)),  "sd_r2_q4": float(np.std(r4s, ddof=1)),
            "mean_delta_cos_lphi": float(np.mean(dls)), "sd_delta_cos_lphi": float(np.std(dls, ddof=1)),
            "mean_ood_sil": float(np.mean(sils)),
        }
        print(f"  ==> [{arm_name} n=3 MEAN±SD] Q4_Cos={np.mean(c4s):+.4f} ± {np.std(c4s, ddof=1):.4f} | "
              f"Q4_R2={np.mean(r4s):+.4f} ± {np.std(r4s, ddof=1):.4f} | "
              f"ΔL_phi_Cos={np.mean(dls):+.4f} | OOD_sil={np.mean(sils):.3f}")

        # Zero-retrain graph-width scaling across N_max in {16, 32, 48, 64, 128, 256}
        width_rows = {}
        for nm in [16, 32, 48, 64, 128, 256]:
            nh = nm - 16
            wc, wr = [], []
            for s, dna in champs:
                ev = audit_stream_fp64(clib, dna, hc, hl, n_max=nm, n_hid=nh, n_streams=32, base_seed=9200001, use_d=use_d)
                assert ev["runtime_allocs"] == 0
                wc.append(ev["cos_q4"]); wr.append(ev["r2_q4"])
            width_rows[str(nm)] = {
                "n_max": nm, "n_hid": nh,
                "mean_cos_q4": float(np.mean(wc)), "sd_cos_q4": float(np.std(wc, ddof=1)),
                "mean_r2_q4": float(np.mean(wr)),  "sd_r2_q4": float(np.std(wr, ddof=1)),
            }
            print(f"    [WIDTH ZERO-RETRAIN {arm_name} N={nm:3d} (hid={nh:3d})] "
                  f"Cos_Q4={np.mean(wc):+.4f} ± {np.std(wc, ddof=1):.4f} | R2_Q4={np.mean(wr):+.4f} ± {np.std(wr, ddof=1):.4f}")
        results["width_scaling"][arm_name] = width_rows
    return results


def sep_cma_evolve_world(gpu_lib, hc, hl, stage, gens, pop, worlds, seed, label, init_dna=None):
    nf = gpu_lib.v92_gpu_dna_floats(hc, hl)
    rng = np.random.default_rng(seed * 10 + stage)
    n_max, n_hid, max_ticks = 64, 8, 1200
    b_mix = 1 if stage >= 2 else 0

    ws_scr = gpu_lib.v92_gpu_create(pop, worlds, nf, n_max, 1)
    ws_cfm = gpu_lib.v92_gpu_create(24, 32, nf, n_max, 1)
    ws_hof = gpu_lib.v92_gpu_create(12, 64, nf, n_max, 1)
    res_scr = (GpuV92WorldResult * (pop * worlds))()
    res_cfm = (GpuV92WorldResult * (24 * 32))()
    res_hof = (GpuV92WorldResult * (12 * 64))()

    def eval_batch(ws, res_buf, dnas, n_w, gseed, mix_flag):
        p = dnas.shape[0]
        arr = np.ascontiguousarray(dnas, dtype=np.float32)
        rc = gpu_lib.v92_gpu_eval_world_gen(
            ws, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            p, n_w, nf, hc, hl, n_max, n_hid, stage, max_ticks, 1, mix_flag, int(gseed), res_buf)
        assert rc == 0
        fits = np.empty((p, n_w), dtype=np.float64)
        mits = np.empty((p, n_w), dtype=np.float64)
        repros = np.empty((p, n_w), dtype=np.float64)
        for idx in range(p * n_w):
            i, j = divmod(idx, n_w)
            r = res_buf[idx]
            # Host recomputation of pure Darwinian physical fitness
            fits[i, j] = float(r.cum_net_energy) + 25.0 * float(r.repro_count) + 0.005 * float(r.ticks_alive)
            mits[i, j] = float(r.mitosis_total)
            repros[i, j] = float(r.repro_count)
        return fits.mean(axis=1), mits.mean(axis=1), repros.mean(axis=1)

    if init_dna is None:
        init_pop = (rng.standard_normal((pop, nf)) * 0.40).astype(np.float32)
        f0, _, _ = eval_batch(ws_scr, res_scr, init_pop, worlds, seed * 1000003 + 7, b_mix)
        top0 = np.argsort(-f0)[:24]
        fc0, _, _ = eval_batch(ws_cfm, res_cfm, init_pop[top0], 32, seed * 1000003 + 19, b_mix)
        best0 = top0[int(np.argmax(fc0))]
        mean = init_pop[best0].astype(np.float64)
        hof = [(float(fc0.max()), init_pop[best0].copy())]
        sigma = 0.30
    else:
        mean = init_dna.astype(np.float64).copy()
        fc0, _, _ = eval_batch(ws_cfm, res_cfm, init_dna[None, :], 32, seed * 1000003 + stage * 73, b_mix)
        hof = [(float(fc0[0]), init_dna.copy())]
        sigma = 0.20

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

    for gen in range(1, gens + 1):
        half = pop // 2
        z_half = rng.standard_normal((half, nf))
        Z = np.vstack([z_half, -z_half])
        D_std = np.sqrt(np.clip(C_diag, 1e-4, 16.0))
        X = mean[None, :] + sigma * (Z * D_std[None, :])
        X_f32 = X.astype(np.float32)

        f_scr, _, _ = eval_batch(ws_scr, res_scr, X_f32, worlds, seed * 1000003 + stage * 500009 + gen * 9173, b_mix)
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

        if gen % 15 == 0 or gen == gens:
            cands = np.vstack([X_f32[order[:23]], mean.astype(np.float32)[None, :]])
            fc, mc, rc = eval_batch(ws_cfm, res_cfm, cands, 32, seed * 1000003 + stage * 500009 + gen * 9173 + 555, b_mix)
            bi = int(np.argmax(fc))
            hof.append((float(fc[bi]), cands[bi].copy()))
            hof.sort(key=lambda t: -t[0])
            hof = hof[:12]
            if gen % 45 == 0 or gen == gens:
                print(f"    [{label} S{stage} seed{seed}] G{gen:03d}/{gens} fit={fc[bi]:+.2f} "
                      f"repro={rc[bi]:.2f} mit={mc[bi]:.1f} sig={sigma:.3f} ({time.perf_counter()-t_start:.1f}s)")

    hof_arr = np.vstack([h[1] for h in hof] + [mean.astype(np.float32)])[:12]
    fh, _, _ = eval_batch(ws_hof, res_hof, hof_arr, 64, seed * 777777 + stage * 33331, 0)
    best_dna = hof_arr[int(np.argmax(fh))].copy()
    gpu_lib.v92_gpu_destroy(ws_scr)
    gpu_lib.v92_gpu_destroy(ws_cfm)
    gpu_lib.v92_gpu_destroy(ws_hof)
    return best_dna, time.perf_counter() - t_start


def audit_world_fp64(cpu_lib, dna, hc, hl, stage, n_worlds=64, base_seed=8800001):
    arr = np.ascontiguousarray(dna, dtype=np.float32) if dna is not None else None
    ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if arr is not None else ctypes.POINTER(ctypes.c_float)()

    def run_mode(mode, p):
        fits, reps, foods, toxs, aws, mits, apos, allocs, eerr = [], [], [], [], [], [], [], 0, 0.0
        for wi in range(n_worlds):
            o = V92WorldOut()
            rc = cpu_lib.v92_run_world(mode, p, hc, hl, 64, 8, stage, 1200, 1, base_seed + stage * 10000, wi, ctypes.byref(o))
            assert rc == 0
            fits.append(o.fitness); reps.append(o.repro_count)
            foods.append(o.food_eaten); toxs.append(o.toxin_eaten)
            aws.append(o.n_awake_final); mits.append(o.mitosis_total); apos.append(o.apoptosis_total)
            allocs += int(o.runtime_allocs); eerr = max(eerr, o.max_energy_err)
        return {
            "fit_mean": float(np.mean(fits)), "fit_med": float(np.median(fits)),
            "repro": float(np.mean(reps)), "food": float(np.mean(foods)), "toxin": float(np.mean(toxs)),
            "ft_ratio": float((np.sum(foods) + 1e-6) / (np.sum(toxs) + 1e-6)),
            "awake_final": float(np.mean(aws)), "mitosis": float(np.mean(mits)), "apoptosis": float(np.mean(apos)),
            "max_energy_err": float(eerr), "runtime_allocs": allocs,
        }

    norm = run_mode(0, ptr)
    np_arr = np.ascontiguousarray(zero_lphi(arr, hc, hl), dtype=np.float32)
    nopl = run_mode(0, np_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return norm, nopl


def run_h3_experiment(gens=100):
    print(f"\n=== [H3] World2DV92 Embodied S1->S2->S3 + Amortized Mitosis Check ({gens} gens/stage, n=3 seeds) ===")
    seeds = [101, 202, 303]
    hc, hl = 10, 10
    clib_d = load_cpu_lib(True)

    # Matched physical baselines across S1..S3 on exact blind seeds
    baselines = {}
    null_ptr = ctypes.POINTER(ctypes.c_float)()
    for st in [1, 2, 3]:
        baselines[f"S{st}"] = {}
        for mname, mode in [("stone", 5), ("true_spin", 16), ("true_ballistic", 17)]:
            fits = []
            for wi in range(64):
                o = V92WorldOut()
                clib_d.v92_run_world(mode, null_ptr, hc, hl, 64, 8, st, 1200, 1, 8800001 + st * 10000, wi, ctypes.byref(o))
                fits.append(o.fitness)
            baselines[f"S{st}"][mname] = {"mean": float(np.mean(fits)), "med": float(np.median(fits))}
        print(f"  [BASELINES S{st}] stone={baselines[f'S{st}']['stone']['mean']:.2f} | "
              f"true_spin={baselines[f'S{st}']['true_spin']['mean']:.2f} | "
              f"true_ballistic={baselines[f'S{st}']['true_ballistic']['mean']:.2f}")

    out = {"baselines": baselines, "arms": {}}
    for arm_name, use_d in [("v92_dendrite", True), ("v92_no_dendrite", False)]:
        glib = load_gpu_lib(use_d)
        clib = load_cpu_lib(use_d)
        arm_res = {"S1": [], "S2": [], "S3": []}
        for s in seeds:
            cur_dna = None
            for st in [1, 2, 3]:
                cur_dna, el = sep_cma_evolve_world(
                    glib, hc, hl, st, gens=gens, pop=256, worlds=8, seed=s, label=arm_name, init_dna=cur_dna)
                cur_dna.tofile(os.path.join(OUT_DIR, f"h3_{arm_name}_S{st}_s{s}.bin"))
                norm, nopl = audit_world_fp64(clib, cur_dna, hc, hl, st, n_worlds=64)
                assert norm["runtime_allocs"] == 0 and nopl["runtime_allocs"] == 0
                d_lphi = norm["fit_mean"] - nopl["fit_mean"]
                arm_res[f"S{st}"].append({
                    "seed": s, "elapsed_s": round(el, 1), "normal": norm, "no_plast": nopl, "delta_lphi": d_lphi
                })
                print(f"  [BLIND FP64 {arm_name} S{st} seed{s}] fit={norm['fit_mean']:+.2f} (NP={nopl['fit_mean']:+.2f}, "
                      f"ΔL={d_lphi:+.2f}) repro={norm['repro']:.2f} f/t={norm['ft_ratio']:.2f} "
                      f"awake={norm['awake_final']:.1f} mit={norm['mitosis']:.1f} apo={norm['apoptosis']:.1f}")

        summary = {}
        for st in [1, 2, 3]:
            rows = arm_res[f"S{st}"]
            fits = [r["normal"]["fit_mean"] for r in rows]
            dls = [r["delta_lphi"] for r in rows]
            mits = [r["normal"]["mitosis"] for r in rows]
            aws = [r["normal"]["awake_final"] for r in rows]
            summary[f"S{st}"] = {
                "fit_mean": float(np.mean(fits)), "fit_sd": float(np.std(fits, ddof=1)),
                "delta_lphi_mean": float(np.mean(dls)), "delta_lphi_sd": float(np.std(dls, ddof=1)),
                "mitosis_mean": float(np.mean(mits)), "awake_mean": float(np.mean(aws)),
                "seeds": rows,
            }
            print(f"  ==> [{arm_name} S{st} n=3] fit={np.mean(fits):+.2f} ± {np.std(fits, ddof=1):.2f} | "
                  f"ΔL_phi={np.mean(dls):+.2f} | mit={np.mean(mits):.1f} | awake={np.mean(aws):.1f}")
        out["arms"][arm_name] = summary
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_120")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--run-h2", action="store_true")
    ap.add_argument("--run-h3", action="store_true")
    ap.add_argument("--h2-gens", type=int, default=160)
    ap.add_argument("--h3-gens", type=int, default=100)
    args = ap.parse_args()

    ptxas = {}
    if not args.skip_build:
        ptxas = compile_libs(args.arch)
        print("[BUILD OK] Compiled CPU FP64 & CUDA sm_120 (dendrite + no-dendrite) libs cleanly.", flush=True)
        for k, v in ptxas.items():
            for ln in v.splitlines():
                if "Used" in ln or "spill" in ln or "Compiling" in ln:
                    print(f"  [{k}] {ln.strip()}", flush=True)

    full_report = {"arch": args.arch, "ptxas": ptxas}
    if not args.skip_parity:
        full_report["parity"] = verify_hardware_parity()

    if args.parity_only:
        with open(os.path.join(OUT_DIR, "parity_v92_5080.json"), "w") as f:
            json.dump(full_report, f, indent=2)
        print(f"[SAVED] {os.path.join(OUT_DIR, 'parity_v92_5080.json')}")
        return

    if args.run_h2:
        full_report["h2_sensory_stream"] = run_h2_experiment(gens=args.h2_gens)
        with open(os.path.join(OUT_DIR, "verify_v92_h2.json"), "w") as f:
            json.dump(full_report, f, indent=2)
        print(f"[SAVED] {os.path.join(OUT_DIR, 'verify_v92_h2.json')}")

    if args.run_h3:
        full_report["h3_world2d_v92"] = run_h3_experiment(gens=args.h3_gens)
        with open(os.path.join(OUT_DIR, "verify_v92_h3.json"), "w") as f:
            json.dump(full_report, f, indent=2)
        print(f"[SAVED] {os.path.join(OUT_DIR, 'verify_v92_h3.json')}")

    with open(os.path.join(OUT_DIR, "verify_v92_single_point_summary.json"), "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"[DONE] Saved consolidated report -> {os.path.join(OUT_DIR, 'verify_v92_single_point_summary.json')}")


if __name__ == "__main__":
    main()
