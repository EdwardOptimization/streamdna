#!/usr/bin/env python3
"""StreamDNA v9.2 Gate-0 Anti-Crutch & Physics-Fix Verification Suite (CPU FP64)."""
from __future__ import annotations

import ctypes
import pathlib
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BRIDGE_CPP = ROOT / "demos/25_streamdna_v92_dendritic/v92_bridge.cpp"


class V92WorldOut(ctypes.Structure):
    _fields_ = [
        ("ticks_alive", ctypes.c_int), ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int), ("toxin_eaten", ctypes.c_int),
        ("n_awake_final", ctypes.c_int), ("mitosis_total", ctypes.c_int),
        ("apoptosis_total", ctypes.c_int), ("fitness", ctypes.c_double),
        ("cum_net_energy", ctypes.c_double), ("max_energy_err", ctypes.c_double),
        ("weight_l1_delta", ctypes.c_double), ("runtime_allocs", ctypes.c_uint64),
    ]


class V92StreamOut(ctypes.Structure):
    _fields_ = [
        ("cos_q1", ctypes.c_double), ("cos_q4", ctypes.c_double),
        ("r2_q1", ctypes.c_double), ("r2_q4", ctypes.c_double),
        ("mse_q1", ctypes.c_double), ("mse_q4", ctypes.c_double),
        ("ood_silence_ratio", ctypes.c_double), ("weight_l1_delta", ctypes.c_double),
        ("n_awake_final", ctypes.c_int), ("mitosis_total", ctypes.c_int),
        ("runtime_allocs", ctypes.c_uint64),
    ]


_LIB = None


def _get_lib(so_path: str):
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(so_path)
        lib.v92_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.v92_dna_floats.restype = ctypes.c_int
        lib.v92_dna_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.v92_dna_bytes.restype = ctypes.c_int
        lib.v92_probe_invariants.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.v92_probe_invariants.restype = ctypes.c_int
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
        _LIB = lib
    return _LIB


def _run_base_task(task):
    so_path, mode, dna_b, hc, hl, st, na, wi = task
    lib = _get_lib(so_path)
    arr = np.frombuffer(dna_b, dtype=np.float32)
    out = V92WorldOut()
    lib.v92_run_world(
        mode, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 64, 8, st, 1200, na, 882000 + st * 1000, wi, ctypes.byref(out),
    )
    return float(out.fitness), int(out.repro_count), float(out.max_energy_err), int(out.runtime_allocs)


def _require(cond, msg):
    if not cond:
        raise RuntimeError(f"[ANTI-CRUTCH FAIL] {msg}")


def main():
    import re
    print("=== StreamDNA v9.2 Gate-0 Anti-Crutch & Physics-Fix Verification ===")
    # 1. Static check (strip // and /* */ comments first): zero hardcoded x - I, zero (1-m), zero G_omega, zero c_depth/c_time
    src_raw = (ROOT / "core/streamdna_v92.hpp").read_text()
    src = re.sub(r"//.*", "", src_raw)
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    for bad in ("G_omega", "c_depth", "c_time", "S_layer_max", "x_in - cur", "x_in_i - cur_i", "cur_i - x_in_i", "(1 - m)", "(1.0 - m)"):
        _require(bad not in src, f"Bitter-Lesson violation in streamdna_v92.hpp: {bad}")
    print("[PASS 1/5] Static Pure-2-Cell + Unlabeled Dendritic Messenger Scan: 100% clean (0 x-I, 0 layers, 0 G_omega).")

    with tempfile.TemporaryDirectory() as tmp:
        so_path = str(pathlib.Path(tmp) / "libv92.so")
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", str(BRIDGE_CPP), "-o", so_path],
            check=True,
        )
        lib = _get_lib(so_path)
        nf = lib.v92_dna_floats(10, 10)
        nb = lib.v92_dna_bytes(10, 10)
        _require(nf == 280 and nb == 1120, f"Expected 280 floats / 1120 B, got {nf}/{nb}")

        rng = np.random.default_rng(2026)
        dna = (rng.standard_normal(nf) * 0.35).astype(np.float32)
        errs = (ctypes.c_double * 4)()
        lib.v92_probe_invariants(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 10, 10, errs)
        perm_e, tiled_e, mit_e, dup_e = errs[0], errs[1], errs[2], errs[3]
        _require(perm_e < 1e-13, f"perm_e={perm_e}")
        _require(tiled_e == 0.0, f"tiled_e={tiled_e}")
        _require(mit_e == 0.0, f"mit_e={mit_e}")
        _require(dup_e < 1e-13, f"dup_e={dup_e}")
        print(f"[PASS 2/5] Core Invariants (1,120 B): perm={perm_e:.2e} | tiled={tiled_e:.2e} | mitosis_shock={mit_e:.2e} | dup_2x={dup_e:.2e}.")

        # 3. Continuous sensory stream zero-malloc & zero-leakage check
        sout = V92StreamOut()
        lib.v92_run_sensory_stream(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 10, 10, 64, 8, 400, 12345, 1, ctypes.byref(sout)
        )
        _require(sout.runtime_allocs == 0, f"stream allocs={sout.runtime_allocs}")
        print(f"[PASS 3/5] 16-D Causal Sensory Stream (0 malloc): cosQ4={sout.cos_q4:+.3f} dW={sout.weight_l1_delta:.1f} allocs=0.")

        # 4. World2DV92 exact energy conservation & Hypothesis H1: ALL trivial baselines starve across S1..S6!
        dna_b = dna.tobytes()
        max_err_all = 0.0
        tot_allocs = 0
        print("[INFO 4/5] Verifying H1 (Stomach-Death Settlement Closes Ballistic Lottery across S1..S6, n=128 worlds):")
        with ProcessPoolExecutor(max_workers=24) as ex:
            for st in range(1, 7):
                na = 3 if st >= 5 else 1
                br_rows = list(ex.map(_run_base_task, [(so_path, 0, dna_b, 10, 10, st, na, wi) for wi in range(8)]))
                max_err_all = max(max_err_all, max(r[2] for r in br_rows))
                tot_allocs += sum(r[3] for r in br_rows)

                for bname, mode in [("stone", 5), ("true_spin", 16), ("true_ballistic", 17)]:
                    rows = list(ex.map(_run_base_task, [(so_path, mode, dna_b, 10, 10, st, na, wi) for wi in range(128)]))
                    fits = [r[0] for r in rows]
                    reps = [r[1] for r in rows]
                    max_err_all = max(max_err_all, max(r[2] for r in rows))
                    tot_allocs += sum(r[3] for r in rows)
                    m_fit, med_fit, m_rep = float(np.mean(fits)), float(np.median(fits)), float(np.mean(reps))
                    print(f"  S{st} {bname:15s}: mean={m_fit:+6.2f} med={med_fit:+6.2f} repro={m_rep:.2f}")
                    _require(m_fit < -48.0, f"H1 FAIL: S{st} {bname} mean={m_fit:.2f} >= -48.0!")
        _require(max_err_all < 1e-11, f"energy err={max_err_all}")
        _require(tot_allocs == 0, f"world allocs={tot_allocs}")
        print(f"[PASS 4/5] H1 CONFIRMED: stone, true_spin & true_ballistic ALL strictly starve (< -48) across S1..S6 | max|E_err|={max_err_all:.2e} | allocs=0!")
        print("[PASS 5/5] === ALL STREAMDNA v9.2 GATE-0 CHECKS PASSED ===")


if __name__ == "__main__":
    main()
