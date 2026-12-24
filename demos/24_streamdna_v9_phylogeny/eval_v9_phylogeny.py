#!/usr/bin/env python3
"""StreamDNA v9.0 — Gate-0 CPU FP64 Diagnostic Harness (Zero GPU Evolution).

Compiles demos/24_streamdna_v9_phylogeny/v9_bridge.cpp into a temporary shared library
and runs smoke diagnostics across all 6 backward-inclusive biomes of World2DV9 with a
minimal ~1 KB (H_c=10, H_l=10 -> 1,040 B) Pure-2-Cell StreamDNA v9 genome.
"""
from __future__ import annotations

import ctypes
import pathlib
import subprocess
import tempfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
BRIDGE_CPP = ROOT / "demos/24_streamdna_v9_phylogeny/v9_bridge.cpp"


class V9EpisodeOut(ctypes.Structure):
    _fields_ = [
        ("ticks_alive", ctypes.c_int),
        ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int),
        ("toxin_eaten", ctypes.c_int),
        ("shells_cracked", ctypes.c_int),
        ("n_awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
        ("apoptosis_total", ctypes.c_int),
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


def compile_bridge(tmp_dir: pathlib.Path) -> ctypes.CDLL:
    so = tmp_dir / "libv9_bridge.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", str(BRIDGE_CPP), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v9_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.v9_dna_floats.restype = ctypes.c_int
    lib.v9_dna_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.v9_dna_bytes.restype = ctypes.c_int
    lib.v9_run_life.argtypes = [
        fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.POINTER(V9EpisodeOut),
    ]
    lib.v9_run_baseline.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.POINTER(V9EpisodeOut),
    ]
    return lib


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        lib = compile_bridge(pathlib.Path(td))
        hc, hl = 10, 10
        n_f = lib.v9_dna_floats(hc, hl)
        n_b = lib.v9_dna_bytes(hc, hl)
        print(f"=== StreamDNA v9.0 Gate-0 Smoke Diagnostic (H_c={hc}, H_l={hl} -> {n_f} floats = {n_b} B) ===")
        rng = np.random.default_rng(9001)
        dna = (rng.standard_normal(n_f) * 0.25).astype(np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        for stage in range(1, 7):
            out = V9EpisodeOut()
            na = 3 if stage >= 5 else 1
            lib.v9_run_life(dna.ctypes.data_as(fp), hc, hl, 64, 8, stage, 300, na, 1, 1000 + stage, ctypes.byref(out))
            print(
                f"  Stage {stage} (agents={na}): ticks={out.ticks_alive:3d} E={out.energy_final:5.2f} "
                f"netE={out.cum_net_energy:+6.2f} food={out.food_eaten} tox={out.toxin_eaten} "
                f"awake={out.n_awake_final} mit={out.mitosis_total} acPeak={out.acoustic_peak:.3f} "
                f"E_err={out.max_energy_err:.2e} allocs={out.runtime_allocs}"
            )


if __name__ == "__main__":
    main()
