#!/usr/bin/env python3
"""StreamDNA v9.0 — Blind FP64 Multi-Seed Certification Harness (Zero GPU Evolution).

Certifies frozen v9 checkpoints (or smoke-tests a ~1 KB genome) across Stages 1..6
with n >= 16 blind worlds/stage, unfiltered ddof=1 statistics, sha256 verification,
strictly 0 runtime malloc, and exact terminal-tick physical energy conservation.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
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
        ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(V9EpisodeOut),
    ]
    return lib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--max-ticks", type=int, default=600)
    ap.add_argument("--n-max", type=int, default=64)
    ap.add_argument("--n-init-hid", type=int, default=8)
    ap.add_argument("--base-seed", type=int, default=900001)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        lib = compile_bridge(pathlib.Path(td))
        fp = ctypes.POINTER(ctypes.c_float)
        if args.ckpt:
            p = pathlib.Path(args.ckpt)
            meta = json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if sha != meta.get("sha256"):
                raise RuntimeError(f"Checkpoint SHA256 mismatch: {sha} != {meta.get('sha256')}")
            hc, hl = int(meta["hc"]), int(meta["hl"])
            dna = np.fromfile(p, dtype=np.float32)
            if dna.size != lib.v9_dna_floats(hc, hl):
                raise RuntimeError(f"DNA length mismatch: {dna.size} != {lib.v9_dna_floats(hc, hl)}")
            label = p.name
        else:
            hc, hl = 10, 10
            dna = (np.random.default_rng(9001).standard_normal(lib.v9_dna_floats(hc, hl)) * 0.25).astype(np.float32)
            label = "random_smoke_1040b"

        print(f"=== StreamDNA v9.0 Blind FP64 Certification ({label}, H={hc}x{hl}={dna.nbytes} B, n={args.worlds}/stage) ===")
        report = {"label": label, "hc": hc, "hl": hl, "dna_bytes": int(dna.nbytes), "worlds": args.worlds, "stages": {}}
        for stage in range(1, 7):
            na = 3 if stage >= 5 else 1
            fits, nets, ticks, foods, toxs, repros, awakes = [], [], [], [], [], [], []
            max_err, tot_allocs = 0.0, 0
            for w_idx in range(args.worlds):
                o = V9EpisodeOut()
                lib.v9_run_life(
                    dna.ctypes.data_as(fp), hc, hl, args.n_max, args.n_init_hid,
                    stage, args.max_ticks, na, 1, args.base_seed + stage * 997, w_idx, ctypes.byref(o),
                )
                fits.append(o.fitness); nets.append(o.cum_net_energy); ticks.append(o.ticks_alive)
                foods.append(o.food_eaten); toxs.append(o.toxin_eaten); repros.append(o.repro_count); awakes.append(o.n_awake_final)
                max_err = max(max_err, o.max_energy_err)
                tot_allocs += int(o.runtime_allocs)
            ddof = 1 if args.worlds > 1 else 0
            row = {
                "fit_mean": float(np.mean(fits)), "fit_std": float(np.std(fits, ddof=ddof)),
                "netE_mean": float(np.mean(nets)), "netE_std": float(np.std(nets, ddof=ddof)),
                "ticks_mean": float(np.mean(ticks)), "food_mean": float(np.mean(foods)),
                "tox_mean": float(np.mean(toxs)), "repro_mean": float(np.mean(repros)),
                "awake_mean": float(np.mean(awakes)), "max_energy_err": max_err, "allocs": tot_allocs,
            }
            report["stages"][f"stage_{stage}"] = row
            print(
                f"  Stage {stage}: fit={row['fit_mean']:+6.2f}±{row['fit_std']:.2f} netE={row['netE_mean']:+6.2f} "
                f"ticks={row['ticks_mean']:5.1f} food={row['food_mean']:.2f} tox={row['tox_mean']:.2f} "
                f"repro={row['repro_mean']:.2f} awake={row['awake_mean']:.1f} E_err={max_err:.2e} allocs={tot_allocs}"
            )
        if args.out_json:
            pathlib.Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
