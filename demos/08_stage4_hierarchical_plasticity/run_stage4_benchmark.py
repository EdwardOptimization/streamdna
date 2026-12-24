"""Stage-4 Blind Native C++17 FP64 Audit: Pure Bitter-Lesson Distributed Option-A Cortex.

Evaluates 3 independently evolved 256 B DNA genomes (seeds 101, 202, 303) across 32 blind
randomly-rotated 12x12x4 Double-XOR Compositional Visual Worlds (96 lives per arm!):
  - ZERO phase/mode switches (no if(recruit_novel)), ZERO x_prec sigmoid, ZERO ||x|| div
  - ZERO if(depth==2/3) choreography (1 uniform T-tick parallel loop for L=1, 2, 3!)
  - 50%/66% overlapping retinotopic RFs (25 -> 9 -> 1), ZERO spatial weight sharing, ZERO weight transport
  - Direct head-to-head vs REAL sealed Stage-3B Frozen-Weight NCA (768 B, L=12 on 12x12x4!)
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import subprocess
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES_DIR = ROOT / "results" / "08_stage4_hierarchical_plasticity"
RES_DIR.mkdir(parents=True, exist_ok=True)


def build_lib() -> ctypes.CDLL:
    so = HERE / "libstage4_fp64.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
         str(HERE / "stage4_audit_fp64.cpp"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.audit_stage4_fp64.argtypes = [
        fp, fp, ctypes.c_int, ctypes.c_ulonglong,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        dp, dp,
    ]
    return lib


def run_arm(lib: ctypes.CDLL, dna_s4: np.ndarray, dna_s3b: np.ndarray,
            n_worlds: int, base_seed: int, mode: int, depth: int, use_td: int,
            f1: int = 0, f2: int = 0, f3: int = 0, save_showcase: bool = False) -> tuple[dict, np.ndarray | None]:
    out_m = np.zeros(14, dtype=np.float64)
    sc = np.zeros(4 * 576, dtype=np.float64) if save_showcase else None
    sc_ptr = sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if sc is not None else ctypes.POINTER(ctypes.c_double)()
    lib.audit_stage4_fp64(
        dna_s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dna_s3b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_worlds, base_seed, mode, depth, use_td, f1, f2, f3,
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sc_ptr,
    )
    res = dict(
        base_retain=float(out_m[0]),
        novel_3shot=float(out_m[1]),
        quad_occ=float(out_m[2]),
        occ_pix_r2=float(out_m[3]),
        probe_matrix_3x3=out_m[4:13].reshape(3, 3).tolist(),
        active_frac=float(out_m[13]),
    )
    return res, (sc.reshape(4, 12, 12, 4) if sc is not None else None)


def main() -> None:
    t0 = time.time()
    lib = build_lib()
    seeds = [101, 202, 303]
    n_worlds = 32

    dna_s3b = np.ascontiguousarray(
        np.fromfile(ROOT / "results" / "06_stage3b_depth_scaling" / "champ_s3b_full_seed101.bin", dtype=np.float32)
    )
    assert dna_s3b.size == 192

    arms_keys = [
        "L1_strokes", "L2_parts", "L3_full_td",
        "ablation_no_td", "ablation_frozen_l2", "ablation_flat_wide_4x",
        "ablation_stage3b_frozen_nca", "ablation_no_plasticity",
    ]
    per_arm = {k: [] for k in arms_keys}
    showcase_arr = None

    print("==========================================================================")
    print(" Stage-4 Blind Native C++17 FP64 Audit (Pure Bitter-Lesson Distributed PC)")
    print(" 256 B DNA | 50%/66% Overlapping RFs | Zero Mode Switches | Zero Crutches")
    print("==========================================================================", flush=True)

    for sd in seeds:
        dna_s4 = np.ascontiguousarray(np.fromfile(RES_DIR / f"champ_s4_hier_seed{sd}.bin", dtype=np.float32))
        assert dna_s4.size == 64, f"Expected 64 floats (256 B), got {dna_s4.size}"
        bs = 920_000 + sd * 100
        print(f"\n--- Evo Seed {sd} ({n_worlds} blind rotated 12x12x4 Double-XOR worlds) ---", flush=True)

        configs = [
            ("L1_strokes",                 0, 1, 0, 0, 0, 0),
            ("L2_parts",                   0, 2, 1, 0, 0, 0),
            ("L3_full_td",                 0, 3, 1, 0, 0, 0),
            ("ablation_no_td",             0, 3, 0, 0, 0, 0),
            ("ablation_frozen_l2",         0, 3, 1, 0, 1, 0),
            ("ablation_flat_wide_4x",      1, 1, 0, 0, 0, 0),
            ("ablation_stage3b_frozen_nca",2, 12,0, 0, 0, 0),
            ("ablation_no_plasticity",     0, 3, 1, 1, 1, 1),
        ]
        for name, mode, dep, td, f1, f2, f3 in configs:
            want_sc = (sd == 101 and name == "L3_full_td" and showcase_arr is None)
            r, sc = run_arm(lib, dna_s4, dna_s3b, n_worlds, bs, mode, dep, td, f1, f2, f3, save_showcase=want_sc)
            if sc is not None and np.abs(sc).sum() > 1e-6:
                showcase_arr = sc
            r["seed"] = sd
            per_arm[name].append(r)
            p_str = ""
            if name in ("L3_full_td", "ablation_frozen_l2"):
                pm = np.array(r["probe_matrix_3x3"])
                p_str = f" | Probes(L1/L2/L3)={100*pm[0,0]:.0f}/{100*pm[1,1]:.0f}/{100*pm[2,2]:.0f}%"
            print(
                f"  {name:<28s} | Base={100*r['base_retain']:5.1f}% | 3ShotNov={100*r['novel_3shot']:5.1f}% "
                f"| QuadOcc={100*r['quad_occ']:5.1f}% | OccR2={r['occ_pix_r2']:+.3f} | Act={100*r['active_frac']:4.1f}%{p_str}",
                flush=True,
            )

    def agg(lst: list[dict]) -> dict:
        b = [x["base_retain"] for x in lst]
        n = [x["novel_3shot"] for x in lst]
        q = [x["quad_occ"] for x in lst]
        r2 = [x["occ_pix_r2"] for x in lst]
        af = [x["active_frac"] for x in lst]
        pm = np.mean([np.array(x["probe_matrix_3x3"]) for x in lst], axis=0)
        return dict(
            base_mean=float(np.mean(b)), base_std=float(np.std(b)),
            novel_mean=float(np.mean(n)), novel_std=float(np.std(n)),
            qocc_mean=float(np.mean(q)), qocc_std=float(np.std(q)),
            r2_mean=float(np.mean(r2)), r2_std=float(np.std(r2)),
            active_frac_mean=float(np.mean(af)),
            probe_matrix_3x3_mean=pm.tolist(),
            per_seed=lst,
        )

    summary = dict(
        dna_bytes=256,
        dna_floats=64,
        architecture="Option_A_overlapping_50pct_66pct_pure_distributed_PC_zero_mode_switches",
        evo_seeds=seeds,
        worlds_per_seed=n_worlds,
        total_lives_per_arm=len(seeds) * n_worlds,
        arms={k: agg(per_arm[k]) for k in arms_keys},
        elapsed_s=round(time.time() - t0, 1),
    )

    if showcase_arr is not None:
        np.save(RES_DIR / "occlusion_showcase.npy", showcase_arr.astype(np.float32))

    out_json = RES_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2))

    print("\n================ STAGE-4 FP64 SUMMARY (3 SEEDS x 32 WORLDS = 96 LIVES) ================")
    for k in arms_keys:
        a = summary["arms"][k]
        print(
            f"  {k:<28s} | Base={100*a['base_mean']:5.1f}±{100*a['base_std']:4.1f}% | "
            f"3ShotNov={100*a['novel_mean']:5.1f}±{100*a['novel_std']:4.1f}% | "
            f"QuadOcc={100*a['qocc_mean']:5.1f}±{100*a['qocc_std']:4.1f}% | "
            f"OccR2={a['r2_mean']:+.3f} | Act={100*a['active_frac_mean']:4.1f}%"
        )
    pm = np.array(summary["arms"]["L3_full_td"]["probe_matrix_3x3_mean"])
    print("\nMechanistic Selectivity Matrix (L1/L2/L3 rows x Stroke/Part/Object cols):")
    print(f"  L1 (25 overlapping cols): S={100*pm[0,0]:5.1f}%  P={100*pm[0,1]:5.1f}%  O={100*pm[0,2]:5.1f}%")
    print(f"  L2 (9 overlapping cols) : S={100*pm[1,0]:5.1f}%  P={100*pm[1,1]:5.1f}%  O={100*pm[1,2]:5.1f}%")
    print(f"  L3 (global distributed) : S={100*pm[2,0]:5.1f}%  P={100*pm[2,1]:5.1f}%  O={100*pm[2,2]:5.1f}%")
    print(f"Saved -> {out_json} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
