"""Stage-2.5 Hard Gate Evaluator: Single 1,452 B (363-float) Zero-NLMS Unified Genome.

Evaluates all 3 independently evolved 1,452 B genomes (champ_joint_1452b_seed{101,202,303}.bin):
  - ZERO hand-written NLMS anywhere (323-float cortex + 40-float naked 4->8->1 bias-free SiLU cell)
  - ZERO MuJoCo, ZERO Mandarin audio, ZERO Chinese flashcards seen during evolution
  - Evaluates ZERO-SHOT across 16 blind random 20-DoF bodies on:
      (1) Demo 03: 0 dB Silent-Room Visual Reading 3D MuJoCo Puppy (Voice Sit, Read Sit/Run/Jump,
          Unseen Tilted Sit, OOD Cat, max|u_think| === 0.0, plus System-1 ablation)
      (2) Proof 1: 6-Stress FP64 Mirror Benchmark on the co-adapted 160 B synaptic cell (genes 323..362)
          to verify spike robustness & emergent zero-drift/silent-axon retention survive Stage-3 co-adaptation!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES_DIR = ROOT / "results" / "04_stage25_evolved_mirror"

sys.path.insert(0, str(ROOT / "demos" / "03_visual_reading_simulator"))
sys.path.insert(0, str(HERE))
import run_visual_reading as demo03
import run_stage25_benchmark as s25


def main() -> int:
    t0 = time.time()
    print("====================================================================")
    print("  Stage-2.5 Hard Gate: Single 1,452 B Zero-NLMS Unified Genomes")
    print("====================================================================")

    bench_lib = s25.build_bench_lib()
    drop_lib = s25.build_dropin_lib()
    m_tmp = mujoco.MjModel.from_xml_path(str(ROOT / "demos" / "03_visual_reading_simulator" / "puppy_reading.xml"))
    d_tmp = mujoco.MjData(m_tmp)
    vis_cache, _ = demo03.capture_real_headcam_retinas(m_tmp, d_tmp)

    nlms_p1 = s25.eval_stress_suite(bench_lib, None, mode=0, n_blind=32)
    print(f"[Mirror 6-Stress] Hand-Written NLMS : overall={nlms_p1['overall_mean']:+.4f} | "
          f"Spikes={nlms_p1['S3_Spikes_12D']['mean']:+.3f} Hard={nlms_p1['S5_Hard_16D']['mean']:+.3f}")

    joint_results = {}
    for seed in (101, 202, 303):
        bp = RES_DIR / f"champ_joint_1452b_seed{seed}.bin"
        assert bp.exists() and bp.stat().st_size == 1452, f"Missing 1,452 B binary: {bp}"
        g363 = np.frombuffer(bp.read_bytes(), dtype=np.float32).copy()
        dna323 = np.ascontiguousarray(g363[:323], dtype=np.float32)
        phi40 = np.ascontiguousarray(g363[323:], dtype=np.float32)

        p1 = s25.eval_stress_suite(bench_lib, phi40, mode=1, n_blind=32)
        law = s25.probe_learned_law(bench_lib, phi40)
        d3 = s25.eval_demo03_dropin(drop_lib, dna323, vis_cache, phi40, True, flags=63, n_blind=16)
        d3_s1 = s25.eval_demo03_dropin(drop_lib, dna323, vis_cache, phi40, True, flags=35, n_blind=16)

        print(
            f"\n[Joint 1,452 B seed={seed}]\n"
            f"  Mirror 6-Stress : overall={p1['overall_mean']:+.4f} (NLMS {nlms_p1['overall_mean']:+.4f}) | "
            f"Spikes={p1['S3_Spikes_12D']['mean']:+.3f} | zero_drift={law['zero_drift_abs']:.1e} "
            f"silent_pre={law['silent_pre_mean_abs']:.4f} silent_post={law['silent_post_mean_abs']:.4f}\n"
            f"  Demo 03 0dB Read: Voice={100*d3['voice_sit']:.1f}% | "
            f"Read(Sit/Run/Jump/Unseen)={100*d3['read_sit']:.1f}/{100*d3['read_run']:.1f}/{100*d3['read_jump']:.1f}/{100*d3['read_unseen_sit']:.1f}% "
            f"(mean={100*d3['read_mean']:.1f}%) | OOD={100*d3['read_ood']:.1f}% | max|u_think|={d3['max_silent_u_absmax']:.1e}\n"
            f"  System-1 Ablat. : Voice={100*d3_s1['voice_sit']:.1f}% | "
            f"Read(Sit/Run/Jump/Unseen)={100*d3_s1['read_sit']:.1f}/{100*d3_s1['read_run']:.1f}/{100*d3_s1['read_jump']:.1f}/{100*d3_s1['read_unseen_sit']:.1f}%",
            flush=True,
        )
        joint_results[str(seed)] = {
            "mirror_6stress": p1,
            "law_summary": {
                "zero_drift_abs": law["zero_drift_abs"],
                "silent_pre_mean_abs": law["silent_pre_mean_abs"],
                "silent_post_mean_abs": law["silent_post_mean_abs"],
            },
            "demo03_0db_reading": d3,
            "demo03_system1_ablation": d3_s1,
        }

    best_seed = max((101, 202, 303), key=lambda s: joint_results[str(s)]["demo03_0db_reading"]["read_mean"])
    out = {
        "genome_bytes": 1452,
        "genome_floats": 363,
        "architecture": "Single 1,452 B zero-NLMS unified genome (323-float cortex + 40-float naked 4->8->1 bias-free SiLU cell), 3-stage phylogenetic co-evolution, ZERO crutches",
        "evo_seeds": [101, 202, 303],
        "best_joint_seed": best_seed,
        "nlms_6stress_baseline": nlms_p1,
        "seeds": joint_results,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (RES_DIR / "joint_1452b_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Best joint 1,452 B seed={best_seed} | Saved {RES_DIR / 'joint_1452b_summary.json'} ({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
