"""Demo 04 (Stage-2.5 Blade #1): Pure Zero-Crutch Evolved 160 B Local Mirror Cell.

Runs two definitive FP64 proofs comparing Hand-Written NLMS vs the 100% pure zero-crutch
evolved 4->8->1 bias-free SiLU cell (40 floats = 160 B, ZERO err=y-pred, ZERO x*err,
ZERO global ||x||^2, ZERO activity gate, ZERO algebraic subtraction trick):

  Proof 1 (6-Stress Mirror Benchmark, 32 blind FP64 bodies x 6 stresses x 3 evo seeds):
    - S1 Clean 8-DoF coupled body
    - S2 Clean 20-DoF coupled body
    - S3 6% Outlier Spikes (12-DoF, +-2.0 sensor glitches)
    - S4 Mid-Life Rewire (12-DoF motor polarity & channel swap)
    - S5 Unseen 16-DoF + Spikes + Rewire
    - S6 Sparse Multi-Modal 20-DoF (8D limbs + 12D vocal uncoupled blocks)
    + Exact zero-drift check L_phi(0,0,0,0), silent-axon / silent-post diagnostics,
      and full 2D learned plasticity law surface dw(x_pre, y_post) + 1D delta & outlier slices.

  Proof 2 (Zero-Re-Evolution Drop-In on Real 3D MuJoCo Demo 03 Visual Reading, 16 blind bodies):
    - Drops the 160 B evolved cell directly into UnifiedCortex<20, 32> (ZERO NLMS, ZERO re-evolution
      of the sealed 1,292 B genome!) and runs the full 0 dB silent-room reading suite
      (Direct Voice Sit, Read '坐'/'跑'/'跳', Unseen Tilted '坐', OOD '猫', u_think === 0.0).
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES_DIR = ROOT / "results" / "04_stage25_evolved_mirror"
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "demos" / "03_visual_reading_simulator"))
import run_visual_reading as demo03


def build_bench_lib() -> ctypes.CDLL:
    so = HERE / "libmirror_bench.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(HERE / "mirror_cell_bench.cpp"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.bench_eval_cell_scalar.argtypes = [fp, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.bench_eval_cell_scalar.restype = ctypes.c_double
    lib.bench_eval_world_fp64.argtypes = [
        fp, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        dp, dp,
    ]
    return lib


class DropInLibAdapter:
    """Adapts libstage25_dropin.so to the exact interface expected by Demo 03 ReadingPuppySim."""

    def __init__(self, so_path: Path):
        self._lib = ctypes.CDLL(str(so_path))
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        self._lib.s25_set_mirror.argtypes = [fp, ctypes.c_int]
        self._lib.s25_create.argtypes = [fp, ctypes.c_int, ctypes.c_int]
        self._lib.s25_create.restype = ctypes.c_void_p
        self._lib.s25_destroy.argtypes = [ctypes.c_void_p]
        self._lib.s25_reset.argtypes = [ctypes.c_void_p]
        self._lib.s25_step.argtypes = [ctypes.c_void_p, dp, dp, dp, dp, dp, dp, ctypes.c_int, dp]
        self._lib.s25_cols.argtypes = [ctypes.c_void_p]; self._lib.s25_cols.restype = ctypes.c_int
        self._lib.s25_st.argtypes = [ctypes.c_void_p]; self._lib.s25_st.restype = ctypes.c_int
        self._lib.s25_msu.argtypes = [ctypes.c_void_p]; self._lib.s25_msu.restype = ctypes.c_double
        self._lib.s25_wm.argtypes = [ctypes.c_void_p, dp]

        self.read_create = self._lib.s25_create
        self.read_destroy = self._lib.s25_destroy
        self.read_reset_episode = self._lib.s25_reset
        self.read_step = self._lib.s25_step
        self.read_active_cols = self._lib.s25_cols
        self.read_silent_steps = self._lib.s25_st
        self.read_max_silent_u = self._lib.s25_msu
        self.read_get_wm = self._lib.s25_wm

    def set_mirror(self, phi: np.ndarray | None, enable: bool) -> None:
        if phi is None:
            self._lib.s25_set_mirror(None, 0)
        else:
            arr = np.ascontiguousarray(phi, dtype=np.float32)
            self._lib.s25_set_mirror(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1 if enable else 0)


def build_dropin_lib() -> DropInLibAdapter:
    so = HERE / "libstage25_dropin.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(HERE / "stage25_dropin_bridge.cpp"), "-o", str(so)],
        check=True,
    )
    return DropInLibAdapter(so)


STRESSES = [
    ("S1_Clean_8D",       8, 0, 0, 0, 3, 0.42),
    ("S2_Clean_20D",     20, 0, 0, 0, 3, 0.42),
    ("S3_Spikes_12D",    12, 1, 0, 0, 3, 0.42),
    ("S4_Rewire_12D",    12, 0, 1, 0, 3, 0.65),
    ("S5_Hard_16D",      16, 1, 1, 0, 3, 0.48),
    ("S6_Sparse_20D",    20, 0, 0, 1, 3, 0.42),
]


def eval_stress_suite(lib: ctypes.CDLL, phi: np.ndarray | None, mode: int, n_blind: int = 32) -> dict:
    phi_ptr = None
    if phi is not None:
        arr = np.ascontiguousarray(phi, dtype=np.float32)
        phi_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    res = {}
    for s_idx, (name, dim, spk, rew, spar, hold, gain) in enumerate(STRESSES):
        fwds, invs = [], []
        for b in range(n_blind):
            of = ctypes.c_double(0.0)
            oi = ctypes.c_double(0.0)
            seed = 770001 + s_idx * 10007 + b * 97
            lib.bench_eval_world_fp64(
                phi_ptr, mode, seed, dim, spk, rew, spar, hold, gain,
                ctypes.byref(of), ctypes.byref(oi),
            )
            fwds.append(of.value)
            invs.append(oi.value)
        res[name] = {
            "fwd": float(np.mean(fwds)),
            "inv": float(np.mean(invs)),
            "mean": float(0.5 * (np.mean(fwds) + np.mean(invs))),
        }
    res["overall_mean"] = float(np.mean([res[s[0]]["mean"] for s in STRESSES]))
    return res


def probe_learned_law(lib: ctypes.CDLL, phi: np.ndarray) -> dict:
    arr = np.ascontiguousarray(phi, dtype=np.float32)
    ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    zero_drift = abs(float(lib.bench_eval_cell_scalar(ptr, 0.0, 0.0, 0.0, 0.0)))

    # Emergent silent-axon & silent-post magnitudes (NO architectural clamp — pure evolved values!)
    silent_pre = [abs(float(lib.bench_eval_cell_scalar(ptr, 0.0, y, yp, w)))
                  for y in (-0.5, 0.0, 0.5) for yp in (-0.5, 0.0, 0.5) for w in (-1.0, 0.0, 1.0)]
    silent_post = [abs(float(lib.bench_eval_cell_scalar(ptr, x, 0.0, 0.0, 0.0)))
                   for x in (-0.8, -0.4, 0.4, 0.8)]

    xs = np.linspace(-1.0, 1.0, 41)
    ys = np.linspace(-2.5, 2.5, 51)
    surf = np.zeros((len(ys), len(xs)), dtype=np.float64)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            surf[iy, ix] = float(lib.bench_eval_cell_scalar(ptr, float(x), float(y), 0.0, 0.0))

    # 1D Delta-Rule slice: fix x_pre = +0.5, y_post = +0.6, sweep y_pred in [-0.6, 1.4]
    yp_grid = np.linspace(-0.6, 1.4, 41)
    delta_slice = [float(lib.bench_eval_cell_scalar(ptr, 0.5, 0.6, float(yp), 0.0)) for yp in yp_grid]

    # 1D Outlier-Rejection slice: fix x_pre = +0.5, y_pred = 0.0, sweep y_post in [-3.5, 3.5]
    y_out_grid = np.linspace(-3.5, 3.5, 71)
    outlier_slice = [float(lib.bench_eval_cell_scalar(ptr, 0.5, float(y), 0.0, 0.0)) for y in y_out_grid]

    return {
        "zero_drift_abs": zero_drift,
        "silent_pre_mean_abs": float(np.mean(silent_pre)),
        "silent_post_mean_abs": float(np.mean(silent_post)),
        "xs": xs.tolist(),
        "ys": ys.tolist(),
        "surface_dw": surf.tolist(),
        "delta_yp_grid": yp_grid.tolist(),
        "delta_dw": delta_slice,
        "outlier_y_grid": y_out_grid.tolist(),
        "outlier_dw": outlier_slice,
    }


def eval_demo03_dropin(drop_lib: DropInLibAdapter, dna: np.ndarray, vis_cache: dict,
                       phi: np.ndarray | None, enable_evolved: bool, flags: int = 63, n_blind: int = 16) -> dict:
    drop_lib.set_mirror(phi, enable_evolved)
    rows = []
    for k in range(n_blind):
        sim = demo03.ReadingPuppySim(drop_lib, dna, vis_cache, flags=flags, seed=60101 + k)
        sim.live_life_training()
        r_v = sim.eval_direct_voice_sit()
        r_s = sim.eval_read_sit("card_sit")
        r_r = sim.eval_read_run()
        r_j = sim.eval_read_jump()
        r_u = sim.eval_read_sit("card_unseen_sit")
        r_o = sim.eval_read_ood()
        rows.append({
            "voice_sit": float(r_v["ok"]),
            "read_sit": float(r_s["ok"]),
            "read_run": float(r_r["ok"]),
            "read_jump": float(r_j["ok"]),
            "read_unseen_sit": float(r_u["ok"]),
            "read_ood": float(r_o["ok"]),
            "max_silent_u": max(r_s["max_silent_u"], r_r["max_silent_u"], r_j["max_silent_u"], r_u["max_silent_u"]),
            "silent_steps_sit": int(r_s["silent_steps"]),
        })
        sim.close()
    return {
        "n_blind": n_blind,
        "voice_sit": float(np.mean([r["voice_sit"] for r in rows])),
        "read_sit": float(np.mean([r["read_sit"] for r in rows])),
        "read_run": float(np.mean([r["read_run"] for r in rows])),
        "read_jump": float(np.mean([r["read_jump"] for r in rows])),
        "read_unseen_sit": float(np.mean([r["read_unseen_sit"] for r in rows])),
        "read_ood": float(np.mean([r["read_ood"] for r in rows])),
        "read_mean": float(np.mean([0.25 * (r["read_sit"] + r["read_run"] + r["read_jump"] + r["read_unseen_sit"]) for r in rows])),
        "max_silent_u_absmax": float(max(r["max_silent_u"] for r in rows)),
        "mean_silent_steps_sit": float(np.mean([r["silent_steps_sit"] for r in rows])),
    }


def main() -> int:
    t0 = time.time()
    print("============================================================")
    print("  Demo 04 (Stage-2.5 Blade #1): Pure Zero-Crutch 160 B Mirror")
    print("============================================================")
    bench_lib = build_bench_lib()

    # 1. Proof 1: 6-Stress FP64 Blind Benchmark (32 bodies x 6 stresses)
    nlms_res = eval_stress_suite(bench_lib, None, mode=0, n_blind=32)
    print(f"[Proof 1] Hand-Written NLMS      | overall={nlms_res['overall_mean']:+.4f} | "
          + " ".join(f"{s[0]}={nlms_res[s[0]]['mean']:+.3f}" for s in STRESSES))

    seed_results = {}
    phis = {}
    for seed in (101, 202, 303):
        p = RES_DIR / f"champ_mirror_pure_seed{seed}.bin"
        assert p.exists() and p.stat().st_size == 160, f"Missing 160 B binary: {p}"
        phi = np.frombuffer(p.read_bytes(), dtype=np.float32).copy()
        phis[seed] = phi
        r = eval_stress_suite(bench_lib, phi, mode=1, n_blind=32)
        seed_results[str(seed)] = r
        print(f"[Proof 1] Pure 160B (seed={seed})   | overall={r['overall_mean']:+.4f} | "
              + " ".join(f"{s[0]}={r[s[0]]['mean']:+.3f}" for s in STRESSES))

    best_seed = max((101, 202, 303), key=lambda s: seed_results[str(s)]["overall_mean"])
    law_probe = probe_learned_law(bench_lib, phis[best_seed])
    print(f"[Law] Best pure seed={best_seed} | zero_drift={law_probe['zero_drift_abs']:.3e} | "
          f"emergent silent_pre={law_probe['silent_pre_mean_abs']:.4f} | silent_post={law_probe['silent_post_mean_abs']:.4f}")

    # 2. Proof 2: Real 3D MuJoCo Demo 03 Drop-In (ZERO NLMS, ZERO re-evolution!)
    import mujoco
    m_tmp = mujoco.MjModel.from_xml_path(str(ROOT / "demos" / "03_visual_reading_simulator" / "puppy_reading.xml"))
    d_tmp = mujoco.MjData(m_tmp)
    vis_cache, _ = demo03.capture_real_headcam_retinas(m_tmp, d_tmp)
    dna_path = ROOT / "results" / "02_voice_embodied_puppy" / "champ_voice_puppy_v2_seed101.bin"
    dna = np.frombuffer(dna_path.read_bytes(), dtype=np.float32).copy()
    assert len(dna) == 323

    drop_lib = build_dropin_lib()
    print("\n[Proof 2] Real 3D MuJoCo Demo 03 Visual Reading (16 blind bodies, ZERO re-evolution)...")
    d3_nlms = eval_demo03_dropin(drop_lib, dna, vis_cache, None, False, flags=63, n_blind=16)
    print(f"  Hand-Written NLMS       : Voice={100*d3_nlms['voice_sit']:.1f}% | Read(Sit/Run/Jump/Unseen)="
          f"{100*d3_nlms['read_sit']:.1f}/{100*d3_nlms['read_run']:.1f}/{100*d3_nlms['read_jump']:.1f}/{100*d3_nlms['read_unseen_sit']:.1f}% "
          f"| OOD={100*d3_nlms['read_ood']:.1f}% | max|u_think|={d3_nlms['max_silent_u_absmax']:.1e}")

    d3_evolved_seeds = {}
    for seed in (101, 202, 303):
        d3_s = eval_demo03_dropin(drop_lib, dna, vis_cache, phis[seed], True, flags=63, n_blind=16)
        d3_evolved_seeds[str(seed)] = d3_s
        print(f"  Pure 160B (seed={seed})   : Voice={100*d3_s['voice_sit']:.1f}% | Read(Sit/Run/Jump/Unseen)="
              f"{100*d3_s['read_sit']:.1f}/{100*d3_s['read_run']:.1f}/{100*d3_s['read_jump']:.1f}/{100*d3_s['read_unseen_sit']:.1f}% "
              f"| OOD={100*d3_s['read_ood']:.1f}% | max|u_think|={d3_s['max_silent_u_absmax']:.1e}")

    best_d3_seed = max((101, 202, 303), key=lambda s: d3_evolved_seeds[str(s)]["read_mean"])
    d3_sys1 = eval_demo03_dropin(drop_lib, dna, vis_cache, phis[best_d3_seed], True, flags=35, n_blind=16)
    print(f"  Pure 160B System-1 (s{best_d3_seed}): Voice={100*d3_sys1['voice_sit']:.1f}% | Read(Sit/Run/Jump/Unseen)="
          f"{100*d3_sys1['read_sit']:.1f}/{100*d3_sys1['read_run']:.1f}/{100*d3_sys1['read_jump']:.1f}/{100*d3_sys1['read_unseen_sit']:.1f}% "
          f"| OOD={100*d3_sys1['read_ood']:.1f}%")

    law_probe_all = {str(sd): probe_learned_law(bench_lib, phis[sd]) for sd in (101, 202, 303)}
    summary = {
        "cell_architecture": "Pure naked 4->8->1 bias-free SiLU MLP (40 float32 = 160 B), ZERO crutches",
        "evo_seeds": [101, 202, 303],
        "best_seed": best_seed,
        "best_demo03_seed": best_d3_seed,
        "proof1_stresses": [s[0] for s in STRESSES],
        "proof1_nlms": nlms_res,
        "proof1_evolved": seed_results,
        "law_probe": law_probe_all[str(best_d3_seed)],
        "law_probe_best_p1": law_probe,
        "law_probe_summary": {
            str(sd): {
                "zero_drift_abs": law_probe_all[str(sd)]["zero_drift_abs"],
                "silent_pre_mean_abs": law_probe_all[str(sd)]["silent_pre_mean_abs"],
                "silent_post_mean_abs": law_probe_all[str(sd)]["silent_post_mean_abs"],
            }
            for sd in (101, 202, 303)
        },
        "proof2_demo03_dropin": {
            "dna_source": "results/02_voice_embodied_puppy/champ_voice_puppy_v2_seed101.bin",
            "nlms_baseline": d3_nlms,
            "pure_160b_seeds": d3_evolved_seeds,
            "pure_160b_system1_ablation": d3_sys1,
            "system1_ablation_seed": best_d3_seed,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {RES_DIR / 'summary.json'} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
