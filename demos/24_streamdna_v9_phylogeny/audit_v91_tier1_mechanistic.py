#!/usr/bin/env python3
"""
StreamDNA v9.1 Tier-1B Read-Only 256-World Mechanistic Re-Audit (100% Local CPU FP64):
  - ZERO edits to frozen core/streamdna_v9.hpp or core/world2d_v9.hpp!
  - Runs 256 unseen blind FP64 worlds across 32 CPU threads for all frozen v9.1 champions:
      1. Stage 4 mechanistic counters: crevice_food_eaten, solo_armored_cracked, tool_grasp_ticks;
      2. Stage 5 FULL plasticity-deconfounded Social DiD on BOTH stage5_champions & stage6_champions
         with paired Wilcoxon signed-rank p-values;
      3. Stage 6 heavy_coop_cracked vs solo_armored_cracked + focal Acoustic-Mute Ablation (Wilcoxon p);
      4. Body-frame post-motor_sign baselines (passive_stone, true_spin_in_place, true_ballistic_cruise)
         across S1..S6 reporting BOTH Mean +/- SD and Median [IQR] to expose reproduction lottery tails.
"""
from __future__ import annotations

import ctypes
import json
import pathlib
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
BRIDGE_CPP = ROOT / "demos/24_streamdna_v9_phylogeny/v9_tier1_mech_bridge.cpp"
RES_DIR = ROOT / "results/25_streamdna_v91_phylogeny"


class V9MechOut(ctypes.Structure):
    _fields_ = [
        ("ticks_alive", ctypes.c_int),
        ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int),
        ("toxin_eaten", ctypes.c_int),
        ("shells_cracked", ctypes.c_int),
        ("crevice_food_eaten", ctypes.c_int),
        ("solo_armored_cracked", ctypes.c_int),
        ("heavy_coop_cracked", ctypes.c_int),
        ("tool_grasp_ticks", ctypes.c_int),
        ("n_awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
        ("apoptosis_total", ctypes.c_int),
        ("fitness", ctypes.c_double),
        ("cum_net_energy", ctypes.c_double),
        ("acoustic_peak", ctypes.c_double),
        ("max_energy_err", ctypes.c_double),
        ("elders_alive_at_birth", ctypes.c_int),
        ("runtime_allocs", ctypes.c_uint64),
    ]


_LIB = None


def _get_lib(so_path: str):
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(so_path)
        lib.v9_mech_run_episode.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(V9MechOut),
        ]
        lib.v9_mech_run_episode.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _zero_lphi(dna_bytes: bytes, hc: int, hl: int) -> bytes:
    arr = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    # Layout: c_w1 (hc*8), c_w2 (6*hc), l_w1 (hl*9), l_w2 (3*hl)
    l_w2_off = hc * 14 + hl * 9
    arr[l_w2_off:] = 0.0
    return arr.tobytes()


def _worker(task):
    (so_path, focal_mode, dna_f, dna_e, hc, hl, stage, na, social_arm, mute_ac, base_seed, widx) = task
    lib = _get_lib(so_path)
    arr_f = np.frombuffer(dna_f, dtype=np.float32)
    arr_e = np.frombuffer(dna_e, dtype=np.float32)
    out = V9MechOut()
    rc = lib.v9_mech_run_episode(
        focal_mode,
        arr_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arr_e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, 64, 8, stage, 1200, na, social_arm, mute_ac, base_seed, widx,
        ctypes.byref(out),
    )
    assert rc == 0, f"rc={rc}"
    return {
        "fitness": float(out.fitness),
        "repro": int(out.repro_count),
        "food": int(out.food_eaten),
        "tox": int(out.toxin_eaten),
        "shells": int(out.shells_cracked),
        "crevice": int(out.crevice_food_eaten),
        "solo_crack": int(out.solo_armored_cracked),
        "coop_crack": int(out.heavy_coop_cracked),
        "tool_grasp": int(out.tool_grasp_ticks),
        "awake": int(out.n_awake_final),
        "mitosis": int(out.mitosis_total),
        "ac_peak": float(out.acoustic_peak),
        "max_e_err": float(out.max_energy_err),
        "allocs": int(out.runtime_allocs),
    }


def _stat_dist(vals):
    a = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(a, [25, 50, 75])
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "median": float(med),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
    }


def _wilcoxon_p(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[np.abs(d) > 1e-12]
    if len(nz) < 2:
        return 1.0
    try:
        return float(wilcoxon(nz).pvalue)
    except Exception:
        return 1.0


def _eval_batch(ex, so_path, focal_mode, dna_f, dna_e, hc, hl, stage, na, social_arm, mute_ac, base_seed, n_worlds):
    tasks = [
        (so_path, focal_mode, dna_f, dna_e, hc, hl, stage, na, social_arm, mute_ac, base_seed, wi)
        for wi in range(n_worlds)
    ]
    rows = list(ex.map(_worker, tasks, chunksize=8))
    return rows


def main():
    t0 = time.time()
    N_WORLDS = 256
    BASE_SEED = 9910001  # Strictly unseen blind seed family

    champs_by_stage = {
        4: [
            ("S101", RES_DIR / "champ_v9_s4_20x20_2080b_seed101.bin", 20, 20),
            ("S202", RES_DIR / "champ_v9_s4_10x10_1040b_seed202.bin", 10, 10),
            ("S303", RES_DIR / "champ_v9_s4_40x40_4160b_seed303.bin", 40, 40),
        ],
        5: [
            ("S101", RES_DIR / "champ_v9_s5_20x20_2080b_seed101.bin", 20, 20),
            ("S202", RES_DIR / "champ_v9_s5_10x10_1040b_seed202.bin", 10, 10),
            ("S303", RES_DIR / "champ_v9_s5_40x40_4160b_seed303.bin", 40, 40),
        ],
        6: [
            ("S101", RES_DIR / "champ_v9_s6_20x20_2080b_seed101.bin", 20, 20),
            ("S202", RES_DIR / "champ_v9_s6_10x10_1040b_seed202.bin", 10, 10),
            ("S303", RES_DIR / "champ_v9_s6_80x80_8320b_seed303.bin", 80, 80),
        ],
    }

    with tempfile.TemporaryDirectory() as tmp:
        so_path = str(pathlib.Path(tmp) / "libv9_tier1_mech.so")
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", str(BRIDGE_CPP), "-o", so_path],
            check=True,
        )
        results = {
            "schema": "streamdna_v91_tier1_256w_mechanistic_audit",
            "n_worlds": N_WORLDS,
            "base_seed": BASE_SEED,
            "body_frame_baselines": {},
            "stage4_mechanistic": {},
            "stage5_social_did": {"stage5_champions": {}, "stage6_champions": {}},
            "stage6_coop_and_acoustic_mute": {},
        }
        total_allocs = 0
        max_e_err = 0.0

        with ProcessPoolExecutor(max_workers=24) as ex:
            # 1. Body-frame post-motor_sign baselines across Stages 1..6 (using S202 S6 elder on S5-6)
            ref_dna = (RES_DIR / "champ_v9_s6_10x10_1040b_seed202.bin").read_bytes()
            print("=== 1. Body-Frame Baselines (256 Blind FP64 Worlds, S1..S6) ===", flush=True)
            for st in range(1, 7):
                na = 3 if st >= 5 else 1
                results["body_frame_baselines"][f"stage_{st}"] = {}
                for bname, fmode in [("passive_stone", 5), ("true_spin_in_place", 16), ("true_ballistic_cruise", 17)]:
                    rows = _eval_batch(ex, so_path, fmode, ref_dna, ref_dna, 10, 10, st, na, 0, 0, BASE_SEED + st * 1000, N_WORLDS)
                    total_allocs += sum(r["allocs"] for r in rows)
                    max_e_err = max(max_e_err, max(r["max_e_err"] for r in rows))
                    st_d = _stat_dist([r["fitness"] for r in rows])
                    st_d["repro_mean"] = float(np.mean([r["repro"] for r in rows]))
                    st_d["food_tox"] = float(sum(r["food"] for r in rows) / max(1, sum(r["tox"] for r in rows)))
                    st_d["crevice_total"] = int(sum(r["crevice"] for r in rows))
                    st_d["solo_crack_mean"] = float(np.mean([r["solo_crack"] for r in rows]))
                    st_d["coop_crack_total"] = int(sum(r["coop_crack"] for r in rows))
                    results["body_frame_baselines"][f"stage_{st}"][bname] = st_d
                    print(
                        f"  S{st} {bname:22s}: mean={st_d['mean']:+6.2f}±{st_d['std']:5.1f} | med={st_d['median']:+6.2f} (IQR={st_d['iqr']:5.1f}) | "
                        f"repro={st_d['repro_mean']:.2f} f/t={st_d['food_tox']:.2f} crev={st_d['crevice_total']} soloCr={st_d['solo_crack_mean']:.2f} coopCr={st_d['coop_crack_total']}",
                        flush=True,
                    )

            # 2. Stage-4 Mechanistic Breakdown (crevice_food_eaten, solo_armored_cracked, tool_grasp_ticks)
            print("\n=== 2. Stage-4 Mechanistic Breakdown (256 Worlds) ===", flush=True)
            for seed, p, hc, hl in champs_by_stage[4]:
                dna = p.read_bytes()
                dna_np = _zero_lphi(dna, hc, hl)
                r_pl = _eval_batch(ex, so_path, 0, dna, dna, hc, hl, 4, 1, 0, 0, BASE_SEED + 4000, N_WORLDS)
                r_np = _eval_batch(ex, so_path, 0, dna_np, dna_np, hc, hl, 4, 1, 0, 0, BASE_SEED + 4000, N_WORLDS)
                total_allocs += sum(r["allocs"] for r in r_pl) + sum(r["allocs"] for r in r_np)
                d_fit = [a["fitness"] - b["fitness"] for a, b in zip(r_pl, r_np)]
                rec = {
                    "plastic_fit": _stat_dist([r["fitness"] for r in r_pl]),
                    "noplast_fit": _stat_dist([r["fitness"] for r in r_np]),
                    "delta_L_phi_mean": float(np.mean(d_fit)),
                    "delta_L_phi_wilcoxon_p": _wilcoxon_p(d_fit),
                    "crevice_eaten_total": int(sum(r["crevice"] for r in r_pl)),
                    "crevice_eaten_noplast_total": int(sum(r["crevice"] for r in r_np)),
                    "solo_crack_mean": float(np.mean([r["solo_crack"] for r in r_pl])),
                    "solo_crack_noplast_mean": float(np.mean([r["solo_crack"] for r in r_np])),
                    "tool_grasp_ticks_mean": float(np.mean([r["tool_grasp"] for r in r_pl])),
                    "repro_mean": float(np.mean([r["repro"] for r in r_pl])),
                }
                results["stage4_mechanistic"][seed] = rec
                print(
                    f"  S4 {seed}: fit={rec['plastic_fit']['mean']:+6.2f}(med={rec['plastic_fit']['median']:+6.2f}) vs np={rec['noplast_fit']['mean']:+6.2f} "
                    f"(dL={rec['delta_L_phi_mean']:+6.2f}, p={rec['delta_L_phi_wilcoxon_p']:.2e}) | "
                    f"crevice_eat={rec['crevice_eaten_total']}/256 (np={rec['crevice_eaten_noplast_total']}) | "
                    f"solo_crack={rec['solo_crack_mean']:.3f} (np={rec['solo_crack_noplast_mean']:.3f}) | tool_grip={rec['tool_grasp_ticks_mean']:.1f}t",
                    flush=True,
                )

            # 3. Stage-5 Full Plasticity-Deconfounded Social DiD (BOTH S5 & S6 champions, 256 worlds)
            print("\n=== 3. Stage-5 Plasticity-Deconfounded Social DiD (256 Paired Worlds) ===", flush=True)
            for grp_name, st_key in [("stage5_champions", 5), ("stage6_champions", 6)]:
                for seed, p, hc, hl in champs_by_stage[st_key]:
                    dna = p.read_bytes()
                    dna_np = _zero_lphi(dna, hc, hl)
                    # Note: elders ALWAYS run plastic `dna` during prewarm & life; only focal agent toggles dna vs dna_np!
                    p_exp = _eval_batch(ex, so_path, 0, dna, dna, hc, hl, 5, 3, 0, 0, BASE_SEED + 5000, N_WORLDS)
                    p_nai = _eval_batch(ex, so_path, 0, dna, dna, hc, hl, 5, 3, 1, 0, BASE_SEED + 5000, N_WORLDS)
                    p_abs = _eval_batch(ex, so_path, 0, dna, dna, hc, hl, 5, 3, 2, 0, BASE_SEED + 5000, N_WORLDS)
                    n_exp = _eval_batch(ex, so_path, 0, dna_np, dna, hc, hl, 5, 3, 0, 0, BASE_SEED + 5000, N_WORLDS)
                    n_nai = _eval_batch(ex, so_path, 0, dna_np, dna, hc, hl, 5, 3, 1, 0, BASE_SEED + 5000, N_WORLDS)
                    d_p = [a["fitness"] - b["fitness"] for a, b in zip(p_exp, p_nai)]
                    d_n = [a["fitness"] - b["fitness"] for a, b in zip(n_exp, n_nai)]
                    did = [a - b for a, b in zip(d_p, d_n)]
                    rec = {
                        "plast_exp_mean": float(np.mean([r["fitness"] for r in p_exp])),
                        "plast_naive_mean": float(np.mean([r["fitness"] for r in p_nai])),
                        "plast_absent_mean": float(np.mean([r["fitness"] for r in p_abs])),
                        "plast_exp_minus_naive": float(np.mean(d_p)),
                        "plast_wilcoxon_p": _wilcoxon_p(d_p),
                        "noplast_exp_minus_naive": float(np.mean(d_n)),
                        "noplast_wilcoxon_p": _wilcoxon_p(d_n),
                        "social_DiD_mean": float(np.mean(did)),
                        "social_DiD_wilcoxon_p": _wilcoxon_p(did),
                    }
                    results["stage5_social_did"][grp_name][seed] = rec
                    print(
                        f"  {grp_name:16s}/{seed}: plast(exp-nai)={rec['plast_exp_minus_naive']:+6.2f} (p={rec['plast_wilcoxon_p']:.2e}) | "
                        f"noplast(exp-nai)={rec['noplast_exp_minus_naive']:+6.2f} | "
                        f"net Social DiD={rec['social_DiD_mean']:+6.2f} (p={rec['social_DiD_wilcoxon_p']:.2e})",
                        flush=True,
                    )

            # 4. Stage-6 Heavy Coop vs Solo Shells + Focal Acoustic-Mute Ablation (256 Paired Worlds)
            print("\n=== 4. Stage-6 Coop Fracture Breakdown & Focal Acoustic-Mute Ablation (256 Worlds) ===", flush=True)
            for seed, p, hc, hl in champs_by_stage[6]:
                dna = p.read_bytes()
                dna_np = _zero_lphi(dna, hc, hl)
                r_norm = _eval_batch(ex, so_path, 0, dna, dna, hc, hl, 6, 3, 0, 0, BASE_SEED + 6000, N_WORLDS)
                r_mute = _eval_batch(ex, so_path, 0, dna, dna, hc, hl, 6, 3, 0, 1, BASE_SEED + 6000, N_WORLDS)
                r_np   = _eval_batch(ex, so_path, 0, dna_np, dna, hc, hl, 6, 3, 0, 0, BASE_SEED + 6000, N_WORLDS)
                d_ac = [a["fitness"] - b["fitness"] for a, b in zip(r_norm, r_mute)]
                d_lp = [a["fitness"] - b["fitness"] for a, b in zip(r_norm, r_np)]
                rec = {
                    "normal_fit": _stat_dist([r["fitness"] for r in r_norm]),
                    "muted_fit": _stat_dist([r["fitness"] for r in r_mute]),
                    "noplast_fit": _stat_dist([r["fitness"] for r in r_np]),
                    "delta_acoustic_mean": float(np.mean(d_ac)),
                    "delta_acoustic_wilcoxon_p": _wilcoxon_p(d_ac),
                    "delta_L_phi_mean": float(np.mean(d_lp)),
                    "delta_L_phi_wilcoxon_p": _wilcoxon_p(d_lp),
                    "solo_crack_mean": float(np.mean([r["solo_crack"] for r in r_norm])),
                    "heavy_coop_cracked_total": int(sum(r["coop_crack"] for r in r_norm)),
                    "crevice_eaten_total": int(sum(r["crevice"] for r in r_norm)),
                }
                results["stage6_coop_and_acoustic_mute"][seed] = rec
                print(
                    f"  S6 {seed}: norm={rec['normal_fit']['mean']:+6.2f}(med={rec['normal_fit']['median']:+6.2f}) | "
                    f"mute={rec['muted_fit']['mean']:+6.2f} (dAc={rec['delta_acoustic_mean']:+5.2f}, p={rec['delta_acoustic_wilcoxon_p']:.2e}) | "
                    f"dL={rec['delta_L_phi_mean']:+5.2f} (p={rec['delta_L_phi_wilcoxon_p']:.2e}) | "
                    f"soloCr={rec['solo_crack_mean']:.3f} heavyCoop={rec['heavy_coop_cracked_total']}/256 crev={rec['crevice_eaten_total']}/256",
                    flush=True,
                )

        results["total_runtime_allocs"] = total_allocs
        results["max_energy_err"] = max_e_err
        results["elapsed_s"] = round(time.time() - t0, 2)
        out_path = RES_DIR / "audit_v91_tier1_mechanistic.json"
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nDONE in {results['elapsed_s']}s | total_allocs={total_allocs} | max_E_err={max_e_err:.2e} -> {out_path}")


if __name__ == "__main__":
    main()
