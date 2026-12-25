#!/usr/bin/env python3
"""
StreamDNA v9.4 — Complete Publication-Grade Mechanistic, Scaling & 3D Cross-Universe Audit

Runs 100% in native C++17 IEEE FP64 (0 runtime malloc) across:
  1. Matched physical baselines (stone, true_spin, true_ballistic) across S1..S6 (n=128 worlds)
  2. Dual-arm comparison (v94_dendrite vs v94_no_dendrite) across S1..S6 (n=3 seeds, ddof=1)
  3. Mechanistic breakdown:
       - Stage 4: crevice_food_eaten, solo_armored_cracked, tool_grasp_ticks
       - Stage 5: Plasticity-deconfounded 3-arm Social DiD (exp_elder vs naive_peer vs absent_peer)
       - Stage 6: heavy_coop_cracked, focal acoustic-mute ablation, S1..S6 backward retention
  4. Zero-retrain muP brain-size scaling on S4 & S6 (n48h0, n64h8, n128h8, n128h48, n256h8)
  5. Optional zero-retrain 3D MuJoCo Quad8-3D & Hand16-3D (n=128, paired Wilcoxon p-values)
"""

import argparse
import concurrent.futures
import ctypes
import glob
import json
import os
import subprocess
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEMO_DIR = os.path.join(ROOT, "demos", "27_streamdna_v94_event_atp")
MECH_CPP = os.path.join(DEMO_DIR, "v94_mech_bridge.cpp")


class V94MechOut(ctypes.Structure):
    _fields_ = [
        ("ticks_alive", ctypes.c_int),
        ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int),
        ("toxin_eaten", ctypes.c_int),
        ("shells_cracked", ctypes.c_int),
        ("crevice_food_eaten", ctypes.c_int),
        ("solo_armored_cracked", ctypes.c_int),
        ("heavy_coop_cracked", ctypes.c_int),
        ("focal_solo_cracked", ctypes.c_int),
        ("focal_coop_cracked", ctypes.c_int),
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


def compile_mech_libs():
    for name, flags in [("libv94_mech.so", []), ("libv94_mech_nodend.so", ["-DSD94_NO_DENDRITE=1"])]:
        so = os.path.join(DEMO_DIR, name)
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}"] + flags + [MECH_CPP, "-o", so],
            check=True,
        )


def _load_mech(use_d):
    so = os.path.join(DEMO_DIR, "libv94_mech.so" if use_d else "libv94_mech_nodend.so")
    lib = ctypes.CDLL(so)
    lib.v94_mech_run_episode.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(V94MechOut),
    ]
    lib.v94_mech_run_episode.restype = ctypes.c_int
    return lib


def zero_lphi(dna, hc, hl):
    out = dna.copy()
    out[hc * 15:] = 0.0
    return out


def _mech_worker(task):
    use_d, mode, f_b, e_b, hc, hl, n_max, n_hid, stage, max_ticks, na, social_arm, mute_ac, bseed, wi = task
    lib = _load_mech(use_d)
    f_arr = np.frombuffer(f_b, dtype=np.float32).copy() if f_b is not None else None
    e_arr = np.frombuffer(e_b, dtype=np.float32).copy() if e_b is not None else None
    fptr = f_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if f_arr is not None else ctypes.POINTER(ctypes.c_float)()
    eptr = e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if e_arr is not None else ctypes.POINTER(ctypes.c_float)()
    o = V94MechOut()
    rc = lib.v94_mech_run_episode(
        mode, fptr, eptr, hc, hl, n_max, n_hid, stage, max_ticks, na, social_arm, mute_ac, bseed, wi, ctypes.byref(o))
    if rc != 0:
        raise RuntimeError(f"v94_mech_run_episode rc={rc}")
    return {
        "fit": float(o.fitness), "netE": float(o.cum_net_energy), "repro": int(o.repro_count),
        "food": int(o.food_eaten), "tox": int(o.toxin_eaten),
        "crev": int(o.crevice_food_eaten), "solo_sh": int(o.solo_armored_cracked),
        "coop_sh": int(o.heavy_coop_cracked), "f_solo_sh": int(o.focal_solo_cracked),
        "f_coop_sh": int(o.focal_coop_cracked), "tool_g": int(o.tool_grasp_ticks),
        "awake": int(o.n_awake_final), "mit": int(o.mitosis_total), "apo": int(o.apoptosis_total),
        "ac_pk": float(o.acoustic_peak), "e_err": float(o.max_energy_err),
        "elders": int(o.elders_alive_at_birth), "allocs": int(o.runtime_allocs),
    }


def run_mech_batch(use_d, mode, dna_focal, dna_elder, hc, hl, stage, n_worlds=128,
                   n_max=64, n_hid=8, social_arm=0, mute_ac=0, workers=32, base_seed=9400001):
    na = 3 if stage >= 5 else 1
    st_seed = base_seed + stage * 100000
    f_b = np.ascontiguousarray(dna_focal, dtype=np.float32).tobytes() if dna_focal is not None else None
    e_b = np.ascontiguousarray(dna_elder, dtype=np.float32).tobytes() if dna_elder is not None else None
    tasks = [(use_d, mode, f_b, e_b, hc, hl, n_max, n_hid, stage, 1200, na, social_arm, mute_ac, st_seed, wi)
             for wi in range(n_worlds)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_mech_worker, tasks))
    allocs = sum(r["allocs"] for r in rows)
    if allocs != 0:
        raise RuntimeError(f"Non-zero allocs {allocs}")
    fits = np.array([r["fit"] for r in rows])
    return {
        "fit_mean": float(fits.mean()), "fit_sd": float(fits.std(ddof=1)), "fit_med": float(np.median(fits)),
        "fits": fits,
        "repro_mean": float(np.mean([r["repro"] for r in rows])),
        "ft_ratio": float((sum(r["food"] for r in rows) + 1e-6) / (sum(r["tox"] for r in rows) + 1e-6)),
        "crevice_eaten_sum": int(sum(r["crev"] for r in rows)),
        "solo_cracked_sum": int(sum(r["solo_sh"] for r in rows)),
        "coop_cracked_sum": int(sum(r["coop_sh"] for r in rows)),
        "focal_solo_cracked_sum": int(sum(r["f_solo_sh"] for r in rows)),
        "focal_coop_cracked_sum": int(sum(r["f_coop_sh"] for r in rows)),
        "tool_grasp_mean": float(np.mean([r["tool_g"] for r in rows])),
        "awake_mean": float(np.mean([r["awake"] for r in rows])),
        "mitosis_mean": float(np.mean([r["mit"] for r in rows])),
        "apoptosis_mean": float(np.mean([r["apo"] for r in rows])),
        "elders_mean": float(np.mean([r["elders"] for r in rows])),
        "max_energy_err": float(max(r["e_err"] for r in rows)),
        "runtime_allocs": int(allocs),
    }


def wilcoxon_p(a, b):
    try:
        from scipy.stats import wilcoxon
        d = np.asarray(a) - np.asarray(b)
        if np.allclose(d, 0.0):
            return 1.0
        return float(wilcoxon(d).pvalue)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--n-worlds", type=int, default=128)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    compile_mech_libs()
    report = {"n_worlds": args.n_worlds, "baselines": {}, "arms": {}, "mechanistic": {}, "width_scaling": {}}

    # 1. Matched Baselines across S1..S6 (exact same seeds as run_v94_phylogeny_5090.py!)
    print("=== [1/4] Matched Physical Baselines (n=128 FP64 worlds) ===", flush=True)
    for st in range(1, 7):
        report["baselines"][f"S{st}"] = {}
        # Dummy elder DNA for S5/S6 baselines
        dummy = np.zeros(280, dtype=np.float32)
        for mname, mode in [("stone", 5), ("true_spin", 16), ("true_ballistic", 17)]:
            r = run_mech_batch(True, mode, None, dummy, 10, 10, st, n_worlds=args.n_worlds, workers=args.workers)
            r.pop("fits")
            report["baselines"][f"S{st}"][mname] = r
        b = report["baselines"][f"S{st}"]
        print(f"  S{st}: stone={b['stone']['fit_mean']:+.2f} | true_spin={b['true_spin']['fit_mean']:+.2f} | "
              f"true_ballistic={b['true_ballistic']['fit_mean']:+.2f} (med={b['true_ballistic']['fit_med']:+.2f})", flush=True)

    # 2. Load lineage summaries & run mechanistic audits for both arms
    for arm in ["dendrite", "no_dendrite"]:
        use_d = (arm == "dendrite")
        lin_files = sorted(glob.glob(os.path.join(args.run_dir, f"lineage_{arm}_s*.json")))
        if not lin_files:
            continue
        lineages = [json.load(open(p)) for p in lin_files]
        arm_stages = {}
        for st in range(1, 7):
            rows = [L["stages"][f"S{st}"] for L in lineages if f"S{st}" in L["stages"]]
            if not rows:
                continue
            fits = [r["blind_fp64_128w"]["fit_mean"] for r in rows]
            nps = [r["no_plast_fp64_128w"]["fit_mean"] for r in rows]
            dls = [r["delta_lphi"] for r in rows]
            reps = [r["blind_fp64_128w"]["repro_mean"] for r in rows]
            aws = [r["blind_fp64_128w"]["awake_mean"] for r in rows]
            mits = [r["blind_fp64_128w"]["mitosis_mean"] for r in rows]
            arm_stages[f"S{st}"] = {
                "n_seeds": len(rows),
                "fit_mean": float(np.mean(fits)), "fit_sd": float(np.std(fits, ddof=1)) if len(rows) > 1 else 0.0,
                "no_plast_mean": float(np.mean(nps)),
                "delta_lphi_mean": float(np.mean(dls)), "delta_lphi_sd": float(np.std(dls, ddof=1)) if len(rows) > 1 else 0.0,
                "repro_mean": float(np.mean(reps)), "awake_mean": float(np.mean(aws)), "mitosis_mean": float(np.mean(mits)),
                "sizes_B": [r["bytes"] for r in rows],
            }
        report["arms"][arm] = arm_stages

        # 3. Deep Mechanistic Breakdown on S4, S5, S6 champions
        print(f"\n=== [2/4] Mechanistic Audit ({arm}, n={args.n_worlds} worlds) ===", flush=True)
        mech_arm = {"S4": [], "S5_social_did": [], "S6_social_did": [], "S6_mech_and_mute": [], "S6_retention": []}
        for L in lineages:
            seed = L["seed"]
            # S4
            if "S4" in L["stages"]:
                s4 = L["stages"]["S4"]
                hc, dna = s4["H"], np.fromfile(os.path.join(args.run_dir, s4["ckpt"]), dtype=np.float32)
                rn = run_mech_batch(use_d, 0, dna, dna, hc, hc, 4, n_worlds=args.n_worlds, workers=args.workers)
                rp = run_mech_batch(use_d, 0, zero_lphi(dna, hc, hc), dna, hc, hc, 4, n_worlds=args.n_worlds, workers=args.workers)
                pv = wilcoxon_p(rn["fits"], rp["fits"])
                fn, fp = rn.pop("fits"), rp.pop("fits")
                mech_arm["S4"].append({"seed": seed, "H": hc, "norm": rn, "no_plast": rp, "delta_lphi": rn["fit_mean"] - rp["fit_mean"], "wilcoxon_p": pv})
                print(f"  [S4 {arm} s{seed} H={hc}] fit={rn['fit_mean']:+.2f} ΔL={rn['fit_mean']-rp['fit_mean']:+.2f} (p={pv}) | "
                      f"crev={rn['crevice_eaten_sum']}/{args.n_worlds} solo_sh={rn['solo_cracked_sum']} tool_g={rn['tool_grasp_mean']:.1f}t", flush=True)

            # S5 3-arm Social DiD (S5 champion)
            if "S5" in L["stages"]:
                s5 = L["stages"]["S5"]
                hc, dna = s5["H"], np.fromfile(os.path.join(args.run_dir, s5["ckpt"]), dtype=np.float32)
                np_dna = zero_lphi(dna, hc, hc)
                r_exp = run_mech_batch(use_d, 0, dna, dna, hc, hc, 5, n_worlds=args.n_worlds, social_arm=0, workers=args.workers)
                r_nai = run_mech_batch(use_d, 0, dna, dna, hc, hc, 5, n_worlds=args.n_worlds, social_arm=1, workers=args.workers)
                r_abs = run_mech_batch(use_d, 0, dna, dna, hc, hc, 5, n_worlds=args.n_worlds, social_arm=2, workers=args.workers)
                n_exp = run_mech_batch(use_d, 0, np_dna, dna, hc, hc, 5, n_worlds=args.n_worlds, social_arm=0, workers=args.workers)
                n_nai = run_mech_batch(use_d, 0, np_dna, dna, hc, hc, 5, n_worlds=args.n_worlds, social_arm=1, workers=args.workers)
                did_naive = (r_exp["fit_mean"] - r_nai["fit_mean"]) - (n_exp["fit_mean"] - n_nai["fit_mean"])
                p_did = wilcoxon_p(r_exp["fits"] - r_nai["fits"], n_exp["fits"] - n_nai["fits"])
                for x in (r_exp, r_nai, r_abs, n_exp, n_nai):
                    x.pop("fits")
                mech_arm["S5_social_did"].append({
                    "seed": seed, "H": hc, "exp": r_exp["fit_mean"], "naive": r_nai["fit_mean"], "absent": r_abs["fit_mean"],
                    "np_exp": n_exp["fit_mean"], "np_naive": n_nai["fit_mean"], "social_did": float(did_naive), "wilcoxon_p": p_did,
                })
                print(f"  [S5-DiD {arm} s{seed}] exp={r_exp['fit_mean']:+.2f} naive={r_nai['fit_mean']:+.2f} abs={r_abs['fit_mean']:+.2f} | "
                      f"NetDiD={did_naive:+.2f} (p={p_did})", flush=True)

            # S6 Mechanistic, Acoustic Mute, Social DiD & Backward Retention
            if "S6" in L["stages"]:
                s6 = L["stages"]["S6"]
                hc, dna = s6["H"], np.fromfile(os.path.join(args.run_dir, s6["ckpt"]), dtype=np.float32)
                np_dna = zero_lphi(dna, hc, hc)
                r_norm = run_mech_batch(use_d, 0, dna, dna, hc, hc, 6, n_worlds=args.n_worlds, mute_ac=0, workers=args.workers)
                r_mute = run_mech_batch(use_d, 0, dna, dna, hc, hc, 6, n_worlds=args.n_worlds, mute_ac=1, workers=args.workers)
                r_np   = run_mech_batch(use_d, 0, np_dna, dna, hc, hc, 6, n_worlds=args.n_worlds, mute_ac=0, workers=args.workers)
                p_lphi = wilcoxon_p(r_norm["fits"], r_np["fits"])
                p_mute = wilcoxon_p(r_norm["fits"], r_mute["fits"])
                for x in (r_norm, r_mute, r_np):
                    x.pop("fits")
                mech_arm["S6_mech_and_mute"].append({
                    "seed": seed, "H": hc, "norm": r_norm, "muted": r_mute, "no_plast": r_np,
                    "delta_lphi": r_norm["fit_mean"] - r_np["fit_mean"], "p_lphi": p_lphi,
                    "delta_acoustic": r_norm["fit_mean"] - r_mute["fit_mean"], "p_mute": p_mute,
                })
                print(f"  [S6 {arm} s{seed} H={hc}] fit={r_norm['fit_mean']:+.2f} ΔL={r_norm['fit_mean']-r_np['fit_mean']:+.2f} (p={p_lphi}) | "
                      f"dAc={r_norm['fit_mean']-r_mute['fit_mean']:+.2f} | coop_sh={r_norm['coop_cracked_sum']}/{args.n_worlds} solo_sh={r_norm['solo_cracked_sum']}", flush=True)

                # Backward retention S1..S6
                ret = {}
                for rst in range(1, 7):
                    rr = run_mech_batch(use_d, 0, dna, dna, hc, hc, rst, n_worlds=64, workers=args.workers)
                    rr.pop("fits")
                    ret[f"S{rst}"] = rr["fit_mean"]
                mech_arm["S6_retention"].append({"seed": seed, "H": hc, "retention": ret})

        report["mechanistic"][arm] = mech_arm

        # 4. Zero-retrain muP brain-size scaling on S4 & S6 champions
        print(f"\n=== [3/4] Zero-Retrain muP Brain-Size Scaling ({arm}) ===", flush=True)
        w_res = {}
        for st_key, st_num in [("S4", 4), ("S6", 6)]:
            w_res[st_key] = {}
            for cfg_name, nm, nh in [("n48h0", 48, 0), ("n64h8", 64, 8), ("n128h8", 128, 8), ("n128h48", 128, 48), ("n256h8", 256, 8)]:
                vals = []
                for L in lineages:
                    if st_key not in L["stages"]:
                        continue
                    s_info = L["stages"][st_key]
                    hc, dna = s_info["H"], np.fromfile(os.path.join(args.run_dir, s_info["ckpt"]), dtype=np.float32)
                    r = run_mech_batch(use_d, 0, dna, dna, hc, hc, st_num, n_worlds=64, n_max=nm, n_hid=nh, workers=args.workers)
                    vals.append(r["fit_mean"])
                w_res[st_key][cfg_name] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
            print(f"  [{arm} {st_key}] " + " | ".join(f"{k}={v['mean']:+.2f}" for k, v in w_res[st_key].items()), flush=True)
        report["width_scaling"][arm] = w_res

    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[SAVED] Full v9.2 mechanistic & scaling audit -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
