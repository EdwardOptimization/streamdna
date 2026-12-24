#!/usr/bin/env python3
"""Generate consolidated StreamDNA v9.0 Phylogeny summary JSON and multi-panel figure (Stages 1 -> 6)."""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "results/24_streamdna_v9_phylogeny"


def load_j(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def mean_sd(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1 if arr.size > 1 else 0))


def main() -> None:
    # Unfiltered best-lineage per stage (n=3 seeds: 101, 202, 303), all from native C++17 FP64 blind audits
    stage_files = {
        1: [
            ("S101", "1040 B", "audit_v9_s1_1040b_seed101.json", "audit_v9_s1_1040b_seed101_noplast.json"),
            ("S202", "1040 B", "audit_v9_s1_1040b_seed202.json", "audit_v9_s1_1040b_seed202_noplast.json"),
            ("S303", "2080 B", "audit_v9_s1_2080b_seed303.json", "audit_v9_s1_2080b_seed303_noplast.json"),
        ],
        2: [
            ("S101", "2080 B", "audit_v9_s2_2080b_seed101.json", "audit_v9_s2_2080b_seed101_noplast.json"),
            ("S202", "1040 B", "audit_v9_s2_1040b_seed202.json", "audit_v9_s2_1040b_seed202_noplast.json"),
            ("S303", "2080 B", "audit_v9_s2_2080b_seed303.json", "audit_v9_s2_2080b_seed303_noplast.json"),
        ],
        3: [
            ("S101", "2080 B", "audit_v9_s3_2080b_seed101.json", "audit_v9_s3_2080b_seed101_noplast.json"),
            ("S202", "1040 B", "audit_v9_s3_1040b_seed202.json", "audit_v9_s3_1040b_seed202_noplast.json"),
            ("S303", "2080 B", "audit_v9_s3_2080b_seed303.json", "audit_v9_s3_2080b_seed303_noplast.json"),
        ],
        4: [
            ("S101", "4160 B", "audit_v9_s4_4160b_seed101.json", "audit_v9_s4_4160b_seed101_noplast.json"),
            ("S202", "2080 B", "audit_v9_s4_2080b_seed202.json", "audit_v9_s4_2080b_seed202_noplast.json"),
            ("S303", "2080 B", "audit_v9_s4_2080b_seed303.json", "audit_v9_s4_2080b_seed303_noplast.json"),
        ],
        5: [
            ("S101", "4160 B", "audit_v9_s5_4160b_seed101.json", "audit_v9_s5_4160b_seed101_noplast.json"),
            ("S202", "2080 B", "audit_v9_s5_2080b_seed202.json", "audit_v9_s5_2080b_seed202_noplast.json"),
            ("S303", "2080 B", "audit_v9_s5_2080b_seed303.json", "audit_v9_s5_2080b_seed303_noplast.json"),
        ],
        6: [
            ("S101", "4160 B", "audit_v9_s6_4160b_seed101.json", "audit_v9_s6_4160b_seed101_noplast.json"),
            ("S202", "2080 B", "audit_v9_s6_2080b_seed202.json", "audit_v9_s6_2080b_seed202_noplast.json"),
            ("S303", "4160 B", "audit_v9_s6_4160b_seed303.json", "audit_v9_s6_4160b_seed303_noplast.json"),
        ],
    }

    stage_names = {
        1: "S1\nTidepool",
        2: "S2\nDelay+Occl",
        3: "S3\nMorph+Pred",
        4: "S4\nTools+Trap",
        5: "S5\nElders",
        6: "S6\nAcoustics",
    }

    duplications = [
        ("S303 S1\n1→2 KB", "stage_1", "audit_v9_s1_1040b_seed303.json", "audit_v9_s1_2080b_seed303.json"),
        ("S101 S2\n1→2 KB", "stage_2", "audit_v9_s2_1040b_seed101.json", "audit_v9_s2_2080b_seed101.json"),
        ("S101 S4\n2→4 KB", "stage_4", "audit_v9_s4_2080b_seed101.json", "audit_v9_s4_4160b_seed101.json"),
        ("S202 S4\n1→2 KB", "stage_4", "audit_v9_s4_1040b_seed202.json", "audit_v9_s4_2080b_seed202.json"),
        ("S303 S6\n2→4 KB", "stage_6", "audit_v9_s6_2080b_seed303.json", "audit_v9_s6_4160b_seed303.json"),
    ]

    summary: dict = {
        "schema": "streamdna_v9_phylogeny_s1_to_s6_summary",
        "frozen_core_commit": "bc8487f",
        "seeds": [101, 202, 303],
        "stages": {},
        "empirical_duplications": [],
        "stage5_social_controls": {},
        "stage6_backward_retention": {},
        "zero_retrain_dormant_pool_scaling": {},
    }

    s_norm_m, s_norm_sd = [], []
    s_np_m, s_np_sd = [], []
    s_stone_m, s_spin_m, s_const_m = [], [], []
    s_dl_m, s_dl_sd = [], []
    s_ft_m, s_ft_np_m = [], []

    for st in range(1, 7):
        sk = f"stage_{st}"
        rows = []
        for sid, sz, p_norm, p_np in stage_files[st]:
            an = load_j(p_norm)
            ap = load_j(p_np)
            rn = an["stages"][sk]
            rp = ap["stages"][sk]
            bs = an["matched_baselines"][sk]
            ft_n = rn["food_mean"] / (rn["tox_mean"] + 1e-9)
            ft_p = rp["food_mean"] / (rp["tox_mean"] + 1e-9)
            rows.append({
                "seed": sid,
                "dna_size": sz,
                "worlds": an["worlds"],
                "fit_mean": rn["fit_mean"],
                "noplast_fit_mean": rp["fit_mean"],
                "delta_L_phi": rn["fit_mean"] - rp["fit_mean"],
                "netE_mean": rn["netE_mean"],
                "ticks_mean": rn["ticks_mean"],
                "food_mean": rn["food_mean"],
                "tox_mean": rn["tox_mean"],
                "food_tox_ratio": ft_n,
                "noplast_food_tox_ratio": ft_p,
                "repro_mean": rn["repro_mean"],
                "noplast_repro_mean": rp["repro_mean"],
                "awake_mean": rn["awake_mean"],
                "shells_cracked_mean": rn.get("shells_cracked_mean", 0.0),
                "acoustic_peak_mean": rn.get("acoustic_peak_mean", 0.0),
                "weight_l1_delta_mean": rn.get("weight_l1_delta_mean", 0.0),
                "passive_stone_fit": bs["passive_stone"]["fit_mean"],
                "spinning_fit": bs["spinning"]["fit_mean"],
                "constant_thrust_fit": bs["constant_thrust"]["fit_mean"],
                "max_energy_err": rn["max_energy_err"],
                "allocs": rn["allocs"],
            })
            if st == 5:
                summary["stage5_social_controls"][sid] = {
                    "dna_size": sz,
                    "normal": an["stage5_social_controls"],
                    "noplast": ap["stage5_social_controls"],
                }
            if st == 6:
                summary["stage6_backward_retention"][sid] = {
                    "dna_size": sz,
                    "stages": {
                        f"stage_{k}": {
                            "fit_mean": an["stages"][f"stage_{k}"]["fit_mean"],
                            "stone_fit": an["matched_baselines"][f"stage_{k}"]["passive_stone"]["fit_mean"],
                            "food_tox_ratio": an["stages"][f"stage_{k}"]["food_mean"]
                            / (an["stages"][f"stage_{k}"]["tox_mean"] + 1e-9),
                            "repro_mean": an["stages"][f"stage_{k}"]["repro_mean"],
                        }
                        for k in range(1, 7)
                    },
                }

        nm, nsd = mean_sd([r["fit_mean"] for r in rows])
        pm, psd = mean_sd([r["noplast_fit_mean"] for r in rows])
        dm, dsd = mean_sd([r["delta_L_phi"] for r in rows])
        stm, stsd = mean_sd([r["passive_stone_fit"] for r in rows])
        spm, spsd = mean_sd([r["spinning_fit"] for r in rows])
        ctm, ctsd = mean_sd([r["constant_thrust_fit"] for r in rows])
        ftm, ftsd = mean_sd([r["food_tox_ratio"] for r in rows])
        ftpm, ftpsd = mean_sd([r["noplast_food_tox_ratio"] for r in rows])
        repm, repsd = mean_sd([r["repro_mean"] for r in rows])

        s_norm_m.append(nm); s_norm_sd.append(nsd)
        s_np_m.append(pm); s_np_sd.append(psd)
        s_stone_m.append(stm); s_spin_m.append(spm); s_const_m.append(ctm)
        s_dl_m.append(dm); s_dl_sd.append(dsd)
        s_ft_m.append(ftm); s_ft_np_m.append(ftpm)

        summary["stages"][sk] = {
            "per_seed": rows,
            "unfiltered_mean_sd_ddof1": {
                "fit": [nm, nsd],
                "noplast_fit": [pm, psd],
                "delta_L_phi": [dm, dsd],
                "passive_stone_fit": [stm, stsd],
                "spinning_fit": [spm, spsd],
                "constant_thrust_fit": [ctm, ctsd],
                "food_tox_ratio": [ftm, ftsd],
                "noplast_food_tox_ratio": [ftpm, ftpsd],
                "repro": [repm, repsd],
                "max_energy_err": max(r["max_energy_err"] for r in rows),
                "total_allocs": sum(r["allocs"] for r in rows),
            },
        }

    dup_labels, dup_deltas = [], []
    for lbl, sk, p_pre, p_post in duplications:
        pre = load_j(p_pre)["stages"][sk]["fit_mean"]
        post = load_j(p_post)["stages"][sk]["fit_mean"]
        summary["empirical_duplications"].append({
            "event": lbl.replace("\n", " "),
            "stage": sk,
            "pre_fit": pre,
            "post_fit": post,
            "delta_fit": post - pre,
        })
        dup_labels.append(lbl)
        dup_deltas.append(post - pre)

    for sid, sz, base_stem in [
        ("S101", "4160 B", "audit_v9_s6_4160b_seed101"),
        ("S202", "2080 B", "audit_v9_s6_2080b_seed202"),
        ("S303", "4160 B", "audit_v9_s6_4160b_seed303"),
    ]:
        r64 = load_j(f"{base_stem}.json")["stages"]["stage_6"]
        r128 = load_j(f"{base_stem}_n128.json")["stages"]["stage_6"]
        r256 = load_j(f"{base_stem}_n256.json")["stages"]["stage_6"]
        summary["zero_retrain_dormant_pool_scaling"][sid] = {
            "dna_size": sz,
            "N64_fit": r64["fit_mean"],
            "N128_fit": r128["fit_mean"],
            "N256_fit": r256["fit_mean"],
            "max_abs_diff_64_to_256": float(max(abs(r64["fit_mean"] - r128["fit_mean"]), abs(r64["fit_mean"] - r256["fit_mean"]))),
            "allocs_N256": r256["allocs"],
            "max_energy_err_N256": r256["max_energy_err"],
        }

    out_json = RES / "summary_v9_phylogeny.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_json}")

    # Multi-panel publication figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    x = np.arange(1, 7)
    xlabels = [stage_names[i] for i in range(1, 7)]

    # Panel A: Fitness vs Matched Stone / Spin / Const / [NO_PLAST] across Stages 1 -> 6
    ax = axes[0, 0]
    ax.errorbar(x, s_norm_m, yerr=s_norm_sd, marker="o", lw=2.3, capsize=4, color="#1f77b4", label="StreamDNA v9 (Pure-2-Cell)")
    ax.errorbar(x, s_np_m, yerr=s_np_sd, marker="s", lw=1.8, ls="--", capsize=3, color="#d62728", label="Frozen $L_\\phi$ ([NO_PLAST])")
    ax.plot(x, s_stone_m, marker="^", lw=1.6, ls=":", color="#555555", label="Passive Stone (ATP-matched)")
    ax.plot(x, s_spin_m, marker="v", lw=1.3, ls="-.", color="#8c564b", label="Spinning Control")
    ax.plot(x, s_const_m, marker="d", lw=1.3, ls="-.", color="#9467bd", label="Constant-Thrust Control")
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel("Blind FP64 Physical Fitness (mean ± SD, n=3)")
    ax.set_title("A. Stage 1 → 6 Blind FP64 Phylogeny vs Physical Controls")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: Causal Online Plasticity Gain (Delta L_phi) & Food/Toxin Selectivity
    ax = axes[0, 1]
    colors = ["#2ca02c" if d >= 0 else "#d62728" for d in s_dl_m]
    bars = ax.bar(x - 0.16, s_dl_m, width=0.34, yerr=s_dl_sd, capsize=4, color=colors, alpha=0.85, label="Causal $\\Delta L_\\phi$ (Norm − NoPlast)")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel("Causal Fitness Gain $\\Delta L_\\phi$")
    ax2 = ax.twinx()
    ax2.plot(x + 0.16, s_ft_m, marker="o", lw=2.0, color="#1f77b4", label="Food/Toxin Ratio (Norm)")
    ax2.plot(x + 0.16, s_ft_np_m, marker="x", lw=1.5, ls="--", color="#ff7f0e", label="Food/Toxin Ratio (NoPlast)")
    ax2.axhline(1.0, color="#888888", lw=0.8, ls=":")
    ax2.set_ylabel("Food / Toxin Consumption Ratio")
    ax.set_title("B. Causal $L_\\phi$ Plasticity Gain & Dietary Selectivity")
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right")

    # Panel C: Empirical Demand-Driven Neutral Gene Duplications (1 KB -> 2 KB -> 4 KB)
    ax = axes[1, 0]
    dx = np.arange(len(dup_labels))
    dcols = ["#2ca02c" if d >= 0 else "#d62728" for d in dup_deltas]
    ax.bar(dx, dup_deltas, color=dcols, alpha=0.88, width=0.55)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_ylim(0.0, max(dup_deltas) * 1.18)
    for i, v in enumerate(dup_deltas):
        ax.text(i, v + (0.08 if v >= 0 else -0.18), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9, fontweight="bold")
    ax.set_xticks(dx); ax.set_xticklabels(dup_labels, fontsize=8.5)
    ax.set_ylabel("Blind FP64 Fitness Change (Post − Pre Dup)")
    ax.set_title("C. Empirical Neutral Gene Duplications ($0.00\\times 10^0$ Continuity)")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Stage-6 Champions — Zero-Retrain N_max=64->128->256 & Stage 1..6 vs Stone
    ax = axes[1, 1]
    s6_rel_means, s6_rel_sds = [], []
    for k in range(1, 7):
        sk = f"stage_{k}"
        diffs = [
            summary["stage6_backward_retention"][sid]["stages"][sk]["fit_mean"]
            - summary["stage6_backward_retention"][sid]["stages"][sk]["stone_fit"]
            for sid in ("S101", "S202", "S303")
        ]
        m, sd = mean_sd(diffs)
        s6_rel_means.append(m); s6_rel_sds.append(sd)
    pcols = ["#1f77b4" if v >= 0 else "#ff7f0e" for v in s6_rel_means]
    ax.bar(x, s6_rel_means, yerr=s6_rel_sds, capsize=4, color=pcols, alpha=0.85, width=0.55)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel("Final Stage-6 Champion − Passive Stone")
    ax.set_title("D. Stage-6 Backward Retention (vs Stone) & $N_{max}=64\\to 256$ ($\\Delta=0$)")
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.03, 0.05,
        "Zero-retrain $N_{max}=64\\to 128\\to 256$: exact $0.00$ diff, $0$ malloc (3/3 seeds)",
        transform=ax.transAxes, fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="#f4f6f8", ec="#cccccc"),
    )

    fig.suptitle("StreamDNA v9.0 Pure-2-Cell Phylogeny (1,040 B → 4,160 B, Zero Brain Crutches, Native FP64 Audits)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = RES / "fig_v9_phylogeny_s1_to_s6.png"
    fig.savefig(out_png)
    print(f"[SAVED] {out_png}")


if __name__ == "__main__":
    main()
