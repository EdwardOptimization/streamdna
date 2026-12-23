"""Generate publication-grade 4-panel Figure 6 (media/fig6_stage3b_depth_scaling.png) for Stage-3B."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "06_stage3b_depth_scaling"
OUT_PNG = ROOT / "media" / "fig6_stage3b_depth_scaling.png"


def main() -> int:
    s = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    depths = s["depths_tested_zero_retrain"]
    sds = [str(x) for x in s["evo_seeds"]]
    mf, mn = s["mean_full"], s["mean_nores"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Zero-Retrain Depth Scaling Law (Seen d=3..6 + UNSEEN Long d=8..11!)
    ax = axes[0, 0]
    y_seen = [100.0 * mf[str(L)]["acc_seen"] for L in depths]
    e_seen = [100.0 * float(np.std([s["seeds_full"][sd][str(L)]["acc_seen"] for sd in sds])) for L in depths]
    y_long = [100.0 * mf[str(L)]["acc_long"] for L in depths]
    e_long = [100.0 * float(np.std([s["seeds_full"][sd][str(L)]["acc_long"] for sd in sds])) for L in depths]
    y_n_long = [100.0 * mn[str(L)]["acc_long"] for L in depths]

    ax.errorbar(depths, y_seen, yerr=e_seen, fmt="o-", capsize=3, linewidth=2.4, markersize=7,
                color="#0f766e", label="StreamBlock2D Seen (d=3..6)")
    ax.errorbar(depths, y_long, yerr=e_long, fmt="s-", capsize=3, linewidth=2.4, markersize=7,
                color="#0284c7", label="StreamBlock2D UNSEEN Long (d=8..11)")
    ax.plot(depths, y_n_long, "^--", linewidth=1.8, markersize=6, color="#64748b",
            label="Ablation: No-Residual (UNSEEN Long)")
    ax.axhline(100.0 * s["mean_flat_global_l1"]["acc_long"], color="#e11d48", linestyle=":", linewidth=1.8,
               label=f"Ablation: Flat Global L=1 (512h) ({100*s['mean_flat_global_l1']['acc_long']:.1f}%)")
    ax.axvline(6, color="#d97706", linestyle="--", alpha=0.65, linewidth=1.2)
    ax.text(6.2, 98.5, "Evolved at L=5,6 only\n→ L=8, 12 zero-retrain!", fontsize=8.0, color="#b45309", fontweight="bold", va="top")
    ax.set_xticks(depths)
    ax.set_ylim(44, 106)
    ax.set_xlabel("Stacked Identical StreamBlock2D Layers  L  [Frozen 768 B DNA]")
    ax.set_ylabel("Blind FP64 Accuracy (%)  [3 seeds × 32 worlds]")
    ax.set_title("A. Backprop-Free Depth Scaling Law (Zero Retraining!)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel B: Few-Shot Sample Efficiency Scaling with Depth (4-shot vs 16-shot)
    ax = axes[0, 1]
    y_4s = [100.0 * mf[str(L)]["acc_4shot"] for L in depths]
    e_4s = [100.0 * float(np.std([s["seeds_full"][sd][str(L)]["acc_4shot"] for sd in sds])) for L in depths]
    y_n4 = [100.0 * mn[str(L)]["acc_4shot"] for L in depths]
    ax.errorbar(depths, y_4s, yerr=e_4s, fmt="D-", capsize=3, linewidth=2.4, markersize=7,
                color="#7c3aed", label="StreamBlock2D 4-Shot (ONLY 2 pos + 2 neg!)")
    ax.plot(depths, y_seen, "o--", linewidth=1.8, markersize=6, color="#0f766e", alpha=0.75,
            label="StreamBlock2D 16-Shot")
    ax.plot(depths, y_n4, "^:", linewidth=1.8, markersize=6, color="#64748b",
            label="Ablation: No-Residual 4-Shot")
    ax.axhline(50.0, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax.set_xticks(depths)
    ax.set_ylim(44, 106)
    ax.set_xlabel("Stacked Identical StreamBlock2D Layers  L  [Frozen 768 B DNA]")
    ax.set_ylabel("4-Shot Blind Accuracy (%)")
    ax.set_title("B. Few-Shot Sample Efficiency Improves with Depth L")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel C: Head-to-Head Ablation Suite at L = 12 (UNSEEN Long Paths d=8..11)
    ax = axes[1, 0]
    labels = ["StreamBlock2D\n(L=12, 768 B)", "No-Residual\n(L=12)", "Flat Global L=1\n(4× wider, 512h)",
              "No-Plasticity\n(Frozen W_sens)", "Random Stack\n(Untrained L=12)"]
    vals_s = [
        100.0 * mf["12"]["acc_seen"],
        100.0 * mn["12"]["acc_seen"],
        100.0 * s["mean_flat_global_l1"]["acc_seen"],
        100.0 * s["mean_no_plasticity_l12"]["acc_seen"],
        100.0 * s["mean_random_stack_l12"]["acc_seen"],
    ]
    vals_l = [
        100.0 * mf["12"]["acc_long"],
        100.0 * mn["12"]["acc_long"],
        100.0 * s["mean_flat_global_l1"]["acc_long"],
        100.0 * s["mean_no_plasticity_l12"]["acc_long"],
        100.0 * s["mean_random_stack_l12"]["acc_long"],
    ]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, vals_s, w, label="Seen Lengths (d=3..6)", color="#0f766e", edgecolor="#134e4a", linewidth=0.7)
    b2 = ax.bar(x + w / 2, vals_l, w, label="UNSEEN Long (d=8..11)", color="#0284c7", edgecolor="#0c4a6e", linewidth=0.7)
    ax.axhline(50.0, color="#94a3b8", linestyle="--", linewidth=0.9)
    for bars, col in [(b1, "#0f766e"), (b2, "#0369a1")]:
        for rect in bars:
            v = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(35, 114)
    ax.set_ylabel("Blind FP64 Accuracy (%)")
    ax.set_title("C. Causal Ablation Breakdown on Raw 12×12×4 Pixels")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel D: Per-Seed Reproducibility Across All 3 Independent Evo Seeds (UNSEEN Long Paths d=8..11)
    ax = axes[1, 1]
    colors = ["#0f766e", "#0284c7", "#d97706"]
    for sd, col in zip(sds, colors):
        yl = [100.0 * s["seeds_full"][sd][str(L)]["acc_long"] for L in depths]
        ax.plot(depths, yl, "o-", linewidth=2.2, markersize=6.5, color=col, label=f"Evo Seed {sd} (UNSEEN d=8..11)")
    ax.axhline(50.0, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax.axvline(6, color="#64748b", linestyle=":", linewidth=1.2)
    ax.set_xticks(depths)
    ax.set_ylim(44, 106)
    ax.set_xlabel("Stacked Identical StreamBlock2D Layers  L  [Frozen 768 B DNA]")
    ax.set_ylabel("UNSEEN Long-Path Accuracy (%)")
    ax.set_title("D. Per-Seed Zero-Retrain Extrapolation (2/3 Reach >92%)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    fig.suptitle("StreamDNA Stage-3B: Backprop-Free Depth Scaling Law on Raw Noisy/Occluded Pixels (Frozen 768 B DNA)",
                 fontsize=12.6, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    print(f"[DONE] Saved {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
