"""Generate publication-grade 4-panel Figure 8 for Stage-4 (Option-A Hierarchical Plasticity)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "08_stage4_hierarchical_plasticity"
MEDIA_DIR = ROOT / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)


def to_rgb_vis(img4: np.ndarray, vmax: float) -> np.ndarray:
    """Project 4D rotated pixels onto RGB for clean visual comparison across panels."""
    rgb = img4[:, :, :3] / (vmax + 1e-8)
    return np.clip(0.5 + 0.5 * rgb, 0.0, 1.0)


def main() -> None:
    data = json.loads((RES_DIR / "summary.json").read_text())
    arms = data["arms"]
    l1 = arms["L1_strokes"]
    l2 = arms["L2_parts"]
    l3 = arms["L3_full_td"]
    ntd = arms["ablation_no_td"]
    fl2 = arms["ablation_frozen_l2"]
    fw = arms["ablation_flat_wide_4x"]
    nca = arms["ablation_stage3b_frozen_nca"]
    np_ab = arms["ablation_no_plasticity"]

    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(14.8, 9.8), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.26, left=0.06, right=0.97, top=0.895, bottom=0.075)

    fig.suptitle(
        "Stage-4: Pure Bitter-Lesson Distributed Multi-Layer Online-Plastic Predictive Cortex (256 B DNA)",
        fontsize=13.0, fontweight="bold", y=0.965, color="#0f172a",
    )
    fig.text(
        0.5, 0.933,
        "50%/66% overlapping RFs (25→9→1) | Zero spatial weight sharing (Option A) | Zero weight transport | "
        "Zero mode switches | Zero backprop/NLMS | 3 seeds × 32 blind worlds (96 lives)",
        ha="center", fontsize=9.3, color="#334155",
    )

    # ---- Panel A: True Online Representation Depth Scaling (L = 1 -> 2 -> 3) ----
    axA = fig.add_subplot(gs[0, 0])
    xs = np.array([0, 1, 2])
    depth_arms = [l1, l2, l3]
    for key, lbl, col, mk, ls in [
        ("base",  "Base Retention (O0–O5)",        "#0284c7", "o", "-"),
        ("novel", "3-Shot Novel XOR Objects (O6–O7)", "#10b981", "s", "-"),
        ("qocc",  "25% Whole-Quadrant Occlusion",  "#f59e0b", "^", "--"),
    ]:
        ms = [100.0 * a[f"{key}_mean"] for a in depth_arms]
        ss = [100.0 * a[f"{key}_std"] for a in depth_arms]
        axA.errorbar(xs, ms, yerr=ss, fmt=ls + mk, color=col, lw=2.5, ms=7.5, capsize=4.5, label=lbl)
        for i, (m, s) in enumerate(zip(ms, ss)):
            if i == 0:
                if key == "base": off = 7.5
                elif key == "novel": off = 14.5
                else: off = -7.5
            elif i == 1:
                if key == "base": off = 5.5
                elif key == "novel": off = 5.5
                else: off = -7.5
            else:  # i == 2
                if key == "novel": off = 6.5
                elif key == "base": off = 1.8
                else: off = -8.5
            ha = "left" if (i == 2 and key == "base") else "center"
            dx = 0.06 if (i == 2 and key == "base") else 0.0
            axA.text(i + dx, m + off, f"{m:.1f}%", ha=ha, va="center", fontsize=8.8, fontweight="bold", color=col)

    axA.set_xticks(xs)
    axA.set_xticklabels(["L = 1\n(25 Overlapping Cols)", "L = 2\n(+9 Overlapping Cols)", "L = 3\n(+Global Distributed)"])
    axA.set_ylim(-2, 114)
    axA.set_ylabel("Blind FP64 Accuracy (%)")
    axA.set_title("A. Online Representation Depth Scaling (Same Frozen 256 B DNA)")
    axA.legend(loc="upper left", fontsize=8.3, framealpha=0.94)
    axA.grid(True, axis="y", ls=":", alpha=0.45)

    # ---- Panel B: Head-to-Head Causal Ablation Showdown ----
    axB = fig.add_subplot(gs[0, 1])
    ab_names = [
        "Stage-4 L=3\n(All Plastic\n+ Top-Down)",
        "No-TopDown\n(β_td ≡ 0)",
        "Frozen-L2\n(No Part\nPlasticity)",
        "Stage-3B\nFrozen NCA\n(L=12, 768 B)",
        "Flat Wide\nL=1 (4×)\n(96h global)",
        "No-Plasticity\n(All Frozen)",
    ]
    ab_arms = [l3, ntd, fl2, nca, fw, np_ab]
    xp = np.arange(len(ab_names))
    w = 0.27
    b_m = [100.0 * a["base_mean"] for a in ab_arms]
    n_m = [100.0 * a["novel_mean"] for a in ab_arms]
    q_m = [100.0 * a["qocc_mean"] for a in ab_arms]

    axB.bar(xp - w, b_m, width=w, color="#0284c7", edgecolor="#0f172a", lw=0.6, label="Base Retain")
    axB.bar(xp,     n_m, width=w, color="#10b981", edgecolor="#0f172a", lw=0.6, label="3-Shot Novel XOR")
    axB.bar(xp + w, q_m, width=w, color="#f59e0b", edgecolor="#0f172a", lw=0.6, label="25% Quad Occlusion")
    for i in range(len(ab_arms)):
        axB.text(xp[i], n_m[i] + 2.2, f"{n_m[i]:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

    axB.set_xticks(xp)
    axB.set_xticklabels(ab_names, fontsize=7.9)
    axB.set_ylim(0, 115)
    axB.set_ylabel("Blind FP64 Accuracy (%)")
    axB.set_title("B. Head-to-Head vs Stage-3B Frozen NCA & Causal Ablations")
    axB.legend(loc="upper right", fontsize=8.0, framealpha=0.94, ncol=3)
    axB.grid(True, axis="y", ls=":", alpha=0.45)

    # ---- Panel C: Black-Box Mechanistic Selectivity Heatmap + Top-Down Occlusion R^2 ----
    sub_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.35)
    axC1 = fig.add_subplot(sub_c[0, 0])
    pm = 100.0 * np.array(l3["probe_matrix_3x3_mean"])
    im = axC1.imshow(pm, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for r in range(3):
        for c in range(3):
            col = "white" if pm[r, c] > 58 else "#0f172a"
            axC1.text(c, r, f"{pm[r, c]:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color=col)
    axC1.set_xticks([0, 1, 2])
    axC1.set_xticklabels(["Stroke S\n(L1 target)", "XOR-Part P\n(L2 target)", "XOR-Obj O\n(L3 target)"], fontsize=8.4)
    axC1.set_yticks([0, 1, 2])
    axC1.set_yticklabels(["L1 (25 cols)", "L2 (9 cols)", "L3 (global)"], fontsize=8.5)
    axC1.set_title("C1. Emergent Layer Selectivity")

    axC2 = fig.add_subplot(sub_c[0, 1])
    r2_vals = [l3["r2_mean"], ntd["r2_mean"], fl2["r2_mean"]]
    r2_errs = [l3["r2_std"], ntd["r2_std"], fl2["r2_std"]]
    r2_cols = ["#10b981", "#94a3b8", "#f97316"]
    axC2.bar([0, 1, 2], r2_vals, yerr=r2_errs, capsize=4, width=0.58, color=r2_cols, edgecolor="#0f172a", lw=0.7)
    axC2.axhline(0.0, color="#334155", lw=1.0)
    for i, (v, e) in enumerate(zip(r2_vals, r2_errs)):
        axC2.text(i, max(v, 0.0) + e + 0.04, f"{v:+.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axC2.set_xticks([0, 1, 2])
    axC2.set_xticklabels(["Stage-4\n(TD=On)", "No-TD\n(β=0)", "Frozen\nL2"], fontsize=8.3)
    axC2.set_ylim(-0.15, 1.05)
    axC2.set_ylabel("Occluded 6×6 Quadrant R²")
    axC2.set_title("C2. Top-Down Pixel Completion")
    axC2.grid(True, axis="y", ls=":", alpha=0.4)

    # ---- Panel D: Visual 25% Whole-Quadrant Occlusion Completion Triptych ----
    axD = fig.add_subplot(gs[1, 1])
    sc_path = RES_DIR / "occlusion_showcase.npy"
    if sc_path.exists():
        sc = np.load(sc_path)  # [clean, occ_in, no_td_rec, td_rec], each (12, 12, 4)
        vmax = float(np.percentile(np.abs(sc[0]), 98))
        order = [
            (sc[1], "1. 25% Blanked Input\n(6×6 quad missing)"),
            (sc[2], "2. No-TopDown Rec\n(missing stays blank)"),
            (sc[3], "3. Stage-4 Top-Down\n(L3→L2→L1 completes!)"),
            (sc[0], "4. Ground Truth Clean\n(unseen rotated 4D)"),
        ]
        pad = np.ones((12, 2, 3))
        tiles = []
        for idx, (arr, _) in enumerate(order):
            tiles.append(to_rgb_vis(arr, vmax))
            if idx < 3:
                tiles.append(pad)
        strip = np.concatenate(tiles, axis=1)
        axD.imshow(strip, interpolation="nearest")
        axD.set_xticks([])
        axD.set_yticks([])
        for sp in axD.spines.values():
            sp.set_visible(False)
        centers = [6, 20, 34, 48]
        for cx, (_, cap) in zip(centers, order):
            axD.text(cx, 13.3, cap, ha="center", va="top", fontsize=7.9, fontweight="bold", color="#0f172a")
        axD.set_ylim(17.0, -0.5)
        axD.set_title("D. Zero-Weight-Transport Top-Down Completion of Missing 6×6 Quadrant")
    else:
        axD.text(0.5, 0.5, "Showcase not captured", ha="center", va="center")

    out_path = MEDIA_DIR / "fig8_stage4_hierarchical_plasticity.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
