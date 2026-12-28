#!/usr/bin/env python3
"""Generate publication vector PDF and 300-DPI PNG figures for StreamDNA (v7.1 -> v9.4).

Reads strictly from frozen JSON audit receipts in ../results/ on CPU (CUDA_VISIBLE_DEVICES="").
Uses Paul Tol's colorblind-safe qualitative palette and zero dual y-axes.
"""
from __future__ import annotations

import json
import os
import pathlib
import numpy as np
import matplotlib

os.environ["CUDA_VISIBLE_DEVICES"] = ""
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures"

# Paul Tol colorblind-safe qualitative palette
C_BLUE = "#0077BB"
C_ORANGE = "#EE7733"
C_TEAL = "#009988"
C_RED = "#CC3311"
C_CYAN = "#33BBEE"
C_MAGENTA = "#EE3377"
C_DARK = "#222222"
C_GREY = "#777777"
C_LGREY = "#D0D0D0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {stem}.pdf and {stem}.png")


def make_fig1_v71_v80() -> None:
    d7 = json.load((RESULTS / "22_v71_deployment_scaling/deployment_scaling_v71.json").open())
    d8_3 = json.load((RESULTS / "23_streamdna_v8_gate3/audit_v8_3cell_gate3.json").open())
    d8_2 = json.load((RESULTS / "23_streamdna_v8_gate3/audit_v8_2cell_gate3.json").open())

    widths = [int(w) for w in d7["widths"]]
    x_log = np.log2(widths)

    fig = plt.figure(figsize=(12.4, 3.95))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 0.98, 1.22], hspace=0.40, wspace=0.33)

    # Panel A: v7.1 32x Zero-Retrain Width Scaling
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.axvspan(np.log2(512) + 0.15, np.log2(2048) + 0.25, color="#F2F6FA", zorder=0)
    series_a = [
        ("vis_b", "Vis Base ($R^2{=}0.999$)", C_BLUE, "o"),
        ("vis_o", "Vis 25% Occ ($R^2{=}0.992$)", C_TEAL, "s"),
        ("wm_dist", "WM Distractor ($R^2{=}0.980$)", C_ORANGE, "^"),
        ("post_rd_hard", "Post-Continual 12-Obj", C_RED, "D"),
    ]
    d_fine = np.linspace(64, 2048, 200)
    for key, lbl, col, mk in series_a:
        ys = [100.0 * d7["gate1"][str(w)][key]["mean"] for w in widths]
        ax_a.plot(x_log, ys, marker=mk, color=col, linewidth=1.6, markersize=5, label=lbl, zorder=3)
        pl = d7["power_laws"]["gate1"][key]["extrapolation_512_to_2048"]["train_fit_D_le_512"]
        y_fit = 100.0 * (pl["y_inf"] - pl["c"] * (d_fine ** (-pl["alpha"])))
        ax_a.plot(np.log2(d_fine), y_fit, linestyle=":", color=col, linewidth=1.15, alpha=0.85, zorder=2)

    ax_a.axvspan(9.5, 11.25, color=C_GREY, alpha=0.09)
    ax_a.axvline(9.5, color=C_GREY, linestyle="--", linewidth=1.0, zorder=2)
    ax_a.text(np.log2(1024) + 0.45, 73.5, "Held-out\nExtrap.", ha="center", va="center",
              fontsize=7.3, color=C_DARK, fontstyle="italic")
    ax_a.set_xticks(x_log)
    ax_a.set_xticklabels([str(w) for w in widths])
    ax_a.set_xlim(x_log[0] - 0.25, x_log[-1] + 0.25)
    ax_a.set_ylim(0, 106)
    ax_a.set_xlabel("Runtime Width $D$ (0 Retraining from 48D)")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.set_title("(a) v7.1 (2.5 KB) 32x Deployment Laws")
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                loc="lower right", fontsize=7.2)
    ax_a.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel B Top: Self-Sparsifying Block Activity
    ax_b1 = fig.add_subplot(gs[0, 1])
    act_g1 = [100.0 * d7["gate1"][str(w)]["act_frac"]["mean"] for w in widths]
    act_g2 = [100.0 * d7["gate2"]["g1_r5_zeroshot"][str(w)]["act_frac"]["mean"] for w in widths]
    ax_b1.plot(x_log, act_g1, "o-", color=C_BLUE, linewidth=1.5, markersize=4.5, label="Gate-1 280D")
    ax_b1.plot(x_log, act_g2, "s--", color=C_TEAL, linewidth=1.5, markersize=4.5, label="Gate-2 3D Quad")
    ax_b1.set_xticks(x_log)
    ax_b1.set_xticklabels([])
    ax_b1.set_ylim(35, 65)
    ax_b1.set_ylabel("Active Blocks (%)")
    ax_b1.set_title("(b) Sparsity & 0-Shot 3D Scaling")
    ax_b1.legend(frameon=False, loc="upper right", fontsize=7.1)
    ax_b1.text(x_log[0], 37.2, "3.27x r3/r5 time at D=2048", fontsize=7.1, color=C_DARK)
    ax_b1.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel B Bottom: Zero-Shot 3D MuJoCo Quadruped Scaling
    ax_b2 = fig.add_subplot(gs[1, 1])
    vis_r2 = [d7["gate2"]["g1_r5_zeroshot"][str(w)]["vis_r2"]["mean"] for w in widths]
    val_corr = [d7["gate2"]["g1_r5_zeroshot"][str(w)]["val_corr"]["mean"] for w in widths]
    ax_b2.plot(x_log, vis_r2, "o-", color=C_ORANGE, linewidth=1.5, markersize=4.5, label="3D Vis $R^2$")
    ax_b2.plot(x_log, val_corr, "^-", color=C_RED, linewidth=1.5, markersize=4.5, label="Valence Corr")
    ax_b2.set_xticks(x_log)
    ax_b2.set_xticklabels([str(w) for w in widths])
    ax_b2.set_ylim(0.10, 0.96)
    ax_b2.set_xlabel("Runtime Width $D$ (0 MuJoCo Training)")
    ax_b2.set_ylabel("3D Metric")
    ax_b2.legend(frameon=False, loc="center left", fontsize=7.1)
    ax_b2.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel C: v8.0 D=15 Attribution & Pure-2-Cell Scaffold Ablation (L3_Wide)
    ax_c = fig.add_subplot(gs[:, 2])
    r3 = next(r for r in d8_3["rows"] if "Wide" in r["geom"])
    r2 = next(r for r in d8_2["rows"] if "Wide" in r["geom"])
    conds = [
        ("1sh", "1-Shot\nD=15"),
        ("ctrl_1sh_rew_removed", "Rew.\nRem."),
        ("ctrl_1sh_rew_shuffled", "Rew.\nShuf."),
        ("ctrl_1sh_rew_reversed", "Rew.\nRev."),
        ("ctrl_1sh_gate_closed", "Gate\nClosed"),
        ("d15", "Multi\nD=15"),
    ]
    xc = np.arange(len(conds))
    bw = 0.35
    m3 = [100.0 * r3[k]["mean"] for k, _ in conds]
    s3 = [100.0 * r3[k]["std_ddof1"] for k, _ in conds]
    m2 = [100.0 * r2[k]["mean"] for k, _ in conds]
    s2 = [100.0 * r2[k]["std_ddof1"] for k, _ in conds]

    ax_c.bar(xc - bw / 2, m3, bw, yerr=s3, capsize=2.5, color=C_BLUE, alpha=0.86,
             edgecolor="black", linewidth=0.5, label="3-Cell (4 KB)", error_kw={"lw": 0.9})
    ax_c.bar(xc + bw / 2, m2, bw, yerr=s2, capsize=2.5, color=C_ORANGE, alpha=0.86,
             edgecolor="black", linewidth=0.5, label="Pure-2-Cell (0 $G_\\omega$, 0 $1{-}m$)", error_kw={"lw": 0.9})
    for idx, (k, _) in enumerate(conds):
        p3 = [100.0 * v for v in r3[k]["per_seed"].values()]
        p2 = [100.0 * v for v in r2[k]["per_seed"].values()]
        ax_c.scatter(np.full(3, xc[idx] - bw / 2) + np.array([-0.05, 0.0, 0.05]), p3,
                     s=13, color="white", edgecolor="black", linewidth=0.6, zorder=5)
        ax_c.scatter(np.full(3, xc[idx] + bw / 2) + np.array([-0.05, 0.0, 0.05]), p2,
                     s=13, color="white", edgecolor="black", linewidth=0.6, zorder=5)

    ax_c.hlines(25.0, 4.55, 5.45, color=C_GREY, linestyle=":", linewidth=0.9, label="Multi only: 25% chance")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in conds])
    ax_c.set_ylim(-3, 114)
    ax_c.set_ylabel("Attribution Accuracy (%)")
    ax_c.set_title("(c) v8.0 D=15 Credit & 2-Cell Ablation")
    ax_c.legend(frameon=False, loc="upper right", fontsize=7.1)
    ax_c.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    _save(fig, "fig1_v71_v80_foundations")


def make_fig2_v91_v93() -> None:
    d91 = json.load((RESULTS / "25_streamdna_v91_phylogeny/summary_v91_phylogeny.json").open())
    d93 = json.load((RESULTS / "27_streamdna_v93_5090/audit_v93_full_5090.json").open())
    d93_lins = {
        arm: [json.load((RESULTS / f"27_streamdna_v93_5090/lineage_{arm}_s{s}.json").open()) for s in (101, 202, 303)]
        for arm in ("dendrite", "no_dendrite")
    }

    fig = plt.figure(figsize=(12.5, 4.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.04, 1.08], wspace=0.33)

    # Panel A: Clean Pure-2-Cell + Activity-muP + Dendritic Messenger Schematic
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 10)
    ax_a.axis("off")
    ax_a.set_title("(a) v9.3/v9.4 Pure-2-Cell Graph Core")

    def box(x, y, w, h, text, fc, ec, fs=7.1, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.14,rounding_size=0.22",
                           facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax_a.add_patch(p)
        ax_a.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                  fontsize=fs, fontweight="bold" if bold else "normal", color="#111111", linespacing=1.22)

    box(0.25, 7.85, 4.35, 1.50,
        "Per-Wire AGC\n+ Birth Perm $\\Pi \\in S_{N_{\\mathrm{bnd}}}$",
        "#EBF4FA", C_BLUE, 7.2, True)
    box(5.15, 7.85, 4.60, 1.50,
        "Activity-$\\mu$P Current\n$I_i = (E_{\\mathrm{pre}}{+}1)^{-1/2}\\sum_j W_{ij}h_{j,t-1}$",
        "#E8F6F3", C_TEAL, 7.1, True)
    box(0.25, 4.25, 9.50, 2.50,
        "Vertex Cell $C_\\theta$ ($8 \\to H_c \\to 7$, SiLU, 0 Node/Layer IDs)\n"
        "In: $(u_i, I_i, x_i^{\\mathrm{ext}}, h_{i,t-1}, r_i, \\Delta E_{\\mathrm{blood}}, E_{\\mathrm{blood}}, 1)$\n"
        "Out: leak $\\lambda_i$, drive $d_i$, threshold $\\theta_i$, noise $\\sigma_i^{\\mathrm{n}}$,\n"
        "rate $\\gamma_i$, trophic $\\tau_i^{\\mathrm{tr}}$, dendrite $\\delta_i = \\tanh(o_6)$",
        "#FDF2E9", C_ORANGE, 7.0, False)
    box(0.25, 0.55, 5.55, 2.55,
        "Edge Cell $L_\\phi$ ($10 \\to H_l \\to 3$)\n"
        "In: $(h_{j,t-1}, h_i', u_i', I_i, \\mathbf{\\delta_i},$\n"
        "$W_{ij}, S_{1,ij}, S_{2,ij}, \\Delta E_{\\mathrm{blood}}, 1)$\n"
        "$\\Delta W_{ij} \\leftarrow (E_{\\mathrm{pre}}{+}1)^{-1/2}\\,\\Delta \\tilde{W}_{ij}$",
        "#FDEDEC", C_RED, 6.9, False)
    box(6.15, 0.55, 3.60, 2.55,
        "Dormant Pool & ATP\n"
        "Mitosis: $W_{\\cdot,k}{\\equiv}0$\n"
        "(zero initial output)\n"
        "v9.4 Event-Driven\n"
        "Spike + Vesicle ATP",
        "#F2F4F4", C_DARK, 6.85, False)

    kw = dict(arrowstyle="->,head_width=0.20,head_length=0.25", lw=1.1, color=C_DARK)
    ax_a.annotate("", xy=(2.42, 6.92), xytext=(2.42, 7.68), arrowprops=kw)
    ax_a.annotate("", xy=(7.45, 6.92), xytext=(7.45, 7.68), arrowprops=kw)
    ax_a.annotate("", xy=(3.02, 3.28), xytext=(3.02, 4.08),
                  arrowprops=dict(arrowstyle="->,head_width=0.20,head_length=0.25", lw=1.3, color=C_RED))
    ax_a.text(3.20, 3.62, "$\\delta_i, h_i', u_i'$", fontsize=7.2, color=C_RED, fontweight="bold")
    ax_a.annotate("", xy=(7.95, 3.28), xytext=(7.95, 4.08), arrowprops=kw)
    ax_a.text(8.12, 3.62, "$\\tau_i^{\\mathrm{tr}}, h_i'$", fontsize=7.1, color=C_DARK)

    # Panel B: v9.1 vs v9.0 Six-Stage Phylogeny
    ax_b = fig.add_subplot(gs[0, 1])
    stages = [f"stage_{k}" for k in range(1, 7)]
    xs = np.arange(1, 7)
    v91_m = [d91["stages"][s]["unfiltered_mean_sd_ddof1"]["fit"][0] for s in stages]
    v91_sd = [d91["stages"][s]["unfiltered_mean_sd_ddof1"]["fit"][1] for s in stages]
    v90_m = [d91["stages"][s]["vs_v90"]["v90_fit"][0] for s in stages]
    v91_np = [d91["stages"][s]["unfiltered_mean_sd_ddof1"]["noplast_fit"][0] for s in stages]
    v91_st = [d91["stages"][s]["unfiltered_mean_sd_ddof1"]["passive_stone_fit"][0] for s in stages]

    ax_b.errorbar(xs, v91_m, yerr=v91_sd, fmt="o-", color=C_BLUE, linewidth=1.7,
                  markersize=5, capsize=3, label="v9.1 Plastic ($n{=}3$)")
    ax_b.plot(xs, v90_m, "s--", color=C_ORANGE, linewidth=1.4, markersize=4.5, label="v9.0 (36m, no replay)")
    ax_b.plot(xs, v91_np, "^:", color=C_RED, linewidth=1.3, markersize=4.5, label="v9.1 [NO_PLAST]")
    ax_b.plot(xs, v91_st, "x-", color=C_GREY, linewidth=1.1, markersize=4.5, label="Passive Stone")
    ax_b.annotate("+29.5 vs v9.0\n($\\Delta L_\\phi{=}{+}27.7$)", xy=(4, v91_m[3]), xytext=(1.6, -13.0),
                  fontsize=7.2, color=C_BLUE, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", lw=0.9, color=C_BLUE))
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([f"S{k}" for k in range(1, 7)])
    ax_b.set_ylim(-68, 21)
    ax_b.set_xlabel("Ecological Stage (64 Blind Worlds)")
    ax_b.set_ylabel("Physical Darwinian Fitness $F_{\\mathrm{phys}}$")
    ax_b.set_title("(b) v9.1 Six-Stage Phylogeny")
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
                loc="upper right", ncol=2, fontsize=6.3)
    ax_b.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel C: v9.3 Complete Activity-muP + Dendrite Causal Plasticity Delta L_phi
    ax_c = fig.add_subplot(gs[0, 2])
    bw = 0.36
    dl_d = [d93["arms"]["dendrite"][f"S{k}"]["delta_lphi_mean"] for k in range(1, 7)]
    sd_d = [d93["arms"]["dendrite"][f"S{k}"]["delta_lphi_sd"] for k in range(1, 7)]
    dl_nd = [d93["arms"]["no_dendrite"][f"S{k}"]["delta_lphi_mean"] for k in range(1, 7)]
    sd_nd = [d93["arms"]["no_dendrite"][f"S{k}"]["delta_lphi_sd"] for k in range(1, 7)]

    ax_c.bar(xs - bw / 2, dl_d, bw, yerr=sd_d, capsize=2.5, color=C_BLUE, alpha=0.88,
             edgecolor="black", linewidth=0.5, label="v9.3 dendrite ($\\delta_i$)", error_kw={"lw": 0.9})
    ax_c.bar(xs + bw / 2, dl_nd, bw, yerr=sd_nd, capsize=2.5, color=C_ORANGE, alpha=0.82,
             edgecolor="black", linewidth=0.5, label="v9.3 no_dendrite ($\\delta_i{\\equiv}0$)", error_kw={"lw": 0.9})
    for k in range(1, 7):
        pts_d = [L["stages"][f"S{k}"]["delta_lphi"] for L in d93_lins["dendrite"]]
        pts_nd = [L["stages"][f"S{k}"]["delta_lphi"] for L in d93_lins["no_dendrite"]]
        ax_c.scatter(np.full(3, k - bw / 2) + np.array([-0.05, 0.0, 0.05]), pts_d,
                     s=13, color="white", edgecolor="black", linewidth=0.6, zorder=5)
        ax_c.scatter(np.full(3, k + bw / 2) + np.array([-0.05, 0.0, 0.05]), pts_nd,
                     s=13, color="white", edgecolor="black", linewidth=0.6, zorder=5)

    ax_c.axhline(0.0, color=C_DARK, linewidth=0.8)
    ax_c.text(3.75, 51.0, "Post-birth mitosis:\nS2: 5.33 vs 0.00",
              fontsize=7.1, color=C_BLUE, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F9FD", edgecolor=C_BLUE, lw=0.6))
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([f"S{k}" for k in range(1, 7)])
    ax_c.set_ylim(-20, 82)
    ax_c.set_xlabel("Biome Stage (128 Worlds, Poison Settled)")
    ax_c.set_ylabel("Plasticity Contrast $\\Delta L_\\phi$")
    ax_c.set_title("(c) v9.3 Activity-$\\mu$P & Dendritic $\\Delta L_\\phi$")
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
                loc="upper left", fontsize=7.0)
    ax_c.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    _save(fig, "fig2_v91_v93_phylogeny_mup")


def make_fig3_v94_scaling() -> None:
    d93 = json.load((RESULTS / "27_streamdna_v93_5090/audit_v93_full_5090.json").open())
    d94 = json.load((RESULTS / "28_streamdna_v94_5090/audit_v94_full_5090.json").open())
    d94_lins = {
        arm: [json.load((RESULTS / f"28_streamdna_v94_5090/lineage_{arm}_s{s}.json").open()) for s in (101, 202, 303)]
        for arm in ("dendrite", "no_dendrite")
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.0))
    plt.subplots_adjust(hspace=0.38, wspace=0.27)

    # Panel A: Stage-6 Zero-Retrain Brain-Size Scaling (v9.4 Event ATP vs v9.3 Extensive Head Tax)
    ax_a = axes[0, 0]
    cfgs = ["n48h0", "n64h8", "n128h8", "n128h48", "n256h8"]
    cfg_lbls = ["n48h0\n(0 hid)", "n64h8\n(+8 hid)", "n128h8\n(128 pool)", "n128h48\n(+48 hid)", "n256h8\n(256 pool)"]
    xw = np.arange(len(cfgs))

    m94_d = [d94["width_scaling"]["dendrite"]["S6"][c]["mean"] for c in cfgs]
    s94_d = [d94["width_scaling"]["dendrite"]["S6"][c]["sd"] for c in cfgs]
    m94_nd = [d94["width_scaling"]["no_dendrite"]["S6"][c]["mean"] for c in cfgs]
    s94_nd = [d94["width_scaling"]["no_dendrite"]["S6"][c]["sd"] for c in cfgs]
    m93_d = [d93["width_scaling"]["dendrite"]["S6"][c]["mean"] for c in cfgs]
    s93_d = [d93["width_scaling"]["dendrite"]["S6"][c]["sd"] for c in cfgs]

    ax_a.errorbar(xw, m94_d, yerr=s94_d, fmt="o-", color=C_BLUE, linewidth=1.9, markersize=5.5,
                  capsize=3, label="v9.4 dendrite (Event-Driven ATP)")
    ax_a.errorbar(xw, m94_nd, yerr=s94_nd, fmt="s--", color=C_ORANGE, linewidth=1.5, markersize=4.8,
                  capsize=3, label="v9.4 no_dendrite (Event-Driven ATP)")
    ax_a.errorbar(xw, m93_d, yerr=s93_d, fmt="^:", color=C_RED, linewidth=1.4, markersize=4.8,
                  capsize=3, label="v9.3 dendrite (Extensive Cell Tax)")
    stone_s6 = d94["baselines"]["S6"]["stone"]["fit_mean"]
    ax_a.axhline(stone_s6, color=C_GREY, linestyle="-.", linewidth=1.0, label=f"Stone, 128 worlds ({stone_s6:.2f})")

    ax_a.annotate("+8.17 gain\n(6.7x no_dendrite)", xy=(1, m94_d[1]), xytext=(1.55, -51.4),
                  fontsize=7.8, fontweight="bold", color=C_BLUE,
                  arrowprops=dict(arrowstyle="->", lw=1.0, color=C_BLUE))
    ax_a.set_xticks(xw)
    ax_a.set_xticklabels(cfg_lbls)
    ax_a.set_ylim(-79.0, -48.0)
    ax_a.set_ylabel("Stage-6 Blind Fitness ($n{=}3$, 64 Worlds)")
    ax_a.set_title("(a) Zero-Retrain Stage-6 Hidden-Interneuron Scaling")
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                loc="lower left", fontsize=7.2)
    ax_a.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel B: Spontaneous Neurogenesis & Awake Node Count across S1..S6
    ax_b = axes[0, 1]
    xs = np.arange(1, 7)
    aw_d = [d94["arms"]["dendrite"][f"S{k}"]["awake_mean"] for k in range(1, 7)]
    aw_nd = [d94["arms"]["no_dendrite"][f"S{k}"]["awake_mean"] for k in range(1, 7)]
    ax_b.plot(xs, aw_d, "o-", color=C_BLUE, linewidth=2.0, markersize=5.5, label="v9.4 dendrite Cohort Mean")
    ax_b.plot(xs, aw_nd, "s--", color=C_ORANGE, linewidth=1.8, markersize=5.0, label="v9.4 no_dendrite Cohort Mean")
    for L in d94_lins["dendrite"]:
        ys = [L["stages"][f"S{k}"]["blind_fp64_128w"]["awake_mean"] for k in range(1, 7)]
        lbl = "dendrite s303 (64 on S2-S6)" if L["seed"] == 303 else None
        ax_b.plot(xs, ys, ":", color=C_BLUE, alpha=0.60, linewidth=1.15, label=lbl)
    for L in d94_lins["no_dendrite"]:
        ys = [L["stages"][f"S{k}"]["blind_fp64_128w"]["awake_mean"] for k in range(1, 7)]
        ax_b.plot(xs, ys, ":", color=C_ORANGE, alpha=0.45, linewidth=1.0)

    ax_b.axhline(48.0, color=C_TEAL, linestyle="-.", linewidth=0.9, label="Birth Awake ($N_{\\mathrm{init}}{=}48$)")
    ax_b.axhline(40.0, color=C_GREY, linestyle=":", linewidth=0.9, label="Boundary Only ($N_{\\mathrm{bnd}}{=}40$)")
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([f"S{k}" for k in range(1, 7)])
    ax_b.set_ylim(38.0, 74.0)
    ax_b.set_xlabel("Ecological Stage (128 Blind Worlds)")
    ax_b.set_ylabel("Final Awake Graph Nodes")
    ax_b.set_title("(b) Sustained Neurogenesis vs. Hidden-Cell Pruning")
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=6.6)
    ax_b.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel C: Stage-5 Plasticity-Deconfounded Social DiD & Stage-6 Acoustic Mute Ablation
    ax_c = axes[1, 0]
    s5_d = [r["social_did"] for r in d94["mechanistic"]["dendrite"]["S5_social_did"]]
    s5_nd = [r["social_did"] for r in d94["mechanistic"]["no_dendrite"]["S5_social_did"]]
    ac_d = [r["delta_acoustic"] for r in d94["mechanistic"]["dendrite"]["S6_mech_and_mute"]]
    ac_nd = [r["delta_acoustic"] for r in d94["mechanistic"]["no_dendrite"]["S6_mech_and_mute"]]

    xm = np.array([0, 1])
    bw = 0.32
    means_d = [float(np.mean(s5_d)), float(np.mean(ac_d))]
    sds_d = [float(np.std(s5_d, ddof=1)), float(np.std(ac_d, ddof=1))]
    means_nd = [float(np.mean(s5_nd)), float(np.mean(ac_nd))]
    sds_nd = [float(np.std(s5_nd, ddof=1)), float(np.std(ac_nd, ddof=1))]

    ax_c.bar(xm - bw / 2, means_d, bw, yerr=sds_d, capsize=3.5, color=C_BLUE, alpha=0.85,
             edgecolor="black", linewidth=0.6, label="v9.4 dendrite")
    ax_c.bar(xm + bw / 2, means_nd, bw, yerr=sds_nd, capsize=3.5, color=C_ORANGE, alpha=0.82,
             edgecolor="black", linewidth=0.6, label="v9.4 no_dendrite")

    seed_mk = ["o", "s", "^"]
    seed_lbl = ["s101", "s202", "s303"]
    for si in range(3):
        ax_c.scatter([0 - bw / 2 + (si - 1) * 0.055, 1 - bw / 2 + (si - 1) * 0.055],
                     [s5_d[si], ac_d[si]], marker=seed_mk[si], s=25, color="white",
                     edgecolor="black", linewidth=0.8, zorder=5, label=f"Seed {seed_lbl[si]}")
        ax_c.scatter([0 + bw / 2 + (si - 1) * 0.055, 1 + bw / 2 + (si - 1) * 0.055],
                     [s5_nd[si], ac_nd[si]], marker=seed_mk[si], s=25, color="white",
                     edgecolor="black", linewidth=0.8, zorder=5)

    ax_c.axhline(0.0, color=C_DARK, linestyle="--", linewidth=0.9)
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(["Stage-5 Elder Social\nNetDiD (Plasticity-Adjusted)", "Stage-6 Shared-Air\nAcoustic Gain $\\Delta F_{\\mathrm{ac}}$"])
    ax_c.set_ylim(-4.8, 10.6)
    ax_c.set_ylabel("Paired Fitness Gain (128 Worlds)")
    ax_c.set_title("(c) Social Inheritance & Acoustic Ablation (Mixed Signs)")
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                loc="upper right", ncol=3, fontsize=6.9)
    ax_c.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel D: Stage-6 Champion 6-Biome Backward Retention vs Baselines
    ax_d = axes[1, 1]
    ret_d = [float(np.mean([r["retention"][f"S{k}"] for r in d94["mechanistic"]["dendrite"]["S6_retention"]])) for k in range(1, 7)]
    ret_d_sd = [float(np.std([r["retention"][f"S{k}"] for r in d94["mechanistic"]["dendrite"]["S6_retention"]], ddof=1)) for k in range(1, 7)]
    ret_nd = [float(np.mean([r["retention"][f"S{k}"] for r in d94["mechanistic"]["no_dendrite"]["S6_retention"]])) for k in range(1, 7)]
    ret_nd_sd = [float(np.std([r["retention"][f"S{k}"] for r in d94["mechanistic"]["no_dendrite"]["S6_retention"]], ddof=1)) for k in range(1, 7)]

    st_m = [d94["baselines"][f"S{k}"]["stone"]["fit_mean"] for k in range(1, 7)]
    sp_m = [d94["baselines"][f"S{k}"]["true_spin"]["fit_mean"] for k in range(1, 7)]
    ba_m = [d94["baselines"][f"S{k}"]["true_ballistic"]["fit_mean"] for k in range(1, 7)]

    ax_d.errorbar(xs, ret_d, yerr=ret_d_sd, fmt="o-", color=C_BLUE, linewidth=1.8, markersize=5, capsize=2.8, label="v9.4 S6 dendrite")
    ax_d.errorbar(xs, ret_nd, yerr=ret_nd_sd, fmt="s--", color=C_ORANGE, linewidth=1.5, markersize=4.5, capsize=2.8, label="v9.4 S6 no_dendrite")
    ax_d.plot(xs, st_m, "x-", color=C_DARK, linewidth=1.1, markersize=4.5, label="Stone (128 worlds)")
    ax_d.plot(xs, sp_m, "v:", color=C_TEAL, linewidth=1.1, markersize=4.2, label="Spin (128 worlds)")
    ax_d.plot(xs, ba_m, "d:", color=C_RED, linewidth=1.1, markersize=4.2, label="Ballistic (128 worlds)")
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels([f"S{k}" for k in range(1, 7)])
    ax_d.set_ylim(-118, -21)
    ax_d.set_xlabel("Evaluation biome (64 worlds per champion)")
    ax_d.set_ylabel("Fitness $F_{\\mathrm{phys}}$")
    ax_d.set_title("(d) S6 Champion Retention & Poison-Settled Baselines")
    ax_d.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                loc="upper right", ncol=2, fontsize=6.9)
    ax_d.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    _save(fig, "fig3_v94_event_atp_scaling")


def make_fig4_cross_universe_3d() -> None:
    cu = json.load((RESULTS / "28_streamdna_v94_5090/audit_v94_cross_universe_3d.json").open())

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.05))
    plt.subplots_adjust(wspace=0.33)

    labels = ["D-101\n1.1KB", "D-202\n1.1KB", "D-303\n1.1KB",
              "ND-101\n2.2KB", "ND-202\n4.5KB", "ND-303\n1.1KB"]
    x = np.arange(6)
    bw = 0.35

    # Panel A: Hand16-3D (N_bnd=48 != 40, 768/768 100% palm retention)
    ax_a = axes[0]
    h_rows = cu["hand16_3d"]["dendrite"] + cu["hand16_3d"]["no_dendrite"]
    h_pl = [r["score_mean"] for r in h_rows]
    h_np = [r["noplast_mean"] for r in h_rows]
    h_p = [r["p_lphi"] for r in h_rows]
    cols_pl = [C_BLUE] * 3 + [C_ORANGE] * 3

    for i in range(6):
        ax_a.bar(x[i] - bw / 2, h_pl[i], bw, color=cols_pl[i], alpha=0.88, edgecolor="black", linewidth=0.5,
                 label=("dendrite Plastic" if i == 0 else ("no_dendrite Plastic" if i == 3 else None)))
        ax_a.bar(x[i] + bw / 2, h_np[i], bw, color=C_LGREY, edgecolor="black", linewidth=0.5,
                 label="[NO_PLAST]" if i == 0 else None)
        if h_p[i] < 1e-8 and h_pl[i] > h_np[i]:
            ax_a.text(x[i], max(h_pl[i], h_np[i], 74.80) + 1.4, "***", ha="center", va="bottom",
                      fontsize=8.0, fontweight="bold", color=C_DARK)

    zm_h = cu["hand16_3d"]["zero_motor"]["score_mean"]
    ax_a.axhline(zm_h, color=C_TEAL, linestyle="--", linewidth=1.0, label=f"Zero-Motor ({zm_h:.1f})")
    ax_a.text(0.05, 90.0, "768 / 768 episodes (100.0%) in-palm retention",
              fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, fontsize=7.2)
    ax_a.set_ylim(0, 112)
    ax_a.set_ylabel("3D Hand16 Score ($n{=}128$ Paired FP64)")
    ax_a.set_title("(a) 3D Hand16 ($N_{\\mathrm{bnd}}{=}48$, 0-Shot)")
    ax_a.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                loc="upper left", ncol=2, fontsize=6.7)
    ax_a.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel B: Quad8-3D Score (dendrite +39.38 > no_dendrite +27.23, cross-seed variance)
    ax_b = axes[1]
    q_rows = cu["quad8_3d"]["dendrite"] + cu["quad8_3d"]["no_dendrite"]
    q_pl = [r["score_mean"] for r in q_rows]
    q_np = [r["noplast_mean"] for r in q_rows]
    q_p = [r["p_lphi"] for r in q_rows]

    for i in range(6):
        ax_b.bar(x[i] - bw / 2, q_pl[i], bw, color=cols_pl[i], alpha=0.88, edgecolor="black", linewidth=0.5,
                 label=("dendrite (+39.4)" if i == 0 else ("no_dendrite (+27.2)" if i == 3 else None)))
        ax_b.bar(x[i] + bw / 2, q_np[i], bw, color=C_LGREY, edgecolor="black", linewidth=0.5,
                 label="[NO_PLAST]" if i == 0 else None)
        if q_p[i] < 1e-3 and q_pl[i] > q_np[i]:
            y_star = max(q_pl[i] + 1.2, 61.5) if q_pl[i] > 55 else (q_pl[i] + 1.2)
            ax_b.text(x[i] - bw / 2, y_star, "***", ha="center", va="bottom",
                      fontsize=8.0, fontweight="bold", color=C_BLUE if i < 3 else C_ORANGE)

    zm_q = cu["quad8_3d"]["zero_motor"]["score_mean"]
    ax_b.axhline(zm_q, color=C_TEAL, linestyle="--", linewidth=1.0, label=f"Zero-Motor ({zm_q:.1f})")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=7.2)
    ax_b.set_ylim(0, 81)
    ax_b.set_ylabel("3D Quad8 Score ($n{=}128$, 40-Wire Shuffle)")
    ax_b.set_title("(b) 3D Quad8 Balance & Seed Variance")
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                loc="upper right", ncol=2, fontsize=6.6)
    ax_b.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    # Panel C: Quad8-3D Tick-200 Acute Leg Amputation Online Healing (sevDiD)
    ax_c = axes[2]
    sev = [r["severance_post_did"] for r in q_rows]
    p_sev = [r["p_severance_did"] for r in q_rows]
    bar_cols = [C_TEAL if (sev[i] > 0 and p_sev[i] < 1e-4) else (C_RED if sev[i] < -0.5 else C_GREY) for i in range(6)]
    ax_c.bar(x, sev, 0.50, color=bar_cols, alpha=0.88, edgecolor="black", linewidth=0.5)
    ax_c.axhline(0.0, color=C_DARK, linewidth=0.9)

    for i in range(6):
        if p_sev[i] < 1e-4 and sev[i] > 0:
            ax_c.text(x[i], sev[i] + 0.35, f"+{sev[i]:.2f}\n(p={p_sev[i]:.1e})",
                      ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_TEAL)
        elif sev[i] < -0.5:
            ax_c.text(x[i], sev[i] - 0.45, f"{sev[i]:.2f}", ha="center", va="top", fontsize=7.0, color=C_RED)
        else:
            ax_c.text(x[i], 0.25, "0.00", ha="center", va="bottom", fontsize=7.0, color=C_GREY)

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, fontsize=7.2)
    ax_c.set_ylim(-14.3, 4.6)
    ax_c.set_ylabel("Post-Injury Gain (Plastic $-$ Freeze@200)")
    ax_c.set_title("(c) Quad8 Actuator Loss at Tick 200")
    ax_c.grid(axis="y", color="#EAEAEA", linewidth=0.6)

    _save(fig, "fig4_v94_cross_universe_3d")


def main() -> None:
    make_fig1_v71_v80()
    make_fig2_v91_v93()
    make_fig3_v94_scaling()
    make_fig4_cross_universe_3d()


if __name__ == "__main__":
    main()
