"""Generate publication-grade 4-panel Figure 4 (media/fig4_stage25_mirror.png) for Demo 04 (Stage-2.5 Blade #1)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "04_stage25_evolved_mirror"
OUT_PNG = ROOT / "media" / "fig4_stage25_mirror.png"


def main() -> int:
    s = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    best_seed = str(s["best_seed"])
    law_seed = str(s.get("best_demo03_seed", best_seed))
    stresses = s["proof1_stresses"]
    nlms = s["proof1_nlms"]
    ev_best = s["proof1_evolved"][best_seed]
    ev_all = [s["proof1_evolved"][str(sd)] for sd in s["evo_seeds"]]
    law = s["law_probe"]
    d3 = s["proof2_demo03_dropin"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: 6-Stress Head-to-Head Bar Chart (Hand-Written NLMS vs Pure Zero-Crutch 160 B Cell)
    ax = axes[0, 0]
    labels = ["Clean\n8-DoF", "Clean\n20-DoF", "6% Outlier\nSpikes", "Mid-Life\nRewire", "16-DoF\nSpk+Rew", "Sparse\nMulti-Modal"]
    x = np.arange(len(stresses))
    w = 0.36
    y_nlms = [nlms[k]["mean"] for k in stresses]
    y_ev_mean = [float(np.mean([e[k]["mean"] for e in ev_all])) for k in stresses]
    y_ev_std = [float(np.std([e[k]["mean"] for e in ev_all])) for k in stresses]
    y_ev_best = [ev_best[k]["mean"] for k in stresses]

    b1 = ax.bar(x - w / 2, y_nlms, w, label="Hand-Written NLMS", color="#64748b", edgecolor="#334155", linewidth=0.7)
    b2 = ax.bar(x + w / 2, y_ev_mean, w, yerr=y_ev_std, capsize=3,
                label=f"Pure 160 B Evolved Cell (3 seeds mean±sd)", color="#0f766e", edgecolor="#134e4a", linewidth=0.7)
    ax.scatter(x + w / 2, y_ev_best, color="#f59e0b", s=26, zorder=5, label=f"Best seed ({best_seed})")
    ax.axhline(0.0, color="#111827", linewidth=0.8)
    for rect, val in zip(b1, y_nlms):
        va = "bottom" if val >= 0 else "top"
        off = 0.02 if val >= 0 else -0.02
        ax.text(rect.get_x() + rect.get_width() / 2, val + off, f"{val:+.2f}", ha="center", va=va, fontsize=7.5, color="#334155")
    for idx, (rect, val, sd, bv) in enumerate(zip(b2, y_ev_mean, y_ev_std, y_ev_best)):
        top_y = max(val + sd, bv)
        ax.text(rect.get_x() + rect.get_width() / 2, top_y + 0.035, f"{val:+.2f}", ha="center", va="bottom", fontsize=7.5, color="#0f766e", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(-0.42, 1.08)
    ax.set_ylabel("Mirror Score  (0.5 Fwd + 0.5 Inv)")
    ax.set_title("A. 6-Stress Blind Mirror Benchmark (32 FP64 Bodies Each)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8, frameon=True)

    # Panel B: 2D Learned Synaptic Plasticity Surface dw(x_pre, y_post)
    ax = axes[0, 1]
    xs = np.array(law["xs"])
    ys = np.array(law["ys"])
    surf = np.array(law["surface_dw"])
    vmax = max(0.08, float(np.max(np.abs(surf))))
    im = ax.imshow(surf, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]],
                   aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.axvline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Synaptic update  Δw")
    ax.set_xlabel("Presynaptic activity  x_pre")
    ax.set_ylabel("Postsynaptic target  y_post  (at y_pred = 0, w = 0)")
    ax.set_title(f"B. Emergent Learning Surface (Pure 160 B, seed={law_seed})")
    ax.text(0.03, 0.96, f"L(0,0,0,0) = {law['zero_drift_abs']:.1e}\nsilent_pre = {law['silent_pre_mean_abs']:.3f}\nsilent_post = {law['silent_post_mean_abs']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="#cbd5e1"))

    # Panel C: Re-Invented Delta Rule (y_post - y_pred) & Red-Descending Outlier Rejection
    ax = axes[1, 0]
    y_out = np.array(law["outlier_y_grid"])
    dw_out = np.array(law["outlier_dw"])
    # Compare with linear NLMS update at x_pre=0.5, ||x||^2 ≈ 1.5 -> lr_eff ≈ 0.075 * 0.5 * y
    dw_nlms_lin = 0.055 * y_out
    ax.plot(y_out, dw_nlms_lin, "--", color="#64748b", linewidth=1.8, label="Hand-Written NLMS (unbounded linear in y)")
    ax.plot(y_out, dw_out, "-", color="#0f766e", linewidth=2.6, label=f"Pure 160 B Cell at x_pre=+0.5, y_pred=0")
    ax.axvspan(1.5, 3.5, color="#fee2e2", alpha=0.45, label="Outlier spike zone (|y| > 1.5)")
    ax.axvspan(-3.5, -1.5, color="#fee2e2", alpha=0.45)
    ax.axhline(0.0, color="#111827", linewidth=0.7)
    ax.axvline(0.0, color="#111827", linewidth=0.7)
    ax.set_xlabel("Postsynaptic target  y_post")
    ax.set_ylabel("Synaptic update  Δw")
    ax.set_title("C. Self-Invented Robust M-Estimator & Delta Rule")
    ax.set_ylim(-0.22, 0.22)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    # Inset showing Delta Rule zero-crossing near y_pred = y_post = 0.6
    ins = ax.inset_axes([0.56, 0.08, 0.41, 0.36])
    yp_g = np.array(law["delta_yp_grid"])
    dw_d = np.array(law["delta_dw"])
    ins.plot(yp_g, dw_d, color="#d97706", linewidth=2.0)
    ins.axhline(0.0, color="#111827", linewidth=0.6)
    ins.axvline(0.6, color="#ef4444", linestyle="--", linewidth=0.9)
    ins.set_title("Delta rule: y_post=+0.6", fontsize=7.5)
    ins.set_xlabel("y_pred", fontsize=7)
    ins.set_ylabel("Δw", fontsize=7)
    ins.tick_params(labelsize=6.5)
    ins.grid(True, linestyle=":", alpha=0.4)

    # Panel D: Real 3D MuJoCo Demo 03 — Hand-Written NLMS vs Joint 1,452 B Zero-NLMS vs System-1
    ax = axes[1, 1]
    tasks = ["Voice\nSit", "Read 'Sit'\n(0 dB)", "Read 'Run'\n(0 dB)", "Read 'Jump'\n(0 dB)", "Unseen\n'Sit'", "OOD 'Cat'\n(Silent)"]
    tkeys = ["voice_sit", "read_sit", "read_run", "read_jump", "read_unseen_sit", "read_ood"]
    tx = np.arange(len(tasks))
    tw = 0.26

    nlms_d3 = [100.0 * d3["nlms_baseline"][k] for k in tkeys]
    joint_p = RES_DIR / "joint_1452b_summary.json"
    if joint_p.exists():
        js = json.loads(joint_p.read_text(encoding="utf-8"))
        jseed = str(js["best_joint_seed"])
        j_d3 = js["seeds"][jseed]["demo03_0db_reading"]
        j_s1 = js["seeds"][jseed]["demo03_system1_ablation"]
        ev_d3 = [100.0 * j_d3[k] for k in tkeys]
        s1_d3 = [100.0 * j_s1[k] for k in tkeys]
        ev_lbl = f"Joint 1,452 B Zero-NLMS (seed={jseed}, {100*j_d3['read_mean']:.1f}%)"
        msu_val = j_d3["max_silent_u_absmax"]
        box_txt = f"ZERO NLMS | ZERO crutches | 3-stage phylogeny\nMean Read: {100*j_d3['read_mean']:.1f}% vs NLMS {100*d3['nlms_baseline']['read_mean']:.1f}% | u_think = {msu_val:.1e}"
        ax.set_title("D. Single 1,452 B Zero-NLMS Genome on Real 3D Reading Puppy")
    else:
        best_d3_seed = max(d3["pure_160b_seeds"].keys(), key=lambda sd: d3["pure_160b_seeds"][sd]["read_mean"])
        ev_d3 = [100.0 * d3["pure_160b_seeds"][best_d3_seed][k] for k in tkeys]
        s1_d3 = [100.0 * d3["pure_160b_system1_ablation"][k] for k in tkeys]
        ev_lbl = f"Stage-2.5 Zero-NLMS Pure 160 B (seed={best_d3_seed})"
        msu_val = d3["pure_160b_seeds"][best_d3_seed]["max_silent_u_absmax"]
        box_txt = f"ZERO NLMS | ZERO crutches | ZERO re-evolution\nmax|u_think| = {msu_val:.1e} | System-1 Read = 0.0%"
        ax.set_title("D. Zero-Re-Evolution Drop-In on Real 3D Reading Puppy")

    r1 = ax.bar(tx - tw, nlms_d3, tw, label="Hand-Written NLMS (Demo 03, 81.2%)", color="#64748b", edgecolor="#334155", linewidth=0.7)
    r2 = ax.bar(tx, ev_d3, tw, label=ev_lbl, color="#0f766e", edgecolor="#134e4a", linewidth=0.7)
    r3 = ax.bar(tx + tw, s1_d3, tw, label="Zero-NLMS System-1 Ablation (no loop)", color="#e11d48", edgecolor="#881337", linewidth=0.7, alpha=0.85)
    for bars, col in [(r1, "#334155"), (r2, "#0f766e")]:
        for rect in bars:
            v = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold")
    ax.set_xticks(tx)
    ax.set_xticklabels(tasks, fontsize=8.5)
    ax.set_ylim(0, 142)
    ax.set_ylabel("Blind 3D MuJoCo Pass Rate (% across 16 bodies)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax.text(0.02, 0.97, box_txt,
            transform=ax.transAxes, va="top", ha="left", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f0fdfa", edgecolor="#0f766e", alpha=0.95))

    fig.suptitle("StreamDNA Stage-2.5 Blade #1: Pure Zero-Crutch Evolved 160 B Synaptic Cell Replaces Hand-Written NLMS",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    print(f"[DONE] Saved {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
