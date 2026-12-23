"""Generate publication-grade 4-panel Figure 9 for Grand-Unified StreamBrain v4.0 (512 B DNA)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "09_streambrain_v4_unified"
MEDIA_DIR = ROOT / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    data = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    arms = data["arms"]
    full = arms["full_streambrain_v4"]
    ntd = arms["ablation_no_topdown"]
    fl2 = arms["ablation_frozen_l2"]
    sys1 = arms["ablation_system1"]
    ftau = arms["ablation_flat_tau"]
    ndrm = arms["ablation_no_dream"]
    hs = data["horizon_scaling"]
    hvy = data["heavy_transfer"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15.4, 10.2), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28, left=0.08, right=0.97, top=0.89, bottom=0.07)

    fig.suptitle(
        "Grand-Unified StreamBrain v4.0: ONE 512 B Cortex for Vision, Voice, Reading, Working Memory & 3D Dreaming",
        fontsize=12.8, fontweight="bold", y=0.965, color="#0f172a",
    )
    fig.text(
        0.5, 0.932,
        "ONE single brain per life | Zero brain/cerebellum split | Zero separate modules | Zero NLMS / RBF / Backprop / Sign Priors | "
        f"3 seeds × {data['lives_per_seed']} blind real 3D MuJoCo lives ({data['total_lives_per_arm']} lives/arm) | max|u_think| ≡ 0.000e+00",
        ha="center", fontsize=9.1, color="#334155",
    )

    # ---- Panel A: Unified 6 x 5 Causal Ablation Matrix ----
    axA = fig.add_subplot(gs[0, 0])
    row_cfgs = [
        ("Full StreamBrain v4\n(512 B DNA)", full),
        ("No-TopDown\n(β_td ≡ 0)", ntd),
        ("Frozen-L2\n(Mid Plasticity Off)", fl2),
        ("System-1 (1-Hop)\n(No Inner Loop)", sys1),
        ("FlatTau\n(wm_a1 ≡ 0)", ftau),
        ("No-Dream (H=0)\n(Reactive 5 Hz)", ndrm),
    ]
    col_keys = [
        ("vis_occ",     "P1: Vision\n25% Occ"),
        ("voice_3d",    "P2: Voice\n→3D Motor"),
        ("read_3d",     "P3: 0 dB\n2-Hop Read"),
        ("wm_3s",       "P4: 4-Obj\n3.0s WM"),
        ("canyon_pass", "P5: 5 Hz\n3D Dream"),
    ]
    mat = np.array([[100.0 * r[1][f"{ck[0]}_mean"] for ck in col_keys] for r in row_cfgs])
    axA.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for r in range(len(row_cfgs)):
        for c in range(len(col_keys)):
            val = mat[r, c]
            tcol = "white" if val > 56 else "#0f172a"
            fw = "bold" if (r == 0 or val < 35) else "normal"
            axA.text(c, r, f"{val:.1f}%", ha="center", va="center", fontsize=9.0, fontweight=fw, color=tcol)
    axA.set_xticks(range(len(col_keys)))
    axA.set_xticklabels([ck[1] for ck in col_keys], fontsize=8.4)
    axA.set_yticks(range(len(row_cfgs)))
    axA.set_yticklabels([rc[0] for rc in row_cfgs], fontsize=8.3)
    axA.set_title("A. Unified 6×5 Causal Ablation Matrix (Single Brain, Real 3D MuJoCo)")

    # ---- Panel B: Emergent L3 Morphogen tau(c_k) + Working Memory 3.0s / Unseen 4.5s ----
    sub_b = gs[0, 1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.34)
    axB1 = fig.add_subplot(sub_b[0, 0])
    ck_x = np.linspace(0.0, 1.0, 48)
    seed_cols = {"101": "#0284c7", "202": "#10b981", "303": "#f59e0b"}
    for sd_str, tp in data["tau_profiles"].items():
        tau_ms = np.array(tp["tau_ms"])
        lbl = f"seed{sd_str} ({tp['tau_ratio']:.0f}×)"
        axB1.semilogy(ck_x, tau_ms, lw=2.3, color=seed_cols.get(sd_str, "#334155"), label=lbl)
    axB1.set_xlabel("L3 Morphogen Coordinate c_k")
    axB1.set_ylabel("Membrane Time Constant τ (ms)")
    axB1.set_title("B1. Emergent L3 τ(c) (0-Sign Prior)")
    axB1.legend(loc="best", fontsize=7.8, framealpha=0.92)
    axB1.grid(True, which="both", ls=":", alpha=0.4)

    axB2 = fig.add_subplot(sub_b[0, 1])
    wm_vals = [100 * full["wm_3s_mean"], 100 * full["wm_45s_mean"], 100 * ftau["wm_3s_mean"], 100 * full["ood_sil_mean"]]
    wm_errs = [100 * full["wm_3s_std"],  100 * full["wm_45s_std"],  100 * ftau["wm_3s_std"],  100 * full["ood_sil_std"]]
    wm_lbls = ["WM\n3.0s", "Unseen\n4.5s", "FlatTau\n3.0s", "OOD\nSilence"]
    wm_cols = ["#0284c7", "#0ea5e9", "#94a3b8", "#10b981"]
    axB2.bar(range(4), wm_vals, yerr=wm_errs, capsize=3.5, width=0.60, color=wm_cols, edgecolor="#0f172a", lw=0.6)
    axB2.axhline(25.0, color="#ef4444", ls="--", lw=1.0, alpha=0.75, label="4-way chance")
    for i, (v, e) in enumerate(zip(wm_vals, wm_errs)):
        axB2.text(i, min(106.0, v + e + 2.5), f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axB2.set_xticks(range(4))
    axB2.set_xticklabels(wm_lbls, fontsize=8.0)
    axB2.set_ylim(0, 118)
    axB2.set_ylabel("Blind Accuracy (%)")
    axB2.set_title("B2. Silence WM & OOD")
    axB2.grid(True, axis="y", ls=":", alpha=0.4)

    # ---- Panel C: Real 3D MuJoCo Dream Horizon Scaling + Unseen 2.5x Heavy 7.22 kg ----
    axC = fig.add_subplot(gs[1, 0])
    h_keys = ["1", "2", "4", "8"]
    hx = np.arange(len(h_keys))
    hm = [100.0 * hs[k]["pass_mean"] for k in h_keys]
    he = [100.0 * hs[k]["pass_std"] for k in h_keys]
    axC.errorbar(hx, hm, yerr=he, fmt="-o", color="#0284c7", lw=2.5, ms=7.5, capsize=4.5,
                 label="StreamBrain v4 (Zero-Retrain Horizon H)")
    for i, (m, e) in enumerate(zip(hm, he)):
        axC.text(i, min(106, m + e + 4.5), f"{m:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0369a1")

    # Add Heavy 2.5x, No-Dream H=0, No-TopDown bars on right side
    bx = [4.0, 4.9, 5.8]
    bm = [100.0 * hvy["pass_mean"], 100.0 * ndrm["canyon_pass_mean"], 100.0 * ntd["canyon_pass_mean"]]
    be = [100.0 * hvy["pass_std"],  100.0 * ndrm["canyon_pass_std"],  100.0 * ntd["canyon_pass_std"]]
    bc = ["#10b981", "#f97316", "#94a3b8"]
    axC.bar(bx, bm, yerr=be, capsize=4.0, width=0.68, color=bc, edgecolor="#0f172a", lw=0.7)
    for x, m, e in zip(bx, bm, be):
        axC.text(x, min(106, m + e + 3.0), f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    axC.set_xticks([0, 1, 2, 3, 4.0, 4.9, 5.8])
    axC.set_xticklabels([
        "H = 1", "H = 2", "H = 4", "H = 8\n(2.89 kg)",
        f"Unseen 2.5×\n({data['heavy_mass_kg']:.1f} kg)", "No-Dream\n(H = 0)", "No-TopDown\n(β_td ≡ 0)"
    ], fontsize=8.0)
    axC.set_ylim(0, 118)
    axC.set_ylabel("Real 3D MuJoCo Canyon Pass (%)")
    axC.set_title("C. Zero-Shot Real 3D MuJoCo 5 Hz Dream Scaling & 2.5× Heavy Mass Transfer")
    axC.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    axC.grid(True, axis="y", ls=":", alpha=0.4)

    # ---- Panel D: Unified Top-Down R^2 (Vision + Physics WM) + Real 3D Canyon Trajectory ----
    sub_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.32)
    axD1 = fig.add_subplot(sub_d[0, 0])
    rx = np.arange(3)
    w = 0.34
    vis_r2s = [full["occ_r2_mean"], ntd["occ_r2_mean"], fl2["occ_r2_mean"]]
    phy_r2s = [full["phys_r2_mean"], ntd["phys_r2_mean"], fl2["phys_r2_mean"]]
    axD1.bar(rx - w / 2, vis_r2s, width=w, color="#0284c7", edgecolor="#0f172a", lw=0.6, label="Visual Quad R²")
    axD1.bar(rx + w / 2, phy_r2s, width=w, color="#10b981", edgecolor="#0f172a", lw=0.6, label="3D Physics WM R²")
    axD1.axhline(0.0, color="#334155", lw=0.9)
    for i in range(3):
        axD1.text(rx[i] - w / 2, max(0.0, vis_r2s[i]) + 0.03, f"{vis_r2s[i]:+.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0369a1")
        axD1.text(rx[i] + w / 2, max(0.0, phy_r2s[i]) + 0.03, f"{phy_r2s[i]:+.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065f46")
    axD1.set_xticks(rx)
    axD1.set_xticklabels(["Full\nStreamBrain", "No-TD\n(β≡0)", "Frozen\nL2"], fontsize=8.0)
    axD1.set_ylim(-0.15, 1.15)
    axD1.set_ylabel("Top-Down Predictive R²")
    axD1.set_title("D1. One Top-Down Engine")
    axD1.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
    axD1.grid(True, axis="y", ls=":", alpha=0.4)

    axD2 = fig.add_subplot(sub_d[0, 1])
    sc = data.get("canyon_showcase")
    if sc is not None:
        side = sc["side"]
        traj = np.array(sc["traj"])
        axD2.axhspan(0.66, 0.90, color="#fecaca", alpha=0.55)
        axD2.axhspan(-0.90, -0.66, color="#fecaca", alpha=0.55)
        axD2.axhline(0.66, color="#dc2626", ls="--", lw=1.2)
        axD2.axhline(-0.66, color="#dc2626", ls="--", lw=1.2)
        axD2.add_patch(Circle((0.72, -0.02 * side), 0.25, fc="#ef4444", ec="#991b1b", alpha=0.65, lw=1.2))
        axD2.add_patch(Circle((0.96,  0.42 * side), 0.28, fc="#ef4444", ec="#991b1b", alpha=0.65, lw=1.2))
        axD2.add_patch(Circle((1.65, 0.0), 0.22, fc="#bbf7d0", ec="#15803d", alpha=0.65, lw=1.3))
        axD2.plot(traj[:, 0], traj[:, 1], "-o", color="#0284c7", lw=2.3, ms=3.5, label="Real 3D MuJoCo Path")
        axD2.plot(traj[0, 0], traj[0, 1], "s", color="#0f172a", ms=6.5, label="Start")
        axD2.plot(1.65, 0.0, "*", color="#15803d", ms=11, label="Goal")
        axD2.set_xlim(-0.15, 2.0)
        axD2.set_ylim(-0.85, 0.85)
        axD2.set_xlabel("World X (m)")
        axD2.set_ylabel("World Y (m)")
        axD2.set_title("D2. Live 3D Canyon Detour")
        axD2.legend(loc="lower left", fontsize=7.2, framealpha=0.9)
        axD2.set_aspect("equal", adjustable="box")
    else:
        axD2.text(0.5, 0.5, "No trajectory", ha="center", va="center")

    out_path = MEDIA_DIR / "fig9_streambrain_v4.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
