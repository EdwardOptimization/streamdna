"""Generate publication-grade 4-panel Figure 5 (media/fig5_stage3a_streamblock.png) for Stage-3A."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "05_stage3a_isomorphic_streamblock"
OUT_PNG = ROOT / "media" / "fig5_stage3a_streamblock.png"


def main() -> int:
    s = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    m_iso = s["mean_isomorphic"]
    m_flat = s["mean_flattau"]
    m_sys1 = s["mean_system1"]
    iso_all = [s["seeds_isomorphic"][str(sd)] for sd in s["evo_seeds"]]
    flat_all = [s["seeds_flattau"][str(sd)] for sd in s["evo_seeds"]]
    sys1_all = [s["seeds_system1"][str(sd)] for sd in s["evo_seeds"]]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Main Benchmark Comparison (3 evo seeds x 32 blind randomly rotated 24D worlds = 96 lives)
    ax = axes[0, 0]
    metrics = ["3.0s Silence\nRule Binding", "UNSEEN 4.5s\nLong Silence", "UNSEEN Zero-Shot\n(Color, Shape)", "Unseen OOD\nSilence"]
    keys = ["acc_3s", "acc_45s", "acc_unseen_comp", "ood_silence"]
    x = np.arange(len(keys))
    w = 0.25

    y_iso = [100.0 * m_iso[k] for k in keys]
    e_iso = [100.0 * float(np.std([d[k] for d in iso_all])) for k in keys]
    y_flat = [100.0 * m_flat[k] for k in keys]
    e_flat = [100.0 * float(np.std([d[k] for d in flat_all])) for k in keys]
    y_sys1 = [100.0 * m_sys1[k] for k in keys]
    e_sys1 = [100.0 * float(np.std([d[k] for d in sys1_all])) for k in keys]

    b1 = ax.bar(x - w, y_iso, w, yerr=e_iso, capsize=3, label="Stage-3A Isomorphic StreamBlock (512 B)", color="#0f766e", edgecolor="#134e4a", linewidth=0.7)
    b2 = ax.bar(x, y_flat, w, yerr=e_flat, capsize=3, label="Ablation: FlatTau (no morphogen gradient)", color="#64748b", edgecolor="#334155", linewidth=0.7)
    b3 = ax.bar(x + w, y_sys1, w, yerr=e_sys1, capsize=3, label="Ablation: System-1 Open-Loop (no critique)", color="#e11d48", edgecolor="#881337", linewidth=0.7, alpha=0.85)
    ax.axhline(50.0, color="#94a3b8", linestyle="--", linewidth=0.9, label="Open-loop 2-rule chance (50%)")
    for bars, col in [(b1, "#0f766e"), (b2, "#334155"), (b3, "#be123c")]:
        for rect in bars:
            v = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.5)
    ax.set_ylim(0, 136)
    ax.set_ylabel("Blind FP64 Accuracy (%)  [3 seeds × 32 worlds]")
    ax.set_title("A. One Isomorphic Sheet Replaces SlowIsoSheet + RBF")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panel B: Spontaneously Evolved Continuous Morphogen Timescale Gradient tau(c)
    ax = axes[0, 1]
    coords = np.linspace(0.0, 1.0, 64)
    colors = ["#0f766e", "#0284c7", "#d97706"]
    for sd, col in zip(s["evo_seeds"], colors):
        d = s["seeds_isomorphic"][str(sd)]
        ax.semilogy(coords, d["taus_ms_profile"], linewidth=2.4, color=col,
                    label=f"Isomorphic seed={sd} ({d['tau_min_ms']:.0f}→{d['tau_max_ms']:.0f} ms, {d['tau_ratio']:.0f}×)")
    d_fl = s["seeds_flattau"][str(s["evo_seeds"][0])]
    ax.semilogy(coords, d_fl["taus_ms_profile"], "--", linewidth=2.0, color="#64748b", label="FlatTau ablation (1.0×)")
    ax.axhspan(18, 90, color="#dcfce7", alpha=0.30)
    ax.axhspan(3000, 16000, color="#fef3c7", alpha=0.30)
    ax.text(0.50, 13.5, "Fast sensory pole (~20 ms) — emerges at EITHER end!", ha="center", va="center", fontsize=7.6, color="#166534", fontweight="bold")
    ax.text(0.50, 6200, "Slow memory pole (~13 s) — spontaneous mirror symmetry breaking!", ha="center", va="center", fontsize=7.6, color="#92400e", fontweight="bold")
    ax.set_ylim(10, 26000)
    ax.set_xlabel("Anatomical morphogen coordinate  c  ∈ [0, 1]")
    ax.set_ylabel("Intrinsic membrane timescale  τ(c)  [ms, log scale]")
    ax.set_title("B. Emergent Fast-to-Slow Gradient (Zero Sign Prior → Mirror Seeds!)")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="center", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel C: Per-Seed Silent Self-Critique (u_think === 0.0) & Predictive Coding Quality
    ax = axes[1, 0]
    sds = [str(sd) for sd in s["evo_seeds"]]
    sx = np.arange(len(sds))
    sw = 0.25
    s_3s = [100.0 * s["seeds_isomorphic"][sd]["acc_3s"] for sd in sds]
    s_45 = [100.0 * s["seeds_isomorphic"][sd]["acc_45s"] for sd in sds]
    s_uc = [100.0 * s["seeds_isomorphic"][sd]["acc_unseen_comp"] for sd in sds]
    ax.bar(sx - sw, s_3s, sw, label="3.0s Silence", color="#0f766e")
    ax.bar(sx, s_45, sw, label="UNSEEN 4.5s Silence", color="#0284c7")
    ax.bar(sx + sw, s_uc, sw, label="UNSEEN (Color, Shape)", color="#d97706")
    for i, sd in enumerate(sds):
        d = s["seeds_isomorphic"][sd]
        ax.text(i, max(s_3s[i], s_45[i], s_uc[i]) + 3.0,
                f"hops={d['mean_hops']:.2f}\nu_think={d['max_silent_u']:.0e}",
                ha="center", va="bottom", fontsize=7.6, color="#111827")
    ax.set_xticks(sx)
    ax.set_xticklabels([f"Evo Seed {sd}" for sd in sds], fontsize=9)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Blind FP64 Accuracy (%)")
    ax.set_title("C. 3/3 Independent Seeds Reproducibility & Zero-Torque Critique")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel D: Zero-Retrain Width Scaling on Frozen 512 B DNA (N = 32 -> 64 -> 128)
    ax = axes[1, 1]
    ws = [32, 64, 128]
    w_data = s["width_scaling_frozen_dna"]
    ax.plot(ws, [100.0 * w_data[str(n)]["acc_3s"] for n in ws], "o-", linewidth=2.4, markersize=7, color="#0f766e", label="3.0s Silence Rule Binding")
    ax.plot(ws, [100.0 * w_data[str(n)]["acc_45s"] for n in ws], "s-", linewidth=2.4, markersize=7, color="#0284c7", label="UNSEEN 4.5s Silence")
    ax.plot(ws, [100.0 * w_data[str(n)]["acc_unseen_comp"] for n in ws], "^-", linewidth=2.4, markersize=7, color="#d97706", label="UNSEEN (Color, Shape) Composition")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ws)
    ax.set_xticklabels([f"N = {n}\nneurons" for n in ws], fontsize=9)
    ax.set_ylim(30, 108)
    ax.set_ylabel("Blind FP64 Accuracy (%) [Frozen 512 B DNA]")
    ax.set_title(f"D. Zero-Retrain Width Scaling (Dot-Product Sheet, seed={s['best_seed']})")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    fig.suptitle("StreamDNA Stage-3A: Universal Isomorphic StreamBlock (512 B DNA, Zero RBF / Zero Octant Hash / Zero SlowIsoSheet)",
                 fontsize=12.6, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    print(f"[DONE] Saved {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
