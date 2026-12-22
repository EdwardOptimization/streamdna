"""Generate Publication-Grade Flagship Figure for Demo 02: media/fig2_voice_puppy.png
  Panel A: Real 16 kHz Mandarin & Brass Bell Biological 12D STRF Cochlea Cosine Matrix
  Panel B: Blind 3D MuJoCo Voice-Embodied Accuracy (Unified StreamDNA v3.2 vs Ablations)
  Bottom : 4 Real 3D MuJoCo Keyframes (Sit / Zero-CPG Run / 4-Paw Jump / 2-Hop Bell->Sit!)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES2 = ROOT / "results" / "02_voice_embodied_puppy"
MEDIA = ROOT / "media"
MEDIA.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
import run_voice_puppy as rvp


def make_fig2() -> None:
    s2 = json.loads((RES2 / "summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(16.0, 9.8), dpi=180)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 0.92], hspace=0.30, wspace=0.42, left=0.09, right=0.98, top=0.90, bottom=0.04)
    fig.suptitle(
        "Demo 02: Zero-Text Voice-Embodied 3D MuJoCo Puppy — Unified Brain & Cerebellum from 1.29 KB DNA\n"
        "(Zero LLM / Zero Whisper / Zero Tokenizer / Zero CPG / Zero Backprop — Born Blank on Random 20-DoF Permutation)",
        fontsize=12.0, fontweight="bold", y=0.975,
    )

    # Panel A (top-left, spans 2 cols): Real 16 kHz STRF Cochlea Cosine Similarity Matrix
    ax_a = fig.add_subplot(gs[0, 0:2])
    wav_keys = ["train_sit", "train_run", "train_jump", "bell", "unseen_sit", "unseen_run", "unseen_jump", "ood_apple", "ood_weather"]
    lbls = ["Train 'Zuo-Xia'\n(Sit)", "Train 'Pao-Bu'\n(Run)", "Train 'Tiao'\n(Jump)", "Brass Bell\n(2-Hop)",
            "Unseen\n(Sit)", "Unseen\n(Run)", "Unseen\n(Jump)", "OOD\n'Ping-Guo'", "OOD\n'Tian-Qi'"]
    vecs = [rvp.wav_to_strf_12d(rvp.AUDIO_DIR / f"{k}.wav") - 0.5 for k in wav_keys]
    mat = np.zeros((len(vecs), 4))
    for i, vi in enumerate(vecs):
        for j in range(4):
            vj = vecs[j]
            mat[i, j] = np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-9)
    im = ax_a.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax_a.set_xticks(range(4)); ax_a.set_xticklabels(lbls[:4], fontsize=8.2)
    ax_a.set_yticks(range(len(lbls))); ax_a.set_yticklabels([x.replace("\n", " ") for x in lbls], fontsize=8.0)
    for i in range(len(lbls)):
        for j in range(4):
            val = mat[i, j]
            ax_a.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.6,
                      color="white" if abs(val) > 0.55 else "black", fontweight="bold" if val > 0.90 else "normal")
    ax_a.set_title("A. Fixed 12D Biological STRF Cochlea (Raw 16 kHz WAV -> Zero Text)")
    fig.colorbar(im, ax=ax_a, fraction=0.04, pad=0.02)

    # Panel B (top-right, spans 2 cols): Blind 3D MuJoCo 4.2.0 Benchmark (Unified v3.2 vs Ablations)
    ax_b = fig.add_subplot(gs[0, 2:4])
    arms = s2["arms"]
    d_arm = arms["D_Unified_StreamDNA_v3.2"]
    s1_arm = arms["Ablation_System1_NoLoop"]
    nm_arm = arms["Ablation_NoMyelin"]
    cats = ["Sit\n('Zuo-Xia')", "Run\n(Zero-CPG)", "Jump\n(4-Paw Air)", "Unseen\nVoice Sit", "Unseen\nVoice Run", "2-Hop\nBell->Sit", "OOD\nSilence"]
    keys = ["sit", "run", "jump", "unseen_sit", "unseen_run", "bell_to_sit", "ood"]
    x = np.arange(len(cats)); w = 0.25
    ax_b.bar(x - w, [100 * d_arm[k] for k in keys], w, color="#0b84a5", label="Unified StreamDNA v3.2 (1.29 KB)")
    ax_b.bar(x,     [100 * nm_arm[k] for k in keys], w, color="#f6c85f", label="Ablation: No Myelin")
    ax_b.bar(x + w, [100 * s1_arm[k] for k in keys], w, color="#6f4e7c", label="Ablation: System-1 (No Inner Loop)")
    ax_b.set_xticks(x); ax_b.set_xticklabels(cats, fontsize=8.0)
    ax_b.set_ylim(0, 134); ax_b.set_ylabel("Blind 3D Physical Success Rate (%)")
    ax_b.set_title(f"B. Blind 3D MuJoCo Performance ({s2['n_blind_seeds']} Random 20-DoF Permutations)")
    ax_b.grid(axis="y", ls="--", alpha=0.3)
    ax_b.legend(fontsize=7.8, loc="upper left", ncol=1, frameon=True, framealpha=0.92)
    ax_b.annotate(
        f"2-Hop Bell -> Sit: {100*d_arm['bell_to_sit']:.1f}%\nSilent u_think ≡ {d_arm['bell_max_silent_u_absmax']:.1e}\nSystem-1 (no loop): {100*s1_arm['bell_to_sit']:.0f}%",
        xy=(5 - w, 100 * d_arm["bell_to_sit"] + 2), xytext=(3.65, 111),
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#eef7fa", ec="#0b84a5", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#0b84a5", lw=1.3),
    )

    # Panel D (bottom row, 4 real MuJoCo keyframes — tightly cropped around the 3D puppy!)
    kf_specs = [
        ("kf_sit.png",  "1. Hears 'Zuo-Xia' -> Sits Cleanly"),
        ("kf_run.png",  "2. Hears 'Pao-Bu' -> Zero-CPG Trot"),
        ("kf_jump.png", "3. Hears 'Tiao-Qi-Lai' -> 4-Paw Leap"),
        ("kf_bell.png", "4. Hears ONLY Bell -> Silent Recall -> Sits!"),
    ]
    for ci, (fn, ttl) in enumerate(kf_specs):
        ax = fig.add_subplot(gs[1, ci])
        p = RES2 / fn
        if p.exists():
            arr = np.asarray(Image.open(p))
            h0, w0 = arr.shape[:2]
            arr = arr[int(0.08*h0):int(0.95*h0), int(0.10*w0):int(0.90*w0)]
            ax.imshow(arr)
        ax.set_title(ttl, fontsize=9.2)
        ax.axis("off")

    out_p = MEDIA / "fig2_voice_puppy.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"[FIG] Saved {out_p}", flush=True)


if __name__ == "__main__":
    make_fig2()
