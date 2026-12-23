"""Generate publication-grade 4-panel Figure 7 for Stage-3C (Counterfactual Dream Mode)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "07_stage3c_dream_mode"
MEDIA_DIR = ROOT / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"


def render_mujoco_triptych(demo_trace: dict) -> list[np.ndarray] | None:
    """Render 3 real 3D MuJoCo perspective keyframes along the audited winning detour."""
    for backend in ("egl", "osmesa"):
        os.environ["MUJOCO_GL"] = backend
        try:
            import mujoco
            xml_txt = XML_PATH.read_text()
            # Inject visual-only (contype=0 conaffinity=0) cliff discs, canyon borders, and goal disc into scene XML
            gx, gy = demo_trace["goal"]
            yw = demo_trace["y_wall"]
            h0, h1 = demo_trace["hazards"]
            vis_geoms = (
                f'<geom name="vis_goal" type="cylinder" pos="{gx:.3f} {gy:.3f} 0.003" size="0.24 0.003" '
                f'rgba="0.12 0.72 0.36 0.85" contype="0" conaffinity="0"/>\n'
                f'<geom name="vis_h0" type="cylinder" pos="{h0[0]:.3f} {h0[1]:.3f} 0.004" size="{h0[2]:.3f} 0.004" '
                f'rgba="0.82 0.16 0.16 0.90" contype="0" conaffinity="0"/>\n'
                f'<geom name="vis_h1" type="cylinder" pos="{h1[0]:.3f} {h1[1]:.3f} 0.004" size="{h1[2]:.3f} 0.004" '
                f'rgba="0.82 0.16 0.16 0.90" contype="0" conaffinity="0"/>\n'
                f'<geom name="vis_wall_l" type="box" pos="0.55 {yw+0.04:.3f} 0.015" size="1.0 0.04 0.015" '
                f'rgba="0.72 0.14 0.14 0.80" contype="0" conaffinity="0"/>\n'
                f'<geom name="vis_wall_r" type="box" pos="0.55 {-yw-0.04:.3f} 0.015" size="1.0 0.04 0.015" '
                f'rgba="0.72 0.14 0.14 0.80" contype="0" conaffinity="0"/>\n'
            )
            patched = xml_txt.replace("<body name=\"torso\"", vis_geoms + "    <body name=\"torso\"")
            m = mujoco.MjModel.from_xml_string(patched)
            d = mujoco.MjData(m)
            renderer = mujoco.Renderer(m, height=280, width=420)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.55, 0.0, 0.12]
            cam.distance = 2.35
            cam.elevation = -42.0
            cam.azimuth = -105.0

            q_stand = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64])
            traj = demo_trace["real_traj"]
            idxs = [0, len(traj) // 2, len(traj) - 1]
            frames = []
            for idx in idxs:
                px, py, pyaw = traj[idx]
                mujoco.mj_resetData(m, d)
                d.qpos[0] = px
                d.qpos[1] = py
                d.qpos[2] = 0.285
                d.qpos[3] = math.cos(0.5 * pyaw)
                d.qpos[6] = math.sin(0.5 * pyaw)
                d.qpos[7:15] = q_stand
                mujoco.mj_forward(m, d)
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render().copy())
            renderer.close()
            return frames
        except Exception:
            continue
    return None


def main() -> None:
    data = json.loads((RES_DIR / "summary.json").read_text())
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(14.5, 9.6), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.25, left=0.06, right=0.97, top=0.90, bottom=0.07)

    d8 = data["dream_h8"]
    nd = data["ablation_no_dream_h0"]
    nw = data["ablation_no_world_model"]
    hv = data["stress_heavy_2p5x_7p2kg"]

    fig.suptitle(
        "Stage-3C: Zero-Shot Real 3D MuJoCo Counterfactual Dream Mode (512 B Frozen DNA, 5 Hz Sparse Cliff Canyon)",
        fontsize=13.5, fontweight="bold", y=0.965, color="#0f172a",
    )
    fig.text(
        0.5, 0.933,
        f"Zero MuJoCo during evolution | Zero caregiver shaping (No Scheme A) | Zero NLMS (160 B SiLU L_phi, WM R²={d8['wm_r2_mean']:.2f}) | "
        f"Zero torque while dreaming (max|u_think|={d8['max_u_think']:.1e} N·m)",
        ha="center", fontsize=9.8, color="#334155",
    )

    # ---- Panel A: Counterfactual Dream Mode Bird's-Eye View ----
    axA = fig.add_subplot(gs[0, 0])
    demo = data.get("demo_trace")
    if demo is not None:
        yw = demo["y_wall"]
        gx, gy = demo["goal"]
        # Canyon cliff walls
        axA.add_patch(Rectangle((-0.25, yw), 1.65, 0.25, facecolor="#fecaca", edgecolor="#b91c1c", hatch="///", lw=1.2, alpha=0.85))
        axA.add_patch(Rectangle((-0.25, -yw - 0.25), 1.65, 0.25, facecolor="#fecaca", edgecolor="#b91c1c", hatch="///", lw=1.2, alpha=0.85))
        axA.axhline(yw, color="#b91c1c", lw=1.6)
        axA.axhline(-yw, color="#b91c1c", lw=1.6)

        # Lethal cliff pits
        for hi, (hx, hy, hr) in enumerate(demo["hazards"]):
            lbl = "Lethal Cliff Pit (Cul-de-Sac)" if hi == 0 else None
            axA.add_patch(Circle((hx, hy), hr, facecolor="#ef4444", edgecolor="#991b1b", lw=1.8, alpha=0.78, label=lbl, zorder=3))
        axA.add_patch(Circle((gx, gy), 0.25, facecolor="#22c55e", edgecolor="#15803d", lw=1.8, alpha=0.35, label="3D Goal Zone", zorder=2))
        axA.plot(gx, gy, marker="*", ms=12, color="#15803d", zorder=5)

        # All 36 imagined H=8 trajectories at t=1 (vetoed red vs approved green!)
        snap = demo["dream_snapshot"]
        scores = np.array(snap["scores"])
        best_idx = int(np.argmax(scores))
        for i, tr in enumerate(snap["trajs"]):
            arr = np.array(tr)
            if i == best_idx:
                continue
            # Check if imagined path hits a hazard or wall
            hits = any(
                abs(py) > yw or any(math.hypot(px - hx, py - hy) < hr for hx, hy, hr in demo["hazards"])
                for px, py in arr
            )
            col = "#dc2626" if hits else "#94a3b8"
            alp = 0.42 if hits else 0.25
            lbl = "Vetoed Imagined Rollout (u=0)" if (hits and i == 0) else None
            axA.plot(arr[:, 0], arr[:, 1], "--", color=col, lw=1.0, alpha=alp, zorder=4)
        axA.plot([], [], "--", color="#dc2626", lw=1.3, alpha=0.75, label="Vetoed Imagined Rollouts (u_think=0)")

        best_tr = np.array(snap["best_traj"])
        axA.plot(best_tr[:, 0], best_tr[:, 1], "-", color="#10b981", lw=2.6, label="Selected H=8 Dream Arc (u_think=0)", zorder=6)

        # Real 3D MuJoCo executed trajectory
        rtr = np.array(demo["real_traj"])
        axA.plot(rtr[:, 0], rtr[:, 1], "-o", color="#0f172a", lw=2.2, ms=3.5, label=f"Real 3D MuJoCo Path ({demo['steps']} steps)", zorder=7)
        axA.plot(rtr[0, 0], rtr[0, 1], "s", color="#2563eb", ms=8, zorder=8)
        axA.set_xlim(-0.18, 1.32)
        axA.set_ylim(-0.84, 0.84)
        axA.set_aspect("equal", adjustable="box")
        axA.set_xlabel("World X (m)")
        axA.set_ylabel("World Y (m)")
        axA.set_title("A. Counterfactual Dreaming & Real 3D MuJoCo Detour")
        axA.legend(loc="lower left", fontsize=7.8, framealpha=0.92, ncol=1)
        axA.grid(True, ls=":", alpha=0.35)

    # ---- Panel B: Zero-Retrain Dream Horizon Scaling (H = 1 -> 2 -> 4 -> 8) ----
    axB = fig.add_subplot(gs[0, 1])
    hs = [1, 2, 4, 8]
    x_pos = np.arange(len(hs))
    pass_m = [100.0 * data["horizon_scaling"][str(h)]["pass_mean"] for h in hs]
    pass_s = [100.0 * data["horizon_scaling"][str(h)]["pass_std"] for h in hs]
    cliff_m = [100.0 * data["horizon_scaling"][str(h)]["cliff_mean"] for h in hs]

    axB.errorbar(x_pos, pass_m, yerr=pass_s, fmt="-o", color="#0284c7", lw=2.6, ms=8, capsize=5,
                 label="Dream Mode Pass Rate (frozen 512 B DNA)")
    for hi, h in enumerate(hs):
        pts = [100.0 * s["pass_rate"] for s in data["horizon_scaling"][str(h)]["per_seed"]]
        axB.scatter([hi] * len(pts) + np.linspace(-0.08, 0.08, len(pts)), pts, color="#0369a1", s=26, alpha=0.75, zorder=5)
        y_top = max(pass_m[hi] + pass_s[hi], max(pts))
        axB.text(hi, y_top + 3.0, f"{pass_m[hi]:.1f}%", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color="#0369a1")

    axB.plot(x_pos, cliff_m, "--s", color="#dc2626", lw=2.0, ms=6.5, label="Lethal Cliff Fall Rate (%)")
    nd_pct = 100.0 * nd["pass_mean"]
    axB.axhline(nd_pct, color="#64748b", ls=":", lw=1.8, label=f"Fair Evolved No-Dream H=0 ({nd_pct:.1f}%)")

    axB.set_xticks(x_pos)
    axB.set_xticklabels([f"H={h}\n({0.2*h:.1f}s)" for h in hs])
    axB.set_ylim(-4, 115)
    axB.set_ylabel("Real 3D MuJoCo Rate (%)")
    axB.set_xlabel("Counterfactual Dream Horizon H (Zero Retraining!)")
    axB.set_title("B. Zero-Retrain Dream Horizon Scaling Law (3 Seeds × 16 Lives)")
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, 0.98), fontsize=8.2, framealpha=0.95)
    axB.grid(True, axis="y", ls=":", alpha=0.45)

    # ---- Panel C: Causal Ablations & Unseen 2.5x Heavy 7.22 kg Body Transfer ----
    axC = fig.add_subplot(gs[1, 0])
    labels = [
        "StreamDNA\nDream H=8\n(2.9 kg)",
        "Unseen 2.5×\nHeavy Puppy\n(7.2 kg, 0-revo)",
        "Fair Evolved\nNo-Dream H=0\n(same 512 B)",
        "No-World-Model\nAblation\n(W_world ≡ 0)",
    ]
    arms = [d8, hv, nd, nw]
    means = [100.0 * a["pass_mean"] for a in arms]
    stds = [100.0 * a["pass_std"] for a in arms]
    colors = ["#0284c7", "#0d9488", "#94a3b8", "#ef4444"]
    xp = np.arange(len(labels))
    bars = axC.bar(xp, means, yerr=stds, capsize=5, width=0.56, color=colors, edgecolor="#0f172a", lw=0.9, alpha=0.90)
    for i, a in enumerate(arms):
        pts = [100.0 * s["pass_rate"] for s in a["per_seed"]]
        axC.scatter([i] * len(pts) + np.linspace(-0.10, 0.10, len(pts)), pts, color="#0f172a", s=24, zorder=6)
        y_top = max(means[i] + stds[i], max(pts))
        axC.text(i, y_top + 2.8, f"{means[i]:.1f}%", ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", color="#0f172a")

    axC.set_xticks(xp)
    axC.set_xticklabels(labels, fontsize=8.8)
    axC.set_ylim(0, 114)
    axC.set_ylabel("Real 3D MuJoCo 5 Hz Pass Rate (%)")
    axC.set_title("C. Causal Ablations & Unseen 2.5× Mass Transfer (Real 3D MuJoCo)")
    axC.grid(True, axis="y", ls=":", alpha=0.45)

    # ---- Panel D: Real 3D MuJoCo Perspective Keyframes (or World-Model Accuracy Backup) ----
    axD = fig.add_subplot(gs[1, 1])
    frames = render_mujoco_triptych(demo) if demo is not None else None
    if frames is not None:
        strip = np.concatenate(frames, axis=1)
        axD.imshow(strip)
        axD.set_xticks([])
        axD.set_yticks([])
        for sp in axD.spines.values():
            sp.set_visible(True)
            sp.set_color("#cbd5e1")
        w = frames[0].shape[1]
        steps_total = demo["steps"]
        titles_sub = [
            "t = 0.0 s · Silent Dream\n(u_think = 0 N·m)",
            f"t = {0.2*(steps_total//2):.1f} s · Open Detour\n(5 Hz sparse, 0 falls)",
            f"t = {0.2*steps_total:.1f} s · 3D Goal!\n(Zero-shot transfer)",
        ]
        for k, txt in enumerate(titles_sub):
            axD.text(w * (k + 0.5), 14, txt, ha="center", va="top", fontsize=7.6, fontweight="bold",
                     color="white", bbox=dict(boxstyle="round,pad=0.28", fc="#0f172a", alpha=0.82, lw=0))
            if k > 0:
                axD.axvline(w * k, color="white", lw=2.2)
        axD.set_title("D. Real 3D MuJoCo Execution Keyframes (puppy_quad.xml)")
    else:
        # Clean fallback if offscreen GL is unavailable
        wm_vals = [100.0 * s["mean_wm_r2"] for s in d8["per_seed"]]
        hv_vals = [100.0 * s["mean_wm_r2"] for s in hv["per_seed"]]
        axD.bar([0, 1], [np.mean(wm_vals), np.mean(hv_vals)], color=["#0284c7", "#0d9488"], width=0.5)
        axD.set_xticks([0, 1])
        axD.set_xticklabels(["2.89 kg Standard", "7.22 kg (2.5× Heavy)"])
        axD.set_ylim(0, 110)
        axD.set_ylabel("Self-Learned World Model R² (%)")
        axD.set_title("D. Zero-NLMS 160 B SiLU Local World-Model Calibration")

    out_path = MEDIA_DIR / "fig7_stage3c_dream_mode.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"[OK] Saved {out_path} (mujoco_3d_rendered={frames is not None})")


if __name__ == "__main__":
    main()
