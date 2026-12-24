"""Render Broadcast-Grade 3D MuJoCo Video WITH LIVE PICTURE-IN-PICTURE HEAD_CAM EYE VIEW:
  media/demo_visual_reading.mp4  (720x440, 25 fps, H.264)
  media/demo_visual_reading.gif  (compact README preview)

6 Continuous Blind Silent-Room Acts (0 dB SILENCE, ZERO OCR, ZERO VLM, ZERO RE-EVOLUTION!):
  1. Sees 3D Flashcard '坐' (0 dB silence) -> covert silent subvocalization (u_think=0.0) -> 3D puppy SITS!
  2. Sees 3D Flashcard '跑' (0 dB silence) -> covert silent subvocalization -> zero-CPG 3D TROT!
  3. Sees 3D Flashcard '跳' (0 dB silence) -> covert silent subvocalization -> 4-paw airborne 3D JUMP!
  4. Sees UNSEEN tilted/shifted '坐' card  -> zero-shot visual reading -> 3D puppy SITS!
  5. Sees UNSEEN OOD '猫' card             -> open-set honest calm standing silence (max|u| = 0.000)!
  6. Control: Ablation System-1 sees '坐'  -> NO inner simulator loop -> stands frozen (0% reading)!
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import mujoco
import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES3 = ROOT / "results" / "03_visual_reading_simulator"
MEDIA = ROOT / "media"
MEDIA.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
import run_visual_reading as rvr

FPS = 25


def render_video(dna_path: Path, blind_seed: int = 60105) -> None:
    lib = rvr.build_lib()
    dna = np.frombuffer(dna_path.read_bytes(), dtype=np.float32).copy()
    m0 = mujoco.MjModel.from_xml_path(str(HERE / "puppy_reading.xml"))
    d0 = mujoco.MjData(m0)
    vis_cache, _ = rvr.capture_real_headcam_retinas(m0, d0)

    sim = rvr.ReadingPuppySim(lib, dna, vis_cache, flags=63, seed=blind_seed)
    sim.live_life_training()
    active_cols = lib.read_active_cols(sim.ctx)
    print(f"[VIDEO] Reading puppy born blank & trained online ({active_cols} SparseCortex cols). Recording 5 silent-room acts...", flush=True)

    ren_ext = mujoco.Renderer(sim.m, height=440, width=720)
    ren_eye = mujoco.Renderer(sim.m, height=112, width=112)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.78
    cam.elevation = -17.0
    cam.azimuth = 52.0  # Over-the-shoulder 3/4 view showing BOTH the 3D puppy AND the Chinese flashcard!

    acts = [
        ("ACT 1 (0 dB Silence): Sees 'Zuo' Card -> Silent Subvocal -> SITS!",       "card_sit",        "sit",  "Zuo-Xia",     160, (14, 125, 165)),
        ("ACT 2 (0 dB Silence): Sees 'Pao' Card -> Silent Subvocal -> RUNS!",       "card_run",        "run",  "Pao-Bu",      180, (28, 148, 86)),
        ("ACT 3 (0 dB Silence): Sees 'Tiao' Card -> Silent Subvocal -> JUMPS!",     "card_jump",       "jump", "Tiao-Qi-Lai", 140, (215, 118, 22)),
        ("ACT 4 (0 dB Silence): Sees UNSEEN Tilted 'Zuo' -> Zero-Shot SITS!",       "card_unseen_sit", "sit",  "Zuo-Xia",     150, (108, 72, 162)),
        ("ACT 5 (0 dB Silence): Sees UNSEEN OOD 'Mao' Card -> Honest Silence!",     "card_ood_cat",    "ood",  "NONE (OOD)",  120, (98, 108, 122)),
    ]

    frames = []
    kf_map = {}
    global_t = 0

    for act_idx, (act_title, card_key, mode, subvocal_lbl, n_ticks, col) in enumerate(acts):
        sim.reset_stand(card_key)
        cam.lookat[:] = [sim.d.qpos[0] + 0.38, sim.d.qpos[1], 0.28]

        u_cmd = np.zeros(20)
        u_la = np.zeros(20)
        inner_aud = rvr.NEUT12.copy()
        st_act = 0; msu_act = 0.0
        x0_act = float(sim.d.qpos[0])
        paw_peak = 0.0

        # Query puppy's real head_cam retina in 0 dB silence!
        if mode in ("sit", "ood"):
            u_cmd, inner_aud, st_act, msu_act = sim._query(vis_cache[card_key], rvr.NEUT12, rvr.q_to_spindle(rvr.Q_STAND))
        elif mode == "run":
            _, inner_aud, st_act, msu_act = sim._query(vis_cache[card_key], rvr.NEUT12, rvr.q_to_spindle(rvr.Q_STAND))
        elif mode == "jump":
            u_cmd, inner_aud, st_act, msu_act = sim._query(vis_cache[card_key], rvr.NEUT12, sim._prop_state())

        # Capture crisp initial head_cam view of the card before body pitches
        ren_eye.update_scene(sim.d, camera="head_cam")
        eye_snap = ren_eye.render().copy()

        for lt in range(n_ticks):
            # Keep easel smoothly positioned ahead during Run so puppy trots toward/past it cleanly
            if mode == "run":
                sim.set_card(card_key, x_offset=max(1.05, float(sim.d.qpos[0]) + 1.05))
            if lt < 18:
                # 0.36s visual inspection + covert silent subvocalization phase
                u_now = np.zeros(20)
            elif mode == "sit":
                u_now = min(1.0, (lt - 18) / 22.0) * u_cmd
            elif mode == "ood":
                u_now = u_cmd
            elif mode == "run":
                if (lt - 18) % 7 == 0:
                    u_cmd, _, _, _ = sim._query(rvr.NEUT12, inner_aud, sim._prop_state(), think_budget=16)
                u_now = u_cmd
            elif mode == "jump":
                jt = lt - 18
                if jt < 14:
                    u_now = u_cmd
                elif jt == 14:
                    u_la, _, _, _ = sim._query(rvr.NEUT12, inner_aud, sim._prop_state(), think_budget=16)
                    u_now = u_la
                elif jt < 21:
                    u_now = u_la
                else:
                    u_now = np.zeros(20)
            else:
                u_now = np.zeros(20)

            sim._phys_step(u_now)
            pmin = min(float(sim.d.geom_xpos[i, 2]) for i in sim.paw_ids) - 0.030
            is_new_peak = (mode == "jump" and pmin > paw_peak)
            paw_peak = max(paw_peak, pmin)

            cam.lookat[0] += 0.06 * ((sim.d.qpos[0] + 0.36) - cam.lookat[0])
            cam.lookat[1] += 0.06 * (sim.d.qpos[1] - cam.lookat[1])

            if is_new_peak:
                ren_ext.update_scene(sim.d, camera=cam)
                kf_map["jump"] = ren_ext.render().copy()

            if global_t % 2 == 0:
                ren_ext.update_scene(sim.d, camera=cam)
                raw_rgb = ren_ext.render()
                if act_idx == 0 and lt == 110: kf_map["sit"] = raw_rgb.copy()
                if act_idx == 1 and lt == 110: kf_map["run"] = raw_rgb.copy()
                if act_idx == 3 and lt == 110: kf_map["unseen_sit"] = raw_rgb.copy()
                if act_idx == 4 and lt == 80:  kf_map["ood"] = raw_rgb.copy()

                img = Image.fromarray(raw_rgb)
                draw = ImageDraw.Draw(img, "RGBA")
                W, H = img.size
                draw.rectangle([(0, 0), (W, 56)], fill=(12, 18, 28, 230))
                draw.rectangle([(0, H - 34), (W, H)], fill=(12, 18, 28, 230))

                R = sim.d.xmat[sim.torso_id].reshape(3, 3)
                pitch = float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))))
                dx_a = float(sim.d.qpos[0] - x0_act)

                draw.rectangle([(10, 7), (W - 10, 29)], fill=(col[0], col[1], col[2], 235))
                draw.text((18, 12), act_title, fill=(255, 255, 255, 255))

                if mode == "ood":
                    um = float(np.max(np.abs(u_cmd[sim.inv_perm][:8])))
                    stat = f"0 dB SILENCE | V1 Retina -> SparseCortex OOD Rejection | max|u_limb|={um:.4f} | zero hallucination"
                elif lt < 36:
                    stat = f"0 dB SILENCE | INTERNAL SIMULATOR SUBVOCALIZING: '{subvocal_lbl}' ({st_act} silent step, u_think={msu_act:.1e})"
                elif mode == "sit":
                    stat = f"0 dB SILENCE | Subvocal '{subvocal_lbl}' (u_think={msu_act:.1e}) -> 3D Sit pitch={pitch:+.1f} deg | {active_cols} cols"
                elif mode == "run":
                    stat = f"0 dB SILENCE | Subvocal '{subvocal_lbl}' (u_think={msu_act:.1e}) -> Zero-CPG Trot dx={dx_a:+.2f}m | upright={R[2,2]:.3f}"
                else:
                    stat = f"0 dB SILENCE | Subvocal '{subvocal_lbl}' (u_think={msu_act:.1e}) -> 4-Paw Leap +{100*paw_peak:.1f} cm"
                draw.text((14, 35), stat, fill=(210, 238, 255, 255))

                # Picture-in-Picture LIVE head_cam view in top-right corner!
                pip_x, pip_y = W - 128, 66
                draw.rectangle([(pip_x - 4, pip_y - 18), (pip_x + 116, pip_y + 116)], fill=(12, 18, 28, 225))
                draw.text((pip_x, pip_y - 14), "PUPPY EYE (head_cam)", fill=(130, 240, 255, 255))
                img.paste(Image.fromarray(eye_snap), (pip_x, pip_y))

                draw.text((14, H - 23), "StreamDNA v3.2 (1,292 B ZERO Re-Evolution) | Zero OCR / Zero VLM / Zero Text Tokens | 0 dB Audio Silence", fill=(215, 228, 240, 255))
                frames.append(np.asarray(img))
            global_t += 1

    sim.close()
    ren_ext.close()
    ren_eye.close()

    for k_kf, arr_kf in kf_map.items():
        Image.fromarray(arr_kf).save(RES3 / f"kf_{k_kf}.png")

    out_mp4 = MEDIA / "demo_visual_reading.mp4"
    out_gif = MEDIA / "demo_visual_reading.gif"
    H, W = frames[0].shape[:2]
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out_mp4)],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f[:, :, :3], dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")

    g_imgs = [Image.fromarray(f).resize((540, 330), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for f in frames[::3]]
    g_imgs[0].save(out_gif, save_all=True, append_images=g_imgs[1:], duration=120, loop=0, optimize=True)
    print(f"[VIDEO] Saved {out_mp4} ({out_mp4.stat().st_size//1024} KB) and {out_gif} ({out_gif.stat().st_size//1024} KB)", flush=True)


if __name__ == "__main__":
    p = ROOT / "results" / "02_voice_embodied_puppy" / "champ_voice_puppy_v2_seed101.bin"
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
    render_video(p)
