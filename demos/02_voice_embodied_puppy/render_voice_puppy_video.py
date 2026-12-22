"""Render Broadcast-Grade 3D MuJoCo Video WITH REAL SYNCHRONIZED 16 kHz HUMAN SPEECH & BELL AUDIO:
  media/demo05_voice_puppy.mp4  (720x440, 25 fps, H.264 + AAC 16 kHz real Mandarin voice + bell)
  media/demo05_voice_puppy.gif  (compact README preview)

6 Continuous Blind-Test Acts (ZERO text, ZERO Whisper, ZERO caregiver, ZERO backprop):
  1. Real 16 kHz "坐下" (SIT)     -> puppy sits cleanly (hindquarters down, head up)
  2. Real 16 kHz "跑步" (RUN)     -> puppy stands up & trots forward (closed-loop, zero CPG!)
  3. Real 16 kHz "跳起来" (JUMP)  -> puppy crouches & leaps all 4 orange paws clear off floor
  4. Unseen OOD "苹果" (APPLE)    -> honest calm standing silence (max|u| = 0.000)
  5. Unseen Voice "坐下"          -> anti-forgetting + new-voice generalization
  6. ONLY "铃声" (BELL, 2-hop!)   -> silent internal recall (u_think = 0.000) -> 3D puppy SITS!
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import wave
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
AUDIO_DIR = HERE / "audio"
RES2 = ROOT / "results" / "02_voice_embodied_puppy"
MEDIA = ROOT / "media"
MEDIA.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
import run_voice_puppy as rvp

SR = 16000
FPS = 25


def load_wav_f32(name: str) -> np.ndarray:
    with wave.open(str(AUDIO_DIR / f"{name}.wav"), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def render_video(dna_path: Path, blind_seed: int = 50102) -> None:
    lib = rvp.build_lib()
    dna = np.frombuffer(dna_path.read_bytes(), dtype=np.float32).copy()
    sim = rvp.VoicePuppySim(lib, dna, flags=63, seed=blind_seed)
    sim.live_life_training()
    active_cols = lib.puppy_active_cols(sim.ctx)
    print(f"[VIDEO] Puppy born blank & trained online ({active_cols} SparseCortex columns recruited). Recording 6 blind acts...", flush=True)

    ren = mujoco.Renderer(sim.m, height=440, width=720)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.48
    cam.elevation = -17.0
    cam.azimuth = 128.0
    sim.reset_stand()
    cam.lookat[:] = [sim.d.qpos[0], sim.d.qpos[1], 0.22]

    # Timeline @ 50 Hz (each frame captured every 2 ticks = 25 fps)
    # Acts: (label_en, wav_key, mode, n_ticks, badge_rgb)
    acts = [
        ("ACT 1: Raw 16kHz Voice 'Zuo-Xia' (SIT)",               "train_sit",  "sit",  180, (14, 125, 165)),
        ("ACT 2: Raw 16kHz Voice 'Pao-Bu' (RUN - Zero CPG!)",    "train_run",  "run",  200, (28, 148, 86)),
        ("ACT 3: Raw 16kHz Voice 'Tiao-Qi-Lai' (JUMP!)",         "train_jump", "jump", 150, (215, 118, 22)),
        ("ACT 4: Unseen OOD Voice 'Ping-Guo' -> Honest Silence", "ood_apple",  "ood",  130, (98, 108, 122)),
        ("ACT 5: Unseen Speaker Voice 'Zuo-Xia' (Anti-Forget)",  "unseen_sit", "sit",  160, (108, 72, 162)),
        ("ACT 6: ONLY Brass Bell (2-Hop Recall: Bell -> SIT!)",  "bell",       "bell", 200, (195, 48, 42)),
    ]
    total_ticks = sum(a[3] for a in acts)
    audio_track = np.zeros(int(total_ticks * 0.02 * SR) + SR, dtype=np.float32)

    frames = []
    kf_map = {}
    t_trace, pitch_tr, x_tr, z_tr, paw_tr, act_id_tr = [], [], [], [], [], []
    global_t = 0
    for act_idx, (act_title, wav_key, mode, n_ticks, col) in enumerate(acts):
        # Mix actual 16 kHz audio clip right at the onset of this act!
        clip = load_wav_f32(wav_key)
        s0 = int(global_t * 0.02 * SR)
        audio_track[s0 : s0 + len(clip)] += 0.92 * clip

        # Smoothly transition to stand before each new act (except continuous Sit->Run!)
        if mode in ("jump", "ood", "bell"):
            for _ in range(30):
                sim._phys_step(np.zeros(20))
                cam.lookat[0] += 0.05 * (sim.d.qpos[0] - cam.lookat[0])
                cam.lookat[1] += 0.05 * (sim.d.qpos[1] - cam.lookat[1])

        u_cmd = np.zeros(20)
        u_la = np.zeros(20)
        st_act = 0; msu_act = 0.0
        z0_act = float(sim.d.qpos[2]); x0_act = float(sim.d.qpos[0])
        paw_peak = 0.0
        audio_ticks = int(len(clip) / SR * 50) + 6

        if mode in ("sit", "bell", "ood"):
            u_cmd, st_act, msu_act = sim._query_command(sim.aud[wav_key], rvp.q_to_spindle(rvp.Q_STAND), think_budget=24)

        for lt in range(n_ticks):
            # Brief 0.24s natural listening pause while voice begins before acting
            if lt < 12:
                u_now = np.zeros(20)
            elif mode in ("sit", "bell"):
                ramp = min(1.0, (lt - 12) / 22.0)
                u_now = ramp * u_cmd
            elif mode == "ood":
                u_now = u_cmd
            elif mode == "run":
                if (lt - 12) % 7 == 0:
                    u_cmd, _, _ = sim._query_command(sim.aud[wav_key], sim._prop_state(), think_budget=16)
                u_now = u_cmd
            elif mode == "jump":
                jt = lt - 12
                if jt == 0:
                    u_cmd, _, _ = sim._query_command(sim.aud[wav_key], sim._prop_state(), think_budget=16)
                if jt < 14:
                    u_now = u_cmd
                elif jt == 14:
                    u_la, _, _ = sim._query_command(sim.aud[wav_key], sim._prop_state(), think_budget=16)
                    u_now = u_la
                elif jt < 21:
                    u_now = u_la
                else:
                    u_now = np.zeros(20)
            else:
                u_now = np.zeros(20)

            sim._phys_step(u_now)
            pmin = min(float(sim.d.geom_xpos[i, 2]) for i in sim.paw_ids) - 0.030
            is_new_jump_peak = (mode == "jump" and pmin > paw_peak)
            paw_peak = max(paw_peak, pmin)

            R_tr = sim.d.xmat[1].reshape(3, 3)
            pitch_now = float(np.degrees(np.arcsin(np.clip(-R_tr[2, 0], -1.0, 1.0))))
            t_trace.append(global_t * 0.02); pitch_tr.append(pitch_now)
            x_tr.append(float(sim.d.qpos[0])); z_tr.append(float(sim.d.qpos[2]))
            paw_tr.append(pmin); act_id_tr.append(act_idx)

            # Smooth low-pass camera (rock-steady horizon + gentle 3/4 side-angle tracking!)
            cam.lookat[0] += 0.05 * (sim.d.qpos[0] - cam.lookat[0])
            cam.lookat[1] += 0.05 * (sim.d.qpos[1] - cam.lookat[1])
            yaw_deg = float(np.degrees(np.arctan2(R_tr[1, 0], R_tr[0, 0])))
            tgt_az = yaw_deg + 128.0
            d_az = ((tgt_az - cam.azimuth + 180.0) % 360.0) - 180.0
            cam.azimuth += 0.04 * d_az

            if is_new_jump_peak:
                ren.update_scene(sim.d, camera=cam)
                kf_map["jump"] = ren.render().copy()

            if global_t % 2 == 0:
                ren.update_scene(sim.d, camera=cam)
                raw_rgb = ren.render()
                if act_idx == 0 and lt == 110: kf_map["sit"] = raw_rgb.copy()
                if act_idx == 1 and lt == 120: kf_map["run"] = raw_rgb.copy()
                if act_idx == 5 and lt == 130: kf_map["bell"] = raw_rgb.copy()
                img = Image.fromarray(raw_rgb)
                draw = ImageDraw.Draw(img, "RGBA")
                W, H = img.size
                draw.rectangle([(0, 0), (W, 56)], fill=(12, 18, 28, 228))
                draw.rectangle([(0, H - 36), (W, H)], fill=(12, 18, 28, 228))

                R = sim.d.xmat[1].reshape(3, 3)
                pitch = float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))))
                dx_a = float(sim.d.qpos[0] - x0_act)

                # Top badge
                draw.rectangle([(10, 8), (W - 10, 30)], fill=(col[0], col[1], col[2], 235))
                draw.text((18, 13), f"{act_title}", fill=(255, 255, 255, 255))

                # Live telemetry row
                if mode == "bell" and lt < 40:
                    stat = f"M_theta SILENT RECALL: bell -> sit ({st_act} silent step, u_think={msu_act:.1e}) | pitch={pitch:+.1f} deg"
                elif mode in ("sit", "bell"):
                    stat = f"Zero-Text 1.29 KB DNA | {active_cols} cols | pitch={pitch:+.1f} deg | z={sim.d.qpos[2]:.2f}m | 0 Backprop"
                elif mode == "run":
                    stat = f"Closed-Loop Trot (Zero CPG!) | {active_cols} cols | dx={dx_a:+.2f}m | upright={R[2,2]:.3f}"
                elif mode == "jump":
                    stat = f"Closed-Loop Jump | {active_cols} cols | z={sim.d.qpos[2]:.2f}m | max paw clearance=+{100*paw_peak:.1f} cm"
                else:
                    um = float(np.max(np.abs(u_cmd[sim.inv_perm][:8])))
                    stat = f"Open-Set SparseCortex OOD Silence | max|u_limb|={um:.4f} | zero hallucinated motion"
                draw.text((14, 36), stat, fill=(210, 236, 255, 255))

                # Live audio indicator & mini waveform bar when sound is playing
                if lt < audio_ticks:
                    draw.rectangle([(W - 172, 66), (W - 12, 108)], fill=(12, 18, 28, 210))
                    draw.text((W - 162, 70), "LIVE 16kHz AUDIO", fill=(130, 240, 255, 255))
                    i_aud = int(lt * 0.02 * SR)
                    seg = clip[max(0, i_aud - 160) : min(len(clip), i_aud + 160)]
                    if len(seg) >= 16:
                        bins = np.array_split(np.abs(seg), 16)
                        for bi, b in enumerate(bins):
                            bh = int(min(18, 2 + 42 * float(np.mean(b))))
                            x0 = W - 160 + bi * 9
                            draw.rectangle([(x0, 102 - bh), (x0 + 6, 102)], fill=(56, 210, 245, 245))

                draw.text((14, H - 24), "StreamDNA v3.2 | 1,292 B Frozen DNA | Zero Text / Zero LLM / Zero Whisper / Zero Backprop | Real 16kHz Audio", fill=(215, 228, 240, 255))
                frames.append(np.asarray(img))
            global_t += 1

    sim.close()

    for k_kf, arr_kf in kf_map.items():
        Image.fromarray(arr_kf).save(RES2 / f"kf_{k_kf}.png")

    # Save 16 kHz WAV track, then encode raw RGB24 frames + real 16 kHz audio in one crisp ffmpeg pass!
    tmp_wav = RES2 / "_tmp_audio.wav"
    out_mp4 = MEDIA / "demo_voice_puppy.mp4"
    out_gif = MEDIA / "demo_voice_puppy.gif"

    n_samps = int(len(frames) / FPS * SR)
    aud_trim = np.clip(audio_track[:n_samps], -1.0, 1.0)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes((aud_trim * 32767.0).astype(np.int16).tobytes())

    H, W = frames[0].shape[:2]
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", str(tmp_wav),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
         "-c:a", "aac", "-b:a", "96k", "-shortest", str(out_mp4)],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f[:, :, :3], dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encoding failed")
    tmp_wav.unlink(missing_ok=True)

    # Compact GIF for GitHub README (~2.5 MB)
    g_imgs = [Image.fromarray(f).resize((540, 330), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for f in frames[::3]]
    g_imgs[0].save(out_gif, save_all=True, append_images=g_imgs[1:], duration=120, loop=0, optimize=True)
    print(f"[VIDEO] Saved {out_mp4} ({out_mp4.stat().st_size//1024} KB, WITH REAL 16kHz AUDIO!) and {out_gif} ({out_gif.stat().st_size//1024} KB)", flush=True)


if __name__ == "__main__":
    p = RES2 / "champ_voice_puppy_v2_seed101.bin"
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
    render_video(p)
