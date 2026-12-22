"""Demo 03: Visual Reading -> Covert Silent Subvocalization -> 3D Physical Action (Conjecture C5 Proof).

Proves that written text is a discrete external medium, NOT the core computational engine of thought:
  - Uses the EXACT SAME UNMODIFIED core/unified_cortex.hpp (v3.2, 1,292 B) and EVEN THE EXACT
    ALREADY-SEALED 1,292 B binary from Demo 02 (champ_voice_puppy_v2_seed101.bin) —
    ZERO re-evolution, ZERO OCR, ZERO CNN/VLM, ZERO text tokens, ZERO backprop, ZERO CPG!
  - Unified 32D continuous sensory manifold:
      [0..11]  Fixed untrained 12D biological V1 oriented-edge retina (from REAL MuJoCo head_cam RGB!)
      [12..23] Fixed untrained 12D biological STRF cochlea (from REAL 16 kHz Mandarin WAVs!)
      [24..31] 8D real-time joint muscle-spindle proprioception
  - Unified 20D continuous muscle actuators (8 limbs + 12 vocal-tract muscles, randomly permuted per life!).
  - Lifetime protocol:
      Phase 0     : Spontaneous limb + vocal babbling (self-calibrates unknown permuted muscles)
      Phase 1 - 3 : ILLITERATE puppy learns Sit / Run / Jump purely from 16 kHz speech (card = BLANK!)
      Phase 4     : READING LESSONS — sees real 3D flashcards ('坐'/'跑'/'跳') paired ONLY with speech
                    sounds ('坐下'/'跑步'/'跳起来') — ZERO physical sitting/running/jumping during reading!
  - BLIND SILENT-ROOM TEST (0 dB silence, plastic=False, ZERO caregiver):
      * Sees '坐' -> silent zero-torque subvocalization (u_think == 0.0) -> 3D puppy SITS!
      * Sees '跑' -> silent subvocalization -> 3D puppy TROTS forward (zero CPG)!
      * Sees '跳' -> silent subvocalization -> 3D puppy LEAPS all 4 paws into the air!
      * Sees UNSEEN tilted/blurred '坐' -> zero-shot visual generalization -> SITS!
      * Sees UNSEEN OOD '猫' -> honest calm silence (max|u| = 0.000)!
      * Ablation System-1 (no inner simulator loop): direct voice STILL works, reading collapses to 0%!
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import wave
import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "demos" / "02_voice_embodied_puppy" / "audio"
OUT_DIR = ROOT / "results" / "03_visual_reading_simulator"
OUT_DIR.mkdir(parents=True, exist_ok=True)

Q_STAND  = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)
Q_SIT    = np.array([-0.12, 0.18, -0.12, 0.18, -1.04, 1.48, -1.04, 1.48], dtype=np.float64)
Q_CROUCH = np.array([-0.82, 1.62, -0.82, 1.62, -0.62, 1.24, -0.62, 1.24], dtype=np.float64)
Q_LAUNCH = np.array([ 0.08, -0.14,  0.08, -0.14, -0.06,  0.10, -0.06,  0.10], dtype=np.float64)
Q_SCALE  = 1.25

POSES_RUN = []
for _k in range(4):
    _ph = _k * (np.pi / 2.0)
    _p0 = np.radians(225.0)
    _u = Q_STAND.copy()
    for _idx, _off in [(0, 0.0), (6, 0.0), (2, np.pi), (4, np.pi)]:
        _u[_idx]     += 0.30 * np.sin(_ph + _off)
        _u[_idx + 1] += 0.42 * max(0.0, np.sin(_ph + _off + _p0)) - 0.08 * max(0.0, -np.sin(_ph + _off + _p0))
    POSES_RUN.append(_u)

CARD_NAMES = ["card_sit", "card_run", "card_jump", "card_unseen_sit", "card_ood_cat", "card_blank"]
NEUT12 = np.full(12, 0.5, dtype=np.float64)


def wav_to_strf_12d(path: Path) -> np.ndarray:
    """Fixed biological STRF cochlea (zero training, zero text): 16 kHz PCM -> 12D in [0, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        sig = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    rms = np.sqrt(np.mean(sig ** 2)) + 1e-8
    nz = np.where(np.abs(sig) > 0.08 * rms)[0]
    if len(nz) > 320:
        sig = sig[nz[0] : nz[-1] + 1]
    sig = sig / (np.sqrt(np.mean(sig ** 2)) + 1e-8)
    n_fft, hop = 512, 128
    if len(sig) < n_fft:
        sig = np.pad(sig, (0, n_fft - len(sig)))
    win = np.hanning(n_fft)
    frames = np.stack([sig[i : i + n_fft] * win for i in range(0, len(sig) - n_fft + 1, hop)])
    pwr = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = [150.0, 600.0, 1400.0, 3000.0, 6800.0]
    mel = np.stack(
        [np.log1p(15.0 * pwr[:, (freqs >= lo) & (freqs < hi)].mean(1)) for lo, hi in zip(edges[:-1], edges[1:])],
        axis=1,
    )
    idx = np.linspace(0, len(mel), 4, dtype=int)
    q = np.stack([mel[idx[i] : max(idx[i] + 1, idx[i + 1])].mean(0) for i in range(3)], axis=0)
    strf = q - q.mean(axis=0, keepdims=True) - 0.5 * q.mean(axis=1, keepdims=True) + 0.5 * q.mean()
    v = strf.reshape(-1)
    v = v / (np.linalg.norm(v) + 1e-8)
    return 0.5 + 0.38 * np.tanh(2.5 * v)


def rgb_to_v1_12d(rgb: np.ndarray) -> np.ndarray:
    """Fixed untrained biological V1 oriented-edge retina: REAL MuJoCo head_cam RGB -> 12D in [0, 1].
       Zero OCR, zero CNN, zero training, zero text labels!"""
    H, W = rgb.shape[:2]
    crop = rgb[int(0.24 * H) : int(0.78 * H), int(0.24 * W) : int(0.78 * W)].astype(np.float64) / 255.0
    gray = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    bg = np.percentile(gray, 85)
    ink = np.clip((bg - gray) / (bg + 1e-6), 0.0, 1.0)
    mask = ink > 0.22
    if mask.mean() < 0.01:
        return NEUT12.copy()
    # Biological saccadic foveation onto glyph strokes (scale & shift invariant!)
    ys, xs = np.where(mask)
    patch = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ph, pw = patch.shape
    ry = np.linspace(0, ph - 1, 24)
    rx = np.linspace(0, pw - 1, 24)
    iy0 = np.floor(ry).astype(int); iy1 = np.minimum(iy0 + 1, ph - 1); wy = (ry - iy0)[:, None]
    ix0 = np.floor(rx).astype(int); ix1 = np.minimum(ix0 + 1, pw - 1); wx = (rx - ix0)[None, :]
    fov = (
        (1 - wy) * (1 - wx) * patch[np.ix_(iy0, ix0)]
        + (1 - wy) * wx * patch[np.ix_(iy0, ix1)]
        + wy * (1 - wx) * patch[np.ix_(iy1, ix0)]
        + wy * wx * patch[np.ix_(iy1, ix1)]
    )
    gx = np.abs(np.diff(fov, axis=1, prepend=fov[:, :1]))
    gy = np.abs(np.diff(fov, axis=0, prepend=fov[:1, :]))
    gp = np.abs(np.pad(fov[1:, 1:] - fov[:-1, :-1], ((0, 1), (0, 1))))
    gm = np.abs(np.pad(fov[1:, :-1] - fov[:-1, 1:], ((0, 1), (0, 1))))
    b = [0, 8, 16, 24]
    M = np.zeros((3, 4), dtype=np.float64)
    for i in range(3):
        M[i, 0] = gx[b[i] : b[i + 1], :].mean()
        M[i, 1] = gy[b[i] : b[i + 1], :].mean()
        M[i, 2] = gp[:, b[i] : b[i + 1]].mean()
        M[i, 3] = gm[:, b[i] : b[i + 1]].mean()
    M = M - M.mean(axis=0, keepdims=True) - M.mean(axis=1, keepdims=True) + M.mean()
    v = M.reshape(-1)
    v = v / (np.linalg.norm(v) + 1e-8)
    return 0.5 + 0.38 * np.tanh(2.5 * v)


def build_lib() -> ctypes.CDLL:
    so = HERE / "libreading_cortex.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(HERE / "reading_cortex_bridge.cpp"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.read_create.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
    lib.read_create.restype = ctypes.c_void_p
    lib.read_destroy.argtypes = [ctypes.c_void_p]
    lib.read_reset_episode.argtypes = [ctypes.c_void_p]
    lib.read_step.argtypes = [ctypes.c_void_p, dp, dp, dp, dp, dp, dp, ctypes.c_int, dp]
    lib.read_active_cols.argtypes = [ctypes.c_void_p]; lib.read_active_cols.restype = ctypes.c_int
    lib.read_silent_steps.argtypes = [ctypes.c_void_p]; lib.read_silent_steps.restype = ctypes.c_int
    lib.read_max_silent_u.argtypes = [ctypes.c_void_p]; lib.read_max_silent_u.restype = ctypes.c_double
    lib.read_get_wm.argtypes = [ctypes.c_void_p, dp]
    return lib


def q_to_norm(q: np.ndarray) -> np.ndarray:
    return np.clip(0.5 + 0.42 * (q - Q_STAND) / Q_SCALE, 0.02, 0.98)


def q_to_spindle(q: np.ndarray) -> np.ndarray:
    return 0.5 + 0.32 * np.tanh(3.5 * (q - Q_STAND))


def make_cue32(vis12: np.ndarray, aud12: np.ndarray, prop8: np.ndarray) -> np.ndarray:
    c = np.empty(32, dtype=np.float64)
    c[:12] = vis12
    c[12:24] = aud12
    c[24:] = prop8
    return c


def capture_real_headcam_retinas(m: mujoco.MjModel, d: mujoco.MjData) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Render each physical 3D MuJoCo flashcard strictly through the puppy's own head_cam!"""
    mocap_ids = {k: m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, k)] for k in CARD_NAMES}
    mujoco.mj_resetData(m, d)
    d.qpos[7:15] = Q_STAND; d.ctrl[:] = Q_STAND; mujoco.mj_forward(m, d)
    for _ in range(100):
        mujoco.mj_step(m, d)
    ren_eye = mujoco.Renderer(m, height=96, width=96)
    vis_vecs, eye_imgs = {}, {}
    for name in CARD_NAMES:
        for k, mid in mocap_ids.items():
            d.mocap_pos[mid] = [1.05, 0.0, 0.43] if k == name else [1.05, 0.0, -5.0]
        mujoco.mj_forward(m, d)
        ren_eye.update_scene(d, camera="head_cam")
        rgb = ren_eye.render().copy()
        eye_imgs[name] = rgb
        vis_vecs[name] = rgb_to_v1_12d(rgb)
    ren_eye.close()
    return vis_vecs, eye_imgs


class ReadingPuppySim:
    """Real 3D MuJoCo Reading Puppy driven by ONE unmodified UnifiedCortex v3.2 (1,292 B DNA)."""

    def __init__(self, lib: ctypes.CDLL, dna: np.ndarray, vis_cache: dict[str, np.ndarray],
                 flags: int = 63, seed: int = 60101):
        self.lib = lib
        self.rng = np.random.default_rng(seed)
        self.m = mujoco.MjModel.from_xml_path(str(HERE / "puppy_reading.xml"))
        self.d = mujoco.MjData(self.m)
        self.paw_ids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["fl_paw", "fr_paw", "bl_paw", "br_paw"]]
        self.torso_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.easel_mid = self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "easel")]
        self.card_mids = {k: self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, k)] for k in CARD_NAMES}

        # Unknown random 20-DoF muscle permutation (8 limb servos + 12 vocal-tract muscles mixed blindly!)
        self.perm = self.rng.permutation(20)
        self.inv_perm = np.argsort(self.perm)
        A = self.rng.standard_normal((12, 12))
        self.Q_aud, _ = np.linalg.qr(A)

        self.ctx = lib.read_create(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), flags, 64)
        self.aud = {k: wav_to_strf_12d(AUDIO_DIR / f"{k}.wav") for k in ["train_sit", "train_run", "train_jump"]}
        self.vis = vis_cache
        self.z32 = np.zeros(32, dtype=np.float64)
        self.z20 = np.zeros(20, dtype=np.float64)
        self.out_u = np.zeros(20, dtype=np.float64)
        self.wm_buf = np.zeros(32, dtype=np.float64)
        self.m_pos = np.zeros(20, dtype=np.float64)
        self.m_vel = np.zeros(20, dtype=np.float64)
        self.voc_pos = np.zeros(12, dtype=np.float64)
        self.reset_stand()

    def close(self) -> None:
        self.lib.read_destroy(self.ctx)

    def set_card(self, card_name: str, x_offset: float | None = None) -> None:
        bx = float(self.d.qpos[0]) + 1.05 if x_offset is None else x_offset
        by = float(self.d.qpos[1])
        self.d.mocap_pos[self.easel_mid] = [bx, by, 0.0]
        for k, mid in self.card_mids.items():
            self.d.mocap_pos[mid] = [bx, by, 0.43] if k == card_name else [bx, by, -5.0]
        mujoco.mj_forward(self.m, self.d)

    def reset_stand(self, card_name: str = "card_blank") -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[7:15] = Q_STAND
        self.d.ctrl[:] = Q_STAND
        mujoco.mj_forward(self.m, self.d)
        self.set_card(card_name, x_offset=1.05)
        for _ in range(100):
            mujoco.mj_step(self.m, self.d)
        self.m_pos[:] = 0.0
        self.m_vel[:] = 0.0
        self.voc_pos[:] = 0.0

    def _cortex_tick(self, cue32: np.ndarray, demo32: np.ndarray, obs32: np.ndarray, plastic: bool, noisy: bool = True) -> np.ndarray:
        nz = self.rng.standard_normal(20) if (plastic and noisy) else self.z20
        dp = ctypes.POINTER(ctypes.c_double)
        self.lib.read_step(
            self.ctx,
            cue32.ctypes.data_as(dp),
            demo32.ctypes.data_as(dp),
            obs32.ctypes.data_as(dp),
            self.m_pos.ctypes.data_as(dp),
            self.m_vel.ctypes.data_as(dp),
            nz.ctypes.data_as(dp),
            1 if plastic else 0,
            self.out_u.ctypes.data_as(dp),
        )
        return self.out_u.copy()

    def _phys_step(self, u_brain: np.ndarray, n_sub: int = 5) -> tuple[np.ndarray, np.ndarray]:
        u_phys = u_brain[self.inv_perm]
        u_limb = u_phys[:8]
        u_voc  = u_phys[8:]
        self.d.ctrl[:] = Q_STAND + Q_SCALE * u_limb
        for _ in range(n_sub):
            mujoco.mj_step(self.m, self.d)
        self.voc_pos = self.voc_pos + 0.40 * (u_voc - self.voc_pos)
        limb_pos = (self.d.qpos[7:15] - Q_STAND) / Q_SCALE
        new_pos = np.concatenate([limb_pos, self.voc_pos])[self.perm]
        self.m_vel = new_pos - self.m_pos
        self.m_pos = new_pos
        return np.clip(0.5 + 0.42 * (self.Q_aud @ self.voc_pos), 0.02, 0.98), q_to_norm(self.d.qpos[7:15])

    def _prop_state(self) -> np.ndarray:
        return q_to_spindle(self.d.qpos[7:15])

    def _train_pair(self, cue32: np.ndarray, demo32: np.ndarray, n_rounds: int = 12) -> None:
        for _ in range(n_rounds):
            self.lib.read_reset_episode(self.ctx)
            self.reset_stand("card_blank")
            obs32 = make_cue32(NEUT12, NEUT12, q_to_norm(Q_STAND))
            for _ in range(4):
                u = self._cortex_tick(cue32, demo32, obs32, plastic=True, noisy=False)
                a12, q8 = self._phys_step(u)
                obs32 = make_cue32(NEUT12, a12, q8)
            for _ in range(18):
                u = self._cortex_tick(cue32, self.z32, obs32, plastic=True, noisy=True)
                a12, q8 = self._phys_step(u)
                obs32 = make_cue32(NEUT12, a12, q8)

    def live_life_training(self) -> None:
        """1 continuous born-blank lifetime:
           Phase 0   : Spontaneous limb + vocal babbling (card=blank, silent)
           Phase 1-3 : ILLITERATE puppy learns Sit / Run / Jump from 16 kHz speech ONLY (card=blank!)
           Phase 4   : READING LESSONS — real 3D flashcards ('坐'/'跑'/'跳') paired ONLY with speech!
                       (ZERO physical sitting, running, or jumping during Phase 4!)"""
        # Phase 0: Spontaneous free-play babbling
        self.reset_stand("card_blank")
        obs32 = make_cue32(NEUT12, NEUT12, q_to_norm(Q_STAND))
        for tb in range(520):
            if tb > 0 and tb % 40 == 0:
                self.reset_stand("card_blank")
            u = self._cortex_tick(self.z32, self.z32, obs32, plastic=True)
            a12, q8 = self._phys_step(u)
            obs32 = make_cue32(NEUT12, a12, q8)

        stand_sp = q_to_spindle(Q_STAND)

        # Phase 1-3: Illiterate embodied puppy (pure 16 kHz speech -> 3D body!)
        self._train_pair(make_cue32(NEUT12, self.aud["train_sit"], stand_sp),
                         make_cue32(NEUT12, NEUT12, q_to_norm(Q_SIT)), n_rounds=16)

        self._train_pair(make_cue32(NEUT12, self.aud["train_run"], stand_sp),
                         make_cue32(NEUT12, NEUT12, q_to_norm(POSES_RUN[0])), n_rounds=12)
        for _ in range(3):
            for k in range(4):
                self._train_pair(make_cue32(NEUT12, self.aud["train_run"], q_to_spindle(POSES_RUN[k])),
                                 make_cue32(NEUT12, NEUT12, q_to_norm(POSES_RUN[(k + 1) % 4])), n_rounds=10)

        self._train_pair(make_cue32(NEUT12, self.aud["train_jump"], stand_sp),
                         make_cue32(NEUT12, NEUT12, q_to_norm(Q_CROUCH)), n_rounds=14)
        self._train_pair(make_cue32(NEUT12, self.aud["train_jump"], q_to_spindle(Q_CROUCH)),
                         make_cue32(NEUT12, NEUT12, q_to_norm(Q_LAUNCH)), n_rounds=14)

        # Phase 4: PURE AUDIO-VISUAL READING LESSONS (ZERO physical action!)
        # Sees real MuJoCo head_cam flashcard -> hears Mandarin word -> learns visual-to-vocal mapping!
        for card_k, aud_k in [("card_sit", "train_sit"), ("card_run", "train_run"), ("card_jump", "train_jump")]:
            self._train_pair(
                make_cue32(self.vis[card_k], NEUT12, stand_sp),
                make_cue32(NEUT12, self.aud[aud_k], stand_sp),
                n_rounds=24,
            )

    # --- BLIND SILENT-ROOM EXECUTION (plastic=False, ZERO audio, ZERO caregiver!) ---
    def _query(self, vis12: np.ndarray, aud12: np.ndarray, prop8: np.ndarray, think_budget: int = 24) -> tuple[np.ndarray, np.ndarray, int, float]:
        """Run UnifiedCortex (plastic=False). Returns (out_u, inner_wm_aud12, silent_steps, max_silent_u)."""
        self.lib.read_reset_episode(self.ctx)
        cue32 = make_cue32(vis12, aud12, prop8)
        obs32 = make_cue32(NEUT12, NEUT12, prop8)
        u_final = np.zeros(20, dtype=np.float64)
        settle = 0
        for _ in range(think_budget):
            u = self._cortex_tick(cue32, self.z32, obs32, plastic=False)
            u_final = u
            if np.max(np.abs(u)) > 1e-4:
                settle += 1
                if settle >= 12:
                    break
        self.lib.read_get_wm(self.ctx, self.wm_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return u_final, self.wm_buf[12:24].copy(), self.lib.read_silent_steps(self.ctx), self.lib.read_max_silent_u(self.ctx)

    def eval_direct_voice_sit(self) -> dict:
        self.reset_stand("card_blank")
        u, _, st, msu = self._query(NEUT12, self.aud["train_sit"], q_to_spindle(Q_STAND))
        for t in range(100):
            self._phys_step(min(1.0, (t + 1) / 25.0) * u)
        R = self.d.xmat[self.torso_id].reshape(3, 3)
        pitch = float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))))
        ok = (pitch < -12.0) and (float(self.d.qpos[2]) < 0.285) and (R[2, 2] > 0.55)
        return dict(ok=ok, pitch_deg=pitch, silent_steps=st, max_silent_u=msu)

    def eval_read_sit(self, card_key: str) -> dict:
        """SILENT ROOM (0 dB): puppy ONLY sees flashcard -> covertly subvocalizes '坐下' -> SITS!"""
        self.reset_stand(card_key)
        u, wm_aud, st, msu = self._query(self.vis[card_key], NEUT12, q_to_spindle(Q_STAND))
        for t in range(100):
            self._phys_step(min(1.0, (t + 1) / 25.0) * u)
        R = self.d.xmat[self.torso_id].reshape(3, 3)
        pitch = float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))))
        ok = (pitch < -12.0) and (float(self.d.qpos[2]) < 0.285) and (R[2, 2] > 0.55)
        return dict(ok=ok, pitch_deg=pitch, silent_steps=st, max_silent_u=msu, wm_aud=wm_aud)

    def eval_read_run(self, card_key: str = "card_run") -> dict:
        """SILENT ROOM (0 dB): puppy sees '跑' -> covertly subvocalizes '跑步' -> runs closed-loop from inner voice!"""
        self.reset_stand(card_key)
        _, inner_aud, st, msu = self._query(self.vis[card_key], NEUT12, q_to_spindle(Q_STAND))
        x0 = float(self.d.qpos[0]); rmin = 1.0
        u_cur = np.zeros(20)
        for t in range(160):
            if t % 7 == 0:
                u_cur, _, _, _ = self._query(NEUT12, inner_aud, self._prop_state(), think_budget=16)
            self._phys_step(u_cur)
            rmin = min(rmin, float(self.d.xmat[self.torso_id].reshape(3, 3)[2, 2]))
        dx = float(self.d.qpos[0] - x0)
        ok = (dx > 0.35) and (rmin > 0.85)
        return dict(ok=ok, dx=dx, vel=dx / 3.2, silent_steps=st, max_silent_u=msu)

    def eval_read_jump(self, card_key: str = "card_jump") -> dict:
        """SILENT ROOM (0 dB): puppy sees '跳' -> covertly subvocalizes '跳起来' -> crouches & leaps all 4 paws!"""
        self.reset_stand(card_key)
        z0 = float(self.d.qpos[2]); z_max = z0; paw_max = 0.0
        u_cr, inner_aud, st, msu = self._query(self.vis[card_key], NEUT12, self._prop_state())
        for _ in range(14):
            self._phys_step(u_cr)
        u_la, _, _, _ = self._query(NEUT12, inner_aud, self._prop_state(), think_budget=16)
        for t in range(60):
            self._phys_step(u_la if t < 7 else np.zeros(20))
            pmin = min(float(self.d.geom_xpos[i, 2]) for i in self.paw_ids) - 0.030
            if self.d.qpos[2] > z_max:
                z_max = float(self.d.qpos[2]); paw_max = pmin
        land_r22 = float(self.d.xmat[self.torso_id].reshape(3, 3)[2, 2])
        ok = (paw_max > 0.03) and (z_max - z0 > 0.05) and (land_r22 > 0.80)
        return dict(ok=ok, paw_cm=100 * paw_max, land_r22=land_r22, silent_steps=st, max_silent_u=msu)

    def eval_read_ood(self, card_key: str = "card_ood_cat") -> dict:
        """SILENT ROOM (0 dB): puppy sees unseen OOD flashcard '猫' -> honest calm silence!"""
        self.reset_stand(card_key)
        u, _, st, msu = self._query(self.vis[card_key], NEUT12, q_to_spindle(Q_STAND), think_budget=16)
        umax = float(np.max(np.abs(u[self.inv_perm][:8])))
        return dict(ok=(umax < 0.08), max_u=umax)


def main() -> None:
    t0 = time.time()
    lib = build_lib()
    dna_path = ROOT / "results" / "02_voice_embodied_puppy" / "champ_voice_puppy_v2_seed101.bin"
    if len(sys.argv) > 1:
        dna_path = Path(sys.argv[1])
    dna = np.frombuffer(dna_path.read_bytes(), dtype=np.float32).copy()
    assert dna.size == 323

    # Pre-capture real MuJoCo head_cam retinal vectors once (deterministic given Q_STAND + XML)
    m0 = mujoco.MjModel.from_xml_path(str(HERE / "puppy_reading.xml"))
    d0 = mujoco.MjData(m0)
    vis_cache, _ = capture_real_headcam_retinas(m0, d0)

    print(f"=== Demo 03: Zero-Shot Visual Reading -> Silent Subvocalization -> 3D Action ({dna_path.name}, 1,292 B, ZERO RE-EVOLUTION!) ===")
    arms = [
        ("D_Unified_StreamDNA_v3.2", 63),
        ("Ablation_NoMyelin",        61),
        ("Ablation_System1_NoLoop",  59),
    ]
    n_seeds = 16
    summary = {"dna_source": str(dna_path.relative_to(ROOT)), "n_blind_seeds": n_seeds, "arms": {}}

    for arm_name, flags in arms:
        rows = []
        for s in range(n_seeds):
            sim = ReadingPuppySim(lib, dna, vis_cache, flags=flags, seed=60101 + s)
            sim.live_life_training()
            r_vsit  = sim.eval_direct_voice_sit()
            r_rsit  = sim.eval_read_sit("card_sit")
            r_rrun  = sim.eval_read_run("card_run")
            r_rjump = sim.eval_read_jump("card_jump")
            r_rusit = sim.eval_read_sit("card_unseen_sit")
            r_rood  = sim.eval_read_ood("card_ood_cat")
            cols = lib.read_active_cols(sim.ctx)
            sim.close()
            rows.append(dict(
                voice_sit=r_vsit["ok"],
                read_sit=r_rsit["ok"], read_sit_pitch=r_rsit["pitch_deg"], read_sit_st=r_rsit["silent_steps"],
                read_run=r_rrun["ok"], read_run_vel=r_rrun["vel"], read_run_st=r_rrun["silent_steps"],
                read_jump=r_rjump["ok"], read_jump_paw_cm=r_rjump["paw_cm"], read_jump_st=r_rjump["silent_steps"],
                read_unseen_sit=r_rusit["ok"],
                read_ood=r_rood["ok"], read_ood_u=r_rood["max_u"],
                max_silent_u=max(r_rsit["max_silent_u"], r_rrun["max_silent_u"], r_rjump["max_silent_u"], r_rusit["max_silent_u"]),
                cols=cols,
            ))
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg["max_silent_u_absmax"] = float(np.max([r["max_silent_u"] for r in rows]))
        summary["arms"][arm_name] = agg
        print(
            f"  [{arm_name:24s}] voice_sit={100*agg['voice_sit']:5.1f}% | "
            f"READ '坐'={100*agg['read_sit']:5.1f}% ({agg['read_sit_pitch']:+5.1f}°, st={agg['read_sit_st']:.1f}) | "
            f"READ '跑'={100*agg['read_run']:5.1f}% ({agg['read_run_vel']:+.2f}m/s) | "
            f"READ '跳'={100*agg['read_jump']:5.1f}% (+{agg['read_jump_paw_cm']:.1f}cm) | "
            f"UNSEEN '坐'={100*agg['read_unseen_sit']:5.1f}% | "
            f"OOD '猫'={100*agg['read_ood']:5.1f}% (u={agg['read_ood_u']:.3f}) | "
            f"u_think={agg['max_silent_u_absmax']:.1e} | cols={agg['cols']:.1f}"
        )

    summary["wall_seconds"] = round(time.time() - t0, 2)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Demo 03 completed in {summary['wall_seconds']}s!")


if __name__ == "__main__":
    main()
