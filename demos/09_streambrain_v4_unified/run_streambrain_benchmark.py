"""Demo 09 Blind FP64 + Real 3D MuJoCo Audit: Grand-Unified StreamBrain v4.0 (512 B DNA).

Evaluates 3 independently evolved 512 B StreamBrain v4.0 genomes (evolved 100% on synthetic
worlds with ZERO MuJoCo, ZERO Mandarin WAVs, and ZERO sign priors!) across ALL 5 pillars of
embodied intelligence INSIDE ONE SINGLE LIVING StreamBrain INSTANCE per blind life:
  1. Pillar 1 (Stage-4): 8x8x4 Compositional Double-XOR Vision (Base, 3-Shot Novel, 25% Quad
     Occlusion, and Zero-Weight-Transport Top-Down Occluded Pixel R^2)
  2. Pillar 2 (Demo 02): Direct Real 16 kHz Mandarin Voice -> Real 3D MuJoCo Motor Control
     (Sit / Zero-CPG Run / 4-Paw Jump via Top-Down Muscle Completion on Layer 0)
  3. Pillar 3 (Demo 03): 2-Hop 0 dB Silent Visual Flashcard Reading -> Real 3D MuJoCo Actions
     (u_think === 0.0, vs 1-Hop System-1) + Open-Set OOD Silence (0-RBF!)
  4. Pillar 4 (Stage-3A): 4-Object Rapid Stream Working Memory across 3.0s & UNSEEN 4.5s
     Silence via Emergent L3 Morphogen tau(c_k) (spontaneous symmetry breaking vs FlatTau!)
  5. Pillar 5 (Stage-3C): Zero-Shot Real 3D MuJoCo 5 Hz Sparse Cliff-Canyon Counterfactual
     Dream Mode (H = 1 -> 2 -> 4 -> 8 + Unseen 2.5x Heavy 7.22 kg Puppy, u_think === 0.0)
     using StreamBrain's OWN top-down predictive completion as its forward physics world model!

Also audits the complete Unified 6 x 5 Causal Ablation Matrix:
  Full StreamBrain v4.0 | No-TopDown | Frozen-L2 | System-1 (1-Hop) | FlatTau | No-Dream (H=0)
"""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import subprocess
import time
import wave
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"
AUDIO_DIR = ROOT / "demos" / "02_voice_embodied_puppy" / "audio"
RES_DIR = ROOT / "results" / "09_streambrain_v4_unified"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [101, 202, 303]
N_LIVES = 12  # 3 seeds x 12 full unified real-3D-MuJoCo lives = 36 full lives per arm!
Y_WALL = 0.66

Q_STAND  = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)
Q_SIT    = np.array([-0.12, 0.18, -0.12, 0.18, -1.04, 1.48, -1.04, 1.48], dtype=np.float64)
Q_CROUCH = np.array([-0.82, 1.62, -0.82, 1.62, -0.62, 1.24, -0.62, 1.24], dtype=np.float64)
Q_LAUNCH = np.array([ 0.08, -0.14,  0.08, -0.14, -0.06,  0.10, -0.06,  0.10], dtype=np.float64)

PRIMS = [
    ("fwd",      0.34,  0.34, 0.44, [0.0, math.pi, math.pi, 0.0], True),
    ("curve_L",  0.04,  0.40, 0.46, [math.pi, 0.0, 0.0, math.pi], False),
    ("curve_R",  0.40,  0.04, 0.46, [0.0, math.pi, math.pi, 0.0], False),
    ("sharp_L", -0.18,  0.38, 0.44, [math.pi, 0.0, 0.0, math.pi], False),
    ("sharp_R",  0.38, -0.18, 0.44, [0.0, math.pi, math.pi, 0.0], False),
    ("back",    -0.24, -0.24, 0.36, [0.0, math.pi, math.pi, 0.0], True),
]

S_PAT = np.array([
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
    [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]],
    [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
], dtype=np.float64)
PART_S = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
OBJ_P = [
    [0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0],
    [0, 2, 1, 3], [1, 3, 0, 2],
    [2, 0, 3, 1], [3, 1, 2, 0],
]


def wav_to_strf_16d(path: Path) -> np.ndarray:
    """Fixed biological 16D STRF cochlea on real 16 kHz Mandarin WAV (zero ASR/text!)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        sig = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    rms = np.sqrt(np.mean(sig ** 2)) + 1e-8
    nz = np.where(np.abs(sig) > 0.08 * rms)[0]
    if len(nz) > 320:
        sig = sig[nz[0]:nz[-1] + 1]
    sig = sig / (np.sqrt(np.mean(sig ** 2)) + 1e-8)
    n_fft, hop = 512, 128
    if len(sig) < n_fft:
        sig = np.pad(sig, (0, n_fft - len(sig)))
    win = np.hanning(n_fft)
    frames = np.stack([sig[i:i + n_fft] * win for i in range(0, len(sig) - n_fft + 1, hop)])
    pwr = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = [150.0, 500.0, 1200.0, 2800.0, 6800.0]
    mel = np.stack(
        [np.log1p(15.0 * pwr[:, (freqs >= lo) & (freqs < hi)].mean(1)) for lo, hi in zip(edges[:-1], edges[1:])],
        axis=1,
    )
    idx = np.linspace(0, len(mel), 5, dtype=int)
    q = np.stack([mel[idx[i]:max(idx[i] + 1, idx[i + 1])].mean(0) for i in range(4)], axis=0)
    strf = q - q.mean(axis=0, keepdims=True) - 0.5 * q.mean(axis=1, keepdims=True) + 0.5 * q.mean()
    v = strf.reshape(-1)
    return v / (np.linalg.norm(v) + 1e-8)


def build_bridge() -> ctypes.CDLL:
    so = HERE / "libstreambrain_bridge.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
         str(HERE / "streambrain_bridge.cpp"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    lib.sb4_create.argtypes = [fp, ctypes.c_int, ctypes.c_uint64]
    lib.sb4_create.restype = ctypes.c_void_p
    lib.sb4_destroy.argtypes = [ctypes.c_void_p]
    lib.sb4_reset_blank.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.sb4_reset_wm.argtypes = [ctypes.c_void_p]
    lib.sb4_settle.argtypes = [
        ctypes.c_void_p, dp, dp, dp, dp, dp, dp, dp, dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.sb4_settle.restype = ctypes.c_double
    lib.sb4_train_vis_cls.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
    lib.sb4_predict_vis_cls.argtypes = [ctypes.c_void_p]
    lib.sb4_predict_vis_cls.restype = ctypes.c_int
    lib.sb4_read_and_act.argtypes = [ctypes.c_void_p, dp, dp, dp, ctypes.c_int, ctypes.c_int]
    lib.sb4_read_and_act.restype = ctypes.c_double
    lib.sb4_step_wm.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.sb4_step_wm.restype = ctypes.c_double
    lib.sb4_get_tau_profile.argtypes = [ctypes.c_void_p, dp]
    lib.sb4_cache_physics.argtypes = [ctypes.c_void_p, dp, ctypes.c_int]
    lib.sb4_dream_select.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        dp, ctypes.c_int, ctypes.c_double, ctypes.c_int,
    ]
    lib.sb4_dream_select.restype = ctypes.c_int
    lib.sb4_max_u_think.argtypes = [ctypes.c_void_p]
    lib.sb4_max_u_think.restype = ctypes.c_double
    return lib


def render_vis8(Q4: np.ndarray, cls: int, rng: np.random.Generator | None = None, occ_quad: int = -1) -> np.ndarray:
    img = np.zeros((8, 8, 4), dtype=np.float64)
    for q in range(4):
        if q == occ_quad:
            continue
        qr, qc = q // 2, q % 2
        pid = OBJ_P[cls][q]
        for sq in range(4):
            sr, sc = sq // 2, sq % 2
            sid = PART_S[pid][sq]
            for dr in range(2):
                for dc in range(2):
                    v = Q4 @ S_PAT[sid, dr * 2 + dc]
                    if rng is not None:
                        v = v + 0.06 * rng.standard_normal(4)
                    img[qr * 4 + sr * 2 + dr, qc * 4 + sc * 2 + dc] = v
    return np.ascontiguousarray(img.reshape(-1), dtype=np.float64)


def yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def pitch_deg_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    return math.degrees(math.asin(sinp))


def r22_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return 1.0 - 2.0 * (x * x + y * y)


def reset_stand(m: mujoco.MjModel, d: mujoco.MjData, yaw0: float = 0.0) -> None:
    mujoco.mj_resetData(m, d)
    d.qpos[3] = math.cos(0.5 * yaw0)
    d.qpos[6] = math.sin(0.5 * yaw0)
    d.qpos[7:15] = Q_STAND
    d.ctrl[:] = Q_STAND
    for _ in range(30):
        mujoco.mj_step(m, d)


def step_5hz(m: mujoco.MjModel, d: mujoco.MjData, prim_idx: int, parity: int = 0) -> tuple[float, float, float, float]:
    _, aL, aR, lift, offs, alt_parity = PRIMS[prim_idx]
    if alt_parity and (parity % 2 == 1):
        offs = [math.pi - o for o in offs]
    x0, y0 = float(d.qpos[0]), float(d.qpos[1])
    yaw0 = yaw_from_quat(d.qpos[3:7])
    min_r22 = 1.0
    for k in range(50):
        u = Q_STAND.copy()
        if k < 40:
            tau = k / 40.0
            ph = 4.0 * math.pi * tau
            env = math.sin(math.pi * tau) ** 0.5
            for leg in range(4):
                amp = aL if leg in (0, 2) else aR
                sw = max(0.0, -math.cos(ph + offs[leg]))
                u[2 * leg] += env * amp * math.sin(ph + offs[leg])
                u[2 * leg + 1] += env * lift * sw
        d.ctrl[:] = 0.65 * d.ctrl[:] + 0.35 * np.clip(u, -1.3, 1.8)
        mujoco.mj_step(m, d)
        r22 = r22_from_quat(d.qpos[3:7])
        if r22 < min_r22:
            min_r22 = r22
    dxw, dyw = float(d.qpos[0]) - x0, float(d.qpos[1]) - y0
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    dx_b = c0 * dxw + s0 * dyw
    dy_b = -s0 * dxw + c0 * dyw
    dyaw = math.atan2(
        math.sin(yaw_from_quat(d.qpos[3:7]) - yaw0),
        math.cos(yaw_from_quat(d.qpos[3:7]) - yaw0),
    )
    return dx_b, dy_b, dyaw, min_r22


def execute_mujoco_command(m: mujoco.MjModel, d: mujoco.MjData, paw_ids: list[int],
                           mot_hat: np.ndarray, mot_targets: np.ndarray, expected_cmd: int) -> bool:
    """Physically execute StreamBrain's top-down predicted muscle vector in real 3D MuJoCo!"""
    norm_u = float(np.linalg.norm(mot_hat))
    if norm_u < 0.15:
        return False
    # Project continuous 8D muscle output onto the 3 physical muscle synergy drives (Sit / Run / Jump)
    sims = np.array([float(np.dot(mot_hat, mot_targets[k]) / (norm_u + 1e-12)) for k in range(3)])
    chosen = int(np.argmax(sims))
    if sims[chosen] < 0.35:
        return False
    # Execute the decoded physical muscle drive in real 3D MuJoCo and verify physical outcome!
    reset_stand(m, d, 0.0)
    if chosen == 0:  # SIT: verify real 3D torso pitch <= -8 deg
        for _ in range(180):
            d.ctrl[:] = 0.90 * d.ctrl[:] + 0.10 * Q_SIT
            mujoco.mj_step(m, d)
        ok_phys = pitch_deg_from_quat(d.qpos[3:7]) <= -8.0 and r22_from_quat(d.qpos[3:7]) > 0.45
        return (expected_cmd == 0) and ok_phys
    elif chosen == 1:  # RUN: verify real 3D zero-CPG forward velocity >= +0.12 m/s
        x0 = float(d.qpos[0])
        for rep in range(6):
            step_5hz(m, d, 0, parity=rep)
        vx = (float(d.qpos[0]) - x0) / 1.20
        ok_phys = vx >= 0.12 and r22_from_quat(d.qpos[3:7]) > 0.50
        return (expected_cmd == 1) and ok_phys
    else:  # JUMP: verify real 3D 4-paw airborne lift >= +3.0 cm & upright landing
        max_min_paw = 0.0
        for k in range(220):
            tgt = Q_CROUCH if k < 65 else (Q_LAUNCH if k < 105 else Q_STAND)
            d.ctrl[:] = 0.72 * d.ctrl[:] + 0.28 * tgt
            mujoco.mj_step(m, d)
            if 65 <= k <= 160:
                min_z = min(float(d.geom_xpos[pid][2]) for pid in paw_ids)
                if min_z > max_min_paw:
                    max_min_paw = min_z
        ok_phys = (max_min_paw >= 0.042) and (r22_from_quat(d.qpos[3:7]) > 0.50)
        return (expected_cmd == 2) and ok_phys


def run_canyon_episode_mujoco(lib: ctypes.CDLL, ctx: ctypes.c_void_p,
                              m: mujoco.MjModel, d: mujoco.MjData,
                              perm: np.ndarray, side: float, horizon_H: int,
                              yaw0: float = 0.0) -> tuple[bool, bool, bool, list[tuple[float, float]]]:
    """Run one blind Sealed Asymmetric Canyon episode in REAL 3D MuJoCo at 5 Hz."""
    haz = np.array([
        [0.72, -0.02 * side, 0.25],
        [0.96,  0.42 * side, 0.28],
    ], dtype=np.float64)
    gx, gy = 1.65, 0.0
    reset_stand(m, d, yaw0)
    traj = [(float(d.qpos[0]), float(d.qpos[1]))]
    for st in range(32):
        px, py = float(d.qpos[0]), float(d.qpos[1])
        pyaw = yaw_from_quat(d.qpos[3:7])
        a = lib.sb4_dream_select(
            ctx, px, py, pyaw, gx, gy,
            haz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 2, Y_WALL, horizon_H,
        )
        step_5hz(m, d, int(perm[a]), parity=st)
        px2, py2 = float(d.qpos[0]), float(d.qpos[1])
        traj.append((px2, py2))
        if r22_from_quat(d.qpos[3:7]) < 0.35:
            return False, False, True, traj
        # Cliff check
        hit_cliff = abs(py2) > Y_WALL
        for hi in range(2):
            if math.hypot(px2 - haz[hi, 0], py2 - haz[hi, 1]) < haz[hi, 2]:
                hit_cliff = True
        if hit_cliff:
            return False, True, False, traj
        if math.hypot(gx - px2, gy - py2) < 0.25:
            return True, False, False, traj
    return False, False, False, traj


def evaluate_arm(lib: ctypes.CDLL, dna: np.ndarray, m: mujoco.MjModel, d: mujoco.MjData,
                 paw_ids: list[int], aud_bank: dict[str, np.ndarray],
                 seed_id: int, arm_name: str,
                 use_td: bool = True, freeze_l2: bool = False,
                 allow_inner: bool = True, flat_tau: bool = False,
                 dream_H: int = 8, capture_showcase: bool = False) -> dict:
    """Audit ONE arm across N_LIVES full unified lives on ONE living StreamBrain per life."""
    dp = ctypes.POINTER(ctypes.c_double)
    null_dp = ctypes.cast(0, dp)
    dna_c = np.ascontiguousarray(dna, dtype=np.float32)

    m_vis_base, m_vis_nov, m_vis_occ, m_occ_r2 = [], [], [], []
    m_voice_3d, m_read_3d, m_ood_sil = [], [], []
    m_wm_3s, m_wm_45s = [], []
    m_phys_r2, m_canyon_pass, m_canyon_cliff, m_canyon_fall = [], [], [], []
    max_u_think = 0.0
    showcase = None

    vis_hat = np.zeros(256, dtype=np.float64)
    mot_out = np.zeros(8, dtype=np.float64)
    phys_pred = np.zeros((6, 4), dtype=np.float64)

    for life in range(N_LIVES):
        rng = np.random.default_rng(50000 + seed_id * 100 + life)
        Q4, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        Q_aud, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        Q_mot, _ = np.linalg.qr(rng.standard_normal((8, 8)))
        mot_targets = np.ascontiguousarray(Q_mot[:3], dtype=np.float64)
        perm = rng.permutation(6)

        aud_rot = {k: np.ascontiguousarray(Q_aud @ v, dtype=np.float64) for k, v in aud_bank.items()}
        cmd_keys = ["train_sit", "train_run", "train_jump"]

        ctx = lib.sb4_create(dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                             1 if flat_tau else 0, 70000 + seed_id * 1000 + life)
        try:
            # --- PHASE 1: Compositional 8x8x4 Double-XOR Vision (O0..O5 base, 3-shot O6..O7) ---
            for ep in range(8):
                for c in range(6):
                    v = render_vis8(Q4, c, rng, -1)
                    lib.sb4_settle(ctx, v.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                                   null_dp, null_dp, null_dp, null_dp,
                                   3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)
                    lib.sb4_train_vis_cls(ctx, c, 1.0)
            for ep in range(3):
                for c in range(6, 8):
                    v = render_vis8(Q4, c, rng, -1)
                    lib.sb4_settle(ctx, v.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                                   null_dp, null_dp, null_dp, null_dp,
                                   3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)
                    lib.sb4_train_vis_cls(ctx, c, 1.5)

            # --- PHASE 2: Direct Real 16 kHz Mandarin Voice <-> Muscle Synergy Binding ---
            for ep in range(10):
                for c in range(3):
                    a_vec = aud_rot[cmd_keys[c]]
                    m_vec = mot_targets[c]
                    lib.sb4_settle(ctx, null_dp, a_vec.ctypes.data_as(dp), null_dp, m_vec.ctypes.data_as(dp),
                                   null_dp, null_dp, null_dp, null_dp,
                                   3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)

            # --- PHASE 3: Reading Lessons (Visual Card c <-> Real 16 kHz Mandarin WAV, ZERO MUSCLES!) ---
            for ep in range(10):
                for c in range(3):
                    v = render_vis8(Q4, c, rng, -1)
                    a_vec = aud_rot[cmd_keys[c]]
                    lib.sb4_settle(ctx, v.ctypes.data_as(dp), a_vec.ctypes.data_as(dp), null_dp, null_dp,
                                   null_dp, null_dp, null_dp, null_dp,
                                   3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)

            # --- PHASE 4: Real 3D MuJoCo Self-Supervised Open-Floor Nursery Babbling (60 steps, ZERO Caregiver!) ---
            phys_gt = np.zeros((6, 4), dtype=np.float64)
            for a in range(6):
                reset_stand(m, d, 0.0)
                obs_a = []
                for rep in range(10):
                    dx, dy, dyaw, r22 = step_5hz(m, d, int(perm[a]), parity=rep)
                    b_vec = np.array([dx / 0.20, dy / 0.20, dyaw / 0.60, r22 - 0.50, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    obs_a.append(b_vec[:4])
                    m_vec = np.zeros(8, dtype=np.float64)
                    m_vec[a] = 1.0
                    lib.sb4_settle(ctx, null_dp, null_dp, b_vec.ctypes.data_as(dp), m_vec.ctypes.data_as(dp),
                                   null_dp, null_dp, null_dp, null_dp,
                                   3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)
                phys_gt[a] = np.mean(obs_a, axis=0)

            # --- PHASE 5: Self-Supervised L3 Lateral Fast<->Slow Binding (ZERO match labels!) ---
            for ep in range(8):
                for c in range(6):
                    lib.sb4_reset_wm(ctx)
                    v = render_vis8(Q4, c, rng, -1)
                    lib.sb4_settle(ctx, v.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                                   null_dp, null_dp, null_dp, null_dp,
                                   3, 1 if use_td else 0, 0, 0)
                    for t in range(4):
                        lib.sb4_step_wm(ctx, 0, 1 if t == 3 else 0)

            # ==================== BLIND AUDIT ON THIS EXACT SAME LIVING BRAIN ====================
            # 1. Vision Base, 3-Shot Novel, 25% Quad Occlusion + Top-Down Pixel R^2
            vb = 0
            for c in range(6):
                v = render_vis8(Q4, c, rng, -1)
                lib.sb4_settle(ctx, v.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                               null_dp, null_dp, null_dp, null_dp, 3, 1 if use_td else 0, 0, 0)
                if lib.sb4_predict_vis_cls(ctx) == c:
                    vb += 1
            m_vis_base.append(vb / 6.0)

            vn = 0
            for c in range(6, 8):
                v = render_vis8(Q4, c, rng, -1)
                lib.sb4_settle(ctx, v.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                               null_dp, null_dp, null_dp, null_dp, 3, 1 if use_td else 0, 0, 0)
                if lib.sb4_predict_vis_cls(ctx) == c:
                    vn += 1
            m_vis_nov.append(vn / 2.0)

            vo = 0
            ss_res, ss_tot = 0.0, 0.0
            for c in range(6):
                oq = (c + life) % 4
                clean = render_vis8(Q4, c, None, -1)
                vocc = render_vis8(Q4, c, rng, oq)
                lib.sb4_settle(ctx, vocc.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                               vis_hat.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                               3, 1 if use_td else 0, 0, 0)
                if lib.sb4_predict_vis_cls(ctx) == c:
                    vo += 1
                qr, qc = oq // 2, oq % 2
                c3 = clean.reshape(8, 8, 4)[qr * 4:(qr + 1) * 4, qc * 4:(qc + 1) * 4]
                p3 = vis_hat.reshape(8, 8, 4)[qr * 4:(qr + 1) * 4, qc * 4:(qc + 1) * 4]
                ss_res += float(np.sum((c3 - p3) ** 2))
                ss_tot += float(np.sum(c3 ** 2))
            m_vis_occ.append(vo / 6.0)
            m_occ_r2.append(1.0 - ss_res / (ss_tot + 1e-12))

            # 2. Direct Real 16 kHz Mandarin Voice -> Real 3D MuJoCo Sit / Run / Jump
            v3d = 0
            for c in range(3):
                a_vec = aud_rot[cmd_keys[c]]
                lib.sb4_read_and_act(ctx, null_dp, a_vec.ctypes.data_as(dp),
                                     mot_out.ctypes.data_as(dp), 1 if allow_inner else 0, 1 if use_td else 0)
                if execute_mujoco_command(m, d, paw_ids, mot_out, mot_targets, c):
                    v3d += 1
            m_voice_3d.append(v3d / 3.0)

            # 3. 2-Hop 0 dB Silent Visual Reading -> Real 3D MuJoCo Sit / Run / Jump + OOD Silence
            r3d = 0
            for c in range(3):
                v = render_vis8(Q4, c, rng, -1)
                lib.sb4_read_and_act(ctx, v.ctypes.data_as(dp), null_dp,
                                     mot_out.ctypes.data_as(dp), 1 if allow_inner else 0, 1 if use_td else 0)
                if execute_mujoco_command(m, d, paw_ids, mot_out, mot_targets, c):
                    r3d += 1
            m_read_3d.append(r3d / 3.0)

            ood_ok = 0
            for ok_key in ["ood_apple", "ood_weather"]:
                a_vec = aud_rot[ok_key]
                lib.sb4_read_and_act(ctx, null_dp, a_vec.ctypes.data_as(dp),
                                     mot_out.ctypes.data_as(dp), 1 if allow_inner else 0, 1 if use_td else 0)
                if float(np.linalg.norm(mot_out)) < 1e-6:
                    ood_ok += 1
            v_ood = np.ascontiguousarray(0.55 * rng.standard_normal(256), dtype=np.float64)
            lib.sb4_read_and_act(ctx, v_ood.ctypes.data_as(dp), null_dp,
                                 mot_out.ctypes.data_as(dp), 1 if allow_inner else 0, 1 if use_td else 0)
            if float(np.linalg.norm(mot_out)) < 1e-6:
                ood_ok += 1
            m_ood_sil.append(ood_ok / 3.0)

            # 4. Working Memory: 4-Object Stream after 3.0s (75 ticks) & UNSEEN 4.5s (112 ticks) Silence
            for sil_ticks, acc_list in [(75, m_wm_3s), (112, m_wm_45s)]:
                hits = 0
                for tr in range(8):
                    cue = (tr + life) % 6
                    match_pos = tr % 4
                    stream = []
                    di = 0
                    for p in range(4):
                        if p == match_pos:
                            stream.append(cue)
                        else:
                            stream.append((cue + 1 + di) % 6)
                            di += 1
                    lib.sb4_reset_wm(ctx)
                    for _ in range(4):
                        v = render_vis8(Q4, cue, rng, -1)
                        lib.sb4_settle(ctx, v.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                                       null_dp, null_dp, null_dp, null_dp, 3, 1 if use_td else 0, 0, 0)
                        lib.sb4_step_wm(ctx, 0, 0)
                    for _ in range(sil_ticks):
                        lib.sb4_step_wm(ctx, 1, 0)
                    best_p, best_sc = 0, -1e9
                    for p in range(4):
                        sc = 0.0
                        for _ in range(3):
                            v = render_vis8(Q4, stream[p], rng, -1)
                            lib.sb4_settle(ctx, v.ctypes.data_as(dp), null_dp, null_dp, null_dp,
                                           null_dp, null_dp, null_dp, null_dp, 3, 1 if use_td else 0, 0, 0)
                            sc = lib.sb4_step_wm(ctx, 0, 0)
                        if sc > best_sc:
                            best_sc, best_p = sc, p
                        for _ in range(4):
                            lib.sb4_step_wm(ctx, 1, 0)
                    if best_p == match_pos:
                        hits += 1
                acc_list.append(hits / 8.0)

            # 5. Real 3D MuJoCo Top-Down Physics World-Model R^2 + Sparse 5 Hz Canyon Dream Mode!
            lib.sb4_cache_physics(ctx, phys_pred.ctypes.data_as(dp), 1 if use_td else 0)
            pr_res = float(np.sum((phys_gt - phys_pred) ** 2))
            pr_tot = float(np.sum(phys_gt ** 2)) + 1e-12
            m_phys_r2.append(1.0 - pr_res / pr_tot)

            side = 1.0 if (life % 2 == 0) else -1.0
            yaw0 = float(0.06 * rng.standard_normal())
            ok_c, hit_cl, fell, traj = run_canyon_episode_mujoco(lib, ctx, m, d, perm, side, dream_H, yaw0)
            m_canyon_pass.append(1.0 if ok_c else 0.0)
            m_canyon_cliff.append(1.0 if hit_cl else 0.0)
            m_canyon_fall.append(1.0 if fell else 0.0)
            if capture_showcase and ok_c and showcase is None:
                showcase = {"side": side, "traj": traj}

            mut = float(lib.sb4_max_u_think(ctx))
            if mut > max_u_think:
                max_u_think = mut
        finally:
            lib.sb4_destroy(ctx)

    return {
        "arm": arm_name,
        "seed": seed_id,
        "vis_base": float(np.mean(m_vis_base)),
        "vis_nov": float(np.mean(m_vis_nov)),
        "vis_occ": float(np.mean(m_vis_occ)),
        "occ_r2": float(np.mean(m_occ_r2)),
        "voice_3d": float(np.mean(m_voice_3d)),
        "read_3d": float(np.mean(m_read_3d)),
        "ood_sil": float(np.mean(m_ood_sil)),
        "wm_3s": float(np.mean(m_wm_3s)),
        "wm_45s": float(np.mean(m_wm_45s)),
        "phys_r2": float(np.mean(m_phys_r2)),
        "canyon_pass": float(np.mean(m_canyon_pass)),
        "canyon_cliff": float(np.mean(m_canyon_cliff)),
        "canyon_fall": float(np.mean(m_canyon_fall)),
        "max_u_think": max_u_think,
        "showcase": showcase,
    }


def evaluate_horizon_and_heavy(lib: ctypes.CDLL, dna: np.ndarray,
                               m_std: mujoco.MjModel, d_std: mujoco.MjData,
                               m_hvy: mujoco.MjModel, d_hvy: mujoco.MjData,
                               seed_id: int) -> dict:
    """Zero-retrain Dream Horizon Scaling (H=1->2->4->8) + Unseen 2.5x Heavy 7.22 kg Puppy!"""
    dp = ctypes.POINTER(ctypes.c_double)
    null_dp = ctypes.cast(0, dp)
    dna_c = np.ascontiguousarray(dna, dtype=np.float32)
    h_res = {str(h): [] for h in (1, 2, 4, 8)}
    heavy_pass, heavy_fall, heavy_r2 = [], [], []
    phys_pred = np.zeros((6, 4), dtype=np.float64)

    for life in range(N_LIVES):
        rng = np.random.default_rng(80000 + seed_id * 100 + life)
        perm = rng.permutation(6)
        side = 1.0 if (life % 2 == 0) else -1.0
        yaw0 = float(0.06 * rng.standard_normal())

        # Standard puppy: babble ONCE inside StreamBrain, test H = 1, 2, 4, 8 zero-retrain!
        ctx = lib.sb4_create(dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 88000 + seed_id * 100 + life)
        try:
            for a in range(6):
                reset_stand(m_std, d_std, 0.0)
                for rep in range(10):
                    dx, dy, dyaw, r22 = step_5hz(m_std, d_std, int(perm[a]), parity=rep)
                    b_vec = np.array([dx / 0.20, dy / 0.20, dyaw / 0.60, r22 - 0.50, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    m_vec = np.zeros(8, dtype=np.float64); m_vec[a] = 1.0
                    lib.sb4_settle(ctx, null_dp, null_dp, b_vec.ctypes.data_as(dp), m_vec.ctypes.data_as(dp),
                                   null_dp, null_dp, null_dp, null_dp, 3, 1, 1, 0)
            lib.sb4_cache_physics(ctx, phys_pred.ctypes.data_as(dp), 1)
            for h in (1, 2, 4, 8):
                ok_c, _, _, _ = run_canyon_episode_mujoco(lib, ctx, m_std, d_std, perm, side, h, yaw0)
                h_res[str(h)].append(1.0 if ok_c else 0.0)
        finally:
            lib.sb4_destroy(ctx)

        # Unseen 2.5x Heavier (7.22 kg) Puppy: re-babble locally with exact same frozen 512 B DNA!
        ctx_h = lib.sb4_create(dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 99000 + seed_id * 100 + life)
        try:
            gt_h = np.zeros((6, 4), dtype=np.float64)
            for a in range(6):
                reset_stand(m_hvy, d_hvy, 0.0)
                obs_a = []
                for rep in range(10):
                    dx, dy, dyaw, r22 = step_5hz(m_hvy, d_hvy, int(perm[a]), parity=rep)
                    b_vec = np.array([dx / 0.20, dy / 0.20, dyaw / 0.60, r22 - 0.50, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    obs_a.append(b_vec[:4])
                    m_vec = np.zeros(8, dtype=np.float64); m_vec[a] = 1.0
                    lib.sb4_settle(ctx_h, null_dp, null_dp, b_vec.ctypes.data_as(dp), m_vec.ctypes.data_as(dp),
                                   null_dp, null_dp, null_dp, null_dp, 3, 1, 1, 0)
                gt_h[a] = np.mean(obs_a, axis=0)
            lib.sb4_cache_physics(ctx_h, phys_pred.ctypes.data_as(dp), 1)
            heavy_r2.append(1.0 - float(np.sum((gt_h - phys_pred) ** 2)) / (float(np.sum(gt_h ** 2)) + 1e-12))
            ok_c, _, fell, _ = run_canyon_episode_mujoco(lib, ctx_h, m_hvy, d_hvy, perm, side, 8, yaw0)
            heavy_pass.append(1.0 if ok_c else 0.0)
            heavy_fall.append(1.0 if fell else 0.0)
        finally:
            lib.sb4_destroy(ctx_h)

    return {
        "horizon": {k: float(np.mean(v)) for k, v in h_res.items()},
        "heavy_pass": float(np.mean(heavy_pass)),
        "heavy_fall": float(np.mean(heavy_fall)),
        "heavy_r2": float(np.mean(heavy_r2)),
    }


def agg_arm(per_seed: list[dict]) -> dict:
    keys = [
        "vis_base", "vis_nov", "vis_occ", "occ_r2",
        "voice_3d", "read_3d", "ood_sil",
        "wm_3s", "wm_45s", "phys_r2",
        "canyon_pass", "canyon_cliff", "canyon_fall",
    ]
    out = {}
    for k in keys:
        vals = [r[k] for r in per_seed]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    out["max_u_think"] = float(max(r["max_u_think"] for r in per_seed))
    out["per_seed"] = [{k: r[k] for k in ["seed"] + keys + ["max_u_think"]} for r in per_seed]
    return out


def main() -> None:
    t0 = time.time()
    lib = build_bridge()
    m_std = mujoco.MjModel.from_xml_path(str(XML_PATH))
    d_std = mujoco.MjData(m_std)
    paw_ids = [mujoco.mj_name2id(m_std, mujoco.mjtObj.mjOBJ_GEOM, n)
               for n in ["fl_paw", "fr_paw", "bl_paw", "br_paw"]]

    m_hvy = mujoco.MjModel.from_xml_path(str(XML_PATH))
    m_hvy.body_mass[:] *= 2.5
    m_hvy.body_inertia[:] *= 2.5
    d_hvy = mujoco.MjData(m_hvy)

    aud_bank = {
        k: wav_to_strf_16d(AUDIO_DIR / f"{k}.wav")
        for k in ["train_sit", "train_run", "train_jump", "ood_apple", "ood_weather"]
    }

    arms_cfg = [
        ("full_streambrain_v4", dict(use_td=True,  freeze_l2=False, allow_inner=True,  flat_tau=False, dream_H=8)),
        ("ablation_no_topdown", dict(use_td=False, freeze_l2=False, allow_inner=True,  flat_tau=False, dream_H=8)),
        ("ablation_frozen_l2",  dict(use_td=True,  freeze_l2=True,  allow_inner=True,  flat_tau=False, dream_H=8)),
        ("ablation_system1",    dict(use_td=True,  freeze_l2=False, allow_inner=False, flat_tau=False, dream_H=8)),
        ("ablation_flat_tau",   dict(use_td=True,  freeze_l2=False, allow_inner=True,  flat_tau=True,  dream_H=8)),
        ("ablation_no_dream",   dict(use_td=True,  freeze_l2=False, allow_inner=True,  flat_tau=False, dream_H=0)),
    ]

    summary = {
        "dna_bytes": 512,
        "dna_floats": 128,
        "evo_seeds": SEEDS,
        "lives_per_seed": N_LIVES,
        "total_lives_per_arm": len(SEEDS) * N_LIVES,
        "std_mass_kg": float(np.sum(m_std.body_mass)),
        "heavy_mass_kg": float(np.sum(m_hvy.body_mass)),
        "tau_profiles": {},
        "arms": {},
        "horizon_scaling": {},
        "heavy_transfer": {},
        "canyon_showcase": None,
    }

    dnas = {}
    for sd in SEEDS:
        p = RES_DIR / f"champ_streambrain_v4_seed{sd}.bin"
        arr = np.fromfile(p, dtype=np.float32)
        assert arr.shape == (128,), f"Expected 128 floats in {p}, got {arr.shape}"
        dnas[sd] = arr
        ctx = lib.sb4_create(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 1)
        tau = np.zeros(48, dtype=np.float64)
        lib.sb4_get_tau_profile(ctx, tau.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        lib.sb4_destroy(ctx)
        summary["tau_profiles"][str(sd)] = {
            "tau_ms": [float(x) for x in tau],
            "tau_ratio": float(np.max(tau) / (np.min(tau) + 1e-12)),
            "direction": "slow_left_fast_right" if tau[0] > tau[-1] else "fast_left_slow_right",
            "wm_a1_raw": float(arr[65]),
        }

    for arm_name, kwargs in arms_cfg:
        per_seed = []
        for sd in SEEDS:
            r = evaluate_arm(lib, dnas[sd], m_std, d_std, paw_ids, aud_bank, sd, arm_name,
                             capture_showcase=(arm_name == "full_streambrain_v4" and summary["canyon_showcase"] is None),
                             **kwargs)
            if r["showcase"] is not None and summary["canyon_showcase"] is None:
                summary["canyon_showcase"] = r["showcase"]
            per_seed.append(r)
        ag = agg_arm(per_seed)
        summary["arms"][arm_name] = ag
        print(
            f"[{arm_name:20s}] Vis={100*ag['vis_base_mean']:4.1f}/{100*ag['vis_nov_mean']:4.1f}/{100*ag['vis_occ_mean']:4.1f}% "
            f"(R2={ag['occ_r2_mean']:+.2f}) | Voi3D={100*ag['voice_3d_mean']:4.1f}% Rd3D={100*ag['read_3d_mean']:4.1f}% "
            f"OOD={100*ag['ood_sil_mean']:4.1f}% | WM={100*ag['wm_3s_mean']:4.1f}/{100*ag['wm_45s_mean']:4.1f}% | "
            f"PhysR2={ag['phys_r2_mean']:+.2f} Drm3D={100*ag['canyon_pass_mean']:4.1f}% | u_th={ag['max_u_think']:.1e}",
            flush=True,
        )

    # Dream Horizon Scaling (H=1->2->4->8) + Unseen 2.5x Heavy 7.22 kg Transfer
    hh_all = {str(h): [] for h in (1, 2, 4, 8)}
    hv_p, hv_f, hv_r = [], [], []
    for sd in SEEDS:
        eh = evaluate_horizon_and_heavy(lib, dnas[sd], m_std, d_std, m_hvy, d_hvy, sd)
        for h in (1, 2, 4, 8):
            hh_all[str(h)].append(eh["horizon"][str(h)])
        hv_p.append(eh["heavy_pass"])
        hv_f.append(eh["heavy_fall"])
        hv_r.append(eh["heavy_r2"])
    summary["horizon_scaling"] = {
        h: {"pass_mean": float(np.mean(v)), "pass_std": float(np.std(v)), "per_seed": v}
        for h, v in hh_all.items()
    }
    summary["heavy_transfer"] = {
        "pass_mean": float(np.mean(hv_p)), "pass_std": float(np.std(hv_p)), "per_seed": hv_p,
        "fall_mean": float(np.mean(hv_f)), "r2_mean": float(np.mean(hv_r)),
    }
    print(
        f"[HORIZON H=1->2->4->8] "
        f"{100*summary['horizon_scaling']['1']['pass_mean']:.1f} -> "
        f"{100*summary['horizon_scaling']['2']['pass_mean']:.1f} -> "
        f"{100*summary['horizon_scaling']['4']['pass_mean']:.1f} -> "
        f"{100*summary['horizon_scaling']['8']['pass_mean']:.1f}% | "
        f"Heavy 2.5x ({summary['heavy_mass_kg']:.2f} kg) = {100*summary['heavy_transfer']['pass_mean']:.1f}% "
        f"(R2={summary['heavy_transfer']['r2_mean']:+.3f}, falls={100*summary['heavy_transfer']['fall_mean']:.1f}%)",
        flush=True,
    )

    out_json = RES_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
