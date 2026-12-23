"""Demo 10 Blind FP64 + Real 3D MuJoCo Audit: Zero-Crutch StreamDNA v5.0 (384 B DNA).

Audits 3 independently evolved 384 B StreamDNA v5.0 genomes (ZERO MuJoCo, ZERO Mandarin WAVs,
ZERO hand-written myelin formula, ZERO cos/sin, ZERO sense_local_cliff, ZERO A*A enum,
ZERO frozen D_psi, ZERO modality names, ZERO hardcoded 2-hop, ZERO if(r_ood), ZERO W_l23_l5,
ZERO W_vis_cls inside brain!) across ALL 5 pillars INSIDE ONE SINGLE LIVING ORGANISM:
  1. Pillar 1: 8x8x4 Double-XOR Vision (external read-only probe + 25% Quad Occlusion R^2)
  2. Pillar 2: Direct Real 16 kHz Mandarin Voice -> Real 3D MuJoCo Sit / Run / Jump
  3. Pillar 3: Modality-Free 2-Cycle 0 dB Silent Reading -> Real 3D MuJoCo + Branchless Exact-0 OOD
  4. Pillar 4: Local-PV L3 4-Object Working Memory across 3.0s & UNSEEN 4.5s Silence (vs FlatTau)
  5. Pillar 5: Pure Sensory-Latent Optical-Flow Childhood Play in REAL 3D MuJoCo ->
     Unseen Real 3D MuJoCo Sealed Asymmetric Canyon Continuous Dreaming (H=1->2->4->6,
     continuous differential gait, O(K*H) sampling, + Unseen 2.5x Heavy 7.22 kg 3D Puppy!)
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
RES_DIR = ROOT / "results" / "10_streamdna_v5_zero_crutch"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [101, 202, 303]
N_LIVES = 12  # 3 seeds x 12 full unified real-3D-MuJoCo lives = 36 lives/arm!
Y_WALL = 0.66
FLOW_H, FLOW_W, FLOW_C = 9, 9, 2
SELF_R, SELF_C = 6, 4
CELL = 0.20

Q_STAND  = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)
Q_SIT    = np.array([-0.12, 0.18, -0.12, 0.18, -1.04, 1.48, -1.04, 1.48], dtype=np.float64)
Q_CROUCH = np.array([-0.82, 1.62, -0.82, 1.62, -0.62, 1.24, -0.62, 1.24], dtype=np.float64)
Q_LAUNCH = np.array([ 0.08, -0.14,  0.08, -0.14, -0.06,  0.10, -0.06,  0.10], dtype=np.float64)

OBJP = [
    [0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0],
    [0, 2, 1, 3], [1, 3, 0, 2],
    [2, 0, 3, 1], [3, 1, 2, 0],
]


def wav_to_strf_16d(path: Path) -> np.ndarray:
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
    so = HERE / "libstreamdna_v5.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
         str(HERE / "streamdna_bridge.cpp"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    lib.sdv5_create.argtypes = [fp, ctypes.c_int, ctypes.c_uint64]
    lib.sdv5_create.restype = ctypes.c_void_p
    lib.sdv5_destroy.argtypes = [ctypes.c_void_p]
    lib.sdv5_reset_wm.argtypes = [ctypes.c_void_p]
    lib.sdv5_settle.argtypes = [
        ctypes.c_void_p, dp, dp, dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.sdv5_settle.restype = ctypes.c_double
    lib.sdv5_think_and_gate.argtypes = [ctypes.c_void_p, dp, dp, ctypes.c_int, ctypes.c_int]
    lib.sdv5_think_and_gate.restype = ctypes.c_double
    lib.sdv5_step_wm.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.sdv5_step_wm.restype = ctypes.c_double
    lib.sdv5_get_tau_profile.argtypes = [ctypes.c_void_p, dp]
    lib.sdv5_learn_flow.argtypes = [ctypes.c_void_p, dp, dp, dp, ctypes.c_double, ctypes.c_double]
    lib.sdv5_imagine_flow.argtypes = [ctypes.c_void_p, dp, dp, dp]
    lib.sdv5_imagine_flow.restype = ctypes.c_double
    lib.sdv5_dream_continuous.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, dp, ctypes.c_int]
    lib.sdv5_dream_continuous_scaled.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, dp, ctypes.c_int]
    lib.sdv5_max_u_think.argtypes = [ctypes.c_void_p]
    lib.sdv5_max_u_think.restype = ctypes.c_double
    lib.sdv5_get_w_val.argtypes = [ctypes.c_void_p, dp]
    return lib


def render_vis8(Q4: np.ndarray, cls: int, rng: np.random.Generator | None = None, occ_quad: int = -1) -> np.ndarray:
    img = np.zeros((8, 8, 4), dtype=np.float64)
    for q in range(4):
        if q == occ_quad:
            continue
        qr, qc = q // 2, q % 2
        pid = OBJP[cls][q]
        for sq in range(4):
            sr, sc = sq // 2, sq % 2
            sid = pid ^ sq
            for dr in range(2):
                for dc in range(2):
                    col_idx = sid ^ (dr * 2 + dc)
                    v = Q4[:, col_idx]
                    if rng is not None:
                        v = v + 0.06 * rng.standard_normal(4)
                    img[qr * 4 + sr * 2 + dr, qc * 4 + sc * 2 + dc] = v
    return np.ascontiguousarray(img.reshape(-1), dtype=np.float64)


def render_ego_view_world(px: float, py: float, pyaw: float, gx: float, gy: float,
                          haz: list[tuple[float, float, float]], y_wall: float) -> np.ndarray:
    """Environment egocentric retina around real 3D MuJoCo torso (NEVER inside brain!)."""
    view = np.zeros((FLOW_H, FLOW_W, FLOW_C), dtype=np.float64)
    c, s = math.cos(pyaw), math.sin(pyaw)
    for r in range(FLOW_H):
        fwd = (SELF_R - r) * CELL
        for col in range(FLOW_W):
            lat = (SELF_C - col) * CELL
            wx = px + c * fwd - s * lat
            wy = py + s * fwd + c * lat
            dh = min(y_wall - wy, y_wall + wy)
            for hx, hy, hr in haz:
                d = math.hypot(wx - hx, wy - hy) - hr
                if d < dh:
                    dh = d
            view[r, col, 0] = 1.0 / (1.0 + math.exp(max(-16.0, min(16.0, 10.0 * dh))))
            dg = math.hypot(wx - gx, wy - gy)
            view[r, col, 1] = max(0.0, min(1.0, 1.0 - dg / 2.6))
    return np.ascontiguousarray(view.reshape(-1), dtype=np.float64)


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


def reset_stand(m: mujoco.MjModel, d: mujoco.MjData, x0: float = 0.0, y0: float = 0.0, yaw0: float = 0.0) -> None:
    mujoco.mj_resetData(m, d)
    d.qpos[0] = x0
    d.qpos[1] = y0
    d.qpos[3] = math.cos(0.5 * yaw0)
    d.qpos[6] = math.sin(0.5 * yaw0)
    d.qpos[7:15] = Q_STAND
    d.ctrl[:] = Q_STAND
    for _ in range(30):
        mujoco.mj_step(m, d)


def step_continuous_5hz_mujoco(m: mujoco.MjModel, d: mujoco.MjData,
                               Q_u: np.ndarray, u_vec: np.ndarray, parity: int = 0) -> float:
    """Clean symmetric continuous 3D MuJoCo quadruped trot at sparse 1.5 Hz (0.66 s = 165 ticks)!
    3 smooth alternating diagonal cycles (2*pi/cycle, zero high-freq tripping) -> laser-straight
    forward (+0.16 m, yaw bias +0.1 deg) & symmetric bilateral turning (+/-18 deg), ZERO discrete table!
    u is rotated by an unknown random orthogonal Q_u per life!
    """
    m_phys = Q_u @ u_vec  # unknown body rotation decoded ONLY by physical muscles!
    fwd_cmd = 0.14 + 0.12 * float(np.clip(m_phys[0], -1.0, 1.0))  # smooth forward drive [0.02, 0.26]
    turn_cmd = 0.22 * float(np.clip(m_phys[1], -1.0, 1.0))        # smooth differential turn [-0.22, +0.22]
    aL = float(np.clip(fwd_cmd - turn_cmd, -0.22, 0.28))
    aR = float(np.clip(fwd_cmd + turn_cmd, -0.22, 0.28))
    lift = 0.34
    min_r22 = 1.0
    for cyc in range(3):
        offs = [0.0, math.pi, math.pi, 0.0] if (cyc % 2 == 0) else [math.pi, 0.0, 0.0, math.pi]
        for k in range(55):  # 3 x 55 * 0.004 s = 0.66 s = SPARSE 1.5 Hz!
            u = Q_STAND.copy()
            if k < 48:
                tau = k / 48.0
                ph = 2.0 * math.pi * tau
                env = math.sin(math.pi * tau) ** 0.5
                for leg in range(4):
                    amp = aL if leg in (0, 2) else aR
                    sw = max(0.0, -math.cos(ph + offs[leg]))
                    u[2 * leg] += env * amp * math.sin(ph + offs[leg])
                    u[2 * leg + 1] += env * lift * sw
            d.ctrl[:] = 0.72 * d.ctrl[:] + 0.28 * np.clip(u, -1.3, 1.8)
            mujoco.mj_step(m, d)
            r22 = r22_from_quat(d.qpos[3:7])
            if r22 < min_r22:
                min_r22 = r22
    return min_r22


def execute_mujoco_command(m: mujoco.MjModel, d: mujoco.MjData, paw_ids: list[int],
                           mot_hat: np.ndarray, mot_targets: np.ndarray, expected_cmd: int) -> bool:
    norm_u = float(np.linalg.norm(mot_hat))
    if norm_u < 0.15:
        return False
    sims = np.array([float(np.dot(mot_hat, mot_targets[k]) / (norm_u + 1e-12)) for k in range(3)])
    chosen = int(np.argmax(sims))
    if sims[chosen] < 0.35:
        return False
    reset_stand(m, d)
    if chosen == 0:
        for _ in range(180):
            d.ctrl[:] = 0.90 * d.ctrl[:] + 0.10 * Q_SIT
            mujoco.mj_step(m, d)
        return (expected_cmd == 0) and (pitch_deg_from_quat(d.qpos[3:7]) <= -8.0) and (r22_from_quat(d.qpos[3:7]) > 0.45)
    elif chosen == 1:
        x0 = float(d.qpos[0])
        I2 = np.eye(2, dtype=np.float64)
        for rep in range(3):
            step_continuous_5hz_mujoco(m, d, I2, np.array([1.0, 0.0]), parity=rep)
        return (expected_cmd == 1) and ((float(d.qpos[0]) - x0) / 1.20 >= 0.12) and (r22_from_quat(d.qpos[3:7]) > 0.50)
    else:
        max_min_paw = 0.0
        for k in range(220):
            tgt = Q_CROUCH if k < 65 else (Q_LAUNCH if k < 105 else Q_STAND)
            d.ctrl[:] = 0.72 * d.ctrl[:] + 0.28 * tgt
            mujoco.mj_step(m, d)
            if 65 <= k <= 160:
                mz = min(float(d.geom_xpos[pid][2]) for pid in paw_ids)
                if mz > max_min_paw:
                    max_min_paw = mz
        return (expected_cmd == 2) and (max_min_paw >= 0.042) and (r22_from_quat(d.qpos[3:7]) > 0.50)


def childhood_flow_play_mujoco(lib: ctypes.CDLL, ctx: ctypes.c_void_p,
                               m: mujoco.MjModel, d: mujoco.MjData,
                               Q_u: np.ndarray, rng: np.random.Generator,
                               n_eps: int = 40, steps_per_ep: int = 16) -> float:
    """Self-supervised childhood exploration in REAL 3D MuJoCo on benign random obstacles (ZERO canyon seen!)."""
    dp = ctypes.POINTER(ctypes.c_double)
    for _ in range(n_eps):
        nhaz = [
            (0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22),
            (0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22),
        ]
        gx, gy = 1.60, -0.35 + 0.70 * float(rng.uniform())
        reset_stand(m, d, 0.0, -0.25 + 0.50 * float(rng.uniform()), 0.5 * float(rng.standard_normal()))
        for st in range(steps_per_ep):
            px, py, pyaw = float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7])
            vt = render_ego_view_world(px, py, pyaw, gx, gy, nhaz, 0.85)
            u = np.ascontiguousarray(np.clip(0.80 * rng.standard_normal(2), -1.0, 1.0), dtype=np.float64)
            r22 = step_continuous_5hz_mujoco(m, d, Q_u, u, parity=st)
            px2, py2, pyaw2 = float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7])
            vtp1 = render_ego_view_world(px2, py2, pyaw2, gx, gy, nhaz, 0.85)
            sp = vtp1.reshape(FLOW_H, FLOW_W, FLOW_C)[SELF_R, SELF_C]
            pain_wire = -2.5 * float(sp[0]) - (1.5 if r22 < 0.5 else 0.0)
            comf_wire = 2.0 * float(sp[1])
            lib.sdv5_learn_flow(ctx, vt.ctypes.data_as(dp), u.ctypes.data_as(dp), vtp1.ctypes.data_as(dp), pain_wire, comf_wire)
            if r22 < 0.4:
                break

    # Measure unseen canyon 1-step REAL 3D MuJoCo optical-flow R^2!
    thaz = [(0.72, -0.02, 0.25), (0.96, 0.42, 0.28)]
    ss_res, ss_tot = 0.0, 1e-12
    vhat = np.zeros(FLOW_H * FLOW_W * FLOW_C, dtype=np.float64)
    for s in range(12):
        reset_stand(m, d, 0.8 * float(rng.uniform()), -0.3 + 0.6 * float(rng.uniform()), 0.4 * float(rng.standard_normal()))
        px, py, pyaw = float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7])
        vt = render_ego_view_world(px, py, pyaw, 1.65, 0.0, thaz, Y_WALL)
        u = np.ascontiguousarray(np.clip(0.6 * rng.standard_normal(2), -1.0, 1.0), dtype=np.float64)
        step_continuous_5hz_mujoco(m, d, Q_u, u, parity=s)
        px2, py2, pyaw2 = float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7])
        vtp1 = render_ego_view_world(px2, py2, pyaw2, 1.65, 0.0, thaz, Y_WALL)
        lib.sdv5_imagine_flow(ctx, vt.ctypes.data_as(dp), u.ctypes.data_as(dp), vhat.ctypes.data_as(dp))
        gt_in = vtp1.reshape(FLOW_H, FLOW_W, FLOW_C)[1:-1, 1:-1]
        pr_in = vhat.reshape(FLOW_H, FLOW_W, FLOW_C)[1:-1, 1:-1]
        ss_res += float(np.sum((gt_in - pr_in) ** 2))
        ss_tot += float(np.sum(gt_in ** 2))
    return 1.0 - ss_res / ss_tot


def run_canyon_continuous_mujoco(lib: ctypes.CDLL, ctx: ctypes.c_void_p,
                                 m: mujoco.MjModel, d: mujoco.MjData,
                                 Q_u: np.ndarray, side: float, horizon_H: int,
                                 yaw0: float = 0.0, use_wm: bool = True) -> tuple[bool, bool, bool, list[tuple[float, float]]]:
    dp = ctypes.POINTER(ctypes.c_double)
    chaz = [(0.72, -0.02 * side, 0.25), (0.96, 0.42 * side, 0.28)]
    gx, gy = 1.65, 0.0
    reset_stand(m, d, 0.0, 0.0, yaw0)
    traj = [(float(d.qpos[0]), float(d.qpos[1]))]
    u_out = np.zeros(2, dtype=np.float64)
    for st in range(60):
        px, py, pyaw = float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7])
        vt = render_ego_view_world(px, py, pyaw, gx, gy, chaz, Y_WALL)
        lib.sdv5_dream_continuous(ctx, vt.ctypes.data_as(dp), horizon_H, u_out.ctypes.data_as(dp), 1 if use_wm else 0)
        r22 = step_continuous_5hz_mujoco(m, d, Q_u, u_out, parity=st)
        px2, py2 = float(d.qpos[0]), float(d.qpos[1])
        traj.append((px2, py2))
        if r22 < 0.35:
            return False, False, True, traj
        hit_cliff = abs(py2) > Y_WALL
        for hx, hy, hr in chaz:
            if math.hypot(px2 - hx, py2 - hy) < hr:
                hit_cliff = True
        if hit_cliff:
            return False, True, False, traj
        if math.hypot(gx - px2, gy - py2) < 0.28:
            return True, False, False, traj
    return False, False, False, traj


def evaluate_arm(lib: ctypes.CDLL, dna: np.ndarray, m: mujoco.MjModel, d: mujoco.MjData,
                 paw_ids: list[int], aud_bank: dict[str, np.ndarray],
                 seed_id: int, arm_name: str,
                 use_td: bool = True, freeze_l2: bool = False,
                 n_read_cycles: int = 2, flat_tau: bool = False,
                 dream_H: int = 4, use_wm: bool = True,
                 capture_showcase: bool = False) -> dict:
    dp = ctypes.POINTER(ctypes.c_double)
    null_dp = ctypes.cast(0, dp)
    dna_c = np.ascontiguousarray(dna, dtype=np.float32)

    m_vis_base, m_vis_nov, m_vis_occ, m_occ_r2 = [], [], [], []
    m_voice_3d, m_read_3d, m_ood_sil = [], [], []
    m_wm_3s, m_wm_45s = [], []
    m_flow_r2, m_canyon_pass, m_canyon_cliff, m_canyon_fall = [], [], [], []
    max_u_think = 0.0
    showcase = None

    x0 = np.zeros(280, dtype=np.float64)
    xhat = np.zeros(280, dtype=np.float64)
    xout = np.zeros(280, dtype=np.float64)
    l3h = np.zeros(48, dtype=np.float64)

    for life in range(N_LIVES):
        rng = np.random.default_rng(60000 + seed_id * 100 + life)
        Q4, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        Q_aud, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        Q_mot, _ = np.linalg.qr(rng.standard_normal((8, 8)))
        ang = 2.0 * math.pi * float(rng.uniform())
        Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
        mot_targets = np.ascontiguousarray(Q_mot[:3], dtype=np.float64)
        aud_rot = {k: np.ascontiguousarray(Q_aud @ v, dtype=np.float64) for k, v in aud_bank.items()}
        cmd_keys = ["train_sit", "train_run", "train_jump"]

        ctx = lib.sdv5_create(dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              1 if flat_tau else 0, 75000 + seed_id * 1000 + life)
        try:
            # Phase 1: Unsupervised Compositional Vision (ZERO labels!)
            for ep in range(8):
                for c in range(6):
                    x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, -1)
                    lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, null_dp, 3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)
            for ep in range(3):
                for c in range(6, 8):
                    x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, -1)
                    lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, null_dp, 3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)

            # Phase 2: Direct Real 16 kHz Mandarin Voice <-> Muscle Synergy Binding
            for ep in range(10):
                for c in range(3):
                    x0[:] = 0.0; x0[256:272] = aud_rot[cmd_keys[c]]; x0[272:280] = mot_targets[c]
                    lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, null_dp, 3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)

            # Phase 3: Silent Reading Lessons (Visual Card <-> Mandarin WAV, Muscles = 0!)
            for ep in range(10):
                for c in range(3):
                    x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, -1); x0[256:272] = aud_rot[cmd_keys[c]]
                    lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, null_dp, 3, 1 if use_td else 0, 1, 1 if freeze_l2 else 0)

            # Phase 4: Self-Supervised L3 Temporal Binding (ZERO W_l23_l5!)
            for ep in range(8):
                for c in range(6):
                    lib.sdv5_reset_wm(ctx)
                    x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, -1)
                    lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, null_dp, 3, 1 if use_td else 0, 0, 0)
                    for t in range(4):
                        lib.sdv5_step_wm(ctx, 0, 1 if t == 3 else 0)

            # Phase 5: Real 3D MuJoCo Childhood Optical-Flow Play (ZERO canyon seen!)
            flw_r2 = childhood_flow_play_mujoco(lib, ctx, m, d, Q_u, rng) if use_wm else 0.0
            m_flow_r2.append(flw_r2)

            # ==================== BLIND AUDIT ====================
            # 1. External Read-Only Centroid Probe on Frozen L3.h (ZERO classifier inside brain!)
            prots = np.zeros((8, 48), dtype=np.float64)
            for c in range(8):
                for _ in range(2):
                    x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, -1)
                    lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, l3h.ctypes.data_as(dp), 3, 1 if use_td else 0, 0, 0)
                    prots[c] += 0.5 * l3h
                prots[c] /= (np.linalg.norm(prots[c]) + 1e-12)

            def probe_cls() -> int:
                return int(np.argmax(prots @ l3h))

            vb = 0
            for c in range(6):
                x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, -1)
                lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, l3h.ctypes.data_as(dp), 3, 1 if use_td else 0, 0, 0)
                if probe_cls() == c:
                    vb += 1
            m_vis_base.append(vb / 6.0)

            vn = 0
            for c in range(6, 8):
                x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, -1)
                lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, l3h.ctypes.data_as(dp), 3, 1 if use_td else 0, 0, 0)
                if probe_cls() == c:
                    vn += 1
            m_vis_nov.append(vn / 2.0)

            vo, ss_res, ss_tot = 0, 0.0, 0.0
            for c in range(6):
                oq = (c + life) % 4
                clean = render_vis8(Q4, c, None, -1)
                x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, oq)
                lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), xhat.ctypes.data_as(dp), l3h.ctypes.data_as(dp), 3, 1 if use_td else 0, 0, 0)
                if probe_cls() == c:
                    vo += 1
                qr, qc = oq // 2, oq % 2
                c3 = clean.reshape(8, 8, 4)[qr * 4:(qr + 1) * 4, qc * 4:(qc + 1) * 4]
                p3 = xhat[:256].reshape(8, 8, 4)[qr * 4:(qr + 1) * 4, qc * 4:(qc + 1) * 4]
                ss_res += float(np.sum((c3 - p3) ** 2))
                ss_tot += float(np.sum(c3 ** 2))
            m_vis_occ.append(vo / 6.0)
            m_occ_r2.append(1.0 - ss_res / (ss_tot + 1e-12))

            # 2. Direct Voice -> Real 3D MuJoCo Sit / Run / Jump
            v3d = 0
            for c in range(3):
                x0[:] = 0.0; x0[256:272] = aud_rot[cmd_keys[c]]
                lib.sdv5_think_and_gate(ctx, x0.ctypes.data_as(dp), xout.ctypes.data_as(dp), 1, 1 if use_td else 0)
                if execute_mujoco_command(m, d, paw_ids, xout[272:280], mot_targets, c):
                    v3d += 1
            m_voice_3d.append(v3d / 3.0)

            # 3. Modality-Free Silent Reading -> Real 3D MuJoCo + Branchless Exact-0 OOD
            r3d = 0
            for c in range(3):
                x0[:] = 0.0; x0[:256] = render_vis8(Q4, c, rng, -1)
                lib.sdv5_think_and_gate(ctx, x0.ctypes.data_as(dp), xout.ctypes.data_as(dp), n_read_cycles, 1 if use_td else 0)
                if execute_mujoco_command(m, d, paw_ids, xout[272:280], mot_targets, c):
                    r3d += 1
            m_read_3d.append(r3d / 3.0)

            ood_ok = 0
            for ok_key in ["ood_apple", "ood_weather"]:
                x0[:] = 0.0; x0[256:272] = aud_rot[ok_key]
                lib.sdv5_think_and_gate(ctx, x0.ctypes.data_as(dp), xout.ctypes.data_as(dp), n_read_cycles, 1 if use_td else 0)
                if float(np.max(np.abs(xout[272:280]))) == 0.0:
                    ood_ok += 1
            x0[:] = 0.0; x0[:256] = 0.55 * rng.standard_normal(256)
            lib.sdv5_think_and_gate(ctx, x0.ctypes.data_as(dp), xout.ctypes.data_as(dp), n_read_cycles, 1 if use_td else 0)
            if float(np.max(np.abs(xout[272:280]))) == 0.0:
                ood_ok += 1
            m_ood_sil.append(ood_ok / 3.0)

            # 4. Local-PV Working Memory across 3.0s & UNSEEN 4.5s Silence
            for sil_ticks, acc_list in [(75, m_wm_3s), (112, m_wm_45s)]:
                hits = 0
                for tr in range(8):
                    cue = (tr + life) % 6
                    mp = tr % 4
                    strm, di = [], 0
                    for p in range(4):
                        if p == mp:
                            strm.append(cue)
                        else:
                            strm.append((cue + 1 + di) % 6); di += 1
                    lib.sdv5_reset_wm(ctx)
                    for _ in range(4):
                        x0[:] = 0.0; x0[:256] = render_vis8(Q4, cue, rng, -1)
                        lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, null_dp, 3, 1 if use_td else 0, 0, 0)
                        lib.sdv5_step_wm(ctx, 0, 0)
                    for _ in range(sil_ticks):
                        lib.sdv5_step_wm(ctx, 1, 0)
                    bp, bsc = 0, -1e9
                    for p in range(4):
                        sc = 0.0
                        for _ in range(3):
                            x0[:] = 0.0; x0[:256] = render_vis8(Q4, strm[p], rng, -1)
                            lib.sdv5_settle(ctx, x0.ctypes.data_as(dp), null_dp, null_dp, 3, 1 if use_td else 0, 0, 0)
                            sc = lib.sdv5_step_wm(ctx, 0, 0)
                        if sc > bsc:
                            bsc, bp = sc, p
                        for _ in range(4):
                            lib.sdv5_step_wm(ctx, 1, 0)
                    if bp == mp:
                        hits += 1
                acc_list.append(hits / 8.0)

            # 5. Pure Sensory-Latent Real 3D MuJoCo Sealed Asymmetric Canyon Continuous Dreaming!
            side = 1.0 if (life % 2 == 0) else -1.0
            yaw0 = float(0.05 * rng.standard_normal())
            ok_c, hit_cl, fell, traj = run_canyon_continuous_mujoco(
                lib, ctx, m, d, Q_u, side, dream_H, yaw0, use_wm=use_wm,
            )
            m_canyon_pass.append(1.0 if ok_c else 0.0)
            m_canyon_cliff.append(1.0 if hit_cl else 0.0)
            m_canyon_fall.append(1.0 if fell else 0.0)
            if capture_showcase and ok_c and showcase is None:
                showcase = {"side": side, "traj": traj}

            mut = float(lib.sdv5_max_u_think(ctx))
            if mut > max_u_think:
                max_u_think = mut
        finally:
            lib.sdv5_destroy(ctx)

    return {
        "arm": arm_name, "seed": seed_id,
        "vis_base": float(np.mean(m_vis_base)), "vis_nov": float(np.mean(m_vis_nov)),
        "vis_occ": float(np.mean(m_vis_occ)), "occ_r2": float(np.mean(m_occ_r2)),
        "voice_3d": float(np.mean(m_voice_3d)), "read_3d": float(np.mean(m_read_3d)),
        "ood_sil": float(np.mean(m_ood_sil)), "wm_3s": float(np.mean(m_wm_3s)),
        "wm_45s": float(np.mean(m_wm_45s)), "flow_r2": float(np.mean(m_flow_r2)),
        "canyon_pass": float(np.mean(m_canyon_pass)), "canyon_cliff": float(np.mean(m_canyon_cliff)),
        "canyon_fall": float(np.mean(m_canyon_fall)), "max_u_think": max_u_think, "showcase": showcase,
    }


def evaluate_horizon_and_heavy(lib: ctypes.CDLL, dna: np.ndarray,
                               m_std: mujoco.MjModel, d_std: mujoco.MjData,
                               m_hvy: mujoco.MjModel, d_hvy: mujoco.MjData,
                               seed_id: int) -> dict:
    dna_c = np.ascontiguousarray(dna, dtype=np.float32)
    h_res = {str(h): [] for h in (1, 2, 4, 6)}
    heavy_pass, heavy_fall, heavy_r2 = [], [], []

    for life in range(N_LIVES):
        rng = np.random.default_rng(85000 + seed_id * 100 + life)
        ang = 2.0 * math.pi * float(rng.uniform())
        Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
        side = 1.0 if (life % 2 == 0) else -1.0
        yaw0 = float(0.05 * rng.standard_normal())

        ctx = lib.sdv5_create(dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 88000 + seed_id * 100 + life)
        try:
            childhood_flow_play_mujoco(lib, ctx, m_std, d_std, Q_u, rng)
            for h in (1, 2, 4, 6):
                ok_c, _, _, _ = run_canyon_continuous_mujoco(lib, ctx, m_std, d_std, Q_u, side, h, yaw0, use_wm=True)
                h_res[str(h)].append(1.0 if ok_c else 0.0)
        finally:
            lib.sdv5_destroy(ctx)

        ctx_h = lib.sdv5_create(dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 99000 + seed_id * 100 + life)
        try:
            r2h = childhood_flow_play_mujoco(lib, ctx_h, m_hvy, d_hvy, Q_u, rng)
            heavy_r2.append(r2h)
            ok_c, _, fell, _ = run_canyon_continuous_mujoco(lib, ctx_h, m_hvy, d_hvy, Q_u, side, 4, yaw0, use_wm=True)
            heavy_pass.append(1.0 if ok_c else 0.0)
            heavy_fall.append(1.0 if fell else 0.0)
        finally:
            lib.sdv5_destroy(ctx_h)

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
        "wm_3s", "wm_45s", "flow_r2",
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
    paw_ids = [mujoco.mj_name2id(m_std, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["fl_paw", "fr_paw", "bl_paw", "br_paw"]]

    m_hvy = mujoco.MjModel.from_xml_path(str(XML_PATH))
    m_hvy.body_mass[:] *= 2.5
    m_hvy.body_inertia[:] *= 2.5
    d_hvy = mujoco.MjData(m_hvy)

    aud_bank = {k: wav_to_strf_16d(AUDIO_DIR / f"{k}.wav")
                for k in ["train_sit", "train_run", "train_jump", "ood_apple", "ood_weather"]}

    arms_cfg = [
        ("full_streamdna_v5",  dict(use_td=True,  freeze_l2=False, n_read_cycles=2, flat_tau=False, dream_H=4, use_wm=True)),
        ("ablation_no_topdown",dict(use_td=False, freeze_l2=False, n_read_cycles=2, flat_tau=False, dream_H=4, use_wm=False)),
        ("ablation_frozen_l2", dict(use_td=True,  freeze_l2=True,  n_read_cycles=2, flat_tau=False, dream_H=4, use_wm=True)),
        ("ablation_system1",   dict(use_td=True,  freeze_l2=False, n_read_cycles=1, flat_tau=False, dream_H=4, use_wm=True)),
        ("ablation_flat_tau",  dict(use_td=True,  freeze_l2=False, n_read_cycles=2, flat_tau=True,  dream_H=4, use_wm=True)),
        ("ablation_no_dream",  dict(use_td=True,  freeze_l2=False, n_read_cycles=2, flat_tau=False, dream_H=0, use_wm=True)),
    ]

    summary = {
        "dna_bytes": 384, "dna_floats": 96,
        "evo_seeds": SEEDS, "lives_per_seed": N_LIVES, "total_lives_per_arm": len(SEEDS) * N_LIVES,
        "std_mass_kg": float(np.sum(m_std.body_mass)),
        "heavy_mass_kg": float(np.sum(m_hvy.body_mass)),
        "tau_profiles": {}, "arms": {}, "horizon_scaling": {}, "experience_scaling": {}, "heavy_transfer": {}, "canyon_showcase": None,
    }

    dnas = {}
    for sd in SEEDS:
        p = RES_DIR / f"champ_streamdna_v5_384b_seed{sd}.bin"
        arr = np.fromfile(p, dtype=np.float32)
        assert arr.shape == (96,), f"Expected 96 floats in {p}, got {arr.shape}"
        dnas[sd] = arr
        ctx = lib.sdv5_create(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 1)
        tau = np.zeros(48, dtype=np.float64)
        lib.sdv5_get_tau_profile(ctx, tau.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        lib.sdv5_destroy(ctx)
        summary["tau_profiles"][str(sd)] = {
            "tau_ms": [float(x) for x in tau],
            "tau_ratio": float(np.max(tau) / (np.min(tau) + 1e-12)),
            "direction": "slow_left_fast_right" if tau[0] > tau[-1] else "fast_left_slow_right",
            "wm_a1_raw": float(arr[71]),
        }

    for arm_name, kwargs in arms_cfg:
        per_seed = []
        for sd in SEEDS:
            r = evaluate_arm(lib, dnas[sd], m_std, d_std, paw_ids, aud_bank, sd, arm_name,
                             capture_showcase=(arm_name == "full_streamdna_v5" and summary["canyon_showcase"] is None),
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
            f"FlwR2={ag['flow_r2_mean']:+.3f} Drm3D={100*ag['canyon_pass_mean']:4.1f}% | u_th={ag['max_u_think']:.1e}",
            flush=True,
        )

    hh_all = {str(h): [] for h in (1, 2, 4, 6)}
    hv_p, hv_f, hv_r = [], [], []
    for sd in SEEDS:
        eh = evaluate_horizon_and_heavy(lib, dnas[sd], m_std, d_std, m_hvy, d_hvy, sd)
        for h in (1, 2, 4, 6):
            hh_all[str(h)].append(eh["horizon"][str(h)])
        hv_p.append(eh["heavy_pass"]); hv_f.append(eh["heavy_fall"]); hv_r.append(eh["heavy_r2"])
    summary["horizon_scaling"] = {
        h: {"pass_mean": float(np.mean(v)), "pass_std": float(np.std(v)), "per_seed": v}
        for h, v in hh_all.items()
    }
    summary["heavy_transfer"] = {
        "pass_mean": float(np.mean(hv_p)), "pass_std": float(np.std(hv_p)), "per_seed": hv_p,
        "fall_mean": float(np.mean(hv_f)), "r2_mean": float(np.mean(hv_r)),
    }
    print(
        f"[HORIZON H=1->2->4->6] "
        f"{100*summary['horizon_scaling']['1']['pass_mean']:.1f} -> "
        f"{100*summary['horizon_scaling']['2']['pass_mean']:.1f} -> "
        f"{100*summary['horizon_scaling']['4']['pass_mean']:.1f} -> "
        f"{100*summary['horizon_scaling']['6']['pass_mean']:.1f}% | "
        f"Heavy 2.5x ({summary['heavy_mass_kg']:.2f} kg) = {100*summary['heavy_transfer']['pass_mean']:.1f}% "
        f"(FlwR2={summary['heavy_transfer']['r2_mean']:+.3f}, falls={100*summary['heavy_transfer']['fall_mean']:.1f}%)",
        flush=True,
    )

    # Zero-Retrain Lifelong Experience Scaling (Play = 288 -> 480 -> 640, exact same frozen 384 B DNA!)
    exp_cfgs = [("288", 24, 12), ("480", 30, 16), ("640", 40, 16)]
    for lbl, ne, se in exp_cfgs:
        ps_vals, r2_vals = [], []
        for sd in SEEDS:
            dna_c = np.ascontiguousarray(dnas[sd], dtype=np.float32)
            sp, sr = [], []
            for life in range(N_LIVES):
                rng = np.random.default_rng(85000 + sd * 100 + life)
                ang = 2.0 * math.pi * float(rng.uniform())
                Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
                side = 1.0 if (life % 2 == 0) else -1.0
                yaw0 = float(0.05 * rng.standard_normal())
                ctx = lib.sdv5_create(dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, 88000 + sd * 100 + life)
                try:
                    sr.append(childhood_flow_play_mujoco(lib, ctx, m_std, d_std, Q_u, rng, n_eps=ne, steps_per_ep=se))
                    ok_c, _, _, _ = run_canyon_continuous_mujoco(lib, ctx, m_std, d_std, Q_u, side, 4, yaw0, use_wm=True)
                    sp.append(1.0 if ok_c else 0.0)
                finally:
                    lib.sdv5_destroy(ctx)
            ps_vals.append(float(np.mean(sp)))
            r2_vals.append(float(np.mean(sr)))
        summary["experience_scaling"][lbl] = {
            "pass_mean": float(np.mean(ps_vals)), "pass_std": float(np.std(ps_vals)),
            "per_seed": ps_vals, "r2_mean": float(np.mean(r2_vals)),
        }
    print(
        f"[EXPERIENCE Play=288->480->640] "
        f"{100*summary['experience_scaling']['288']['pass_mean']:.1f} -> "
        f"{100*summary['experience_scaling']['480']['pass_mean']:.1f} -> "
        f"{100*summary['experience_scaling']['640']['pass_mean']:.1f}%",
        flush=True,
    )

    out_json = RES_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
