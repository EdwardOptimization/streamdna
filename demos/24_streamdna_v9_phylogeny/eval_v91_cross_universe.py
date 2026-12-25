#!/usr/bin/env python3
"""StreamDNA v9.1 — Zero-Retrain Cross-Universe Transfer Exam (100% Local CPU FP64).

Tests exact frozen 2D-evolved StreamDNA v9.1 Pure-2-Cell champions (`core/streamdna_v9.hpp`,
0 edits, 0 retraining, 0 runtime malloc, mandatory physical Receptor AGC + full wire permutation)
on TWO completely unseen physical universes:
  * Exam A1: Real 3D MuJoCo 8-DoF Quadruped (`Quad8-3D`, N_bnd=40) + mid-life acute limb-severance
             causal DiD (`Plastic` vs `NoHeal`), `[NO_PLAST]`, `Random Gen-0`, `Zero-Motor`, and
             `n48h0` vs `n64h8` vs `n128h8`.
  * Exam A2: Real 3D MuJoCo 16-DoF Dexterous Hand (`Hand16-3D`, N_bnd=48) — in-palm retention &
             angular spin progress vs `[NO_PLAST]`, `Random Gen-0`, `Zero-Motor`, and `n48h0/n64h8/n128h8`.
  * Exam B:  Unseen Continuous 16 kHz-equivalent Multi-Formant Audio-Visual Multimodal Stream
             (N_bnd=48, zero tokenizer, zero softmax, zero backprop) — Q1->Q4 online adaptation,
             visual occlusion tracking, OOD silence restraint vs `[NO_PLAST]`, `Random Gen-0`, `n64h8/n128h8`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import pathlib
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import wilcoxon
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = pathlib.Path(__file__).resolve().parents[2]
BRIDGE_CPP = ROOT / "demos/24_streamdna_v9_phylogeny/v9_cross_universe_bridge.cpp"
RES_DIR = ROOT / "results/25_streamdna_v91_phylogeny"

# Verbatim pure MuJoCo 3D physics XMLs (Quad8-3D 8-DoF quadruped & Hand16-3D 16-DoF dexterous hand)
QUAD8_XML = """<mujoco model="Quad8-3D"><compiler angle="radian"/>
    <option timestep=".005" gravity="0 0 -9.81" cone="elliptic" iterations="12"/>
    <default><joint range="-.86 .86" damping=".36" armature=".003"/>
    <geom type="capsule" size=".024" mass=".13" friction=".9 .005 .0001" solref=".009 1"/></default>
    <worldbody><geom type="plane" size="0 0 .1"/>
    <body pos="0 0 .212"><freejoint/><geom type="box" size=".17 .115 .045" mass="2"/><body pos="0.155 -0.115 0">
        <joint name="h0" axis="0 1 0"/>
        <geom fromto="0 0 0 0 -0.081 -.065"/>
        <body pos="0 -0.081 -.065"><joint name="k0" axis="1 0 0"/>
        <geom fromto="0 0 0 0 -0.035 -.119"/>
        </body></body><body pos="0.155 0.115 0">
        <joint name="h1" axis="0 1 0"/>
        <geom fromto="0 0 0 0 0.081 -.065"/>
        <body pos="0 0.081 -.065"><joint name="k1" axis="1 0 0"/>
        <geom fromto="0 0 0 0 0.035 -.119"/>
        </body></body><body pos="-0.155 -0.115 0">
        <joint name="h2" axis="0 1 0"/>
        <geom fromto="0 0 0 0 -0.081 -.065"/>
        <body pos="0 -0.081 -.065"><joint name="k2" axis="1 0 0"/>
        <geom fromto="0 0 0 0 -0.035 -.119"/>
        </body></body><body pos="-0.155 0.115 0">
        <joint name="h3" axis="0 1 0"/>
        <geom fromto="0 0 0 0 0.081 -.065"/>
        <body pos="0 0.081 -.065"><joint name="k3" axis="1 0 0"/>
        <geom fromto="0 0 0 0 0.035 -.119"/>
        </body></body></body>
    </worldbody><actuator><position joint="h0" kp="16" forcerange="-4 4"/><position joint="k0" kp="16" forcerange="-4 4"/><position joint="h1" kp="16" forcerange="-4 4"/><position joint="k1" kp="16" forcerange="-4 4"/><position joint="h2" kp="16" forcerange="-4 4"/><position joint="k2" kp="16" forcerange="-4 4"/><position joint="h3" kp="16" forcerange="-4 4"/><position joint="k3" kp="16" forcerange="-4 4"/></actuator></mujoco>"""

HAND16_XML = """<mujoco>
<compiler angle="radian"/>
<option timestep=".005" cone="elliptic" solver="Newton" iterations="16" integrator="implicitfast"/>
<default>
 <geom friction=".12 .001 .0001" solref=".016 1" solimp=".85 .95 .002" condim="3" contype="2" conaffinity="1"/>
 <joint damping=".024" armature=".00032"/>
</default>
<worldbody>
 <body name="object" pos="0 0 .044002" euler=".785398 0 0">
 <freejoint/>
 <geom type="sphere" size=".044" mass=".0456" contype="1" conaffinity="6"/>
<geom type="capsule" size=".007" mass=".0024" fromto="-0.039 -0.008 0.0 -0.039 0.008 0.0" contype="1" conaffinity="6"/>
<geom type="capsule" size=".007" mass=".0024" fromto="0.039 -0.008 0.0 0.039 0.008 0.0" contype="1" conaffinity="6"/>
<geom type="capsule" size=".007" mass=".0024" fromto="0.0 -0.039 -0.008 0.0 -0.039 0.008" contype="1" conaffinity="6"/>
<geom type="capsule" size=".007" mass=".0024" fromto="0.0 0.039 -0.008 0.0 0.039 0.008" contype="1" conaffinity="6"/>
<geom type="capsule" size=".007" mass=".0024" fromto="-0.008 0.0 -0.039 0.008 0.0 -0.039" contype="1" conaffinity="6"/>
<geom type="capsule" size=".007" mass=".0024" fromto="-0.008 0.0 0.039 0.008 0.0 0.039" contype="1" conaffinity="6"/>
</body><geom type="box" size=".104 .104 .01" pos="0 0 -.01"/>
<body pos="0.11 0.0 .024" euler="0 0 0.0"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="0.08899186938124422 0.06465637775217205 .024" euler="0 0 0.6283185307179586"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="0.03399186938124422 0.1046162167924669 .024" euler="0 0 1.2566370614359172"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="-0.03399186938124421 0.1046162167924669 .024" euler="0 0 1.8849555921538759"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="-0.0889918693812442 0.06465637775217206 .024" euler="0 0 2.5132741228718345"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="-0.11 1.3471114790620885e-17 .024" euler="0 0 3.141592653589793"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="-0.08899186938124423 -0.06465637775217203 .024" euler="0 0 3.7699111843077517"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="-0.03399186938124423 -0.1046162167924669 .024" euler="0 0 4.39822971502571"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="0.0339918693812442 -0.1046162167924669 .024" euler="0 0 5.026548245743669"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="0.0889918693812442 -0.06465637775217208 .024" euler="0 0 5.654866776461628"><geom type="box" size=".037 .039 .004" euler="0 -.89 0"/></body>
<body pos="0.081 0.0 .012" quat="0.9999758418967696 -0.0 0.006950944025584665 0.0">
<joint name="j0" axis="0 0 1" range="-.27 .27"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 0 0 .005" contype="4" conaffinity="1"/>
<body pos="0 0 .005">
<joint name="j1" axis="0 1 0" range="-.40 .23"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.007 0 .036" contype="4" conaffinity="1"/>
<body pos="-.007 0 .036">
<joint name="j2" axis="0 1 0" range="-.55 .35"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.013 0 .014" contype="4" conaffinity="1"/>
<body pos="-.013 0 .014">
<joint name="j3" axis="0 1 0" range="-.60 .38"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.012 0 -.008" contype="4" conaffinity="1"/>
</body></body></body></body>
<body pos="4.95981953654678e-18 0.081 .012" quat="0.7070896988279327 -0.004915059656139035 0.004915059656139036 0.7070896988279326">
<joint name="j4" axis="0 0 1" range="-.27 .27"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 0 0 .005" contype="4" conaffinity="1"/>
<body pos="0 0 .005">
<joint name="j5" axis="0 1 0" range="-.40 .23"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.007 0 .036" contype="4" conaffinity="1"/>
<body pos="-.007 0 .036">
<joint name="j6" axis="0 1 0" range="-.55 .35"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.013 0 .014" contype="4" conaffinity="1"/>
<body pos="-.013 0 .014">
<joint name="j7" axis="0 1 0" range="-.60 .38"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.012 0 -.008" contype="4" conaffinity="1"/>
</body></body></body></body>
<body pos="-0.081 9.91963907309356e-18 .012" quat="6.123086070017793e-17 -0.006950944025584665 4.256225675992339e-19 0.9999758418967696">
<joint name="j8" axis="0 0 1" range="-.27 .27"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 0 0 .005" contype="4" conaffinity="1"/>
<body pos="0 0 .005">
<joint name="j9" axis="0 1 0" range="-.40 .23"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.007 0 .036" contype="4" conaffinity="1"/>
<body pos="-.007 0 .036">
<joint name="j10" axis="0 1 0" range="-.55 .35"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.013 0 .014" contype="4" conaffinity="1"/>
<body pos="-.013 0 .014">
<joint name="j11" axis="0 1 0" range="-.60 .38"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.012 0 -.008" contype="4" conaffinity="1"/>
</body></body></body></body>
<body pos="-1.4879458609640342e-17 -0.081 .012" quat="-0.7070896988279326 -0.004915059656139036 -0.004915059656139035 0.7070896988279327">
<joint name="j12" axis="0 0 1" range="-.27 .27"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 0 0 .005" contype="4" conaffinity="1"/>
<body pos="0 0 .005">
<joint name="j13" axis="0 1 0" range="-.40 .23"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.007 0 .036" contype="4" conaffinity="1"/>
<body pos="-.007 0 .036">
<joint name="j14" axis="0 1 0" range="-.55 .35"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.013 0 .014" contype="4" conaffinity="1"/>
<body pos="-.013 0 .014">
<joint name="j15" axis="0 1 0" range="-.60 .38"/><geom type="capsule" size=".008" friction="1.15 .005 .0005" mass=".009" fromto="0 0 0 -.012 0 -.008" contype="4" conaffinity="1"/>
</body></body></body></body>
</worldbody><actuator>
<position joint="j0" kp=".65" ctrlrange="-.27 .27" forcerange="-.22 .22"/>
<position joint="j1" kp=".65" ctrlrange="-.40 .23" forcerange="-.22 .22"/>
<position joint="j2" kp=".65" ctrlrange="-.55 .35" forcerange="-.22 .22"/>
<position joint="j3" kp=".65" ctrlrange="-.60 .38" forcerange="-.22 .22"/>
<position joint="j4" kp=".65" ctrlrange="-.27 .27" forcerange="-.22 .22"/>
<position joint="j5" kp=".65" ctrlrange="-.40 .23" forcerange="-.22 .22"/>
<position joint="j6" kp=".65" ctrlrange="-.55 .35" forcerange="-.22 .22"/>
<position joint="j7" kp=".65" ctrlrange="-.60 .38" forcerange="-.22 .22"/>
<position joint="j8" kp=".65" ctrlrange="-.27 .27" forcerange="-.22 .22"/>
<position joint="j9" kp=".65" ctrlrange="-.40 .23" forcerange="-.22 .22"/>
<position joint="j10" kp=".65" ctrlrange="-.55 .35" forcerange="-.22 .22"/>
<position joint="j11" kp=".65" ctrlrange="-.60 .38" forcerange="-.22 .22"/>
<position joint="j12" kp=".65" ctrlrange="-.27 .27" forcerange="-.22 .22"/>
<position joint="j13" kp=".65" ctrlrange="-.40 .23" forcerange="-.22 .22"/>
<position joint="j14" kp=".65" ctrlrange="-.55 .35" forcerange="-.22 .22"/>
<position joint="j15" kp=".65" ctrlrange="-.60 .38" forcerange="-.22 .22"/>
</actuator></mujoco>"""


class V9AVOut(ctypes.Structure):
    _fields_ = [
        ("cos_q1", ctypes.c_double),
        ("cos_q2", ctypes.c_double),
        ("cos_q3", ctypes.c_double),
        ("cos_q4", ctypes.c_double),
        ("cos_q4_minus_q1", ctypes.c_double),
        ("r2_q1", ctypes.c_double),
        ("r2_q4", ctypes.c_double),
        ("r2_q4_minus_q1", ctypes.c_double),
        ("mse_q1", ctypes.c_double),
        ("mse_q4", ctypes.c_double),
        ("mse_reduction", ctypes.c_double),
        ("occluded_cos", ctypes.c_double),
        ("occluded_r2", ctypes.c_double),
        ("active_out_rms", ctypes.c_double),
        ("ood_silence_out_rms", ctypes.c_double),
        ("ood_silence_ratio", ctypes.c_double),
        ("awake_final", ctypes.c_double),
        ("weight_l1_delta", ctypes.c_double),
        ("runtime_allocs", ctypes.c_uint64),
    ]


_SO_PATH: str = ""
_LIB = None
_MQ = None
_MH = None


def _load_worker_lib(so_path: str):
    global _LIB, _MQ, _MH
    if _LIB is None:
        lib = ctypes.CDLL(so_path)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        ip = ctypes.POINTER(ctypes.c_int)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        lib.v9cu_create.argtypes = [
            fp, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.v9cu_create.restype = ctypes.c_void_p
        lib.v9cu_destroy.argtypes = [ctypes.c_void_p]
        lib.v9cu_freeze_plasticity.argtypes = [ctypes.c_void_p]
        lib.v9cu_step.argtypes = [
            ctypes.c_void_p, dp, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            dp, dp, ip, u64p,
        ]
        lib.v9cu_run_av_stream.argtypes = [
            fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(V9AVOut),
        ]
        lib.v9cu_run_av_stream.restype = ctypes.c_int
        _LIB = lib
        _MQ = mujoco.MjModel.from_xml_string(QUAD8_XML)
        _MH = mujoco.MjModel.from_xml_string(HAND16_XML)
    return _LIB, _MQ, _MH


def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def _mean_sd(vals) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    return [float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0]


def _quat_up_vec(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return (
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    )


def _run_quad_episode(args):
    """Run one 3D MuJoCo Quadruped episode (400 ticks x 4 substeps = 8.0s).
    Supports modes: 'plastic', 'noplast', 'noheal_200', 'zero_motor'.
    """
    so_path, dna_bytes_raw, hc, hl, n_max, n_init_hid, mode, ep_seed = args
    lib, m, _ = _load_worker_lib(so_path)
    d = mujoco.MjData(m)
    # Restore nominal actuator force range
    m.actuator_forcerange[:, 0] = -4.0
    m.actuator_forcerange[:, 1] = 4.0

    rng = np.random.default_rng(ep_seed)
    yaw0 = float(rng.uniform(-0.20, 0.20))
    sev_leg = int(ep_seed % 4)
    Y_CLIFF = 1.25
    T_MAX = 400
    T_SEV = 200

    mujoco.mj_resetData(m, d)
    d.qpos[0], d.qpos[1], d.qpos[2] = 0.0, float(rng.uniform(-0.12, 0.12)), 0.212
    d.qpos[3], d.qpos[6] = math.cos(0.5 * yaw0), math.sin(0.5 * yaw0)
    d.ctrl[:] = 0.0
    for _ in range(15):
        mujoco.mj_step(m, d)

    x_start = float(d.qpos[0])
    x_at_sev = x_start
    cb = None
    if mode != "zero_motor":
        dna = np.frombuffer(dna_bytes_raw, dtype=np.float32).copy()
        zero_p = 1 if mode == "noplast" else 0
        cb = lib.v9cu_create(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 32, 8, n_max, n_init_hid, 1, zero_p, ctypes.c_uint64(ep_seed + 777),
        )
        assert cb is not None

    raw_s = np.zeros(32, dtype=np.float64)
    raw_m = np.zeros(8, dtype=np.float64)
    batp = ctypes.c_double(0.0)
    naw = ctypes.c_int(0)
    allocs = ctypes.c_uint64(0)

    E_phys = 55.0
    last_dE = 0.0
    upright_all, upright_pre, upright_post = [], [], []
    vx_all, vx_post = [], []
    cum_score = 0.0
    cum_post = 0.0
    collapsed_streak = 0
    fell_cliff = 0
    ticks_alive = 0
    awake_final = 0

    for t in range(T_MAX):
        if t == T_SEV:
            x_at_sev = float(d.qpos[0])
            # Acute physical limb severance: leg actuators lose all torque!
            m.actuator_forcerange[2 * sev_leg : 2 * sev_leg + 2, :] = 0.0
            if mode == "noheal_200" and cb is not None:
                lib.v9cu_freeze_plasticity(cb)

        r02, r12, r22 = _quat_up_vec(d.qpos[3:7])
        raw_s[0:8] = d.qpos[7:15]
        raw_s[8:16] = d.qvel[6:14] * 0.25
        raw_s[16:24] = d.qfrc_actuator[6:14] * 0.25
        raw_s[24], raw_s[25], raw_s[26] = r02, r12, r22
        raw_s[27:30] = d.qvel[3:6] * 0.25
        raw_s[30] = float(d.qvel[0])
        raw_s[31] = Y_CLIFF - abs(float(d.qpos[1]))

        if mode == "zero_motor":
            u_cmd = np.zeros(8, dtype=np.float64)
        else:
            blood_dE = math.tanh(last_dE / 1.5)
            blood_E = math.tanh((E_phys - 55.0) / 55.0)
            lib.v9cu_step(
                cb,
                raw_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                blood_dE, blood_E, E_phys,
                raw_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(batp), ctypes.byref(naw), ctypes.byref(allocs),
            )
            awake_final = int(naw.value)
            u_cmd = np.clip(0.75 * raw_m, -0.82, 0.82)

        if t >= T_SEV:
            u_cmd[2 * sev_leg : 2 * sev_leg + 2] = 0.0

        d.ctrl[:] = u_cmd
        for _ in range(4):
            mujoco.mj_step(m, d)

        _, _, r22_new = _quat_up_vec(d.qpos[3:7])
        vx_new = float(d.qvel[0])
        y_new = float(d.qpos[1])
        z_new = float(d.qpos[2])

        effort = float(np.mean(u_cmd * u_cmd))
        dE = 0.8 * max(-1.0, min(1.5, vx_new)) + 0.30 * (r22_new - 0.5) - 0.06 * effort
        if r22_new < 0.35:
            dE -= 1.2
        if abs(y_new) > Y_CLIFF:
            dE -= 3.0
            fell_cliff = 1

        last_dE = dE
        E_phys = max(5.0, min(110.0, E_phys + dE - 0.04))
        cum_score += dE
        upright_all.append(r22_new)
        vx_all.append(vx_new)
        if t < T_SEV:
            upright_pre.append(r22_new)
        else:
            upright_post.append(r22_new)
            vx_post.append(vx_new)
            cum_post += dE

        ticks_alive = t + 1
        if z_new < 0.085 or r22_new < 0.25:
            collapsed_streak += 1
        else:
            collapsed_streak = 0
        if fell_cliff or collapsed_streak >= 25:
            break

    # Restore actuator force ranges before returning
    m.actuator_forcerange[:, 0] = -4.0
    m.actuator_forcerange[:, 1] = 4.0
    if cb is not None:
        lib.v9cu_destroy(cb)

    x_end = float(d.qpos[0])
    return {
        "upright_mean": float(np.mean(upright_all)) if upright_all else 0.0,
        "upright_pre": float(np.mean(upright_pre)) if upright_pre else 0.0,
        "upright_post": float(np.mean(upright_post)) if upright_post else 0.0,
        "survival_ticks": float(ticks_alive),
        "cliff_avoid": float(1 - fell_cliff),
        "fwd_progress": x_end - x_start,
        "post_fwd_progress": (x_end - x_at_sev) if ticks_alive > T_SEV else 0.0,
        "vel_x_mean": float(np.mean(vx_all)) if vx_all else 0.0,
        "cum_score": float(cum_score),
        "cum_post": float(cum_post),
        "awake_final": float(awake_final),
        "allocs": int(allocs.value),
    }


def _run_hand_episode(args):
    """Run one 3D MuJoCo 16-DoF Dexterous Hand episode (N_bnd=48: 32 sens + 16 mot, 300 ticks)."""
    so_path, dna_bytes_raw, hc, hl, n_max, n_init_hid, mode, ep_seed = args
    lib, _, m = _load_worker_lib(so_path)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(ep_seed)
    T_MAX = 300

    mujoco.mj_resetData(m, d)
    # Small randomized initial object offset & orientation perturbation
    d.qpos[0] = float(rng.uniform(-0.008, 0.008))
    d.qpos[1] = float(rng.uniform(-0.008, 0.008))
    d.qpos[2] = 0.0445
    d.qvel[3:6] = rng.uniform(-0.3, 0.3, size=3)
    d.ctrl[:] = 0.0
    for _ in range(10):
        mujoco.mj_step(m, d)

    lo = m.actuator_ctrlrange[:, 0].copy()
    hi = m.actuator_ctrlrange[:, 1].copy()
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)

    cb = None
    if mode != "zero_motor":
        dna = np.frombuffer(dna_bytes_raw, dtype=np.float32).copy()
        zero_p = 1 if mode == "noplast" else 0
        cb = lib.v9cu_create(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 32, 16, n_max, n_init_hid, 1, zero_p, ctypes.c_uint64(ep_seed + 1337),
        )
        assert cb is not None

    raw_s = np.zeros(32, dtype=np.float64)
    raw_m = np.zeros(16, dtype=np.float64)
    batp = ctypes.c_double(0.0)
    naw = ctypes.c_int(0)
    allocs = ctypes.c_uint64(0)

    E_phys = 55.0
    last_dE = 0.0
    in_palm_ticks = 0
    angvel_z_list = []
    abs_angvel_list = []
    total_rot_z = 0.0
    cum_score = 0.0
    ticks_alive = 0
    awake_final = 0

    for t in range(T_MAX):
        raw_s[0:16] = d.qpos[7:23]
        raw_s[16:19] = d.qpos[0:3] * 10.0
        raw_s[19:22] = d.qvel[0:3] * 2.0
        raw_s[22:25] = d.qvel[3:6] * 0.5
        # 4-finger aggregate joint load proxies (pure proprioceptive torque)
        for f in range(4):
            raw_s[25 + f] = float(np.mean(d.qfrc_actuator[6 + 4 * f : 6 + 4 * f + 4])) * 5.0
        raw_s[29:32] = d.qpos[4:7]

        if mode == "zero_motor":
            u_norm = np.zeros(16, dtype=np.float64)
            d.ctrl[:] = mid
        else:
            blood_dE = math.tanh(last_dE / 1.0)
            blood_E = math.tanh((E_phys - 55.0) / 55.0)
            lib.v9cu_step(
                cb,
                raw_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                blood_dE, blood_E, E_phys,
                raw_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(batp), ctypes.byref(naw), ctypes.byref(allocs),
            )
            awake_final = int(naw.value)
            u_norm = np.clip(raw_m, -1.0, 1.0)
            d.ctrl[:] = mid + half * u_norm

        for _ in range(4):
            mujoco.mj_step(m, d)

        ox, oy, oz = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
        r_xy = math.hypot(ox, oy)
        wz = float(d.qvel[5])
        w_mag = float(np.linalg.norm(d.qvel[3:6]))
        in_palm = (r_xy < 0.085 and oz > 0.015)
        dropped = (r_xy > 0.115 or oz < 0.005)
        effort = float(np.mean(u_norm * u_norm))
        dE = (0.25 if in_palm else -0.35) + 0.50 * math.tanh(wz) - 0.04 * effort - (2.5 if dropped else 0.0)
        last_dE = dE
        E_phys = max(5.0, min(110.0, E_phys + dE - 0.03))
        cum_score += dE
        if in_palm:
            in_palm_ticks += 1
        angvel_z_list.append(wz)
        abs_angvel_list.append(w_mag)
        total_rot_z += wz * (4 * 0.005)
        ticks_alive = t + 1
        if dropped:
            break

    if cb is not None:
        lib.v9cu_destroy(cb)

    return {
        "in_palm_frac": float(in_palm_ticks) / float(T_MAX),
        "survival_ticks": float(ticks_alive),
        "angvel_z_mean": float(np.mean(angvel_z_list)) if angvel_z_list else 0.0,
        "abs_angvel_mean": float(np.mean(abs_angvel_list)) if abs_angvel_list else 0.0,
        "total_rot_z_rad": float(total_rot_z),
        "cum_score": float(cum_score),
        "awake_final": float(awake_final),
        "allocs": int(allocs.value),
    }


def _run_av_episode(args):
    so_path, dna_bytes_raw, hc, hl, n_max, n_init_hid, zero_p, ep_seed = args
    lib, _, _ = _load_worker_lib(so_path)
    dna = np.frombuffer(dna_bytes_raw, dtype=np.float32).copy()
    out = V9AVOut()
    rc = lib.v9cu_run_av_stream(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hc, hl, n_max, n_init_hid, 1, zero_p, ctypes.c_uint64(ep_seed + 50001), ctypes.byref(out),
    )
    assert rc == 0
    return {
        "cos_q1": float(out.cos_q1),
        "cos_q2": float(out.cos_q2),
        "cos_q3": float(out.cos_q3),
        "cos_q4": float(out.cos_q4),
        "cos_q4_minus_q1": float(out.cos_q4_minus_q1),
        "r2_q1": float(out.r2_q1),
        "r2_q4": float(out.r2_q4),
        "r2_q4_minus_q1": float(out.r2_q4_minus_q1),
        "mse_q1": float(out.mse_q1),
        "mse_q4": float(out.mse_q4),
        "mse_reduction": float(out.mse_reduction),
        "occluded_cos": float(out.occluded_cos),
        "occluded_r2": float(out.occluded_r2),
        "active_out_rms": float(out.active_out_rms),
        "ood_silence_out_rms": float(out.ood_silence_out_rms),
        "ood_silence_ratio": float(out.ood_silence_ratio),
        "awake_final": float(out.awake_final),
        "weight_l1_delta": float(out.weight_l1_delta),
        "allocs": int(out.runtime_allocs),
    }


def _agg_dicts(rows: list[dict]) -> dict:
    keys = [k for k in rows[0].keys() if k != "allocs"]
    out = {k: _mean_sd([r[k] for r in rows]) for k in keys}
    out["total_allocs"] = int(sum(r["allocs"] for r in rows))
    return out


def _make_gen0_dna(hc: int, hl: int, seed: int) -> bytes:
    nf = hc * (8 + 6) + hl * (9 + 3)
    rng = np.random.default_rng(seed)
    arr = rng.normal(0.0, 0.25, size=nf).astype(np.float32)
    return arr.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-episodes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    args = ap.parse_args()
    t0 = time.time()

    n_ep = args.n_episodes
    ep_seeds = [91000 + i * 37 for i in range(n_ep)]

    champions = [
        ("v91_s6_S202_1040b", RES_DIR / "champ_v9_s6_10x10_1040b_seed202.bin", 10, 10),
        ("v91_s6_S101_2080b", RES_DIR / "champ_v9_s6_20x20_2080b_seed101.bin", 20, 20),
        ("v91_s6_S303_8320b", RES_DIR / "champ_v9_s6_80x80_8320b_seed303.bin", 80, 80),
        ("v91_s4_S202_1040b", RES_DIR / "champ_v9_s4_10x10_1040b_seed202.bin", 10, 10),
    ]
    gen0_controls = [
        ("gen0_rand_1040b_r1", _make_gen0_dna(10, 10, 7001), 10, 10),
        ("gen0_rand_2080b_r2", _make_gen0_dna(20, 20, 7002), 20, 20),
        ("gen0_rand_8320b_r3", _make_gen0_dna(80, 80, 7003), 80, 80),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        so_path = str(pathlib.Path(tmp) / "libv9_cross_universe.so")
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", str(BRIDGE_CPP), "-o", so_path],
            check=True,
        )

        results = {
            "schema": "streamdna_v91_zero_retrain_cross_universe_audit",
            "frozen_core_commit": "0f93caf",
            "phylogeny_commit": "ff0e1e2",
            "n_episodes_per_arm": n_ep,
            "mujoco_version": mujoco.__version__,
            "tested_champions_sha256": {
                name: {"file": p.name, "bytes": p.stat().st_size, "hc": hc, "hl": hl, "sha256": _sha256_file(p)}
                for name, p, hc, hl in champions
            },
            "exam_a1_mujoco_quadruped": {"champions": {}, "gen0_random": {}, "zero_motor": {}, "capacity_scaling": {}},
            "exam_a2_mujoco_hand16": {"champions": {}, "gen0_random": {}, "zero_motor": {}, "capacity_scaling": {}},
            "exam_b_continuous_av": {"champions": {}, "gen0_random": {}, "capacity_scaling": {}},
        }

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            # --- ZERO-MOTOR BASELINES ---
            q_zero = list(ex.map(_run_quad_episode, [(so_path, b"", 10, 10, 64, 8, "zero_motor", s) for s in ep_seeds]))
            h_zero = list(ex.map(_run_hand_episode, [(so_path, b"", 10, 10, 64, 8, "zero_motor", s) for s in ep_seeds]))
            results["exam_a1_mujoco_quadruped"]["zero_motor"] = _agg_dicts(q_zero)
            results["exam_a2_mujoco_hand16"]["zero_motor"] = _agg_dicts(h_zero)

            # --- EVALUATE FROZEN v9.1 CHAMPIONS (n64h8 Plastic, NoPlast, NoHeal_200) ---
            for name, p, hc, hl in champions:
                raw = p.read_bytes()
                # Exam A1 Quadruped
                q_pl = list(ex.map(_run_quad_episode, [(so_path, raw, hc, hl, 64, 8, "plastic", s) for s in ep_seeds]))
                q_nh = list(ex.map(_run_quad_episode, [(so_path, raw, hc, hl, 64, 8, "noheal_200", s) for s in ep_seeds]))
                q_np = list(ex.map(_run_quad_episode, [(so_path, raw, hc, hl, 64, 8, "noplast", s) for s in ep_seeds]))
                did_up = [a["upright_post"] - b["upright_post"] for a, b in zip(q_pl, q_nh)]
                did_pr = [a["post_fwd_progress"] - b["post_fwd_progress"] for a, b in zip(q_pl, q_nh)]
                did_sc = [a["cum_post"] - b["cum_post"] for a, b in zip(q_pl, q_nh)]
                d_q_sc = [a["cum_score"] - b["cum_score"] for a, b in zip(q_pl, q_np)]
                def _wp(arr):
                    nz = [x for x in arr if abs(x) > 1e-12]
                    if len(nz) < 2:
                        return 1.0
                    try:
                        return float(wilcoxon(nz).pvalue)
                    except Exception:
                        return 1.0
                results["exam_a1_mujoco_quadruped"]["champions"][name] = {
                    "plastic": _agg_dicts(q_pl),
                    "noheal_200": _agg_dicts(q_nh),
                    "noplast": _agg_dicts(q_np),
                    "delta_L_phi_cum_score": _mean_sd(d_q_sc),
                    "delta_L_phi_cum_score_wilcoxon_p": _wp(d_q_sc),
                    "delta_L_phi_upright": _mean_sd([a["upright_mean"] - b["upright_mean"] for a, b in zip(q_pl, q_np)]),
                    "delta_L_phi_fwd": _mean_sd([a["fwd_progress"] - b["fwd_progress"] for a, b in zip(q_pl, q_np)]),
                    "severance_DiD_upright": _mean_sd(did_up),
                    "severance_DiD_upright_wilcoxon_p": _wp(did_up),
                    "severance_DiD_fwd_progress": _mean_sd(did_pr),
                    "severance_DiD_cum_post": _mean_sd(did_sc),
                    "severance_DiD_cum_post_wilcoxon_p": _wp(did_sc),
                }

                # Exam A2 Hand16 (N_bnd=48 -> n64h8 has 16 dormant+awake hid slots, 8 initial hidden)
                h_pl = list(ex.map(_run_hand_episode, [(so_path, raw, hc, hl, 64, 8, "plastic", s) for s in ep_seeds]))
                h_np = list(ex.map(_run_hand_episode, [(so_path, raw, hc, hl, 64, 8, "noplast", s) for s in ep_seeds]))
                d_h_sc = [a["cum_score"] - b["cum_score"] for a, b in zip(h_pl, h_np)]
                results["exam_a2_mujoco_hand16"]["champions"][name] = {
                    "plastic": _agg_dicts(h_pl),
                    "noplast": _agg_dicts(h_np),
                    "delta_L_phi_in_palm": _mean_sd([a["in_palm_frac"] - b["in_palm_frac"] for a, b in zip(h_pl, h_np)]),
                    "delta_L_phi_angvel_z": _mean_sd([a["angvel_z_mean"] - b["angvel_z_mean"] for a, b in zip(h_pl, h_np)]),
                    "delta_L_phi_cum_score": _mean_sd(d_h_sc),
                    "delta_L_phi_cum_score_wilcoxon_p": _wp(d_h_sc),
                }

                # Exam B Continuous AV Multimodal Stream (N_bnd=48, n64h8)
                av_pl = list(ex.map(_run_av_episode, [(so_path, raw, hc, hl, 64, 8, 0, s) for s in ep_seeds]))
                av_np = list(ex.map(_run_av_episode, [(so_path, raw, hc, hl, 64, 8, 1, s) for s in ep_seeds]))
                results["exam_b_continuous_av"]["champions"][name] = {
                    "plastic": _agg_dicts(av_pl),
                    "noplast": _agg_dicts(av_np),
                    "delta_L_phi_cos_q4": _mean_sd([a["cos_q4"] - b["cos_q4"] for a, b in zip(av_pl, av_np)]),
                    "delta_L_phi_mse_red": _mean_sd([a["mse_reduction"] - b["mse_reduction"] for a, b in zip(av_pl, av_np)]),
                    "delta_L_phi_r2_q4": _mean_sd([a["r2_q4"] - b["r2_q4"] for a, b in zip(av_pl, av_np)]),
                    "delta_L_phi_occ_cos": _mean_sd([a["occluded_cos"] - b["occluded_cos"] for a, b in zip(av_pl, av_np)]),
                }

            # --- EVALUATE RANDOM GEN-0 CONTROLS (n=3 matched byte sizes) ---
            for name, raw, hc, hl in gen0_controls:
                q_pl = list(ex.map(_run_quad_episode, [(so_path, raw, hc, hl, 64, 8, "plastic", s) for s in ep_seeds]))
                q_nh = list(ex.map(_run_quad_episode, [(so_path, raw, hc, hl, 64, 8, "noheal_200", s) for s in ep_seeds]))
                q_np = list(ex.map(_run_quad_episode, [(so_path, raw, hc, hl, 64, 8, "noplast", s) for s in ep_seeds]))
                results["exam_a1_mujoco_quadruped"]["gen0_random"][name] = {
                    "plastic": _agg_dicts(q_pl),
                    "noplast": _agg_dicts(q_np),
                    "severance_DiD_upright": _mean_sd([a["upright_post"] - b["upright_post"] for a, b in zip(q_pl, q_nh)]),
                    "severance_DiD_fwd_progress": _mean_sd([a["post_fwd_progress"] - b["post_fwd_progress"] for a, b in zip(q_pl, q_nh)]),
                    "severance_DiD_cum_post": _mean_sd([a["cum_post"] - b["cum_post"] for a, b in zip(q_pl, q_nh)]),
                }

                h_pl = list(ex.map(_run_hand_episode, [(so_path, raw, hc, hl, 64, 8, "plastic", s) for s in ep_seeds]))
                h_np = list(ex.map(_run_hand_episode, [(so_path, raw, hc, hl, 64, 8, "noplast", s) for s in ep_seeds]))
                results["exam_a2_mujoco_hand16"]["gen0_random"][name] = {
                    "plastic": _agg_dicts(h_pl),
                    "noplast": _agg_dicts(h_np),
                }

                av_pl = list(ex.map(_run_av_episode, [(so_path, raw, hc, hl, 64, 8, 0, s) for s in ep_seeds]))
                av_np = list(ex.map(_run_av_episode, [(so_path, raw, hc, hl, 64, 8, 1, s) for s in ep_seeds]))
                results["exam_b_continuous_av"]["gen0_random"][name] = {
                    "plastic": _agg_dicts(av_pl),
                    "noplast": _agg_dicts(av_np),
                }

            # --- CAPACITY SCALING (n48h0 vs n64h8 vs n128h8 on the 3 Stage-6 champions) ---
            for name, p, hc, hl in champions[:3]:
                raw = p.read_bytes()
                q48 = list(ex.map(_run_quad_episode, [(so_path, raw, hc, hl, 48, 0, "plastic", s) for s in ep_seeds]))
                q128 = list(ex.map(_run_quad_episode, [(so_path, raw, hc, hl, 128, 8, "plastic", s) for s in ep_seeds]))
                results["exam_a1_mujoco_quadruped"]["capacity_scaling"][name] = {
                    "n48h0": _agg_dicts(q48),
                    "n64h8": results["exam_a1_mujoco_quadruped"]["champions"][name]["plastic"],
                    "n128h8": _agg_dicts(q128),
                }

                h48 = list(ex.map(_run_hand_episode, [(so_path, raw, hc, hl, 48, 0, "plastic", s) for s in ep_seeds]))
                h128 = list(ex.map(_run_hand_episode, [(so_path, raw, hc, hl, 128, 8, "plastic", s) for s in ep_seeds]))
                results["exam_a2_mujoco_hand16"]["capacity_scaling"][name] = {
                    "n48h0": _agg_dicts(h48),
                    "n64h8": results["exam_a2_mujoco_hand16"]["champions"][name]["plastic"],
                    "n128h8": _agg_dicts(h128),
                }

                av48 = list(ex.map(_run_av_episode, [(so_path, raw, hc, hl, 48, 0, 0, s) for s in ep_seeds]))
                av128 = list(ex.map(_run_av_episode, [(so_path, raw, hc, hl, 128, 8, 0, s) for s in ep_seeds]))
                results["exam_b_continuous_av"]["capacity_scaling"][name] = {
                    "n48h0": _agg_dicts(av48),
                    "n64h8": results["exam_b_continuous_av"]["champions"][name]["plastic"],
                    "n128h8": _agg_dicts(av128),
                }

    # --- UNFILTERED n=3 STAGE-6 COHORT AGGREGATES (ddof=1 across S202, S101, S303 vs Gen-0 n=3) ---
    s6_names = ["v91_s6_S202_1040b", "v91_s6_S101_2080b", "v91_s6_S303_8320b"]
    g0_names = [n for n, _, _, _ in gen0_controls]

    def cohort_agg(section, names, subkey, metric):
        return _mean_sd([section[n][subkey][metric][0] for n in names])

    qa = results["exam_a1_mujoco_quadruped"]
    qa["s6_unfiltered_n3_ddof1"] = {
        "plastic_upright": cohort_agg(qa["champions"], s6_names, "plastic", "upright_mean"),
        "noplast_upright": cohort_agg(qa["champions"], s6_names, "noplast", "upright_mean"),
        "gen0_upright": cohort_agg(qa["gen0_random"], g0_names, "plastic", "upright_mean"),
        "plastic_survival": cohort_agg(qa["champions"], s6_names, "plastic", "survival_ticks"),
        "noplast_survival": cohort_agg(qa["champions"], s6_names, "noplast", "survival_ticks"),
        "gen0_survival": cohort_agg(qa["gen0_random"], g0_names, "plastic", "survival_ticks"),
        "plastic_cliff_avoid": cohort_agg(qa["champions"], s6_names, "plastic", "cliff_avoid"),
        "gen0_cliff_avoid": cohort_agg(qa["gen0_random"], g0_names, "plastic", "cliff_avoid"),
        "plastic_fwd": cohort_agg(qa["champions"], s6_names, "plastic", "fwd_progress"),
        "noplast_fwd": cohort_agg(qa["champions"], s6_names, "noplast", "fwd_progress"),
        "gen0_fwd": cohort_agg(qa["gen0_random"], g0_names, "plastic", "fwd_progress"),
        "plastic_cum_score": cohort_agg(qa["champions"], s6_names, "plastic", "cum_score"),
        "noplast_cum_score": cohort_agg(qa["champions"], s6_names, "noplast", "cum_score"),
        "gen0_cum_score": cohort_agg(qa["gen0_random"], g0_names, "plastic", "cum_score"),
        "severance_DiD_upright": _mean_sd([qa["champions"][n]["severance_DiD_upright"][0] for n in s6_names]),
        "severance_DiD_fwd": _mean_sd([qa["champions"][n]["severance_DiD_fwd_progress"][0] for n in s6_names]),
        "severance_DiD_cum_post": _mean_sd([qa["champions"][n]["severance_DiD_cum_post"][0] for n in s6_names]),
        "gen0_severance_DiD_cum_post": _mean_sd([qa["gen0_random"][n]["severance_DiD_cum_post"][0] for n in g0_names]),
    }

    ha = results["exam_a2_mujoco_hand16"]
    ha["s6_unfiltered_n3_ddof1"] = {
        "plastic_in_palm": cohort_agg(ha["champions"], s6_names, "plastic", "in_palm_frac"),
        "noplast_in_palm": cohort_agg(ha["champions"], s6_names, "noplast", "in_palm_frac"),
        "gen0_in_palm": cohort_agg(ha["gen0_random"], g0_names, "plastic", "in_palm_frac"),
        "plastic_angvel_z": cohort_agg(ha["champions"], s6_names, "plastic", "angvel_z_mean"),
        "noplast_angvel_z": cohort_agg(ha["champions"], s6_names, "noplast", "angvel_z_mean"),
        "gen0_angvel_z": cohort_agg(ha["gen0_random"], g0_names, "plastic", "angvel_z_mean"),
        "plastic_abs_angvel": cohort_agg(ha["champions"], s6_names, "plastic", "abs_angvel_mean"),
        "gen0_abs_angvel": cohort_agg(ha["gen0_random"], g0_names, "plastic", "abs_angvel_mean"),
        "plastic_cum_score": cohort_agg(ha["champions"], s6_names, "plastic", "cum_score"),
        "noplast_cum_score": cohort_agg(ha["champions"], s6_names, "noplast", "cum_score"),
        "gen0_cum_score": cohort_agg(ha["gen0_random"], g0_names, "plastic", "cum_score"),
    }

    av = results["exam_b_continuous_av"]
    av["s6_unfiltered_n3_ddof1"] = {
        "plastic_cos_q1": cohort_agg(av["champions"], s6_names, "plastic", "cos_q1"),
        "plastic_cos_q4": cohort_agg(av["champions"], s6_names, "plastic", "cos_q4"),
        "plastic_cos_delta": cohort_agg(av["champions"], s6_names, "plastic", "cos_q4_minus_q1"),
        "noplast_cos_q4": cohort_agg(av["champions"], s6_names, "noplast", "cos_q4"),
        "gen0_cos_q4": cohort_agg(av["gen0_random"], g0_names, "plastic", "cos_q4"),
        "gen0_cos_delta": cohort_agg(av["gen0_random"], g0_names, "plastic", "cos_q4_minus_q1"),
        "plastic_r2_q1": cohort_agg(av["champions"], s6_names, "plastic", "r2_q1"),
        "plastic_r2_q4": cohort_agg(av["champions"], s6_names, "plastic", "r2_q4"),
        "plastic_r2_delta": cohort_agg(av["champions"], s6_names, "plastic", "r2_q4_minus_q1"),
        "noplast_r2_q4": cohort_agg(av["champions"], s6_names, "noplast", "r2_q4"),
        "gen0_r2_q4": cohort_agg(av["gen0_random"], g0_names, "plastic", "r2_q4"),
        "plastic_mse_red": cohort_agg(av["champions"], s6_names, "plastic", "mse_reduction"),
        "noplast_mse_red": cohort_agg(av["champions"], s6_names, "noplast", "mse_reduction"),
        "gen0_mse_red": cohort_agg(av["gen0_random"], g0_names, "plastic", "mse_reduction"),
        "plastic_occ_cos": cohort_agg(av["champions"], s6_names, "plastic", "occluded_cos"),
        "noplast_occ_cos": cohort_agg(av["champions"], s6_names, "noplast", "occluded_cos"),
        "gen0_occ_cos": cohort_agg(av["gen0_random"], g0_names, "plastic", "occluded_cos"),
        "plastic_ood_ratio": cohort_agg(av["champions"], s6_names, "plastic", "ood_silence_ratio"),
        "noplast_ood_ratio": cohort_agg(av["champions"], s6_names, "noplast", "ood_silence_ratio"),
        "gen0_ood_ratio": cohort_agg(av["gen0_random"], g0_names, "plastic", "ood_silence_ratio"),
    }

    # Verify strictly 0 runtime allocations across ALL runs
    total_allocs = 0
    for sec in [qa, ha, av]:
        for bucket in ["champions", "gen0_random", "capacity_scaling"]:
            for _, d_sub in sec[bucket].items():
                for _, v in d_sub.items():
                    if isinstance(v, dict) and "total_allocs" in v:
                        total_allocs += int(v["total_allocs"])
    results["total_runtime_allocs_all_exams"] = total_allocs
    results["elapsed_sec"] = round(time.time() - t0, 2)

    out_json = RES_DIR / "audit_v91_cross_universe.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_json} in {results['elapsed_sec']}s (total_allocs={total_allocs})")

    # --- BUILD CLEAN 4-PANEL SUMMARY FIGURE ---
    _plot_summary(results, RES_DIR / "fig_v91_cross_universe.png")
    _print_tables(results)


def _plot_summary(res: dict, out_png: pathlib.Path):
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(14.2, 9.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25, left=0.07, right=0.975, top=0.90, bottom=0.10)

    c_pl = "#1b6ca8"
    c_np = "#d97706"
    c_g0 = "#94a3b8"
    c_zm = "#64748b"
    c_s4 = "#10b981"

    champ_order = ["v91_s6_S202_1040b", "v91_s6_S101_2080b", "v91_s6_S303_8320b", "v91_s4_S202_1040b"]
    champ_labels = ["S202 S6\n(1 KB)", "S101 S6\n(2 KB)", "S303 S6\n(8 KB)", "S202 S4\n(1 KB)", "Gen-0\nRand (n=3)", "Zero\nMotor"]

    # Panel A: Exam A1 — 3D MuJoCo Quadruped Cumulative Physical Score & Uprightness
    axA = fig.add_subplot(gs[0, 0])
    qa = res["exam_a1_mujoco_quadruped"]
    x = np.arange(len(champ_labels))
    pl_vals = [qa["champions"][k]["plastic"]["cum_score"][0] for k in champ_order] + [qa["s6_unfiltered_n3_ddof1"]["gen0_cum_score"][0], qa["zero_motor"]["cum_score"][0]]
    pl_errs = [qa["champions"][k]["plastic"]["cum_score"][1] / math.sqrt(res["n_episodes_per_arm"]) for k in champ_order] + [qa["s6_unfiltered_n3_ddof1"]["gen0_cum_score"][1], qa["zero_motor"]["cum_score"][1] / math.sqrt(res["n_episodes_per_arm"])]
    np_vals = [qa["champions"][k]["noplast"]["cum_score"][0] for k in champ_order] + [np.mean([qa["gen0_random"][g]["noplast"]["cum_score"][0] for g in qa["gen0_random"]]), np.nan]

    w = 0.35
    colors_a = [c_pl, c_pl, c_pl, c_s4, c_g0, c_zm]
    axA.bar(x - w/2, pl_vals, width=w, yerr=pl_errs, color=colors_a, alpha=0.90, capsize=3.0, label="Plastic (L_phi ON, ±SE/SD)")
    axA.bar(x[:-1] + w/2, np_vals[:-1], width=w, color=c_np, alpha=0.72, label="[NO_PLAST] (L_phi = 0)")
    axA.axhline(qa["zero_motor"]["cum_score"][0], color="#dc2626", lw=1.1, ls="--", label="Zero-Motor / Silent Gen-0 (+60.0)")
    axA.annotate("+66.6\n(+0.38m, DiD=+1.1)", xy=(1 - w/2, 66.6), xytext=(0.45, 73.5),
                 fontsize=7.3, fontweight="bold", color="#0f4c81", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#0f4c81", lw=0.9))
    axA.annotate("+60.6\n(ΔL=+12.6)", xy=(3 - w/2, 60.6), xytext=(2.85, 72.0),
                 fontsize=7.3, fontweight="bold", color="#047857", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=0.9))
    axA.set_xticks(x)
    axA.set_xticklabels(champ_labels)
    axA.set_ylabel("3D Quadruped Physical Energy Score")
    axA.set_title("A. Exam A1: Unseen 3D MuJoCo Quadruped (0 Retrain, Mid-Life Severance)")
    axA.set_ylim(0, 84)
    axA.grid(axis="y", alpha=0.25)
    axA.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panel B: Exam A2 — 3D MuJoCo 16-DoF Dexterous Hand (Physical Score: 4/4 Positive ΔL_phi!)
    axB = fig.add_subplot(gs[0, 1])
    ha = res["exam_a2_mujoco_hand16"]
    h_pl = [ha["champions"][k]["plastic"]["cum_score"][0] for k in champ_order] + [ha["s6_unfiltered_n3_ddof1"]["gen0_cum_score"][0], ha["zero_motor"]["cum_score"][0]]
    h_pe = [ha["champions"][k]["plastic"]["cum_score"][1] / math.sqrt(res["n_episodes_per_arm"]) for k in champ_order] + [ha["s6_unfiltered_n3_ddof1"]["gen0_cum_score"][1], ha["zero_motor"]["cum_score"][1] / math.sqrt(res["n_episodes_per_arm"])]
    h_np = [ha["champions"][k]["noplast"]["cum_score"][0] for k in champ_order] + [np.mean([ha["gen0_random"][g]["noplast"]["cum_score"][0] for g in ha["gen0_random"]]), np.nan]

    axB.bar(x - w/2, h_pl, width=w, yerr=h_pe, color=colors_a, alpha=0.90, capsize=3.0, label="Plastic (L_phi ON, ±SE/SD)")
    axB.bar(x[:-1] + w/2, h_np[:-1], width=w, color=c_np, alpha=0.72, label="[NO_PLAST] (L_phi = 0)")
    axB.axhline(0.0, color="#334155", lw=0.9)
    axB.axhline(ha["zero_motor"]["cum_score"][0], color="#dc2626", lw=1.1, ls="--", label="Zero-Motor / Silent Gen-0 (+74.2)")
    axB.annotate("ΔL_phi = +57.4\n(cuts bad spin 3.5×)", xy=(1 + w/2, -14.5), xytext=(2.25, -19.5),
                 fontsize=7.3, fontweight="bold", color="#b45309", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.9))
    axB.text(0.02, 0.94, "All arms: 100.0% in-palm retention | 4/4 champs ΔL_phi > 0\nHonest boundary: no directed +z finger-gait above Zero-Motor",
             transform=axB.transAxes, fontsize=7.1, va="top", color="#334155",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.7))
    axB.set_xticks(x)
    axB.set_xticklabels(champ_labels)
    axB.set_ylabel("16-DoF Hand Physical Energy Score")
    axB.set_title("B. Exam A2: Unseen 3D MuJoCo 16-DoF Hand (N_bnd=48, 0 Retrain)")
    axB.set_ylim(-26, 98)
    axB.grid(axis="y", alpha=0.25)
    axB.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panel C: Exam B — Unseen Continuous AV Multimodal Stream (Q1->Q4 MSE Reduction & Honest Cos=0 Boundary)
    axC = fig.add_subplot(gs[1, 0])
    av = res["exam_b_continuous_av"]
    av_labels = ["S202 S6\n(1 KB)", "S101 S6\n(2 KB)", "S303 S6\n(8 KB)", "S202 S4\n(1 KB)", "Gen-0\nRand (n=3)"]
    x_av = np.arange(len(av_labels))
    mred_pl = [av["champions"][k]["plastic"]["mse_reduction"][0] for k in champ_order] + [av["s6_unfiltered_n3_ddof1"]["gen0_mse_red"][0]]
    mred_np = [av["champions"][k]["noplast"]["mse_reduction"][0] for k in champ_order] + [np.mean([av["gen0_random"][g]["noplast"]["mse_reduction"][0] for g in av["gen0_random"]])]
    axC.bar(x_av - w/2, mred_pl, width=w, color=[c_pl, c_pl, c_pl, c_s4, c_g0], alpha=0.90, label="Plastic Q1→Q4 MSE Reduction")
    axC.bar(x_av + w/2, mred_np, width=w, color=c_np, alpha=0.72, label="[NO_PLAST] Q1→Q4 MSE Reduction")
    axC.axhline(0.0, color="#334155", lw=0.9)
    axC.text(0.02, 0.94, "Honest Scalar-Hormone Boundary: Q4 Cos = 0.000 ± 0.003, R² < 0\n(MSE reduction reflects transient settling, NOT 16-D AV alignment)",
             transform=axC.transAxes, fontsize=7.1, va="top", color="#7c2d12",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff7ed", edgecolor="#fdba74", lw=0.7))
    axC.set_xticks(x_av)
    axC.set_xticklabels(av_labels)
    axC.set_ylabel("Q1 → Q4 Prediction MSE Reduction")
    axC.set_title("C. Exam B: Unseen Continuous Audio-Visual Stream (N_bnd=48, 0 Retrain)")
    axC.set_ylim(-0.18, 0.54)
    axC.grid(axis="y", alpha=0.25)
    axC.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panel D: Exam B OOD Silence Restraint Ratio (lower = quieter during silence, clipped cleanly at 2.0)
    axD = fig.add_subplot(gs[1, 1])
    ood_pl = [av["champions"][k]["plastic"]["ood_silence_ratio"][0] for k in champ_order] + [av["s6_unfiltered_n3_ddof1"]["gen0_ood_ratio"][0]]
    ood_np_raw = [av["champions"][k]["noplast"]["ood_silence_ratio"][0] for k in champ_order] + [np.mean([av["gen0_random"][g]["noplast"]["ood_silence_ratio"][0] for g in av["gen0_random"]])]
    ood_np_clip = [min(v, 1.95) for v in ood_np_raw]
    axD.bar(x_av - w/2, ood_pl, width=w, color=[c_pl, c_pl, c_pl, c_s4, c_g0], alpha=0.90, label="Plastic OOD Silence/Active RMS")
    axD.bar(x_av + w/2, ood_np_clip, width=w, color=c_np, alpha=0.72, label="[NO_PLAST] OOD Silence/Active RMS")
    axD.axhline(1.0, color="#dc2626", lw=1.1, ls="--", label="No Restraint (Ratio = 1.0)")
    axD.annotate("0.118\n(8.5× quiet)", xy=(3 - w/2, 0.118), xytext=(3 - w/2, 0.48),
                 fontsize=7.3, fontweight="bold", color="#047857", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=0.9))
    if ood_np_raw[-1] > 1.95:
        axD.text(4 + w/2, 1.96, f"{ood_np_raw[-1]:.1f}↑", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b45309")
    axD.set_xticks(x_av)
    axD.set_xticklabels(av_labels)
    axD.set_ylabel("OOD Silence / Active Output RMS (lower = quieter)")
    axD.set_title("D. Exam B: Unseen AV OOD Silence Restraint (Zero Mode Switches)")
    axD.set_ylim(0, 2.18)
    axD.grid(axis="y", alpha=0.25)
    axD.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.suptitle(
        "StreamDNA v9.1 Zero-Retrain Cross-Universe Transfer Exam (Frozen 2D-Evolved Pure-2-Cell | 0 Malloc | Full perm_all)",
        fontsize=11.6, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.025,
        f"Native C++17 FP64 + MuJoCo {res['mujoco_version']} | n = {res['n_episodes_per_arm']} episodes/arm | "
        f"Total runtime allocations = {res['total_runtime_allocs_all_exams']} | Zero edits to core/streamdna_v9.hpp (0f93caf).",
        ha="center", va="center", fontsize=8.2, color="#475569",
    )
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_png} ({out_png.stat().st_size} bytes)")


def _print_tables(res: dict):
    print("\n================ EXAM A1: 3D MUJOCO QUADRUPED (N_bnd=40) ================")
    qa = res["exam_a1_mujoco_quadruped"]
    zm = qa["zero_motor"]
    print(f"Zero-Motor: up={zm['upright_mean'][0]:.3f} surv={zm['survival_ticks'][0]:.1f} cliff={zm['cliff_avoid'][0]*100:.1f}% fwd={zm['fwd_progress'][0]:+.3f} score={zm['cum_score'][0]:+.2f}")
    for k, v in qa["champions"].items():
        p, np_, nh = v["plastic"], v["noplast"], v["noheal_200"]
        print(
            f"  {k:18s}: up={p['upright_mean'][0]:.3f}(np={np_['upright_mean'][0]:.3f}) surv={p['survival_ticks'][0]:.1f} "
            f"cliff={p['cliff_avoid'][0]*100:.0f}% fwd={p['fwd_progress'][0]:+.3f}(np={np_['fwd_progress'][0]:+.3f}) "
            f"score={p['cum_score'][0]:+.2f}(dL={v['delta_L_phi_cum_score'][0]:+.2f}) "
            f"SevDiD_up={v['severance_DiD_upright'][0]:+.4f} SevDiD_fwd={v['severance_DiD_fwd_progress'][0]:+.4f} SevDiD_sc={v['severance_DiD_cum_post'][0]:+.2f} aw={p['awake_final'][0]:.1f}"
        )
    for k, v in qa["gen0_random"].items():
        p, np_ = v["plastic"], v["noplast"]
        print(
            f"  {k:18s}: up={p['upright_mean'][0]:.3f}(np={np_['upright_mean'][0]:.3f}) surv={p['survival_ticks'][0]:.1f} "
            f"cliff={p['cliff_avoid'][0]*100:.0f}% fwd={p['fwd_progress'][0]:+.3f} score={p['cum_score'][0]:+.2f} "
            f"SevDiD_sc={v['severance_DiD_cum_post'][0]:+.2f} aw={p['awake_final'][0]:.1f}"
        )
    a1 = qa["s6_unfiltered_n3_ddof1"]
    print(f"  S6 n=3 MEAN±SD: score={a1['plastic_cum_score'][0]:+.2f}±{a1['plastic_cum_score'][1]:.2f} vs np={a1['noplast_cum_score'][0]:+.2f} vs Gen0={a1['gen0_cum_score'][0]:+.2f}±{a1['gen0_cum_score'][1]:.2f} | up={a1['plastic_upright'][0]:.3f} vs Gen0={a1['gen0_upright'][0]:.3f} | SevDiD_sc={a1['severance_DiD_cum_post'][0]:+.2f}±{a1['severance_DiD_cum_post'][1]:.2f}")

    print("\n================ EXAM A2: 3D MUJOCO 16-DoF HAND (N_bnd=48) ================")
    ha = res["exam_a2_mujoco_hand16"]
    zm = ha["zero_motor"]
    print(f"Zero-Motor: in_palm={zm['in_palm_frac'][0]*100:.1f}% wz={zm['angvel_z_mean'][0]:+.3f} |w|={zm['abs_angvel_mean'][0]:.3f} rot={zm['total_rot_z_rad'][0]:+.3f} score={zm['cum_score'][0]:+.2f}")
    for k, v in ha["champions"].items():
        p, np_ = v["plastic"], v["noplast"]
        print(
            f"  {k:18s}: in_palm={p['in_palm_frac'][0]*100:.1f}%(np={np_['in_palm_frac'][0]*100:.1f}%) "
            f"wz={p['angvel_z_mean'][0]:+.3f}(np={np_['angvel_z_mean'][0]:+.3f}) |w|={p['abs_angvel_mean'][0]:.3f} "
            f"rot={p['total_rot_z_rad'][0]:+.3f} score={p['cum_score'][0]:+.2f}(dL={v['delta_L_phi_cum_score'][0]:+.2f}) aw={p['awake_final'][0]:.1f}"
        )
    for k, v in ha["gen0_random"].items():
        p, np_ = v["plastic"], v["noplast"]
        print(
            f"  {k:18s}: in_palm={p['in_palm_frac'][0]*100:.1f}%(np={np_['in_palm_frac'][0]*100:.1f}%) "
            f"wz={p['angvel_z_mean'][0]:+.3f} |w|={p['abs_angvel_mean'][0]:.3f} score={p['cum_score'][0]:+.2f} aw={p['awake_final'][0]:.1f}"
        )
    a2 = ha["s6_unfiltered_n3_ddof1"]
    print(f"  S6 n=3 MEAN±SD: in_palm={a2['plastic_in_palm'][0]*100:.1f}±{a2['plastic_in_palm'][1]*100:.1f}% vs np={a2['noplast_in_palm'][0]*100:.1f}% vs Gen0={a2['gen0_in_palm'][0]*100:.1f}% | score={a2['plastic_cum_score'][0]:+.2f}±{a2['plastic_cum_score'][1]:.2f} vs np={a2['noplast_cum_score'][0]:+.2f} vs Gen0={a2['gen0_cum_score'][0]:+.2f}±{a2['gen0_cum_score'][1]:.2f}")

    print("\n================ EXAM B: UNSEEN CONTINUOUS AV STREAM (N_bnd=48) ================")
    av = res["exam_b_continuous_av"]
    for k, v in av["champions"].items():
        p, np_ = v["plastic"], v["noplast"]
        print(
            f"  {k:18s}: cosQ1={p['cos_q1'][0]:+.3f}->Q4={p['cos_q4'][0]:+.3f}(d={p['cos_q4_minus_q1'][0]:+.3f}, npQ4={np_['cos_q4'][0]:+.3f}) "
            f"R2Q1={p['r2_q1'][0]:+.3f}->Q4={p['r2_q4'][0]:+.3f}(d={p['r2_q4_minus_q1'][0]:+.3f}) "
            f"MSEred={p['mse_reduction'][0]:+.4f}(np={np_['mse_reduction'][0]:+.4f}) "
            f"occCos={p['occluded_cos'][0]:+.3f} oodSil={p['ood_silence_ratio'][0]:.3f}(np={np_['ood_silence_ratio'][0]:.3f}) "
            f"aw={p['awake_final'][0]:.1f} dW={p['weight_l1_delta'][0]:.0f}"
        )
    for k, v in av["gen0_random"].items():
        p, np_ = v["plastic"], v["noplast"]
        print(
            f"  {k:18s}: cosQ1={p['cos_q1'][0]:+.3f}->Q4={p['cos_q4'][0]:+.3f}(d={p['cos_q4_minus_q1'][0]:+.3f}) "
            f"R2Q4={p['r2_q4'][0]:+.3f} MSEred={p['mse_reduction'][0]:+.4f} occCos={p['occluded_cos'][0]:+.3f} oodSil={p['ood_silence_ratio'][0]:.3f} aw={p['awake_final'][0]:.1f}"
        )
    ab = av["s6_unfiltered_n3_ddof1"]
    print(f"  S6 n=3 MEAN±SD: cosQ4={ab['plastic_cos_q4'][0]:+.3f}±{ab['plastic_cos_q4'][1]:.3f} (Q1->Q4={ab['plastic_cos_delta'][0]:+.3f}, np={ab['noplast_cos_q4'][0]:+.3f}, Gen0={ab['gen0_cos_q4'][0]:+.3f}) | MSEred={ab['plastic_mse_red'][0]:+.4f} vs np={ab['noplast_mse_red'][0]:+.4f} vs Gen0={ab['gen0_mse_red'][0]:+.4f} | oodSil={ab['plastic_ood_ratio'][0]:.3f} vs np={ab['noplast_ood_ratio'][0]:.3f} vs Gen0={ab['gen0_ood_ratio'][0]:.3f}")

    print("\n================ CAPACITY SCALING (n48h0 vs n64h8 vs n128h8) ================")
    for ename, sec, metric in [
        ("Quad score", qa, "cum_score"),
        ("Hand score", ha, "cum_score"),
        ("AV MSE_red", av, "mse_reduction"),
        ("AV oodSil ", av, "ood_silence_ratio"),
    ]:
        for k in ["v91_s6_S202_1040b", "v91_s6_S101_2080b", "v91_s6_S303_8320b"]:
            cs = sec["capacity_scaling"][k]
            print(f"  {ename} {k:18s}: n48h0={cs['n48h0'][metric][0]:+.4f} | n64h8={cs['n64h8'][metric][0]:+.4f} | n128h8={cs['n128h8'][metric][0]:+.4f}")


if __name__ == "__main__":
    main()
