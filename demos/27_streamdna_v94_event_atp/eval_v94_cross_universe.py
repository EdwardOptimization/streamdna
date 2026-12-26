#!/usr/bin/env python3
"""StreamDNA v9.4 — Zero-Retrain 3D MuJoCo Cross-Universe Transfer Exam (100% Local CPU FP64).

Evaluates all 6 frozen 2D-evolved Stage-6 champions (`dendrite` s101/s202/s303 vs `no_dendrite` s101/s202/s303)
on completely unseen 3D MuJoCo `Quad8-3D` (N_bnd=40, mid-life leg severance at t=200) and `Hand16-3D` (N_bnd=48)
with n=128 paired episodes/genome, mandatory Receptor AGC (agc_var=1.0), full wire permutation, and 0 runtime malloc.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import wilcoxon
import mujoco

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demos/24_streamdna_v9_phylogeny"))
from eval_v91_cross_universe import QUAD8_XML, HAND16_XML, _quat_up_vec  # noqa: E402

MECH_CPP = ROOT / "demos/27_streamdna_v94_event_atp/v94_mech_bridge.cpp"

_LIB_CACHE = {}
_MQ = None
_MH = None


def _load_v94cu(so_path: str):
    global _MQ, _MH
    if so_path not in _LIB_CACHE:
        lib = ctypes.CDLL(so_path)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        ip = ctypes.POINTER(ctypes.c_int)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        lib.v94cu_create.argtypes = [
            fp, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.v94cu_create.restype = ctypes.c_void_p
        lib.v94cu_destroy.argtypes = [ctypes.c_void_p]
        lib.v94cu_freeze_plasticity.argtypes = [ctypes.c_void_p]
        lib.v94cu_step.argtypes = [
            ctypes.c_void_p, dp, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            dp, dp, ip, u64p,
        ]
        _LIB_CACHE[so_path] = lib
    if _MQ is None:
        _MQ = mujoco.MjModel.from_xml_string(QUAD8_XML)
        _MH = mujoco.MjModel.from_xml_string(HAND16_XML)
    return _LIB_CACHE[so_path], _MQ, _MH


def _quad_worker(task):
    so_path, dna_b, hc, hl, n_max, n_hid, mode, ep_seed = task
    lib, m, _ = _load_v94cu(so_path)
    d = mujoco.MjData(m)
    m.actuator_forcerange[:, 0] = -4.0
    m.actuator_forcerange[:, 1] = 4.0

    rng = np.random.default_rng(ep_seed)
    yaw0 = float(rng.uniform(-0.20, 0.20))
    sev_leg = int(ep_seed % 4)
    Y_CLIFF, T_MAX, T_SEV = 1.25, 400, 200

    mujoco.mj_resetData(m, d)
    d.qpos[0], d.qpos[1], d.qpos[2] = 0.0, float(rng.uniform(-0.12, 0.12)), 0.212
    d.qpos[3], d.qpos[6] = math.cos(0.5 * yaw0), math.sin(0.5 * yaw0)
    d.ctrl[:] = 0.0
    for _ in range(15):
        mujoco.mj_step(m, d)

    x_start = float(d.qpos[0])
    cb = None
    if mode != "zero_motor":
        dna = np.frombuffer(dna_b, dtype=np.float32).copy()
        zero_p = 1 if mode == "noplast" else 0
        cb = lib.v94cu_create(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 32, 8, n_max, n_hid, 1, zero_p, ctypes.c_uint64(ep_seed + 777),
        )
        if not cb:
            raise RuntimeError("v94cu_create returned NULL")

    raw_s = np.zeros(32, dtype=np.float64)
    raw_m = np.zeros(8, dtype=np.float64)
    batp = ctypes.c_double(0.0)
    naw = ctypes.c_int(0)
    allocs = ctypes.c_uint64(0)

    E_phys, last_dE = 55.0, 0.0
    cum_score, cum_post = 0.0, 0.0
    up_all, up_post = [], []
    collapsed_streak, fell_cliff, ticks_alive, awake_final = 0, 0, 0, 0

    for t in range(T_MAX):
        if t == T_SEV:
            m.actuator_forcerange[2 * sev_leg : 2 * sev_leg + 2, :] = 0.0
            if mode == "noheal_200" and cb is not None:
                lib.v94cu_freeze_plasticity(cb)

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
            lib.v94cu_step(
                cb, raw_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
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
        up_all.append(r22_new)
        if t >= T_SEV:
            up_post.append(r22_new)
            cum_post += dE
        ticks_alive = t + 1
        collapsed_streak = (collapsed_streak + 1) if (z_new < 0.085 or r22_new < 0.25) else 0
        if fell_cliff or collapsed_streak >= 25:
            break

    m.actuator_forcerange[:, 0] = -4.0
    m.actuator_forcerange[:, 1] = 4.0
    if cb is not None:
        lib.v94cu_destroy(cb)
    return {
        "score": float(cum_score),
        "post_score": float(cum_post),
        "upright": float(np.mean(up_all)) if up_all else 0.0,
        "upright_post": float(np.mean(up_post)) if up_post else 0.0,
        "fwd": float(d.qpos[0]) - x_start,
        "surv": float(ticks_alive),
        "awake": float(awake_final),
        "allocs": int(allocs.value),
    }


def _hand_worker(task):
    so_path, dna_b, hc, hl, n_max, n_hid, mode, ep_seed = task
    lib, _, m = _load_v94cu(so_path)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(ep_seed)
    T_MAX = 300

    mujoco.mj_resetData(m, d)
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
        dna = np.frombuffer(dna_b, dtype=np.float32).copy()
        zero_p = 1 if mode == "noplast" else 0
        cb = lib.v94cu_create(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hc, hl, 32, 16, n_max, n_hid, 1, zero_p, ctypes.c_uint64(ep_seed + 1337),
        )
        if not cb:
            raise RuntimeError("v94cu_create returned NULL")

    raw_s = np.zeros(32, dtype=np.float64)
    raw_m = np.zeros(16, dtype=np.float64)
    batp = ctypes.c_double(0.0)
    naw = ctypes.c_int(0)
    allocs = ctypes.c_uint64(0)

    E_phys, last_dE = 55.0, 0.0
    in_palm_ticks, cum_score, awake_final = 0, 0.0, 0
    wz_list, wmag_list = [], []

    for t in range(T_MAX):
        raw_s[0:16] = d.qpos[7:23]
        raw_s[16:19] = d.qpos[0:3] * 10.0
        raw_s[19:22] = d.qvel[0:3] * 2.0
        raw_s[22:25] = d.qvel[3:6] * 0.5
        for f in range(4):
            raw_s[25 + f] = float(np.mean(d.qfrc_actuator[6 + 4 * f : 6 + 4 * f + 4])) * 5.0
        raw_s[29:32] = d.qpos[4:7]

        if mode == "zero_motor":
            u_norm = np.zeros(16, dtype=np.float64)
            d.ctrl[:] = mid
        else:
            blood_dE = math.tanh(last_dE / 1.0)
            blood_E = math.tanh((E_phys - 55.0) / 55.0)
            lib.v94cu_step(
                cb, raw_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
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
        wz_list.append(wz)
        wmag_list.append(w_mag)
        if dropped:
            break

    if cb is not None:
        lib.v94cu_destroy(cb)
    return {
        "score": float(cum_score),
        "in_palm": float(in_palm_ticks) / float(T_MAX),
        "wz": float(np.mean(wz_list)) if wz_list else 0.0,
        "wmag": float(np.mean(wmag_list)) if wmag_list else 0.0,
        "awake": float(awake_final),
        "allocs": int(allocs.value),
    }


def _w_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0.0):
        return 1.0
    return float(wilcoxon(d).pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "results/28_streamdna_v94_5090"))
    ap.add_argument("--out-json", default=str(ROOT / "results/28_streamdna_v94_5090/audit_v94_cross_universe_3d.json"))
    ap.add_argument("--n-seeds", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    run_dir = pathlib.Path(args.run_dir)
    with tempfile.TemporaryDirectory() as td:
        so_d = os.path.join(td, "libv94cu_dend.so")
        so_nd = os.path.join(td, "libv94cu_nodend.so")
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", str(MECH_CPP), "-o", so_d], check=True)
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", "-DSD94_NO_DENDRITE=1", str(MECH_CPP), "-o", so_nd], check=True)

        ep_seeds = [10000 + i * 37 for i in range(args.n_seeds)]
        report = {"n_seeds": args.n_seeds, "agc_var_init": 1.0, "quad8_3d": {}, "hand16_3d": {}, "total_runtime_allocs": 0}
        total_allocs = 0

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            # Baselines
            q_zm = list(ex.map(_quad_worker, [(so_d, b"", 10, 10, 64, 8, "zero_motor", s) for s in ep_seeds]))
            h_zm = list(ex.map(_hand_worker, [(so_d, b"", 10, 10, 64, 8, "zero_motor", s) for s in ep_seeds]))
            report["quad8_3d"]["zero_motor"] = {
                "score_mean": float(np.mean([r["score"] for r in q_zm])),
                "fwd_mean": float(np.mean([r["fwd"] for r in q_zm])),
                "upright_mean": float(np.mean([r["upright"] for r in q_zm])),
            }
            report["hand16_3d"]["zero_motor"] = {
                "score_mean": float(np.mean([r["score"] for r in h_zm])),
                "in_palm_pct": float(np.mean([r["in_palm"] for r in h_zm]) * 100.0),
                "wmag_mean": float(np.mean([r["wmag"] for r in h_zm])),
            }

            for arm, so_p in [("dendrite", so_d), ("no_dendrite", so_nd)]:
                report["quad8_3d"][arm] = []
                report["hand16_3d"][arm] = []
                for lf in sorted(glob.glob(str(run_dir / f"lineage_{arm}_s*.json"))):
                    L = json.loads(pathlib.Path(lf).read_text())
                    sd = L["seed"]
                    s6 = L["stages"]["S6"]
                    hc = s6["H"]
                    ck = run_dir / pathlib.Path(s6["ckpt"]).name
                    dna_b = ck.read_bytes()
                    sha = hashlib.sha256(dna_b).hexdigest()

                    # Quad8-3D
                    qp = list(ex.map(_quad_worker, [(so_p, dna_b, hc, hc, 64, 8, "plastic", s) for s in ep_seeds]))
                    qnp = list(ex.map(_quad_worker, [(so_p, dna_b, hc, hc, 64, 8, "noplast", s) for s in ep_seeds]))
                    qnh = list(ex.map(_quad_worker, [(so_p, dna_b, hc, hc, 64, 8, "noheal_200", s) for s in ep_seeds]))
                    total_allocs += sum(r["allocs"] for r in qp + qnp + qnh)
                    sp = [r["score"] for r in qp]
                    snp = [r["score"] for r in qnp]
                    post_p = [r["post_score"] for r in qp]
                    post_nh = [r["post_score"] for r in qnh]
                    q_row = {
                        "seed": sd, "H": hc, "bytes": len(dna_b), "sha256": sha,
                        "score_mean": float(np.mean(sp)), "score_sd": float(np.std(sp, ddof=1)),
                        "noplast_mean": float(np.mean(snp)),
                        "delta_lphi": float(np.mean(sp) - np.mean(snp)),
                        "p_lphi": _w_p(sp, snp),
                        "fwd_mean": float(np.mean([r["fwd"] for r in qp])),
                        "upright_mean": float(np.mean([r["upright"] for r in qp])),
                        "severance_post_did": float(np.mean(post_p) - np.mean(post_nh)),
                        "severance_up_did": float(np.mean([r["upright_post"] for r in qp]) - np.mean([r["upright_post"] for r in qnh])),
                        "p_severance_did": _w_p(post_p, post_nh),
                    }
                    report["quad8_3d"][arm].append(q_row)

                    # Hand16-3D (N_bnd=48 -> use n_max=64, n_hid=8)
                    hp = list(ex.map(_hand_worker, [(so_p, dna_b, hc, hc, 64, 8, "plastic", s) for s in ep_seeds]))
                    hnp = list(ex.map(_hand_worker, [(so_p, dna_b, hc, hc, 64, 8, "noplast", s) for s in ep_seeds]))
                    total_allocs += sum(r["allocs"] for r in hp + hnp)
                    hsp = [r["score"] for r in hp]
                    hsnp = [r["score"] for r in hnp]
                    h_row = {
                        "seed": sd, "H": hc, "bytes": len(dna_b),
                        "score_mean": float(np.mean(hsp)), "score_sd": float(np.std(hsp, ddof=1)),
                        "noplast_mean": float(np.mean(hsnp)),
                        "delta_lphi": float(np.mean(hsp) - np.mean(hsnp)),
                        "p_lphi": _w_p(hsp, hsnp),
                        "in_palm_pct": float(np.mean([r["in_palm"] for r in hp]) * 100.0),
                        "wz_mean": float(np.mean([r["wz"] for r in hp])),
                        "wmag_mean": float(np.mean([r["wmag"] for r in hp])),
                    }
                    report["hand16_3d"][arm].append(h_row)
                    print(f"[{arm} s{sd} H={hc}] Quad8={q_row['score_mean']:+.2f} (ΔL={q_row['delta_lphi']:+.2f}, p={q_row['p_lphi']:.3g}, "
                          f"fwd={q_row['fwd_mean']:+.3f}m, sevDiD={q_row['severance_post_did']:+.2f}) | "
                          f"Hand16={h_row['score_mean']:+.2f} (ΔL={h_row['delta_lphi']:+.2f}, p={h_row['p_lphi']:.3g}, "
                          f"palm={h_row['in_palm_pct']:.1f}%, |w|={h_row['wmag_mean']:.3f})", flush=True)

        if total_allocs != 0:
            raise RuntimeError(f"Non-zero runtime mallocs in 3D cross-universe exam: {total_allocs}")
        report["total_runtime_allocs"] = 0
        report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        pathlib.Path(args.out_json).write_text(json.dumps(report, indent=2))
        print(f"[DONE] 3D Cross-Universe Exam (n={args.n_seeds}, 0 malloc) in {report['elapsed_sec']}s -> {args.out_json}")


if __name__ == "__main__":
    main()
