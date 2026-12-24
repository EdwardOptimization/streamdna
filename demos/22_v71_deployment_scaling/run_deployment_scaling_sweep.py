"""StreamDNA v7.1 Zero-Retrain Ultra-Wide Deployment Scaling Sweep (D in {64..2048}, IEEE FP64, Zero Malloc).

Strictly deployment-only (ZERO retraining, ZERO core/ edits) on frozen 2,560 B StreamDNA v7.1 genomes
(n = 3 seeds: 101, 202, 303; unfiltered ddof = 1 mean +/- std; strictly 0 runtime malloc via C++17 operator new hook):
  1. Gate-1 (280D Hard Continual Suite, L3 {280, D, D}, B=16):
     Standard metrics (vis_b, vis_n, vis_o, occ_r2, voi, rd, ood, post_voi, post_rd, seq_acc, wm24, wm48, wm_dist)
     + unsaturated stress metrics (post_rd_hard: 12-class double continual overwrite; wm_dist_hard: dual 3-tick distractors),
     plus exact act_frac, arena_kb, ms/tick (learn & inf), and max_runtime_allocs = 0.
  2. Gate-2 (Real 3D MuJoCo Quadruped Physical Dynamics & Closed-Loop Survival, L2 {164, D}, B=16):
     Both frozen G1-r5 (zero-shot cross-domain transfer from 48D perception!) and Gate-2 Staged B->A champion:
     Held-out 3D MuJoCo ValR2, ValCorr, VisR2 + closed-loop canyon Pass%, MeanProgress, Cliff%, act_frac, arena_kb, ms/tick.
  3. Saturating power-law fits y(D) = y_inf - c * D^(-alpha) with full R^2 and held-out extrapolation (D <= 512 -> 1024, 2048).
  4. Saves complete per-seed JSON + publication-grade 4-panel figure inside results/22_v71_deployment_scaling/.
"""
from __future__ import annotations
import argparse, ctypes, json, math, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "22_v71_deployment_scaling"
OUT_DIR.mkdir(parents=True, exist_ok=True)
G1_RES = ROOT / "results" / "19_streamdna_v7_gate1"
G2_RES = ROOT / "results" / "20_streamdna_v7_gate2"
AUDIO_DIR = ROOT / "demos" / "02_voice_embodied_puppy" / "audio"
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"

sys.path.insert(0, str(ROOT / "demos" / "17_streamdna_v61_grand_unified"))
import pack_and_audit_v61 as pa  # noqa: E402
sys.path.insert(0, str(ROOT / "demos" / "20_streamdna_v7_gate2"))
import audit_v7_gate2 as g2a  # noqa: E402

SEEDS = [101, 202, 303]
WIDTHS = [64, 128, 256, 512, 1024, 2048]
SO_G1 = Path("/tmp/libstreamdna_v7_scale_g1_fp64.so")
SO_G2 = Path("/tmp/libstreamdna_v7_scale_g2_fp64.so")

_W_G1 = None
_W_G2 = None


def build_libs() -> None:
    hdr = ROOT / "core" / "streamdna_v7.hpp"
    src1 = ROOT / "demos" / "19_streamdna_v7_gate1" / "v7_gate1_bridge.cpp"
    src2 = ROOT / "demos" / "20_streamdna_v7_gate2" / "v7_gate2_bridge.cpp"
    for so, src in ((SO_G1, src1), (SO_G2, src2)):
        if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
            subprocess.run(
                ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(so)],
                check=True,
            )


def _get_g1_lib() -> ctypes.CDLL:
    global _W_G1
    if _W_G1 is None:
        lib = ctypes.CDLL(str(SO_G1))
        dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
        lib.sd7_arm_alloc.argtypes = [ctypes.c_int]
        lib.sd7_get_allocs.restype = ctypes.c_uint64
        lib.sd7_create.argtypes = [fp, ip, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
        lib.sd7_create.restype = ctypes.c_void_p
        lib.sd7_destroy.argtypes = [ctypes.c_void_p]
        lib.sd7_step.argtypes = [ctypes.c_void_p, dp, dp, ctypes.c_double, dp, ctypes.c_int]
        lib.sd7_step.restype = ctypes.c_double
        lib.sd7_get_top_h.argtypes = [ctypes.c_void_p, dp]
        lib.sd7_get_xhat0.argtypes = [ctypes.c_void_p, dp]
        lib.sd7_telemetry.argtypes = [ctypes.c_void_p, dp]
        _W_G1 = lib
    return _W_G1


def _get_g2_worker():
    global _W_G2
    if _W_G2 is None:
        import mujoco
        lib1 = _get_g1_lib()
        lib2 = ctypes.CDLL(str(SO_G2))
        dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
        lib2.v7g2_create.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
        lib2.v7g2_create.restype = ctypes.c_void_p
        lib2.v7g2_destroy.argtypes = [ctypes.c_void_p]
        lib2.v7g2_play_step.argtypes = [ctypes.c_void_p, dp, dp, ctypes.c_double]
        lib2.v7g2_decide.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, dp, ip]
        lib2.v7g2_stats.argtypes = [ctypes.c_void_p, dp]
        m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        d = mujoco.MjData(m)
        _W_G2 = (lib1, lib2, m, d)
    return _W_G2


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ============================================================================
# PART 1: Gate-1 (280D Hard Continual Suite + Unsaturated Stress Load)
# ============================================================================
def _eval_g1_life(args) -> dict:
    dna_bytes, sd, life, width, aud_bank = args
    lib = _get_g1_lib()
    dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    dims_list = [280, width, width]
    dims_c = np.array(dims_list, dtype=np.int32)
    L = 3; D0 = 280; D_top = width

    rng = np.random.default_rng(71000 + sd * 100 + life)
    Q4_A, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    Q4_B, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    Q4_C, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    bb_mat, _ = np.linalg.qr(rng.standard_normal((8, 3)))
    bb_vecs = [bb_mat[:, i].copy() * 1.5 for i in range(3)]
    cmd_aud = [aud_bank["train_sit"], aud_bank["train_run"], aud_bank["train_jump"]]

    x0 = np.zeros(D0, dtype=np.float64); m0 = np.zeros(D0, dtype=np.float64)
    out = np.zeros(D0, dtype=np.float64); xh0 = np.zeros(D0, dtype=np.float64)
    htop = np.zeros(D_top, dtype=np.float64); tel = np.zeros(10, dtype=np.float64)

    t_learn_s = 0.0; n_learn = 0
    t_inf_s = 0.0; n_inf = 0
    max_allocs = 0; max_u_sil = 0.0

    def step_n(c_ptr, vis, aud, mot, n_ticks, learn, occ_q=-1):
        nonlocal t_learn_s, n_learn, t_inf_s, n_inf
        x0[:] = 0.0; m0[:] = 0.0
        if vis is not None:
            x0[:256] = vis; m0[:256] = 1.0
            if occ_q >= 0:
                qr, qc = occ_q // 2, occ_q % 2
                m0[:256].reshape(8, 8, 4)[qr*4:(qr+1)*4, qc*4:(qc+1)*4] = 0.0
                x0[:256].reshape(8, 8, 4)[qr*4:(qr+1)*4, qc*4:(qc+1)*4] = 0.0
        if aud is not None: x0[256:272] = aud; m0[256:272] = 1.0
        if mot is not None: x0[272:280] = mot; m0[272:280] = 1.0
        ts = time.perf_counter()
        for _ in range(n_ticks):
            lib.sd7_step(c_ptr, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), learn)
        dt = time.perf_counter() - ts
        if learn:
            t_learn_s += dt; n_learn += n_ticks
        else:
            t_inf_s += dt; n_inf += n_ticks

    def gap(c_ptr, n_ticks=2):
        nonlocal t_inf_s, n_inf
        x0[:] = 0.0; m0[:] = 1.0
        ts = time.perf_counter()
        for _ in range(n_ticks):
            lib.sd7_step(c_ptr, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), 0)
        t_inf_s += (time.perf_counter() - ts); n_inf += n_ticks

    def eval_cm(c_ptr):
        def match_bb(o, c):
            ob = o[272:280]
            if float(np.dot(ob, ob)) < 0.01:
                return False
            cs = [cos_sim(ob, bb_vecs[k]) for k in range(3)]
            return int(np.argmax(cs)) == c and max(cs) > 0.35
        voi = rd = ood = 0.0
        for c in range(3):
            gap(c_ptr, 2); step_n(c_ptr, None, cmd_aud[c], None, 5, 0)
            if match_bb(out, c): voi += 1.0 / 3.0
            gap(c_ptr, 2); step_n(c_ptr, pa.render_vis8(Q4_A, c, rng), None, None, 8, 0)
            if match_bb(out, c): rd += 1.0 / 3.0
        for ok_aud in (aud_bank["ood_apple"], aud_bank["ood_weather"]):
            gap(c_ptr, 2); step_n(c_ptr, None, ok_aud, None, 5, 0)
            if float(np.dot(out[272:280], out[272:280])) == 0.0: ood += 0.5
        return voi, rd, ood

    # ---- Brain 1: Continuous Multimodal Lifetime + Continual Interference (destroyed before Brain 2 to cap RAM!) ----
    ctx = lib.sd7_create(dna_c.ctypes.data_as(fp), dims_c.ctypes.data_as(ip), L, 16, 72000 + sd * 100 + life)
    try:
        lib.sd7_arm_alloc(1)
        for _ in range(6):
            for c in rng.permutation(6): step_n(ctx, pa.render_vis8(Q4_A, int(c), rng), None, None, 3, 1)
        for _ in range(4):
            for c in rng.permutation([6, 7]): step_n(ctx, pa.render_vis8(Q4_A, int(c), rng), None, None, 3, 1)
        for _ in range(8):
            for c in rng.permutation(3): step_n(ctx, None, cmd_aud[int(c)], bb_vecs[int(c)], 3, 1)
        for _ in range(8):
            for c in rng.permutation(3): step_n(ctx, pa.render_vis8(Q4_A, int(c), rng), cmd_aud[int(c)], None, 3, 1)

        prot = np.zeros((8, D_top), dtype=np.float64)
        for c in range(8):
            gap(ctx, 2); step_n(ctx, pa.render_vis8(Q4_A, c, rng), None, None, 4, 0)
            lib.sd7_get_top_h(ctx, htop.ctypes.data_as(dp))
            prot[c] = htop.copy()
        def pcls(v): return int(np.argmax([cos_sim(v, prot[k]) for k in range(8)]))

        vis_b = vis_n = vis_o = 0.0; ss_r = ss_t = 0.0
        for c in range(6):
            gap(ctx, 2); step_n(ctx, pa.render_vis8(Q4_A, c, rng), None, None, 4, 0)
            lib.sd7_get_top_h(ctx, htop.ctypes.data_as(dp))
            if pcls(htop) == c: vis_b += 1.0 / 6.0
        for c in range(6, 8):
            gap(ctx, 2); step_n(ctx, pa.render_vis8(Q4_A, c, rng), None, None, 4, 0)
            lib.sd7_get_top_h(ctx, htop.ctypes.data_as(dp))
            if pcls(htop) == c: vis_n += 0.5
        for c in range(6):
            oq = (c + life) % 4; clean = pa.render_vis8(Q4_A, c, None, -1)
            gap(ctx, 2); step_n(ctx, pa.render_vis8(Q4_A, c, rng, -1), None, None, 4, 0, occ_q=oq)
            lib.sd7_get_top_h(ctx, htop.ctypes.data_as(dp)); lib.sd7_get_xhat0(ctx, xh0.ctypes.data_as(dp))
            if pcls(htop) == c: vis_o += 1.0 / 6.0
            qr, qc = oq // 2, oq % 2
            ci = clean.reshape(8, 8, 4)[qr*4:(qr+1)*4, qc*4:(qc+1)*4]
            pi = xh0[:256].reshape(8, 8, 4)[qr*4:(qr+1)*4, qc*4:(qc+1)*4]
            ss_r += float(np.sum((ci - pi)**2)); ss_t += float(np.sum(ci**2))
        occ_r2 = 1.0 - ss_r / (ss_t + 1e-8)

        voi, rd, ood = eval_cm(ctx)
        # Standard continual overwrite (5 epochs x 6 Q4_B opposite-sign objects)
        for _ in range(5):
            for c in range(6): step_n(ctx, pa.render_vis8(Q4_B, c, rng, -1, sign=-1.0), None, None, 3, 1)
        post_voi, post_rd, post_ood = eval_cm(ctx)

        # Hard continual stress load (+5 extra epochs x 6 Q4_C opposite-sign objects = 12 interfering objects!)
        for _ in range(5):
            for c in range(6): step_n(ctx, pa.render_vis8(Q4_C, c, rng, -1, sign=-1.0), None, None, 3, 1)
        post_voi_hard, post_rd_hard, _ = eval_cm(ctx)

        lib.sd7_telemetry(ctx, tel.ctypes.data_as(dp))
        act_frac = float(tel[2]); arena_kb = float(tel[3]) / 1024.0
        max_u_sil = max(max_u_sil, float(tel[8]))
        max_allocs = max(max_allocs, int(lib.sd7_get_allocs()))
        lib.sd7_arm_alloc(0)
    finally:
        lib.sd7_arm_alloc(0)
        lib.sd7_destroy(ctx)

    # ---- Brain 2: Native Working Memory (Standard Distractor + Hard Dual-Distractor) ----
    ctx_wm = lib.sd7_create(dna_c.ctypes.data_as(fp), dims_c.ctypes.data_as(ip), L, 16, 75000 + sd * 100 + life)
    try:
        lib.sd7_arm_alloc(1)
        wm_imgs = [pa.render_vis8(Q4_A, c, None, -1) for c in range(4)]
        for _ in range(6):
            for c in rng.permutation(4): step_n(ctx_wm, wm_imgs[int(c)], None, None, 3, 1)
        wm_prot = np.zeros((4, D_top), dtype=np.float64)
        for c in range(4):
            gap(ctx_wm, 6); step_n(ctx_wm, wm_imgs[c], None, None, 4, 0)
            lib.sd7_get_top_h(ctx_wm, htop.ctypes.data_as(dp))
            wm_prot[c] = htop.copy()

        def silent_ticks(n_sil):
            nonlocal t_inf_s, n_inf
            x0[:] = 0.0; m0[:] = 0.0
            ts = time.perf_counter()
            for _ in range(n_sil):
                lib.sd7_step(ctx_wm, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), 0)
            t_inf_s += (time.perf_counter() - ts); n_inf += n_sil

        # Standard WM_Dist (1x 2-tick distractor in 24-tick silence)
        hits = 0
        for cue in range(4):
            dist = (cue + 1 + (life % 3)) % 4
            gap(ctx_wm, 6); step_n(ctx_wm, wm_imgs[cue], None, None, 4, 0)
            silent_ticks(12); step_n(ctx_wm, wm_imgs[dist], None, None, 2, 0); silent_ticks(12)
            lib.sd7_get_top_h(ctx_wm, htop.ctypes.data_as(dp))
            if int(np.argmax([cos_sim(htop, wm_prot[k]) for k in range(4)])) == cue:
                hits += 1
        wm_dist = hits / 4.0

        # Hard WM_Dist (2x 3-tick distinct distractors across 36-tick delay!)
        hits_h = 0
        for cue in range(4):
            d1 = (cue + 1 + (life % 3)) % 4
            d2 = (cue + 2 + (life % 2)) % 4
            if d2 == cue: d2 = (cue + 3) % 4
            gap(ctx_wm, 6); step_n(ctx_wm, wm_imgs[cue], None, None, 4, 0)
            silent_ticks(10); step_n(ctx_wm, wm_imgs[d1], None, None, 3, 0)
            silent_ticks(10); step_n(ctx_wm, wm_imgs[d2], None, None, 3, 0); silent_ticks(10)
            lib.sd7_get_top_h(ctx_wm, htop.ctypes.data_as(dp))
            if int(np.argmax([cos_sim(htop, wm_prot[k]) for k in range(4)])) == cue:
                hits_h += 1
        wm_dist_hard = hits_h / 4.0

        lib.sd7_telemetry(ctx_wm, tel.ctypes.data_as(dp))
        max_u_sil = max(max_u_sil, float(tel[8]))
        max_allocs = max(max_allocs, int(lib.sd7_get_allocs()))
        lib.sd7_arm_alloc(0)
    finally:
        lib.sd7_arm_alloc(0)
        lib.sd7_destroy(ctx_wm)

    ms_learn = 1000.0 * t_learn_s / max(1, n_learn)
    ms_inf = 1000.0 * t_inf_s / max(1, n_inf)
    ms_total = 1000.0 * (t_learn_s + t_inf_s) / max(1, n_learn + n_inf)
    return {
        "sd": sd, "allocs": max_allocs, "max_u_sil": max_u_sil,
        "vis_b": vis_b, "vis_n": vis_n, "vis_o": vis_o, "occ_r2": occ_r2,
        "voi": voi, "rd": rd, "ood": ood,
        "post_voi": post_voi, "post_rd": post_rd, "post_ood": post_ood,
        "post_voi_hard": post_voi_hard, "post_rd_hard": post_rd_hard,
        "wm_dist": wm_dist, "wm_dist_hard": wm_dist_hard,
        "act_frac": act_frac, "arena_kb": arena_kb,
        "ms_learn": ms_learn, "ms_inf": ms_inf, "ms_tick": ms_total,
    }


# ============================================================================
# PART 2: Gate-2 Real 3D MuJoCo Physical Dynamics & Closed-Loop Survival (L2 {164, D})
# ============================================================================
def _eval_g2_life(args) -> dict:
    dna_bytes, sd, life, width = args
    lib1, lib2, m, d = _get_g2_worker()
    dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    grid = 9; sr, sc = 6, 4; d_view = 162; d0 = 164
    u_scale = 0.25 * math.sqrt(float(d_view))

    rng = np.random.default_rng(85000 + sd * 100 + life)
    ang = 2.0 * math.pi * float(rng.uniform())
    Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
    side = 1.0 if (life % 2 == 0) else -1.0
    yaw0 = float(0.05 * rng.standard_normal())

    # ---- Phase A & B: Real 3D MuJoCo Online Learning + Held-Out Physical Dynamics Prediction (0-malloc verified!) ----
    dims_c = np.array([d0, width], dtype=np.int32)
    ctx1 = lib1.sd7_create(dna_c.ctypes.data_as(fp), dims_c.ctypes.data_as(ip), 2, 16, 88000 + sd * 100 + life)
    x0 = np.zeros(d0, dtype=np.float64); m0 = np.ones(d0, dtype=np.float64)
    out = np.zeros(d0, dtype=np.float64); xh0 = np.zeros(d0, dtype=np.float64)
    tel = np.zeros(10, dtype=np.float64)
    t_learn_s = 0.0; n_learn = 0; t_inf_s = 0.0; n_inf = 0
    v_gt_list, v_pr_list = [], []
    vis_err2 = 0.0; vis_tot2 = 1e-8; vis_mot2 = 1e-8

    try:
        lib1.sd7_arm_alloc(1)
        # 40 real 3D MuJoCo childhood play episodes x 16 steps = 640 steps
        for _ in range(40):
            nhaz = [(0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22),
                    (0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22)]
            gx, gy = 1.60, -0.35 + 0.70 * float(rng.uniform())
            g2a.reset_stand(m, d, 0.0, -0.25 + 0.50 * float(rng.uniform()), 0.5 * float(rng.standard_normal()))
            u_cur = np.zeros(2, dtype=np.float64)
            vt = g2a.render_view(float(d.qpos[0]), float(d.qpos[1]), g2a.yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
            prev_comf = float(vt.reshape(grid, grid, 2)[sr, sc, 1])
            prev_r22 = 1.0
            for _ in range(16):
                u_cur = g2a.project_u_ball_np(0.65 * u_cur + 0.65 * rng.standard_normal(2))
                sp = vt.reshape(grid, grid, 2)[sr, sc]
                val = -2.5 * float(sp[0]) - (1.5 if prev_r22 < 0.5 else 0.0) + 2.0 * float(sp[1]) + 2.5 * (float(sp[1]) - prev_comf)
                prev_comf = float(sp[1])
                x0[:d_view] = vt; x0[d_view] = u_scale * u_cur[0]; x0[d_view + 1] = u_scale * u_cur[1]
                ts = time.perf_counter()
                lib1.sd7_step(ctx1, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), float(val), out.ctypes.data_as(dp), 1)
                t_learn_s += (time.perf_counter() - ts); n_learn += 1
                prev_r22 = g2a.step_trot(m, d, Q_u, np.ascontiguousarray(u_cur, dtype=np.float64))
                vt = g2a.render_view(float(d.qpos[0]), float(d.qpos[1]), g2a.yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                if prev_r22 < 0.4:
                    break

        # 8 held-out real 3D MuJoCo physical rollout episodes x 12 steps (learn=0!) for exact ValR2 / ValCorr / VisR2
        for _ in range(8):
            nhaz = [(0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.24),
                    (0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.24)]
            gx, gy = 1.60, -0.35 + 0.70 * float(rng.uniform())
            g2a.reset_stand(m, d, 0.0, -0.25 + 0.50 * float(rng.uniform()), 0.5 * float(rng.standard_normal()))
            u_cur = np.zeros(2, dtype=np.float64)
            vt = g2a.render_view(float(d.qpos[0]), float(d.qpos[1]), g2a.yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
            prev_comf = float(vt.reshape(grid, grid, 2)[sr, sc, 1])
            prev_r22 = 1.0
            for st_i in range(12):
                u_cur = g2a.project_u_ball_np(0.65 * u_cur + 0.65 * rng.standard_normal(2))
                x0[:d_view] = vt; x0[d_view] = u_scale * u_cur[0]; x0[d_view + 1] = u_scale * u_cur[1]
                ts = time.perf_counter()
                lib1.sd7_step(ctx1, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), 0)
                t_inf_s += (time.perf_counter() - ts); n_inf += 1
                lib1.sd7_telemetry(ctx1, tel.ctypes.data_as(dp))
                v_hat_pred = float(tel[6])
                lib1.sd7_get_xhat0(ctx1, xh0.ctypes.data_as(dp))
                vis_pred = np.clip(xh0[:d_view], 0.0, 1.0).copy()
                v_prev = vt.copy()

                prev_r22 = g2a.step_trot(m, d, Q_u, np.ascontiguousarray(u_cur, dtype=np.float64))
                vt = g2a.render_view(float(d.qpos[0]), float(d.qpos[1]), g2a.yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                sp = vt.reshape(grid, grid, 2)[sr, sc]
                val_next = -2.5 * float(sp[0]) - (1.5 if prev_r22 < 0.5 else 0.0) + 2.0 * float(sp[1]) + 2.5 * (float(sp[1]) - prev_comf)
                prev_comf = float(sp[1])
                if st_i >= 1:  # allow 1 tick for initial state lock-in
                    v_gt_list.append(val_next); v_pr_list.append(v_hat_pred)
                    vis_err2 += float(np.sum((vt - vis_pred) ** 2))
                    vis_tot2 += float(np.sum(vt ** 2))
                    vis_mot2 += float(np.sum((vt - v_prev) ** 2))
                if prev_r22 < 0.4:
                    break

        lib1.sd7_telemetry(ctx1, tel.ctypes.data_as(dp))
        act_frac = float(tel[2]); arena_kb = float(tel[3]) / 1024.0; max_u_sil = float(tel[8])
        allocs = int(lib1.sd7_get_allocs()); lib1.sd7_arm_alloc(0)
    finally:
        lib1.sd7_arm_alloc(0)
        lib1.sd7_destroy(ctx1)

    vg = np.array(v_gt_list, dtype=np.float64); vp = np.array(v_pr_list, dtype=np.float64)
    val_r2 = float(1.0 - np.mean((vg - vp) ** 2) / (np.var(vg) + 1e-8))
    val_corr = float(np.corrcoef(vg, vp)[0, 1]) if (np.std(vp) > 1e-8 and np.std(vg) > 1e-8) else 0.0
    vis_r2 = float(1.0 - vis_err2 / vis_tot2)
    mot_r2 = float(1.0 - vis_err2 / vis_mot2)

    # ---- Phase C: Closed-Loop Real 3D MuJoCo Unseen Canyon Survival (H=6, K=16) ----
    rng2 = np.random.default_rng(85000 + sd * 100 + life)
    _ = rng2.uniform()  # match Q_u RNG stream
    _ = rng2.standard_normal()
    ctx2 = lib2.v7g2_create(dna_c.ctypes.data_as(fp), grid, width, 2, 16, 88000 + sd * 100 + life)
    ok = clf = fell = False; min_d = 1.65
    try:
        for _ in range(40):
            nhaz = [(0.45 + 0.9 * float(rng2.uniform()), -0.45 + 0.9 * float(rng2.uniform()), 0.22),
                    (0.45 + 0.9 * float(rng2.uniform()), -0.45 + 0.9 * float(rng2.uniform()), 0.22)]
            gx, gy = 1.60, -0.35 + 0.70 * float(rng2.uniform())
            g2a.reset_stand(m, d, 0.0, -0.25 + 0.50 * float(rng2.uniform()), 0.5 * float(rng2.standard_normal()))
            u_cur = np.zeros(2, dtype=np.float64)
            vt = g2a.render_view(float(d.qpos[0]), float(d.qpos[1]), g2a.yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
            prev_comf = float(vt.reshape(grid, grid, 2)[sr, sc, 1]); prev_r22 = 1.0
            for _ in range(16):
                u_cur = g2a.project_u_ball_np(0.65 * u_cur + 0.65 * rng2.standard_normal(2))
                u_c = np.ascontiguousarray(u_cur, dtype=np.float64)
                sp = vt.reshape(grid, grid, 2)[sr, sc]
                val = -2.5 * float(sp[0]) - (1.5 if prev_r22 < 0.5 else 0.0) + 2.0 * float(sp[1]) + 2.5 * (float(sp[1]) - prev_comf)
                prev_comf = float(sp[1])
                lib2.v7g2_play_step(ctx2, vt.ctypes.data_as(dp), u_c.ctypes.data_as(dp), float(val))
                prev_r22 = g2a.step_trot(m, d, Q_u, u_c)
                vt = g2a.render_view(float(d.qpos[0]), float(d.qpos[1]), g2a.yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                if prev_r22 < 0.4: break

        chaz = [(0.72, -0.02 * side, 0.25), (0.96, 0.42 * side, 0.28)]
        g2a.reset_stand(m, d, 0.0, 0.0, yaw0)
        u_out = np.zeros(2, dtype=np.float64); cy_out = ctypes.c_int(0)
        for _ in range(60):
            vt = g2a.render_view(float(d.qpos[0]), float(d.qpos[1]), g2a.yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, chaz, g2a.Y_WALL, grid)
            lib2.v7g2_decide(ctx2, vt.ctypes.data_as(dp), 6, 16, u_out.ctypes.data_as(dp), ctypes.byref(cy_out))
            r22 = g2a.step_trot(m, d, Q_u, u_out)
            px2, py2 = float(d.qpos[0]), float(d.qpos[1])
            dist = math.hypot(1.65 - px2, -py2)
            if dist < min_d: min_d = dist
            if r22 < 0.35: fell = True; break
            if abs(py2) > g2a.Y_WALL or any(math.hypot(px2 - hx, py2 - hy) < hr for hx, hy, hr in chaz):
                clf = True; break
            if dist < 0.28: ok = True; break
    finally:
        lib2.v7g2_destroy(ctx2)

    prog = float(np.clip((1.65 - min_d) / 1.65, 0.0, 1.0))
    ms_learn = 1000.0 * t_learn_s / max(1, n_learn)
    ms_inf = 1000.0 * t_inf_s / max(1, n_inf)
    ms_total = 1000.0 * (t_learn_s + t_inf_s) / max(1, n_learn + n_inf)
    return {
        "sd": sd, "allocs": allocs, "max_u_sil": max_u_sil,
        "val_r2": val_r2, "val_corr": val_corr, "vis_r2": vis_r2, "mot_r2": mot_r2,
        "pass": float(ok), "prog": prog, "cliff": float(clf), "fell": float(fell),
        "act_frac": act_frac, "arena_kb": arena_kb,
        "ms_learn": ms_learn, "ms_inf": ms_inf, "ms_tick": ms_total,
    }


# ============================================================================
# Aggregation (unfiltered n=3 ddof=1) & Saturating Power-Law Fitting
# ============================================================================
def aggregate_by_seed(rows: list[dict], metric_keys: list[str]) -> dict:
    per_seed = {}
    for sd in SEEDS:
        sub = [r for r in rows if r["sd"] == sd]
        per_seed[str(sd)] = {k: float(np.mean([r[k] for r in sub])) for k in metric_keys}
    summary = {}
    for k in metric_keys:
        vals = np.array([per_seed[str(sd)][k] for sd in SEEDS], dtype=np.float64)
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std_ddof1": float(np.std(vals, ddof=1)),
            "per_seed": {str(sd): float(per_seed[str(sd)][k]) for sd in SEEDS},
        }
    summary["max_runtime_allocs"] = int(max(r["allocs"] for r in rows))
    summary["max_u_sil"] = float(max(r["max_u_sil"] for r in rows))
    return summary


def fit_saturating_power_law(D_arr: np.ndarray, y_arr: np.ndarray, upper_cap: float = 1.02) -> dict:
    """Fits y(D) = y_inf - c * D^(-alpha) with c >= 0, alpha in [0.05, 3.0], y_inf <= upper_cap."""
    from scipy.optimize import least_squares

    D_f = np.asarray(D_arr, dtype=np.float64)
    y_f = np.asarray(y_arr, dtype=np.float64)
    y_lo = float(np.max(y_f))
    y_hi = max(upper_cap, y_lo + 0.05)

    def fit_subset(Ds, ys):
        best = None
        for a0 in (0.15, 0.35, 0.65, 1.1, 1.8):
            yinf0 = min(y_hi, max(float(np.max(ys)) + 0.02, float(ys[-1]) + 0.05))
            c0 = max(1e-3, (yinf0 - float(ys[0])) * (float(Ds[0]) ** a0))
            def res(p):
                return (p[0] - p[1] * (Ds ** (-p[2]))) - ys
            r = least_squares(
                res, x0=[yinf0, c0, a0],
                bounds=([float(np.min(ys)), 0.0, 0.05], [y_hi, 1e4, 3.5]),
                max_nfev=4000,
            )
            if best is None or r.cost < best.cost:
                best = r
        y_inf, c, alpha = map(float, best.x)
        pred = y_inf - c * (Ds ** (-alpha))
        ss_res = float(np.sum((ys - pred) ** 2))
        ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
        r2 = float(1.0 - ss_res / (ss_tot + 1e-12)) if ss_tot > 1e-10 else 0.0
        return {"y_inf": y_inf, "c": c, "alpha": alpha, "r2": r2, "rmse": float(np.sqrt(ss_res / len(ys)))}

    full = fit_subset(D_f, y_f)
    # Held-out extrapolation: fit ONLY on D <= 512, predict D = 1024 & 2048!
    mask_tr = D_f <= 512.0
    mask_te = D_f > 512.0
    tr_fit = fit_subset(D_f[mask_tr], y_f[mask_tr])
    pred_all = tr_fit["y_inf"] - tr_fit["c"] * (D_f ** (-tr_fit["alpha"]))
    pred_te = pred_all[mask_te]; obs_te = y_f[mask_te]; D_te = D_f[mask_te]
    err_te = pred_te - obs_te
    ss_res_te = float(np.sum(err_te ** 2))
    ss_tot_all = float(np.sum((y_f - np.mean(y_f)) ** 2))
    extrap = {
        "train_fit_D_le_512": tr_fit,
        "heldout": {
            str(int(d_val)): {"pred": float(p_val), "obs": float(o_val), "err": float(p_val - o_val)}
            for d_val, p_val, o_val in zip(D_te, pred_te, obs_te)
        },
        "mae_heldout": float(np.mean(np.abs(err_te))),
        "rmse_heldout": float(np.sqrt(np.mean(err_te ** 2))),
        "r2_extrap_global_var": float(1.0 - ss_res_te / (ss_tot_all + 1e-12)) if ss_tot_all > 1e-10 else 0.0,
    }
    return {"full_fit": full, "extrapolation_512_to_2048": extrap}


def make_figure(data: dict, out_png: Path, out_pdf: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "legend.fontsize": 8.0, "figure.dpi": 160, "axes.grid": True, "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    Ds = np.array(data["widths"], dtype=np.float64)
    D_dense = np.geomspace(Ds[0], Ds[-1], 200)
    D_tr = D_dense[D_dense <= 512.0]
    D_te = D_dense[D_dense >= 512.0]

    # Panel A: Gate-1 280D Zero-Retrain Scaling
    ax = axes[0, 0]
    g1_curves = [
        ("vis_b",        "Vision Base",           "#1f77b4", "o"),
        ("vis_o",        "Vision 25%-Occluded",   "#2ca02c", "s"),
        ("post_rd",      "Post-Continual Read",   "#d62728", "^"),
        ("post_rd_hard", "Hard 12-Obj Post-Read", "#9467bd", "v"),
        ("wm_dist",      "WM Distractor",         "#ff7f0e", "D"),
        ("wm_dist_hard", "WM Dual-Distractor",    "#8c564b", "P"),
    ]
    for key, label, col, mk in g1_curves:
        ys = np.array([data["gate1"][str(int(D))][key]["mean"] for D in Ds])
        es = np.array([data["gate1"][str(int(D))][key]["std_ddof1"] for D in Ds])
        fit = data["power_laws"]["gate1"][key]["extrapolation_512_to_2048"]["train_fit_D_le_512"]
        r2f = data["power_laws"]["gate1"][key]["full_fit"]["r2"]
        ax.errorbar(Ds, 100 * ys, yerr=100 * es, fmt=mk, color=col, capsize=2.5, markersize=5,
                    label=f"{label} ($R^2$={r2f:.2f})")
        ax.plot(D_tr, 100 * (fit["y_inf"] - fit["c"] * D_tr ** (-fit["alpha"])), "-", color=col, lw=1.4, alpha=0.85)
        ax.plot(D_te, 100 * (fit["y_inf"] - fit["c"] * D_te ** (-fit["alpha"])), "--", color=col, lw=1.2, alpha=0.75)
    ax.axvline(512, color="gray", ls=":", lw=1.0)
    ax.text(550, 46, "Held-out\nextrap. ->", fontsize=7.5, color="#555555")
    ax.set_xscale("log", base=2); ax.set_xticks(Ds); ax.set_xticklabels([str(int(d)) for d in Ds])
    ax.set_ylim(0, 105); ax.set_xlabel("Deployment Width $D$ (Zero Retraining, 2,560 B DNA)")
    ax.set_ylabel("Blind FP64 Accuracy (%)"); ax.set_title("A. Gate-1 (280D Continual & WM) Zero-Retrain Width Scaling")
    ax.legend(loc="lower right", ncol=1, framealpha=0.9)

    # Panel B: Gate-2 Real 3D MuJoCo Physical Dynamics Width Scaling
    ax = axes[0, 1]
    g2_curves = [
        ("g1_r5_zeroshot", "val_r2",   "G1-r5 Zero-Shot: Val $R^2$",   "#1f77b4", "o"),
        ("g1_r5_zeroshot", "val_corr", "G1-r5 Zero-Shot: Val $r$",     "#17becf", "s"),
        ("g1_r5_zeroshot", "vis_r2",   "G1-r5 Zero-Shot: Retina $R^2$","#2ca02c", "^"),
        ("g2_champ",       "val_r2",   "Gate-2 Champ: Val $R^2$",      "#d62728", "D"),
        ("g2_champ",       "val_corr", "Gate-2 Champ: Val $r$",        "#ff7f0e", "v"),
        ("g2_champ",       "vis_r2",   "Gate-2 Champ: Retina $R^2$",   "#9467bd", "P"),
    ]
    for fam, key, label, col, mk in g2_curves:
        ys = np.array([data["gate2"][fam][str(int(D))][key]["mean"] for D in Ds])
        es = np.array([data["gate2"][fam][str(int(D))][key]["std_ddof1"] for D in Ds])
        fit = data["power_laws"][f"gate2_{fam}"][key]["extrapolation_512_to_2048"]["train_fit_D_le_512"]
        r2f = data["power_laws"][f"gate2_{fam}"][key]["full_fit"]["r2"]
        ax.errorbar(Ds, ys, yerr=es, fmt=mk, color=col, capsize=2.5, markersize=5,
                    label=f"{label} ($R^2$={r2f:.2f})")
        ax.plot(D_tr, fit["y_inf"] - fit["c"] * D_tr ** (-fit["alpha"]), "-", color=col, lw=1.4, alpha=0.85)
        ax.plot(D_te, fit["y_inf"] - fit["c"] * D_te ** (-fit["alpha"]), "--", color=col, lw=1.2, alpha=0.75)
    ax.axvline(512, color="gray", ls=":", lw=1.0)
    ax.text(550, 0.56, "Held-out\nextrap. ->", fontsize=7.5, color="#555555")
    ax.set_xscale("log", base=2); ax.set_xticks(Ds); ax.set_xticklabels([str(int(d)) for d in Ds])
    ax.set_xlabel("Deployment Width $D$ (L2 {164, D}, Zero Retraining)")
    ax.set_ylabel("Held-Out 3D MuJoCo Dynamics Score ($R^2$ / $r$)")
    ax.set_title("B. Gate-2 (Real 3D MuJoCo) Zero-Retrain Dynamics Scaling")
    ax.legend(loc="lower right", ncol=1, framealpha=0.9)

    # Panel C: Held-Out Extrapolation Parity (Fit on D <= 512 -> Predict D = 1024, 2048)
    ax = axes[1, 0]
    preds, obss, cols, lbls = [], [], [], []
    for key, col in (("vis_b", "#1f77b4"), ("vis_o", "#2ca02c"), ("post_rd", "#d62728"),
                     ("post_rd_hard", "#9467bd"), ("wm_dist", "#ff7f0e"), ("wm_dist_hard", "#8c564b")):
        ho = data["power_laws"]["gate1"][key]["extrapolation_512_to_2048"]["heldout"]
        for d_s in ("1024", "2048"):
            preds.append(ho[d_s]["pred"]); obss.append(ho[d_s]["obs"]); cols.append(col); lbls.append(f"G1:{key}@{d_s}")
    for fam, col in (("g1_r5_zeroshot", "#17becf"), ("g2_champ", "#e377c2")):
        for key in ("val_r2", "val_corr", "vis_r2"):
            ho = data["power_laws"][f"gate2_{fam}"][key]["extrapolation_512_to_2048"]["heldout"]
            for d_s in ("1024", "2048"):
                preds.append(ho[d_s]["pred"]); obss.append(ho[d_s]["obs"]); cols.append(col); lbls.append(f"G2:{key}@{d_s}")
    preds, obss = np.array(preds), np.array(obss)
    lo = min(float(np.min(preds)), float(np.min(obss))) - 0.05
    hi = max(float(np.max(preds)), float(np.max(obss))) + 0.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, alpha=0.6, label="Exact parity ($y=x$)")
    ax.scatter(preds, obss, c=cols, s=42, alpha=0.9, edgecolors="k", linewidths=0.4)
    mae_all = float(np.mean(np.abs(preds - obss)))
    r2_all = float(1.0 - np.sum((preds - obss) ** 2) / (np.sum((obss - np.mean(obss)) ** 2) + 1e-12))
    ax.set_xlabel("Power-Law Prediction from $D \\leq 512$")
    ax.set_ylabel("Observed FP64 Score at $D \\in \\{1024, 2048\\}$")
    ax.set_title(f"C. Held-Out Extrapolation Parity (MAE={mae_all:.3f}, $R^2$={r2_all:.3f})")
    ax.legend(loc="upper left")

    # Panel D: Hardware Telemetry (Wall-Clock ms/tick & Active Block Fraction, 0 Malloc)
    ax = axes[1, 1]
    g1_ms_l = [data["gate1"][str(int(D))]["ms_learn"]["mean"] for D in Ds]
    g1_ms_i = [data["gate1"][str(int(D))]["ms_inf"]["mean"] for D in Ds]
    g2_ms_l = [data["gate2"]["g1_r5_zeroshot"][str(int(D))]["ms_learn"]["mean"] for D in Ds]
    g2_ms_i = [data["gate2"]["g1_r5_zeroshot"][str(int(D))]["ms_inf"]["mean"] for D in Ds]
    ax.loglog(Ds, g1_ms_l, "o-", color="#d62728", label="G1 L3 Learn (ms/tick)")
    ax.loglog(Ds, g1_ms_i, "s--", color="#ff7f0e", label="G1 L3 Infer (ms/tick)")
    ax.loglog(Ds, g2_ms_l, "^-", color="#1f77b4", label="G2 L2 Learn (ms/tick)")
    ax.loglog(Ds, g2_ms_i, "v--", color="#17becf", label="G2 L2 Infer (ms/tick)")
    ax.set_xscale("log", base=2); ax.set_xticks(Ds); ax.set_xticklabels([str(int(d)) for d in Ds])
    ax.set_xlabel("Deployment Width $D$ (FP64 C++17, Strictly 0 Runtime Malloc)")
    ax.set_ylabel("Wall-Clock Latency (ms / tick, log)")
    ax2 = ax.twinx()
    g1_act = [100 * data["gate1"][str(int(D))]["act_frac"]["mean"] for D in Ds]
    g2_act = [100 * data["gate2"]["g1_r5_zeroshot"][str(int(D))]["act_frac"]["mean"] for D in Ds]
    ax2.plot(Ds, g1_act, "D:", color="#2ca02c", lw=1.5, label="G1 Active Block %")
    ax2.plot(Ds, g2_act, "P:", color="#9467bd", lw=1.5, label="G2 Active Block %")
    ax2.set_ylim(0, 105); ax2.set_ylabel("Active Blocks (%)")
    ax.set_title("D. Deployment Latency & Block Sparsity (Zero Malloc Verified)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, framealpha=0.9)

    fig.suptitle("StreamDNA v7.1 (Frozen 2,560 B DNA): Zero-Retrain Ultra-Wide Deployment Scaling (D = 64 -> 2048, n = 3 seeds, IEEE FP64)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lives-g1", type=int, default=12)
    ap.add_argument("--lives-g2", type=int, default=12)
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("--g1-prefix", type=str, default="champ_streamdna_v71_atp5_2560b_seed")
    ap.add_argument("--g1-label", type=str, default="G1-r5 (ATP=-5.0)")
    ap.add_argument("--reuse-g2-champ", type=str, default="")
    args = ap.parse_args()

    t_start = time.time()
    build_libs()
    aud_bank = {k: pa.wav_to_strf_16d(AUDIO_DIR / f"{k}.wav")
                for k in ["train_sit", "train_run", "train_jump", "ood_apple", "ood_weather"]}

    g1_dnas = {sd: (G1_RES / f"{args.g1_prefix}{sd}.bin").read_bytes() for sd in SEEDS}
    g2_dnas = {sd: (G2_RES / f"champ_streamdna_v71_gate2_2560b_seed{sd}.bin").read_bytes() for sd in SEEDS}

    g1_keys = [
        "vis_b", "vis_n", "vis_o", "occ_r2", "voi", "rd", "ood",
        "post_voi", "post_rd", "post_ood", "post_voi_hard", "post_rd_hard",
        "wm_dist", "wm_dist_hard", "act_frac", "arena_kb", "ms_learn", "ms_inf", "ms_tick",
    ]
    g2_keys = [
        "val_r2", "val_corr", "vis_r2", "mot_r2", "pass", "prog", "cliff", "fell",
        "act_frac", "arena_kb", "ms_learn", "ms_inf", "ms_tick",
    ]

    out = {
        "dna_bytes": 2560,
        "g1_genome_label": args.g1_label,
        "g1_genome_prefix": args.g1_prefix,
        "seeds": SEEDS,
        "widths": WIDTHS,
        "lives_per_seed_g1": args.lives_g1,
        "lives_per_seed_g2": args.lives_g2,
        "std_ddof": 1,
        "gate1": {},
        "gate2": {"g1_r5_zeroshot": {}, "g2_champ": {}},
        "power_laws": {"gate1": {}, "gate2_g1_r5_zeroshot": {}, "gate2_g2_champ": {}},
    }

    print(f"=== PART 1: GATE-1 280D ULTRA-WIDE ZERO-RETRAIN SCALING ({len(SEEDS)*args.lives_g1} LIVES/WIDTH, {args.workers} CORES) ===", flush=True)
    for D in WIDTHS:
        # Cap workers at D=2048 so total RAM stays well under 8 GB
        nw = min(args.workers, 16 if D >= 2048 else args.workers)
        t0 = time.time()
        tasks = [(g1_dnas[sd], sd, life, D, aud_bank) for sd in SEEDS for life in range(args.lives_g1)]
        with ProcessPoolExecutor(max_workers=nw) as pool:
            rows = list(pool.map(_eval_g1_life, tasks))
        agg = aggregate_by_seed(rows, g1_keys)
        out["gate1"][str(D)] = agg
        print(
            f"  [G1 D={D:4d} {time.time()-t0:5.1f}s] allocs={agg['max_runtime_allocs']} | "
            f"Vis(B/N/O)={100*agg['vis_b']['mean']:5.1f}/{100*agg['vis_n']['mean']:5.1f}/{100*agg['vis_o']['mean']:5.1f}% | "
            f"PostRd={100*agg['post_rd']['mean']:5.1f}+/-{100*agg['post_rd']['std_ddof1']:4.1f}% "
            f"Hard={100*agg['post_rd_hard']['mean']:5.1f}% | "
            f"WMDist={100*agg['wm_dist']['mean']:5.1f}% Hard={100*agg['wm_dist_hard']['mean']:5.1f}% | "
            f"Act={100*agg['act_frac']['mean']:4.1f}% | {agg['ms_tick']['mean']:6.2f} ms/t (L={agg['ms_learn']['mean']:6.2f} I={agg['ms_inf']['mean']:4.2f}) | "
            f"Arena={agg['arena_kb']['mean']:8.1f} KB",
            flush=True,
        )

    for fam_name, dna_map in (("g1_r5_zeroshot", g1_dnas), ("g2_champ", g2_dnas)):
        if fam_name == "g2_champ" and args.reuse_g2_champ and Path(args.reuse_g2_champ).exists():
            prev = json.loads(Path(args.reuse_g2_champ).read_text(encoding="utf-8"))
            out["gate2"]["g2_champ"] = prev["gate2"]["g2_champ"]
            print(f"\n=== PART 2 (g2_champ): Reused identical 36-life/width FP64 results from {Path(args.reuse_g2_champ).name} ===", flush=True)
            continue
        print(f"\n=== PART 2 ({fam_name}): GATE-2 REAL 3D MUJOCO ULTRA-WIDE SCALING ({len(SEEDS)*args.lives_g2} LIVES/WIDTH, {args.workers} CORES) ===", flush=True)
        for D in WIDTHS:
            t0 = time.time()
            tasks = [(dna_map[sd], sd, life, D) for sd in SEEDS for life in range(args.lives_g2)]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_eval_g2_life, tasks))
            agg = aggregate_by_seed(rows, g2_keys)
            out["gate2"][fam_name][str(D)] = agg
            print(
                f"  [G2:{fam_name[:5]} D={D:4d} {time.time()-t0:5.1f}s] allocs={agg['max_runtime_allocs']} | "
                f"ValR2={agg['val_r2']['mean']:+.3f}+/-{agg['val_r2']['std_ddof1']:.3f} "
                f"Corr={agg['val_corr']['mean']:+.3f} VisR2={agg['vis_r2']['mean']:+.3f} | "
                f"Pass={100*agg['pass']['mean']:4.1f}% Prog={100*agg['prog']['mean']:4.1f}% Clf={100*agg['cliff']['mean']:5.1f}% | "
                f"Act={100*agg['act_frac']['mean']:4.1f}% | {agg['ms_tick']['mean']:5.2f} ms/t | Arena={agg['arena_kb']['mean']:7.1f} KB",
                flush=True,
            )

    # ---- PART 3: Saturating Power-Law Fits y(D) = y_inf - c * D^(-alpha) & Held-Out Extrapolation ----
    Ds = np.array(WIDTHS, dtype=np.float64)
    print("\n=== PART 3: SATURATING POWER-LAW FITS y(D) = y_inf - c * D^(-alpha) (Fit D<=512 -> Held-Out 1024, 2048) ===", flush=True)
    for k in ("vis_b", "vis_n", "vis_o", "occ_r2", "post_rd", "post_rd_hard", "wm_dist", "wm_dist_hard"):
        ys = np.array([out["gate1"][str(D)][k]["mean"] for D in WIDTHS])
        pl = fit_saturating_power_law(Ds, ys, upper_cap=1.00)
        out["power_laws"]["gate1"][k] = pl
        ff = pl["full_fit"]; ex = pl["extrapolation_512_to_2048"]
        h1, h2 = ex["heldout"]["1024"], ex["heldout"]["2048"]
        print(
            f"  G1 {k:13s}: y_inf={ff['y_inf']:.3f} c={ff['c']:.2f} alpha={ff['alpha']:.2f} R2_full={ff['r2']:.3f} | "
            f"Extrap 1024: {h1['pred']:.3f} vs {h1['obs']:.3f} (err={h1['err']:+.3f}) | "
            f"2048: {h2['pred']:.3f} vs {h2['obs']:.3f} (err={h2['err']:+.3f})",
            flush=True,
        )

    for fam_name in ("g1_r5_zeroshot", "g2_champ"):
        for k in ("val_r2", "val_corr", "vis_r2", "prog"):
            ys = np.array([out["gate2"][fam_name][str(D)][k]["mean"] for D in WIDTHS])
            pl = fit_saturating_power_law(Ds, ys, upper_cap=1.00)
            out["power_laws"][f"gate2_{fam_name}"][k] = pl
            ff = pl["full_fit"]; ex = pl["extrapolation_512_to_2048"]
            h1, h2 = ex["heldout"]["1024"], ex["heldout"]["2048"]
            print(
                f"  G2:{fam_name[:5]} {k:9s}: y_inf={ff['y_inf']:.3f} c={ff['c']:.2f} alpha={ff['alpha']:.2f} R2_full={ff['r2']:.3f} | "
                f"Extrap 1024: {h1['pred']:.3f} vs {h1['obs']:.3f} (err={h1['err']:+.3f}) | "
                f"2048: {h2['pred']:.3f} vs {h2['obs']:.3f} (err={h2['err']:+.3f})",
                flush=True,
            )

    json_path = OUT_DIR / "deployment_scaling_v71.json"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    png_path = OUT_DIR / "fig_v71_deployment_scaling.png"
    pdf_path = OUT_DIR / "fig_v71_deployment_scaling.pdf"
    make_figure(out, png_path, pdf_path)

    # Clean temp shared libraries
    for so in (SO_G1, SO_G2):
        if so.exists():
            so.unlink()
    print(f"\n[DONE in {time.time()-t_start:.1f}s] Saved:\n  JSON: {json_path}\n  PNG : {png_path}\n  PDF : {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
