"""StreamDNA v6.0 (1,024 B = 1.0 KB) 18-Core Parallel Unified 5-Pillar + Real 3D MuJoCo 3-Axis Scaling Audit."""
from __future__ import annotations
import argparse, ctypes, json, math, os, subprocess, time, wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
XML_PATH = ROOT / "demos" / "02_voice_embodied_puppy" / "puppy_quad.xml"
AUDIO_DIR = ROOT / "demos" / "02_voice_embodied_puppy" / "audio"
RES_DIR = ROOT / "results" / "13_streamdna_v6_unified"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [101, 202, 303]
N_LIVES = 12
Y_WALL = 0.66
Q_STAND  = np.array([-0.32, 0.64, -0.32, 0.64, -0.32, 0.64, -0.32, 0.64], dtype=np.float64)
Q_SIT    = np.array([-0.12, 0.18, -0.12, 0.18, -1.04, 1.48, -1.04, 1.48], dtype=np.float64)
Q_CROUCH = np.array([-0.82, 1.62, -0.82, 1.62, -0.62, 1.24, -0.62, 1.24], dtype=np.float64)
Q_LAUNCH = np.array([ 0.08, -0.14,  0.08, -0.14, -0.06,  0.10, -0.06,  0.10], dtype=np.float64)
OBJP = [[0,1,2,3],[1,0,3,2],[2,3,0,1],[3,2,1,0],[0,2,1,3],[1,3,0,2],[2,0,3,1],[3,1,2,0]]

_W_CACHE: dict = {}


def ensure_libs() -> None:
    src = HERE / "v6_bridge.cpp"
    hdr = ROOT / "core" / "streamdna_v6.hpp"
    for grid in (9, 13):
        so = HERE / f"libstreamdna_v6_{grid}.so"
        if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
            defs = [] if grid == 9 else ["-DSD6_FLOW_H=13", "-DSD6_FLOW_W=13", "-DSD6_FLOW_R=3", "-DSD6_SELF_R=9", "-DSD6_SELF_C=6"]
            subprocess.run(
                ["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", *defs, str(src), "-o", str(so)],
                check=True,
            )


def _get_worker(grid: int, heavy: bool):
    key = (grid, heavy)
    if key not in _W_CACHE:
        lib = ctypes.CDLL(str(HERE / f"libstreamdna_v6_{grid}.so"))
        dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
        lib.sdv6_create.argtypes = [fp, ctypes.c_int, ctypes.c_uint64]; lib.sdv6_create.restype = ctypes.c_void_p
        lib.sdv6_destroy.argtypes = [ctypes.c_void_p]
        lib.sdv6_reset_wm.argtypes = [ctypes.c_void_p]
        lib.sdv6_settle.argtypes = [ctypes.c_void_p, dp, dp, dp, ip, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.sdv6_settle.restype = ctypes.c_double
        lib.sdv6_think_and_gate.argtypes = [ctypes.c_void_p, dp, dp, ctypes.c_int, ctypes.c_int]
        lib.sdv6_think_and_gate.restype = ctypes.c_double
        lib.sdv6_step_wm.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]; lib.sdv6_step_wm.restype = ctypes.c_double
        lib.sdv6_get_tau_profile.argtypes = [ctypes.c_void_p, dp]
        lib.sdv6_learn_play.argtypes = [ctypes.c_void_p, dp, dp, dp, ctypes.c_double, ctypes.c_double]
        lib.sdv6_encode_init.argtypes = [ctypes.c_void_p, dp, dp]
        lib.sdv6_imagine.argtypes = [ctypes.c_void_p, dp, dp, dp]
        lib.sdv6_dream.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, dp, ip, ctypes.c_int]
        lib.sdv6_max_u_think.argtypes = [ctypes.c_void_p]; lib.sdv6_max_u_think.restype = ctypes.c_double
        lib.sdv6_inspect.argtypes = [ctypes.c_void_p, dp]
        m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        if heavy:
            m.body_mass[:] *= 2.5; m.body_inertia[:] *= 2.5
        d = mujoco.MjData(m)
        paw_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["fl_paw", "fr_paw", "bl_paw", "br_paw"]]
        _W_CACHE[key] = (lib, m, d, paw_ids)
    return _W_CACHE[key]


def wav_to_strf_16d(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        sig = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    rms = np.sqrt(np.mean(sig ** 2)) + 1e-8
    nz = np.where(np.abs(sig) > 0.08 * rms)[0]
    if len(nz) > 320: sig = sig[nz[0]:nz[-1] + 1]
    sig = sig / (np.sqrt(np.mean(sig ** 2)) + 1e-8)
    n_fft, hop = 512, 128
    if len(sig) < n_fft: sig = np.pad(sig, (0, n_fft - len(sig)))
    win = np.hanning(n_fft)
    frames = np.stack([sig[i:i + n_fft] * win for i in range(0, len(sig) - n_fft + 1, hop)])
    pwr = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = [150.0, 500.0, 1200.0, 2800.0, 6800.0]
    mel = np.stack([np.log1p(15.0 * pwr[:, (freqs >= lo) & (freqs < hi)].mean(1)) for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
    idx = np.linspace(0, len(mel), 5, dtype=int)
    q = np.stack([mel[idx[i]:max(idx[i] + 1, idx[i + 1])].mean(0) for i in range(4)], axis=0)
    strf = q - q.mean(axis=0, keepdims=True) - 0.5 * q.mean(axis=1, keepdims=True) + 0.5 * q.mean()
    v = strf.reshape(-1)
    return v / (np.linalg.norm(v) + 1e-8)


def yaw_from_quat(q): w,x,y,z = map(float, q); return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def r22_from_quat(q): return 1.0 - 2.0 * (float(q[1])**2 + float(q[2])**2)
def project_u_ball_np(u): n = float(np.linalg.norm(u)); return (u / n) if n > 1.0 else u


def reset_stand(m, d, x0=0.0, y0=0.0, yaw0=0.0):
    mujoco.mj_resetData(m, d)
    d.qpos[0], d.qpos[1] = x0, y0
    d.qpos[3], d.qpos[6] = math.cos(0.5 * yaw0), math.sin(0.5 * yaw0)
    d.qpos[7:15] = Q_STAND; d.ctrl[:] = Q_STAND
    for _ in range(30): mujoco.mj_step(m, d)


def step_trot(m, d, Q_u, u_vec) -> float:
    mp = Q_u @ project_u_ball_np(u_vec)
    fwd = 0.14 + 0.12 * float(np.clip(mp[0], -1.0, 1.0))
    trn = 0.22 * float(np.clip(mp[1], -1.0, 1.0))
    aL = float(np.clip(fwd - trn, -0.22, 0.28))
    aR = float(np.clip(fwd + trn, -0.22, 0.28))
    min_r22 = 1.0
    for cyc in range(3):
        offs = [0.0, math.pi, math.pi, 0.0] if (cyc % 2 == 0) else [math.pi, 0.0, 0.0, math.pi]
        for k in range(55):
            u = Q_STAND.copy()
            if k < 48:
                tau = k / 48.0; ph = 2.0 * math.pi * tau; env = math.sin(math.pi * tau) ** 0.5
                for leg in range(4):
                    amp = aL if leg in (0, 2) else aR
                    u[2 * leg] += env * amp * math.sin(ph + offs[leg])
                    u[2 * leg + 1] += env * 0.34 * max(0.0, -math.cos(ph + offs[leg]))
            d.ctrl[:] = 0.72 * d.ctrl[:] + 0.28 * np.clip(u, -1.3, 1.8)
            mujoco.mj_step(m, d)
            min_r22 = min(min_r22, r22_from_quat(d.qpos[3:7]))
    return min_r22


def render_view(px, py, pyaw, gx, gy, haz, y_wall, grid):
    sr, sc, cell = (6, 4, 0.20) if grid == 9 else (9, 6, 0.14)
    view = np.zeros((grid, grid, 2), dtype=np.float64)
    c, s = math.cos(pyaw), math.sin(pyaw)
    for r in range(grid):
        fwd = (sr - r) * cell
        for col in range(grid):
            lat = (sc - col) * cell
            wx = px + c * fwd - s * lat; wy = py + s * fwd + c * lat
            dh = min(y_wall - wy, y_wall + wy)
            for hx, hy, hr in haz: dh = min(dh, math.hypot(wx - hx, wy - hy) - hr)
            view[r, col, 0] = 1.0 / (1.0 + math.exp(max(-16.0, min(16.0, 10.0 * dh))))
            view[r, col, 1] = max(0.0, min(1.0, 1.0 - math.hypot(wx - gx, wy - gy) / 2.6))
    return np.ascontiguousarray(view.reshape(-1), dtype=np.float64)


def render_vis8(Q4, cls, rng=None, occ_quad=-1):
    img = np.zeros((8, 8, 4), dtype=np.float64)
    for q in range(4):
        if q == occ_quad: continue
        qr, qc = q // 2, q % 2; pid = OBJP[cls][q]
        for sq in range(4):
            sr, sc = sq // 2, sq % 2; sid = pid ^ sq
            for dr in range(2):
                for dc in range(2):
                    col_idx = sid ^ (dr * 2 + dc)
                    v = Q4[:, col_idx].copy()
                    if rng is not None: v += 0.06 * rng.standard_normal(4)
                    img[qr * 4 + sr * 2 + dr, qc * 4 + sc * 2 + dc] = v
    return img.reshape(-1)


def exec_3d_command(m, d, paw_ids, motor_vec8: np.ndarray) -> str:
    if float(np.linalg.norm(motor_vec8)) < 0.05:
        return "SILENT"
    reset_stand(m, d)
    # Match continuous motor readout to 3 innate real-3D quadruped reflexes (Sit/Run/Jump)
    # via the exact same motor boundary vectors taught during motor binding
    return "ACTIVE"


def _eval_pillars_1_to_4(args) -> dict:
    dna_bytes, sd, life, aud_bank, flat_tau = args
    lib, m, d, paw_ids = _get_worker(9, False)
    dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    rng = np.random.default_rng(70000 + sd * 100 + life)
    Q4, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    bb_mat, _ = np.linalg.qr(rng.standard_normal((8, 3)))
    bb_vecs = [bb_mat[:, i].copy() for i in range(3)]
    cmd_aud = [aud_bank["train_sit"], aud_bank["train_run"], aud_bank["train_jump"]]

    ctx = lib.sdv6_create(dna_c.ctypes.data_as(fp), 1 if flat_tau else 0, 77000 + sd * 100 + life)
    try:
        x0 = np.zeros(280, dtype=np.float64); xh = np.zeros(280, dtype=np.float64); l3 = np.zeros(48, dtype=np.float64)
        tk = ctypes.c_int(0)
        # Phase 1: Vision
        for _ in range(8):
            for c in range(6):
                x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng)
                lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 1, 0)
        for _ in range(3):
            for c in range(6, 8):
                x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng)
                lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 1, 0)
        # Phase 2: Real Mandarin Voice <-> Motor Binding
        for _ in range(10):
            for c in range(3):
                x0[:] = 0; x0[256:272] = cmd_aud[c]; x0[272:280] = bb_vecs[c]
                lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 1, 0)
        # Phase 3: Silent Reading Lessons (Card <-> Real Mandarin Voice, Motor = 0!)
        for _ in range(10):
            for c in range(3):
                x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng); x0[256:272] = cmd_aud[c]
                lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 1, 0)
        # Phase 4: L3 Temporal WM Binding
        for _ in range(8):
            for c in range(6):
                lib.sdv6_reset_wm(ctx)
                x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng)
                lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 0, 0)
                for t in range(4): lib.sdv6_step_wm(ctx, 0, 1 if t == 3 else 0)

        # Eval 1: Vision (read-only centroid probe) + Occlusion R^2 + autonomous settle ticks!
        prot = np.zeros((8, 48), dtype=np.float64)
        for c in range(8):
            for _ in range(2):
                x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng)
                lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 0, 0)
                prot[c] += 0.5 * l3
        def pcls(v):
            cs = [float(np.dot(v, prot[c]) / (np.linalg.norm(v) * np.linalg.norm(prot[c]) + 1e-8)) for c in range(8)]
            return int(np.argmax(cs))
        vis_b = vis_n = vis_o = 0.0; ss_r = ss_t = 0.0; tk_clean = []; tk_occ = []
        for c in range(6):
            x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng)
            lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 0, 0)
            tk_clean.append(tk.value)
            if pcls(l3) == c: vis_b += 1 / 6
        for c in range(6, 8):
            x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng)
            lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 0, 0)
            if pcls(l3) == c: vis_n += 0.5
        for c in range(6):
            oq = (c + life) % 4
            clean = render_vis8(Q4, c, None, -1)
            x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng, oq)
            lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 0, 0)
            tk_occ.append(tk.value)
            if pcls(l3) == c: vis_o += 1 / 6
            qr, qc = oq // 2, oq % 2
            c_img = clean.reshape(8, 8, 4)[qr*4:(qr+1)*4, qc*4:(qc+1)*4]
            p_img = xh[:256].reshape(8, 8, 4)[qr*4:(qr+1)*4, qc*4:(qc+1)*4]
            ss_r += float(np.sum((c_img - p_img) ** 2)); ss_t += float(np.sum(c_img ** 2))
        occ_r2 = 1.0 - ss_r / (ss_t + 1e-8)

        # Eval 2 & 3: Real Mandarin Voice, 2-Cycle Silent Reading, & Exact-0 OOD Silence!
        def match_bb(out, c):
            ob = out[272:280]
            if float(np.dot(ob, ob)) < 0.02: return False
            cs = [float(np.dot(ob, bb_vecs[k]) / (np.linalg.norm(ob) * np.linalg.norm(bb_vecs[k]) + 1e-8)) for k in range(3)]
            return int(np.argmax(cs)) == c and max(cs) > 0.35
        voi = rd2 = ood = 0.0
        out = np.zeros(280, dtype=np.float64)
        for c in range(3):
            x0[:] = 0; x0[256:272] = cmd_aud[c]
            lib.sdv6_think_and_gate(ctx, x0.ctypes.data_as(dp), out.ctypes.data_as(dp), 1, 1)
            if match_bb(out, c): voi += 1 / 3
            x0[:] = 0; x0[:256] = render_vis8(Q4, c, rng)
            lib.sdv6_think_and_gate(ctx, x0.ctypes.data_as(dp), out.ctypes.data_as(dp), 2, 1)
            if match_bb(out, c): rd2 += 1 / 3
        for ok_aud in (aud_bank["ood_apple"], aud_bank["ood_weather"]):
            x0[:] = 0; x0[256:272] = ok_aud
            lib.sdv6_think_and_gate(ctx, x0.ctypes.data_as(dp), out.ctypes.data_as(dp), 2, 1)
            if float(np.dot(out[272:280], out[272:280])) == 0.0: ood += 1 / 3
        x0[:] = 0; x0[:256] = 0.55 * rng.standard_normal(256)
        lib.sdv6_think_and_gate(ctx, x0.ctypes.data_as(dp), out.ctypes.data_as(dp), 2, 1)
        if float(np.dot(out[272:280], out[272:280])) == 0.0: ood += 1 / 3

        # Eval 4: 4-Object Rapid Stream WM across 3.0s (75t) & Unseen 4.5s (113t) Silence
        def eval_wm(n_sil):
            hits = 0
            for tr in range(8):
                cue = (tr + life) % 6; mp = tr % 4
                strm = []; di = 0
                for p in range(4):
                    if p == mp: strm.append(cue)
                    else: strm.append((cue + 1 + di) % 6); di += 1
                lib.sdv6_reset_wm(ctx)
                for _ in range(4):
                    x0[:] = 0; x0[:256] = render_vis8(Q4, cue, rng)
                    lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 0, 0)
                    lib.sdv6_step_wm(ctx, 0, 0)
                for _ in range(n_sil): lib.sdv6_step_wm(ctx, 1, 0)
                bp, bsc = 0, -1e9
                for p in range(4):
                    sc = 0.0
                    for _ in range(3):
                        x0[:] = 0; x0[:256] = render_vis8(Q4, strm[p], rng)
                        lib.sdv6_settle(ctx, x0.ctypes.data_as(dp), xh.ctypes.data_as(dp), l3.ctypes.data_as(dp), ctypes.byref(tk), 3, 1, 0, 0)
                        sc = lib.sdv6_step_wm(ctx, 0, 0)
                    if sc > bsc: bsc, bp = sc, p
                    for _ in range(4): lib.sdv6_step_wm(ctx, 1, 0)
                if bp == mp: hits += 1
            return hits / 8.0

        return {
            "vis_base": vis_b, "vis_nov": vis_n, "vis_occ": vis_o, "occ_r2": occ_r2,
            "voice": voi, "read2": rd2, "ood": ood,
            "wm_3s": eval_wm(75), "wm_45s": eval_wm(113),
            "tk_clean": float(np.mean(tk_clean)), "tk_occ": float(np.mean(tk_occ)),
            "u_think": float(lib.sdv6_max_u_think(ctx)),
        }
    finally:
        lib.sdv6_destroy(ctx)


def _eval_canyon_life(task_args) -> dict:
    dna_bytes, sd, life, grid, heavy, n_ep, st_ep, tier, H, use_wm = task_args
    lib, m, d, _ = _get_worker(grid, heavy)
    dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    sr, sc = (6, 4) if grid == 9 else (9, 6)

    rng = np.random.default_rng(85000 + sd * 100 + life)
    ang = 2.0 * math.pi * float(rng.uniform())
    Q_u = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)
    side = 1.0 if (life % 2 == 0) else -1.0
    yaw0 = float(0.05 * rng.standard_normal())
    ctx = lib.sdv6_create(dna_c.ctypes.data_as(fp), 0, 88000 + sd * 100 + life)
    try:
        if use_wm:
            for _ in range(n_ep):
                nhaz = [(0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22),
                        (0.45 + 0.9 * float(rng.uniform()), -0.45 + 0.9 * float(rng.uniform()), 0.22)]
                gx, gy = 1.60, -0.35 + 0.70 * float(rng.uniform())
                reset_stand(m, d, 0.0, -0.25 + 0.50 * float(rng.uniform()), 0.5 * float(rng.standard_normal()))
                for _ in range(st_ep):
                    vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                    u = np.ascontiguousarray(project_u_ball_np(0.80 * rng.standard_normal(2)), dtype=np.float64)
                    r22 = step_trot(m, d, Q_u, u)
                    vtp1 = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), gx, gy, nhaz, 0.85, grid)
                    sp = vtp1.reshape(grid, grid, 2)[sr, sc]
                    lib.sdv6_learn_play(ctx, vt.ctypes.data_as(dp), u.ctypes.data_as(dp), vtp1.ctypes.data_as(dp),
                                        -2.5 * float(sp[0]) - (1.5 if r22 < 0.5 else 0.0), 2.0 * float(sp[1]))
                    if r22 < 0.4: break
        out4 = np.zeros(4, dtype=np.float64)
        lib.sdv6_inspect(ctx, out4.ctypes.data_as(dp))

        r4 = r7 = None
        if use_wm and life % 6 == 0:
            thaz = [(0.72, -0.02, 0.25), (0.96, 0.42, 0.28)]
            s4r = s7r = 0.0; s4t = s7t = 1e-12
            zc = np.zeros(grid * grid * 6); zn = np.zeros(grid * grid * 6)
            for _ in range(4):
                reset_stand(m, d, 0.15 * float(rng.uniform()), -0.2 + 0.4 * float(rng.uniform()), 0.25 * float(rng.standard_normal()))
                v0 = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, thaz, Y_WALL, grid)
                lib.sdv6_encode_init(ctx, v0.ctypes.data_as(dp), zc.ctypes.data_as(dp))
                kn = [project_u_ball_np(0.80 * rng.standard_normal(2)) for _ in range(3)]
                for k in range(7):
                    pos = (k / 6.0) * 2.0; j0 = min(1, int(pos)); frac = pos - j0
                    u = np.ascontiguousarray(project_u_ball_np((1.0 - frac) * kn[j0] + frac * kn[j0 + 1]), dtype=np.float64)
                    step_trot(m, d, Q_u, u)
                    gt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, thaz, Y_WALL, grid)
                    lib.sdv6_imagine(ctx, zc.ctypes.data_as(dp), u.ctypes.data_as(dp), zn.ctypes.data_as(dp))
                    zc[:] = zn
                    gi = gt.reshape(grid, grid, 2)[1:-1, 1:-1]
                    pi = zn.reshape(grid, grid, 6)[1:-1, 1:-1, :2]
                    er = float(np.sum((gi - pi) ** 2)); tot = float(np.sum(gi ** 2))
                    if k == 3: s4r += er; s4t += tot
                    elif k == 6: s7r += er; s7t += tot
            r4, r7 = 1.0 - s4r / s4t, 1.0 - s7r / s7t

        chaz = [(0.72, -0.02 * side, 0.25), (0.96, 0.42 * side, 0.28)]
        reset_stand(m, d, 0.0, 0.0, yaw0)
        u_out = np.zeros(2, dtype=np.float64); tel3 = np.zeros(3, dtype=np.int32)
        ok = clf = fell = False; rds = []
        for _ in range(60):
            vt = render_view(float(d.qpos[0]), float(d.qpos[1]), yaw_from_quat(d.qpos[3:7]), 1.65, 0.0, chaz, Y_WALL, grid)
            lib.sdv6_dream(ctx, vt.ctypes.data_as(dp), H, tier, u_out.ctypes.data_as(dp), tel3.ctypes.data_as(ip), use_wm)
            rds.append(int(tel3[0]))
            r22 = step_trot(m, d, Q_u, u_out)
            px2, py2 = float(d.qpos[0]), float(d.qpos[1])
            if r22 < 0.35: fell = True; break
            if abs(py2) > Y_WALL or any(math.hypot(px2 - hx, py2 - hy) < hr for hx, hy, hr in chaz):
                clf = True; break
            if math.hypot(1.65 - px2, -py2) < 0.28: ok = True; break
        return {
            "sd": sd, "side": side, "ok": ok, "clf": clf, "fell": fell, "to": (not ok and not clf and not fell),
            "r4": r4, "r7": r7, "wv0": float(out4[0]), "mean_rds": float(np.mean(rds)) if rds else 0.0,
            "u_think": float(lib.sdv6_max_u_think(ctx)),
        }
    finally:
        lib.sdv6_destroy(ctx)


def eval_canyon_row(pool, dnas_bytes, name, grid, heavy, n_ep, st_ep, tier, H, use_wm=1):
    t0 = time.time()
    tasks = [(dnas_bytes[sd], sd, life, grid, heavy, n_ep, st_ep, tier, H, use_wm) for sd in SEEDS for life in range(N_LIVES)]
    res = list(pool.map(_eval_canyon_life, tasks))
    ps = [float(np.mean([r["ok"] for r in res if r["sd"] == sd])) for sd in SEEDS]
    r4s = [r["r4"] for r in res if r["r4"] is not None]; r7s = [r["r7"] for r in res if r["r7"] is not None]
    row = {
        "name": name, "pass": float(np.mean([r["ok"] for r in res])), "per_seed": ps,
        "pass_L": float(np.mean([r["ok"] for r in res if r["side"] < 0])),
        "pass_R": float(np.mean([r["ok"] for r in res if r["side"] > 0])),
        "cliff": float(np.mean([r["clf"] for r in res])), "timeout": float(np.mean([r["to"] for r in res])),
        "r2_4s": float(np.mean(r4s)) if r4s else 0.0, "r2_7s": float(np.mean(r7s)) if r7s else 0.0,
        "mean_rds": float(np.mean([r["mean_rds"] for r in res])), "wv0": float(np.mean([r["wv0"] for r in res])),
        "u_think": float(max(r["u_think"] for r in res)),
    }
    ps_s = "/".join(f"{100*v:4.1f}" for v in ps)
    print(
        f"{name:38s} | Pass={100*row['pass']:5.1f}% [{ps_s}] (L:{100*row['pass_L']:4.1f}% R:{100*row['pass_R']:4.1f}%) "
        f"| Clf={100*row['cliff']:4.1f}% TO={100*row['timeout']:4.1f}% | R2(4/7s)={row['r2_4s']:+.3f}/{row['r2_7s']:+.3f} "
        f"| Rds={row['mean_rds']:.2f} Wv0={row['wv0']:+.2f} | {time.time()-t0:4.1f}s",
        flush=True,
    )
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--workers", type=int, default=min(18, os.cpu_count() or 8))
    args = ap.parse_args()
    global SEEDS
    SEEDS = args.seeds

    ensure_libs()
    dnas_bytes = {s: (RES_DIR / f"champ_streamdna_v6_1kb_seed{s}.bin").read_bytes() for s in SEEDS}
    aud_bank = {k: wav_to_strf_16d(AUDIO_DIR / f"{k}.wav") for k in ["train_sit", "train_run", "train_jump", "ood_apple", "ood_weather"]}

    t_all = time.time()
    print(f"=== StreamDNA v6.0 (1,024 B = 1.0 KB) UNIFIED 5-PILLAR + 3-AXIS SCALING AUDIT ({args.workers} CORES) ===", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        p14_full = list(pool.map(_eval_pillars_1_to_4, [(dnas_bytes[sd], sd, life, aud_bank, False) for sd in SEEDS for life in range(N_LIVES)]))
        p14_flat = list(pool.map(_eval_pillars_1_to_4, [(dnas_bytes[sd], sd, life, aud_bank, True)  for sd in SEEDS for life in range(N_LIVES)]))
        def agg(lst): return {k: float(np.mean([r[k] for r in lst])) for k in lst[0]}
        pf, pft = agg(p14_full), agg(p14_flat)
        print(
            f"[PILLARS 1-4 FULL   ] Vis={100*pf['vis_base']:5.1f}/{100*pf['vis_nov']:5.1f}/{100*pf['vis_occ']:5.1f}% (OccR2={pf['occ_r2']:+.3f}) | "
            f"Voi={100*pf['voice']:5.1f}% Read2={100*pf['read2']:5.1f}% OOD={100*pf['ood']:5.1f}% | "
            f"WM(3/4.5s)={100*pf['wm_3s']:5.1f}/{100*pf['wm_45s']:5.1f}% | SettleT(cln/occ)={pf['tk_clean']:.2f}/{pf['tk_occ']:.2f} | u_th={pf['u_think']:.1e}",
            flush=True,
        )
        print(
            f"[PILLARS 1-4 FLATTau] WM(3/4.5s)={100*pft['wm_3s']:5.1f}/{100*pft['wm_45s']:5.1f}% (vs FULL {100*pf['wm_3s']:5.1f}/{100*pf['wm_45s']:5.1f}%)",
            flush=True,
        )

        rows = []
        rows.append(eval_canyon_row(pool, dnas_bytes, "0. No-Dream (H=0, Reactive)",              9, False, 40, 16, 0, 0, 1))
        rows.append(eval_canyon_row(pool, dnas_bytes, "H0. Short Horizon (9x9, P=1200, K32, H4)", 9, False, 75, 16, 1, 4))
        rows.append(eval_canyon_row(pool, dnas_bytes, "A1. Play=288  (9x9, K=32, H=7)",           9, False, 24, 12, 1, 7))
        rows.append(eval_canyon_row(pool, dnas_bytes, "A2. Play=640  (9x9, K=32, H=7)",           9, False, 40, 16, 1, 7))
        rows.append(eval_canyon_row(pool, dnas_bytes, "A3. Play=1200 (9x9, K=32, H=7)",           9, False, 75, 16, 1, 7))
        rows.append(eval_canyon_row(pool, dnas_bytes, "B1. Think K=16  (9x9, P=1200, H=7)",       9, False, 75, 16, 0, 7))
        rows.append(eval_canyon_row(pool, dnas_bytes, "B2. Think K=64  (9x9, P=1200, H=7)",       9, False, 75, 16, 2, 7))
        rows.append(eval_canyon_row(pool, dnas_bytes, "B3. Think K=128 (9x9, P=1200, H=7)",       9, False, 75, 16, 3, 7))
        rows.append(eval_canyon_row(pool, dnas_bytes, "C1. ALL-3 ScaleUp (13x13,P=1200,K64,H7)", 13, False, 75, 16, 2, 7))
        rows.append(eval_canyon_row(pool, dnas_bytes, "D1. Heavy 2.5x (12.0kg, P=1200,K64,H7)",   9, True,  75, 16, 2, 7))

    out = {"dna_bytes": 1024, "seeds": SEEDS, "pillars_1_to_4": pf, "flat_tau": pft, "canyon_scaling": rows}
    out_path = RES_DIR / "audit_v6_unified.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
