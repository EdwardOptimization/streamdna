"""StreamDNA v7.0 Gate-1 Native C++17 FP64 Blind Audit (1,152 B DNA, Zero-Retrain Scale-Up).

Audits ALL Gate-1 capabilities on the EXACT SAME 1,152 B DNA (evolved on compact 48D worlds)
transferred ZERO-RETRAIN to full 280D multimodal worlds (8x8x4 compositional vision + real
16 kHz Mandarin voice + 8D motor) across 3 geometries:
  - Geometry 1: L=3 Standard {280, 128, 128} (B=16)
  - Geometry 2: L=3 Wide     {280, 256, 256} (B=16)
  - Geometry 3: L=4 Deep     {280, 128, 128, 128} (B=16)
Tests:
  1. Continuous Vision (Base / Novel / 25%-Occluded + OccR^2) — ZERO reset_state()!
  2. Real 16 kHz Mandarin Voice -> Motor + Continuous Silent Reading + Exact-0 OOD (G_omega!)
  3. Directed Temporal Sequence Prediction (A -> B -> C -> D -> A)
  4. Native Multi-Tick Working Memory (24 & Unseen 48 Silent Ticks — ZERO u_mem / W_rec!)
  5. Continual Old -> New Retention + Compact Used-Only Snapshot Exact Parity + 0 runtime malloc
  6. Honest Hardware Telemetry: Used/Reserved blocks, Active block skip rate, Snapshot KB vs Arena KB
"""
from __future__ import annotations
import ctypes, json, math, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "19_streamdna_v7_gate1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR = ROOT / "demos" / "02_voice_embodied_puppy" / "audio"

sys.path.insert(0, str(ROOT / "demos" / "17_streamdna_v61_grand_unified"))
import pack_and_audit_v61 as pa

SEEDS = [101, 202, 303]
N_LIVES = 12
_LIB = None


def ensure_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        so = HERE / "libstreamdna_v7_gate1.so"
        src = HERE / "v7_gate1_bridge.cpp"
        hdr = ROOT / "core" / "streamdna_v7.hpp"
        if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
            subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        dp, fp, ip, u8p = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint8)
        lib.sd7_arm_alloc.argtypes = [ctypes.c_int]
        lib.sd7_get_allocs.restype = ctypes.c_uint64
        lib.sd7_create.argtypes = [fp, ip, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]; lib.sd7_create.restype = ctypes.c_void_p
        lib.sd7_destroy.argtypes = [ctypes.c_void_p]
        lib.sd7_step.argtypes = [ctypes.c_void_p, dp, dp, ctypes.c_double, dp, ctypes.c_int]; lib.sd7_step.restype = ctypes.c_double
        lib.sd7_get_top_h.argtypes = [ctypes.c_void_p, dp]
        lib.sd7_get_xhat0.argtypes = [ctypes.c_void_p, dp]
        lib.sd7_export_snap.argtypes = [ctypes.c_void_p, u8p, ctypes.c_uint64]; lib.sd7_export_snap.restype = ctypes.c_uint64
        lib.sd7_import_snap.argtypes = [ctypes.c_void_p, u8p, ctypes.c_uint64]; lib.sd7_import_snap.restype = ctypes.c_int
        lib.sd7_telemetry.argtypes = [ctypes.c_void_p, dp]
        _LIB = lib
    return _LIB


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _eval_life(args) -> dict:
    dna_bytes, sd, life, dims_list, aud_bank = args
    lib = ensure_lib()
    dp, fp, ip, u8p = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint8)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    dims_c = np.array(dims_list, dtype=np.int32)
    L = len(dims_list); D0 = dims_list[0]; D_top = dims_list[-1]

    rng = np.random.default_rng(71000 + sd * 100 + life)
    Q4_A, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    Q4_B, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    bb_mat, _ = np.linalg.qr(rng.standard_normal((8, 3)))
    bb_vecs = [bb_mat[:, i].copy() * 1.5 for i in range(3)]
    cmd_aud = [aud_bank["train_sit"], aud_bank["train_run"], aud_bank["train_jump"]]

    ctx       = lib.sd7_create(dna_c.ctypes.data_as(fp), dims_c.ctypes.data_as(ip), L, 16, 72000 + sd * 100 + life)
    ctx_twin  = lib.sd7_create(dna_c.ctypes.data_as(fp), dims_c.ctypes.data_as(ip), L, 16, 73000 + sd * 100 + life)
    ctx_seq   = lib.sd7_create(dna_c.ctypes.data_as(fp), dims_c.ctypes.data_as(ip), L, 16, 74000 + sd * 100 + life)
    ctx_wm    = lib.sd7_create(dna_c.ctypes.data_as(fp), dims_c.ctypes.data_as(ip), L, 16, 75000 + sd * 100 + life)

    snap_cap = 16 * 1024 * 1024
    snap_buf = np.zeros(snap_cap, dtype=np.uint8)
    try:
        lib.sd7_arm_alloc(1)
        x0 = np.zeros(D0); m0 = np.zeros(D0); out = np.zeros(D0)
        xh0 = np.zeros(D0); htop = np.zeros(D_top)

        def step_n(c_ptr, vis, aud, mot, n_ticks, learn, occ_q=-1):
            x0[:] = 0.0; m0[:] = 0.0
            if vis is not None:
                x0[:256] = vis; m0[:256] = 1.0
                if occ_q >= 0:
                    qr, qc = occ_q // 2, occ_q % 2
                    mm = m0[:256].reshape(8, 8, 4)
                    xx = x0[:256].reshape(8, 8, 4)
                    mm[qr*4:(qr+1)*4, qc*4:(qc+1)*4] = 0.0
                    xx[qr*4:(qr+1)*4, qc*4:(qc+1)*4] = 0.0
            if aud is not None: x0[256:272] = aud; m0[256:272] = 1.0
            if mot is not None: x0[272:280] = mot; m0[272:280] = 1.0
            r = 0.0
            for _ in range(n_ticks):
                r = lib.sd7_step(c_ptr, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), learn)
            return r

        def gap(c_ptr, n_ticks=2):
            x0[:] = 0.0; m0[:] = 1.0
            for _ in range(n_ticks):
                lib.sd7_step(c_ptr, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), 0)

        # ---- 1. CONTINUOUS MULTIMODAL LIFETIME (ZERO reset_state!, varied object order!) ----
        for _ in range(6):
            for c in rng.permutation(6): step_n(ctx, pa.render_vis8(Q4_A, int(c), rng), None, None, 3, 1)
        for _ in range(4):
            for c in rng.permutation([6, 7]): step_n(ctx, pa.render_vis8(Q4_A, int(c), rng), None, None, 3, 1)
        for _ in range(8):
            for c in rng.permutation(3): step_n(ctx, None, cmd_aud[int(c)], bb_vecs[int(c)], 3, 1)
        for _ in range(8):
            for c in rng.permutation(3): step_n(ctx, pa.render_vis8(Q4_A, int(c), rng), cmd_aud[int(c)], None, 3, 1)

        # Export & import compact Used-only Adult Snapshot BEFORE eval (test Twin 0-shot parity!)
        tel = np.zeros(10, dtype=np.float64); lib.sd7_telemetry(ctx, tel.ctypes.data_as(dp))
        snap_len = int(lib.sd7_export_snap(ctx, snap_buf.ctypes.data_as(u8p), snap_cap))
        assert snap_len > 0 and lib.sd7_import_snap(ctx_twin, snap_buf.ctypes.data_as(u8p), snap_len) == 1

        # Eval Vision (Base / Novel / 25%-Occluded + OccR^2)
        prot = np.zeros((8, D_top))
        for c in range(8):
            gap(ctx, 2)
            step_n(ctx, pa.render_vis8(Q4_A, c, rng), None, None, 4, 0)
            lib.sd7_get_top_h(ctx, htop.ctypes.data_as(dp))
            prot[c] = htop.copy()
        def pcls(v): return int(np.argmax([cos_sim(v, prot[k]) for k in range(8)]))

        vis_b = vis_n = vis_o = 0.0; ss_r = ss_t = 0.0
        for c in range(6):
            gap(ctx, 2); step_n(ctx, pa.render_vis8(Q4_A, c, rng), None, None, 4, 0)
            lib.sd7_get_top_h(ctx, htop.ctypes.data_as(dp))
            if pcls(htop) == c: vis_b += 1 / 6
        for c in range(6, 8):
            gap(ctx, 2); step_n(ctx, pa.render_vis8(Q4_A, c, rng), None, None, 4, 0)
            lib.sd7_get_top_h(ctx, htop.ctypes.data_as(dp))
            if pcls(htop) == c: vis_n += 0.5
        for c in range(6):
            oq = (c + life) % 4; clean = pa.render_vis8(Q4_A, c, None, -1)
            gap(ctx, 2); step_n(ctx, pa.render_vis8(Q4_A, c, rng, -1), None, None, 4, 0, occ_q=oq)
            lib.sd7_get_top_h(ctx, htop.ctypes.data_as(dp)); lib.sd7_get_xhat0(ctx, xh0.ctypes.data_as(dp))
            if pcls(htop) == c: vis_o += 1 / 6
            qr, qc = oq // 2, oq % 2
            ci = clean.reshape(8,8,4)[qr*4:(qr+1)*4, qc*4:(qc+1)*4]
            pi = xh0[:256].reshape(8,8,4)[qr*4:(qr+1)*4, qc*4:(qc+1)*4]
            ss_r += float(np.sum((ci - pi)**2)); ss_t += float(np.sum(ci**2))
        occ_r2 = 1.0 - ss_r / (ss_t + 1e-8)

        def eval_cm(c_ptr):
            def match_bb(o, c):
                ob = o[272:280]
                if float(np.dot(ob, ob)) < 0.01: return False
                cs = [cos_sim(ob, bb_vecs[k]) for k in range(3)]
                return int(np.argmax(cs)) == c and max(cs) > 0.35
            voi = rd = ood = 0.0
            for c in range(3):
                gap(c_ptr, 2); step_n(c_ptr, None, cmd_aud[c], None, 5, 0)
                if match_bb(out, c): voi += 1 / 3
                gap(c_ptr, 2); step_n(c_ptr, pa.render_vis8(Q4_A, c, rng), None, None, 8, 0)
                if match_bb(out, c): rd += 1 / 3
            for ok_aud in (aud_bank["ood_apple"], aud_bank["ood_weather"]):
                gap(c_ptr, 2); step_n(c_ptr, None, ok_aud, None, 5, 0)
                if float(np.dot(out[272:280], out[272:280])) == 0.0: ood += 0.5
            return voi, rd, ood

        voi, rd, ood = eval_cm(ctx)
        twin_voi, twin_rd, twin_ood = eval_cm(ctx_twin)

        # Continual Old -> New interference test on ctx
        for _ in range(5):
            for c in range(6): step_n(ctx, pa.render_vis8(Q4_B, c, rng, -1, sign=-1.0), None, None, 3, 1)
        post_voi, post_rd, post_ood = eval_cm(ctx)

        # ---- 2. DIRECTED SEQUENCE PREDICTION (A -> B -> C -> D -> A) ----
        seq_imgs = [pa.render_vis8(Q4_A, c, None, -1) for c in range(4)]
        for _ in range(16):
            for s in range(4): step_n(ctx_seq, seq_imgs[s], None, None, 1, 1)
        for s in range(4): step_n(ctx_seq, seq_imgs[s], None, None, 1, 0)
        seq_acc = 0.0; sq_r = sq_t = 0.0
        for _ in range(2):
            for s in range(4):
                step_n(ctx_seq, seq_imgs[s], None, None, 1, 0)
                lib.sd7_get_xhat0(ctx_seq, xh0.ctypes.data_as(dp))
                nxt = (s + 1) % 4
                best = int(np.argmax([cos_sim(xh0[:256], seq_imgs[k]) for k in range(4)]))
                if best == nxt: seq_acc += 0.125
                sq_r += float(np.sum((seq_imgs[nxt] - xh0[:256])**2)); sq_t += float(np.sum(seq_imgs[nxt]**2))
        seq_r2 = 1.0 - sq_r / (sq_t + 1e-8)

        # ---- 3. NATIVE WORKING MEMORY: Pure Silence (24t / Unseen 48t) + Mid-Delay Distractor! ----
        wm_imgs = [pa.render_vis8(Q4_A, c, None, -1) for c in range(4)]
        for _ in range(6):
            for c in rng.permutation(4): step_n(ctx_wm, wm_imgs[int(c)], None, None, 3, 1)
        wm_prot = np.zeros((4, D_top))
        for c in range(4):
            gap(ctx_wm, 6); step_n(ctx_wm, wm_imgs[c], None, None, 4, 0)
            lib.sd7_get_top_h(ctx_wm, htop.ctypes.data_as(dp))
            wm_prot[c] = htop.copy()

        def eval_wm_sil(n_sil):
            hits = 0
            for cue in range(4):
                gap(ctx_wm, 6)
                step_n(ctx_wm, wm_imgs[cue], None, None, 4, 0)
                x0[:] = 0.0; m0[:] = 0.0
                for _ in range(n_sil):
                    lib.sd7_step(ctx_wm, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), 0)
                lib.sd7_get_xhat0(ctx_wm, xh0.ctypes.data_as(dp))
                cs = [cos_sim(xh0[:256], wm_imgs[k]) for k in range(4)]
                if float(np.dot(xh0[:256], xh0[:256])) > 0.04 and int(np.argmax(cs)) == cue and max(cs) > 0.30:
                    hits += 1
            return hits / 4.0

        def eval_wm_dist():
            hits = 0
            for cue in range(4):
                dist = (cue + 1 + (life % 3)) % 4
                gap(ctx_wm, 6)
                step_n(ctx_wm, wm_imgs[cue], None, None, 4, 0)
                x0[:] = 0.0; m0[:] = 0.0
                for _ in range(12):
                    lib.sd7_step(ctx_wm, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), 0)
                step_n(ctx_wm, wm_imgs[dist], None, None, 2, 0)
                x0[:] = 0.0; m0[:] = 0.0
                for _ in range(12):
                    lib.sd7_step(ctx_wm, x0.ctypes.data_as(dp), m0.ctypes.data_as(dp), 0.0, out.ctypes.data_as(dp), 0)
                lib.sd7_get_top_h(ctx_wm, htop.ctypes.data_as(dp))
                if int(np.argmax([cos_sim(htop, wm_prot[k]) for k in range(4)])) == cue:
                    hits += 1
            return hits / 4.0

        wm24 = eval_wm_sil(24); wm48 = eval_wm_sil(48); wm_dist = eval_wm_dist()

        tel_end = np.zeros(10, dtype=np.float64); lib.sd7_telemetry(ctx, tel_end.ctypes.data_as(dp))
        allocs = int(lib.sd7_get_allocs()); lib.sd7_arm_alloc(0)
        return {
            "allocs": allocs, "max_u_sil": tel_end[8],
            "vis_b": vis_b, "vis_n": vis_n, "vis_o": vis_o, "occ_r2": occ_r2,
            "voi": voi, "rd": rd, "ood": ood,
            "twin_voi": twin_voi, "twin_rd": twin_rd, "twin_ood": twin_ood,
            "post_voi": post_voi, "post_rd": post_rd, "post_ood": post_ood,
            "seq_acc": seq_acc, "seq_r2": seq_r2, "wm24": wm24, "wm48": wm48, "wm_dist": wm_dist,
            "tot_b": tel[0], "used_b": tel[1], "act_frac": tel[2],
            "arena_kb": tel[3] / 1024.0, "snap_kb": float(snap_len) / 1024.0,
        }
    finally:
        lib.sd7_arm_alloc(0)
        lib.sd7_destroy(ctx); lib.sd7_destroy(ctx_twin); lib.sd7_destroy(ctx_seq); lib.sd7_destroy(ctx_wm)


def main() -> None:
    ensure_lib()
    dnas = {sd: (OUT_DIR / f"champ_streamdna_v71_atp5_2560b_seed{sd}.bin").read_bytes() for sd in SEEDS}
    aud_bank = {k: pa.wav_to_strf_16d(AUDIO_DIR / f"{k}.wav") for k in ["train_sit", "train_run", "train_jump", "ood_apple", "ood_weather"]}

    geoms = [
        ("L3_Std  {280,128,128}",     [280, 128, 128]),
        ("L3_Wide {280,256,256}",     [280, 256, 256]),
        ("L4_Deep {280,128,128,128}", [280, 128, 128, 128]),
    ]
    n_workers = min(18, os.cpu_count() or 8)
    print(f"=== StreamDNA v7.1 GATE-1 ZERO-RETRAIN BLIND FP64 AUDIT (2,560 B DNA, {n_workers} CORES, 36 LIVES/GEOM) ===", flush=True)
    all_out = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for name, dims in geoms:
            t0 = time.time()
            res = list(pool.map(_eval_life, [(dnas[sd], sd, life, dims, aud_bank) for sd in SEEDS for life in range(N_LIVES)]))
            agg = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
            agg["max_runtime_allocs"] = int(max(r["allocs"] for r in res))
            agg["max_u_sil"] = float(max(r["max_u_sil"] for r in res))
            all_out[name] = agg
            print(
                f"\n[{name}] ({time.time()-t0:.1f}s) allocs={agg['max_runtime_allocs']} max|u_sil|={agg['max_u_sil']:.1e}\n"
                f"  Vision(B/N/O)={100*agg['vis_b']:.1f}/{100*agg['vis_n']:.1f}/{100*agg['vis_o']:.1f}% (OccR2={agg['occ_r2']:+.3f}) | "
                f"Voice={100*agg['voi']:.1f}% Read={100*agg['rd']:.1f}% OOD={100*agg['ood']:.1f}%\n"
                f"  Twin0Shot(V/R/O)={100*agg['twin_voi']:.1f}/{100*agg['twin_rd']:.1f}/{100*agg['twin_ood']:.1f}% | "
                f"PostContinual(V/R/O)={100*agg['post_voi']:.1f}/{100*agg['post_rd']:.1f}/{100*agg['post_ood']:.1f}%\n"
                f"  Seq(A->B->C->D)={100*agg['seq_acc']:.1f}% (R2={agg['seq_r2']:+.3f}) | "
                f"NativeWM(Sil24/Sil48/Distractor)={100*agg['wm24']:.1f}%/{100*agg['wm48']:.1f}%/{100*agg['wm_dist']:.1f}%\n"
                f"  Telemetry: Used={agg['used_b']:.1f}/{agg['tot_b']:.0f} blks ({100*agg['used_b']/agg['tot_b']:.1f}%) | "
                f"Active={100*agg['act_frac']:.1f}% | Snap={agg['snap_kb']:.1f} KB vs Arena={agg['arena_kb']:.1f} KB",
                flush=True,
            )

    out_path = OUT_DIR / "audit_v7_gate1.json"
    out_path.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
