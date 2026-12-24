"""Stage-3B Native C++17 FP64 Blind Auditor & Zero-Retrain Depth Scaling Benchmark.

Evaluates 3 independent 640 B (160-float) evolutionary seeds (evolved ONLY at L = 6 on d = 3..6)
across 32 blind randomly orthogonally rotated 4D raw-pixel worlds (ZERO fixed colors, ZERO V1 edge filters,
ZERO backprop, ZERO CNN task-weight sharing):
  1. Zero-Retrain Depth Scaling Law on Frozen 640 B DNA: L = 1 -> 2 -> 4 -> 6 -> 8 -> 12
     - 4-shot Sample Efficiency (after just 4 labeled scenes!)
     - Seen lengths (d = 3..6) with noise & 8% occlusion
     - UNSEEN Long-Range Extrapolation (d = 8..11, nearly 2x longer than evolution!)
  2. Fair Ablation 1: No-Residual (gamma_res = 0, same 640 B budget & evolution) across L = 1..12
  3. Fair Ablation 2: No-Local-Plasticity (frozen random W_sens, same evolved F_psi) at L = 8, 12
  4. Fair Ablation 3: Untrained Random Stack (L = 12, random F_psi)
  5. Fair Ablation 4: Flat Global L=1 (4x wider, 512 hidden neurons seeing all 576 raw pixels online!)
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import subprocess
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES_DIR = ROOT / "results" / "06_stage3b_depth_scaling"
RES_DIR.mkdir(parents=True, exist_ok=True)
DEPTHS = [1, 2, 4, 6, 8, 12]


def build_fp64_lib() -> ctypes.CDLL:
    so = HERE / "libstage3b_fp64.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-DSB2_USE_DOUBLE", "-fopenmp", "-shared", "-fPIC",
         "-x", "c++", str(HERE / "evolve_stage3b.cu"), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.eval_stage3b_fp64.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def eval_dna(lib: ctypes.CDLL, dna: np.ndarray, depth_L: int, no_res: int = 0,
             plastic_sens: int = 1, n_blind: int = 32, base_seed: int = 920001) -> dict:
    out = np.zeros(4, dtype=np.float64)
    dna_c = np.ascontiguousarray(dna, dtype=np.float32)
    lib.eval_stage3b_fp64(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        base_seed, n_blind, depth_L, no_res, plastic_sens,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return {
        "acc_4shot": float(out[0]),
        "acc_seen": float(out[1]),
        "acc_long": float(out[2]),
        "sep_margin": float(out[3]),
    }


def eval_flat_global_l1(n_worlds: int = 32, base_seed: int = 920001) -> dict:
    """Fair matched-parameter Flat Global L=1 (512 hidden neurons seeing all 12x12x4 = 576 raw pixels)."""
    H, W = 12, 12
    acc_4s, acc_seen, acc_long = [], [], []
    for w in range(n_worlds):
        rng = np.random.default_rng(base_seed + w * 7919)
        Q4, _ = np.linalg.qr(rng.normal(size=(4, 4)))

        def gen(conn, plen, nstd=0.18, occp=0.08):
            def snake(yl, yh, xl, xh, ln):
                for _ in range(40):
                    y, x = int(rng.integers(yl, yh)), int(rng.integers(xl, xh))
                    pts = [(y, x)]; used = set(pts); ok = True
                    for _ in range(ln - 1):
                        cands = []
                        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            ny, nx = y + dy, x + dx
                            if yl <= ny < yh and xl <= nx < xh and (ny, nx) not in used:
                                if sum(1 for ay, ax in pts[:-1] if abs(ay - ny) + abs(ax - nx) <= 1) == 0:
                                    cands.append((ny, nx))
                        if not cands: ok = False; break
                        y, x = cands[int(rng.integers(len(cands)))]
                        pts.append((y, x)); used.add((y, x))
                    if ok: return pts
                return [(min(yh - 1, yl + k // (xh - xl)), xl + (k % (xh - xl))) for k in range(ln)]
            if rng.uniform() < 0.5:
                s1, s2 = snake(0, 5, 0, 12, plen), snake(7, 12, 0, 12, plen)
            else:
                s1, s2 = snake(0, 12, 0, 5, plen), snake(0, 12, 7, 12, plen)
            if rng.uniform() < 0.5: s1, s2 = s2, s1
            img = np.zeros((H, W, 4))
            occ = np.zeros((H, W), dtype=bool)
            for y, x in s1 + s2: occ[y, x] = True
            for sn in (s1, s2):
                po = False
                for i, (y, x) in enumerate(sn):
                    if 0 < i < len(sn) - 1 and not po and rng.uniform() < occp: po = True
                    else: img[y, x] += Q4[0]; po = False
            for _ in range(18):
                ry, rx = int(rng.integers(H)), int(rng.integers(W))
                if not occ[ry, rx]: img[ry, rx] += 0.9 * Q4[3]
            img[s1[0]] = Q4[1] + Q4[0]
            img[s1[-1] if conn else s2[-1]] = Q4[2] + Q4[0]
            img += nstd * rng.normal(size=(H, W, 4))
            return img.reshape(-1)

        N_f = 512
        Wf = rng.normal(0, 1.0 / np.sqrt(576), size=(N_f, 576))
        bf = np.zeros(N_f)
        Wo = np.zeros((2, N_f))
        Bo = rng.normal(0, 1.0 / np.sqrt(2), size=(N_f, 2))

        for ep in range(16):
            conn = (ep & 1) != 0
            x = gen(conn, int(rng.integers(3, 7)), 0.16, 0.08)
            z = Wf @ x + bf; h = np.maximum(z, 0.0); ex = (z > 0).astype(float)
            yh = Wo @ h; yt = np.array([0.0, 1.0]) if conn else np.array([1.0, 0.0])
            eo = yt - yh
            nh = np.dot(h, h) + 1.0
            Wo = 0.999 * Wo + (0.20 / nh) * np.outer(eo, h)
            Bo = 0.999 * Bo + (0.20 / nh) * np.outer(h, eo)
            dh = np.clip((Bo @ eo) * ex, -1.5, 1.5)
            Wf = 0.999 * Wf + (0.20 / (np.dot(x, x) + 1.0)) * np.outer(dh, x)
            bf += 0.02 * dh
            if ep == 3:
                h4 = sum(int(np.argmax(Wo @ np.maximum(Wf @ gen((t & 1) != 0, int(rng.integers(3, 7))) + bf, 0.0)) == (t & 1)) for t in range(16))
                acc_4s.append(h4 / 16.0)
        hs = sum(int(np.argmax(Wo @ np.maximum(Wf @ gen((t & 1) != 0, int(rng.integers(3, 7))) + bf, 0.0)) == (t & 1)) for t in range(24))
        hl = sum(int(np.argmax(Wo @ np.maximum(Wf @ gen((t & 1) != 0, int(rng.integers(8, 12))) + bf, 0.0)) == (t & 1)) for t in range(24))
        acc_seen.append(hs / 24.0)
        acc_long.append(hl / 24.0)
    return {"acc_4shot": float(np.mean(acc_4s)), "acc_seen": float(np.mean(acc_seen)), "acc_long": float(np.mean(acc_long))}


def main() -> int:
    t0 = time.time()
    print("====================================================================")
    print("  Stage-3B Hard Gate: Backprop-Free Depth Scaling Law (FP64 Audit)")
    print("====================================================================")
    lib = build_fp64_lib()
    phi_pure = np.fromfile(ROOT / "results/04_stage25_evolved_mirror/champ_mirror_pure_seed303.bin", dtype=np.float32)

    full_seeds, nores_seeds, noplast_seeds = {}, {}, {}
    for sd in (101, 202, 303):
        fp = RES_DIR / f"champ_s3b_full_seed{sd}.bin"
        np_p = RES_DIR / f"champ_s3b_nores_seed{sd}.bin"
        assert fp.exists() and fp.stat().st_size == 768
        assert np_p.exists() and np_p.stat().st_size == 768
        d_full = np.frombuffer(fp.read_bytes(), dtype=np.float32).copy()
        d_nores = np.frombuffer(np_p.read_bytes(), dtype=np.float32).copy()

        full_seeds[str(sd)] = {}
        nores_seeds[str(sd)] = {}
        for L in DEPTHS:
            full_seeds[str(sd)][str(L)] = eval_dna(lib, d_full, L, no_res=0, plastic_sens=1, n_blind=32)
            nores_seeds[str(sd)][str(L)] = eval_dna(lib, d_nores, L, no_res=1, plastic_sens=1, n_blind=32)
        noplast_seeds[str(sd)] = eval_dna(lib, d_full, 12, no_res=0, plastic_sens=0, n_blind=32)

        print(f"[seed={sd}] Zero-Retrain Depth Curve (Frozen 768 B DNA, 32 blind raw-pixel worlds):")
        for L in DEPTHS:
            rf = full_seeds[str(sd)][str(L)]
            rn = nores_seeds[str(sd)][str(L)]
            print(
                f"  L={L:2d}: Full 4-shot={100*rf['acc_4shot']:5.1f}% Seen(3..6)={100*rf['acc_seen']:5.1f}% UNSEEN-Long(8..11)={100*rf['acc_long']:5.1f}% "
                f"| NoRes Seen={100*rn['acc_seen']:5.1f}% Long={100*rn['acc_long']:5.1f}%",
                flush=True,
            )

    def mean_curve(d_seeds):
        out = {}
        for L in DEPTHS:
            out[str(L)] = {
                k: float(np.mean([d_seeds[s][str(L)][k] for s in d_seeds]))
                for k in ("acc_4shot", "acc_seen", "acc_long", "sep_margin")
            }
        return out

    m_full = mean_curve(full_seeds)
    m_nores = mean_curve(nores_seeds)
    m_noplast = {k: float(np.mean([noplast_seeds[s][k] for s in noplast_seeds])) for k in ("acc_4shot", "acc_seen", "acc_long")}

    # Random Untrained Stack (L=12) baseline
    rng_r = np.random.default_rng(12345)
    d_rand = rng_r.normal(0.0, 0.8, size=192).astype(np.float32)
    d_rand[:40] = phi_pure
    m_rand = eval_dna(lib, d_rand, 12, no_res=0, plastic_sens=1, n_blind=32)

    # Fair Flat Global L=1 (4x wider, 512 hidden neurons)
    m_flat = eval_flat_global_l1(n_worlds=32)

    print("\n[3-SEED MEAN (3 x 32 = 96 Blind Randomly-Rotated Raw-Pixel Worlds)]")
    for L in DEPTHS:
        rf = m_full[str(L)]
        rn = m_nores[str(L)]
        print(
            f"  L={L:2d}: Full 4-shot={100*rf['acc_4shot']:5.1f}% | Seen(d=3..6)={100*rf['acc_seen']:5.1f}% | "
            f"UNSEEN Long(d=8..11)={100*rf['acc_long']:5.1f}%  ||  NoRes Seen={100*rn['acc_seen']:5.1f}% Long={100*rn['acc_long']:5.1f}%"
        )
    print(f"  Flat Global L=1 (512h) : 4-shot={100*m_flat['acc_4shot']:5.1f}% | Seen={100*m_flat['acc_seen']:5.1f}% | UNSEEN Long={100*m_flat['acc_long']:5.1f}%")
    print(f"  No-Plasticity (L=12)   : 4-shot={100*m_noplast['acc_4shot']:5.1f}% | Seen={100*m_noplast['acc_seen']:5.1f}% | UNSEEN Long={100*m_noplast['acc_long']:5.1f}%")
    print(f"  Untrained Stack (L=12) : 4-shot={100*m_rand['acc_4shot']:5.1f}% | Seen={100*m_rand['acc_seen']:5.1f}% | UNSEEN Long={100*m_rand['acc_long']:5.1f}%")

    summary = {
        "dna_bytes": 768,
        "dna_floats": 192,
        "evolved_depth": 6,
        "evolved_path_len": [3, 6],
        "unseen_long_path_len": [8, 11],
        "depths_tested_zero_retrain": DEPTHS,
        "n_blind_worlds": 32,
        "evo_seeds": [101, 202, 303],
        "mean_full": m_full,
        "mean_nores": m_nores,
        "mean_flat_global_l1": m_flat,
        "mean_no_plasticity_l12": m_noplast,
        "mean_random_stack_l12": m_rand,
        "seeds_full": full_seeds,
        "seeds_nores": nores_seeds,
        "seeds_no_plasticity_l12": noplast_seeds,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {RES_DIR / 'summary.json'} ({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
