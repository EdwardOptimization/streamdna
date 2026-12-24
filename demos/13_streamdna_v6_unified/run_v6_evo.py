"""#3 Single-Cortex Grand Unification (StreamDNA v6.0, 1,024 B = 1.0 KB) Staged B->A Driver.

Initializes:
  - [0..63]   STRICTLY FROZEN conserved Stage-1 256 B Homeostatic NMDA L_phi3
  - [64..207] Route-B 10-step sharpened 576 B F_theta (10s R^2 = +0.933..+0.943)
  - [208..237] Warm-started from v5.0 cortical morphogen scalars (zero bias re-search!)
  - [238..255] Neutral anytime thinking scalars (ZERO urgency, ZERO v_lat, ZERO maxp_w!)
and aligns ALL 5 pillars + K=16/48 Anytime 3-Knot S-Curve Dreaming via PGPE!
"""
from __future__ import annotations
import argparse, ctypes, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
LPHI3_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"
DEEP4_DIR = ROOT / "results" / "12_autonomous_deep_thinking"
V5_DIR = ROOT / "results" / "10_streamdna_v5_zero_crutch"
OUT_DIR = ROOT / "results" / "13_streamdna_v6_unified"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FLOATS = 256
N_POP = 48
N_WORLDS = 8


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_v6.so"
    src = DEMO_DIR / "evolve_v6.cu"
    hdr = ROOT / "core" / "streamdna_v6.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run(
            ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
             str(src), "-o", str(so)],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    lib.sdv6_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gseed: int):
    pc = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pc.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 12), dtype=np.float32)
    lib.sdv6_gpu_eval(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gseed),
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def init_genome(seed: int) -> np.ndarray:
    mu = np.zeros(N_FLOATS, dtype=np.float32)
    # [0..63] Conserved Stage-1 256 B L_phi3 (strictly frozen!)
    lphi3 = np.fromfile(LPHI3_DIR / f"champ_lphi3_256b_seed{seed}.bin", dtype=np.float32)
    # [64..207] Route-B 10-step sharpened F_theta
    rb = np.fromfile(DEEP4_DIR / f"champ_deep4_route_b_seed{seed}.bin", dtype=np.float32)
    mu[:64] = lphi3
    mu[64:208] = rb[64:208]
    # [208..235] Transfer v5.0 cortical morphogen/WM/OOD scalars if available (fast clean warm-start!)
    v5_path = V5_DIR / f"champ_streamdna_v5_384b_seed{seed}.bin"
    if v5_path.exists():
        v5 = np.fromfile(v5_path, dtype=np.float32)
        mu[208:222] = v5[56:70]   # 7 depth-morphogen pairs
        mu[222:230] = v5[70:78]   # L3 temporal morphogen + pres_eps
        mu[230:233] = v5[78:81]   # ood_bias, ood_slope, pv_floor
        mu[233:236] = v5[90:93]   # loop_gain, l3_pv_rel, l3_hom_g
    # [238..250] Transfer Route-B flow_lr/val_lr/gains + neutral anytime thinking scalars
    mu[238] = rb[208]  # flow_lr
    mu[239] = rb[209]  # val_lr
    mu[240] = 0.6      # dream_gamma ~ 0.96
    mu[241] = 0.3      # dream_prog_w
    mu[242] = 0.0      # dream_pain_w (balanced, NO double-penalty maxp_w!)
    mu[243] = 0.4      # dream_pain_exp ~ 2.4
    mu[244] = 0.4      # dream_term_w
    mu[248] = rb[220]  # gain_sens
    mu[249] = rb[221]  # gain_hid
    return mu


def evolve_seed(lib: ctypes.CDLL, seed: int, gens: int) -> None:
    mu = init_genome(seed)
    rng = np.random.default_rng(seed + 6060)
    sigma = np.full(N_FLOATS, 0.25, dtype=np.float32)
    sigma[:64] = 0.0        # STRICTLY freeze conserved L_phi3!
    sigma[64:208] = 0.045   # gentle fine-tuning around Route-B sharp F_theta
    sigma[208:238] = 0.18   # adapt cortical morphogens to L_phi3 homeostatic damping
    sigma[238:] = 0.32      # optimize pure anytime thinking scalars!

    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    t0 = time.time()

    print(f"\n================ StreamDNA v6.0 (1 KB Unified) SEED {seed} (gens={gens}) ================", flush=True)
    for g in range(gens):
        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        eps[:, :64] = 0.0
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        fits, mets = eval_pop(lib, pop, (seed * 4_000_037 + g * 9176 + 606) & 0xFFFFFFFFFFFFFFFF)
        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi]); best_mu = pop[bi].copy()

        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, N_POP, dtype=np.float32)
        r_pos, r_neg = ranks[0::2], ranks[1::2]
        grad_mu = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)
        grad_mu[:64] = 0.0; grad_sig[:64] = 0.0

        prog = g / float(gens)
        lr = 0.14 * (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        vel = 0.75 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > 0.22: vel *= (0.22 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        sigma[64:] = sigma[64:] * np.exp(np.clip(0.04 * (grad_sig[64:] / (float(np.linalg.norm(grad_sig[64:])) + 1e-8)), -0.15, 0.15))
        sigma[64:208] = np.clip(sigma[64:208], 0.015, 0.09)
        sigma[208:238] = np.clip(sigma[208:238], 0.04, 0.35)
        sigma[238:] = np.clip(sigma[238:], 0.05, 0.45)

        if g % 5 == 0 or g == gens - 1:
            m = mets[bi]
            print(
                f"  [v6 S{seed} g={g:02d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"Vis={100*m[0]:3.0f}/{100*m[1]:3.0f}/{100*m[2]:3.0f}% R2={m[3]:+.2f} | "
                f"Voi={100*m[4]:3.0f}% Rd={100*m[5]:3.0f}% OOD={100*m[6]:3.0f}% WM={100*m[7]:3.0f}% | "
                f"R7={m[8]:+.2f} K16/48={100*m[9]:3.0f}/{100*m[10]:3.0f}% Clf={100*m[11]:2.0f}%",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 999991 + 606)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    print(
        f"  [DONE v6 S{seed}] fresh={fc[wi]:.2f} | Vis={100*m[0]:.0f}/{100*m[1]:.0f}/{100*m[2]:.0f}% "
        f"Voi={100*m[4]:.0f}% Rd={100*m[5]:.0f}% OOD={100*m[6]:.0f}% WM={100*m[7]:.0f}% | "
        f"R7={m[8]:+.2f} K16/48={100*m[9]:.0f}/{100*m[10]:.0f}% Clf={100*m[11]:.0f}%",
        flush=True,
    )
    out = OUT_DIR / f"champ_streamdna_v6_1kb_seed{seed}.bin"
    chk[wi].astype(np.float32).tofile(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--gens", type=int, default=35)
    args = ap.parse_args()
    lib = compile_cuda()
    for sd in args.seeds:
        evolve_seed(lib, sd, args.gens)


if __name__ == "__main__":
    main()
