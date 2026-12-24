"""StreamDNA v6.1 Radical Bitter-Lesson Driver: Evolves V_eta (168 B) from ZERO prior!"""
from __future__ import annotations
import argparse, ctypes, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
LPHI3_DIR = ROOT / "results" / "11_stage5_evolved_latent_wm"
DEEP4_DIR = ROOT / "results" / "12_autonomous_deep_thinking"
OUT_DIR = ROOT / "results" / "16_v61_evolved_vcell"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FLOATS = 256
N_POP = 48
N_WORLDS = 8


def compile_cuda() -> ctypes.CDLL:
    so = DEMO_DIR / "libevolve_vcell61.so"
    src = DEMO_DIR / "evolve_vcell.cu"
    hdr = DEMO_DIR / "vcell_sheet.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run(
            ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std=c++17", "--use_fast_math", "-arch=native",
             str(src), "-o", str(so)],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    lib.vcell61_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    return lib


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, gseed: int):
    pc = np.ascontiguousarray(pop, dtype=np.float32)
    n_pop = pc.shape[0]
    fits = np.zeros((n_pop, N_WORLDS), dtype=np.float32)
    mets = np.zeros((n_pop, N_WORLDS, 6), dtype=np.float32)
    lib.vcell61_gpu_eval(
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        fits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pop, N_WORLDS, ctypes.c_uint64(gseed),
    )
    return fits.mean(axis=1), mets.mean(axis=1)


def evolve_seed(lib: ctypes.CDLL, seed: int, gens: int) -> None:
    mu = np.zeros(N_FLOATS, dtype=np.float32)
    # [0..63] Conserved Stage-1 256 B L_phi3 (strictly frozen!)
    lphi3 = np.fromfile(LPHI3_DIR / f"champ_lphi3_256b_seed{seed}.bin", dtype=np.float32)
    # [64..207] Route-B 10-step sharpened 576 B F_theta
    rb = np.fromfile(DEEP4_DIR / f"champ_deep4_route_b_seed{seed}.bin", dtype=np.float32)
    mu[:64] = lphi3
    mu[64:208] = rb[64:208]
    # [208..249] V_eta starts at EXACT ZERO (mu = 0.0 -> ZERO human formula prior!)
    mu[250] = rb[208]  # flow_lr
    mu[251] = rb[209]  # val_lr
    mu[254] = rb[220]  # gain_sens
    mu[255] = rb[221]  # gain_hid

    rng = np.random.default_rng(seed + 6161)
    sigma = np.zeros(N_FLOATS, dtype=np.float32)
    sigma[:64] = 0.0         # STRICTLY frozen L_phi3!
    sigma[64:208] = 0.025    # gentle co-adaptation around sharp F_theta
    sigma[208:250] = 0.45    # evolve V_eta completely from scratch (mu = 0.0)!
    sigma[250:] = 0.15

    vel = np.zeros(N_FLOATS, dtype=np.float32)
    best_mu, best_fit = mu.copy(), -1e9
    t0 = time.time()

    print(f"\n================ v6.1 EVOLVED V_eta (1 KB, ZERO FORMULA) SEED {seed} (gens={gens}) ================", flush=True)
    for g in range(gens):
        half = N_POP // 2
        eps = rng.standard_normal((half, N_FLOATS)).astype(np.float32)
        eps[:, :64] = 0.0
        pop = np.zeros((N_POP, N_FLOATS), dtype=np.float32)
        pop[0::2] = mu + eps * sigma
        pop[1::2] = mu - eps * sigma
        pop[0] = mu

        fits, mets = eval_pop(lib, pop, (seed * 6_100_007 + g * 9176 + 61) & 0xFFFFFFFFFFFFFFFF)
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
        lr = 0.22 * (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        vel = 0.78 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > 0.30: vel *= (0.30 / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        sigma[64:] = sigma[64:] * np.exp(np.clip(0.05 * (grad_sig[64:] / (float(np.linalg.norm(grad_sig[64:])) + 1e-8)), -0.15, 0.15))
        sigma[64:208] = np.clip(sigma[64:208], 0.01, 0.06)
        sigma[208:250] = np.clip(sigma[208:250], 0.06, 0.65)
        sigma[250:] = np.clip(sigma[250:], 0.03, 0.30)

        if g % 5 == 0 or g == gens - 1:
            m = mets[bi]
            print(
                f"  [V_eta S{seed} g={g:02d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"R8={m[0]:+.3f} | Pass(H7K16/H9K48)={100*m[1]:3.0f}%/{100*m[2]:3.0f}% | "
                f"Clf={100*m[4]:2.0f}% TO={100*m[5]:2.0f}% Prog={100*m[3]:3.0f}%",
                flush=True,
            )

    chk = np.stack([mu, best_mu], axis=0)
    fc, mc = eval_pop(lib, chk, seed * 616161 + 61)
    wi = 0 if fc[0] >= fc[1] else 1
    m = mc[wi]
    print(
        f"  [DONE V_eta S{seed}] fresh={fc[wi]:.2f} | R8={m[0]:+.3f} | "
        f"Pass(H7K16/H9K48)={100*m[1]:.0f}%/{100*m[2]:.0f}% | Clf={100*m[4]:.0f}% TO={100*m[5]:.0f}%",
        flush=True,
    )
    out = OUT_DIR / f"champ_v61_vcell_1kb_seed{seed}.bin"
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
