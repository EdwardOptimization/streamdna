"""StreamDNA v7.1 Gate-2 GPU Evolution (2,560 B FROZEN DNA, ZERO CEM, ZERO V_eta!).
Supports BOTH Pure Route A (`--gens 600`) AND Demo-11 Verified Staged Route B -> A (`--staged-b2a --init-prefix ...`)!
"""
from __future__ import annotations
import argparse, ctypes, json, math, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES  = ROOT / "results" / "20_streamdna_v7_gate2"
DNA_DIM = 640


def build_gpu_lib() -> ctypes.CDLL:
    so  = HERE / "libevolve_v7_gate2_gpu.so"
    src = HERE / "evolve_v7_gate2.cu"
    hdr = ROOT / "core" / "streamdna_v7.hpp"
    if not so.exists() or so.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run([
            "nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-std", "c++17",
            "--use_fast_math", "-arch", "native", str(src), "-o", str(so),
        ], check=True)
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v7_gate2_gpu_eval.argtypes = [fp, fp, fp, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    return lib


def evolve_seed(lib: ctypes.CDLL, seed: int, gens: int, pop_size: int, n_worlds: int,
                init_path: Path | None = None, staged_b2a: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    if init_path is not None and init_path.exists():
        mu = np.fromfile(init_path, dtype=np.float32).astype(np.float64).copy()
        assert mu.shape == (DNA_DIM,)
        tag = f"STAGED B->A ({init_path.name})"
    else:
        mu = np.zeros(DNA_DIM, dtype=np.float64)
        tag = "ZERO-PRIOR PURE A"

    if staged_b2a:
        # Exact Demo 11 Arm 4 protocol: conserve L_phi [312:532], adapt C_theta [0:312], aggressive G_omega [532:630]!
        sigma = np.full(DNA_DIM, 0.12, dtype=np.float64)
        sigma[312:532] = 0.035  # keep Route-B L_phi steady
        sigma[532:630] = 0.24   # let G_omega adapt rapidly to true non-diff closed-loop canyon survival!
        sigma[630:]    = 0.0
        lr_base, vel_cap = 0.14, 0.22
    else:
        sigma = np.full(DNA_DIM, 0.45, dtype=np.float64)
        sigma[630:] = 0.0
        lr_base, vel_cap = 0.35, 0.55

    vel = np.zeros(DNA_DIM, dtype=np.float64)
    n_pairs = pop_size // 2
    pop = np.zeros((pop_size, DNA_DIM), dtype=np.float32)
    fit_raw = np.zeros(pop_size * n_worlds, dtype=np.float32)
    met_raw = np.zeros((pop_size * n_worlds, 6), dtype=np.float32)
    fp = ctypes.POINTER(ctypes.c_float)

    best_dna = mu.astype(np.float32).copy()
    best_fit = -1e9
    t0 = time.time()
    print(f"\n================ StreamDNA v7.1 GATE-2 GPU ({tag}) SEED {seed} (gens={gens}, pop={pop_size}, worlds={n_worlds}) ================", flush=True)

    for g in range(gens):
        eps = rng.standard_normal((n_pairs, DNA_DIM))
        for i in range(n_pairs):
            if 2 * i + 1 < pop_size:
                pop[2 * i]     = (mu + sigma * eps[i]).astype(np.float32)
                pop[2 * i + 1] = (mu - sigma * eps[i]).astype(np.float32)
        pop[0] = mu.astype(np.float32)

        lib.v7_gate2_gpu_eval(
            pop.ctypes.data_as(fp), fit_raw.ctypes.data_as(fp), met_raw.ctypes.data_as(fp),
            pop_size, n_worlds, int(seed * 1000003 + g * 9176 + 13),
        )
        fits = fit_raw.reshape(pop_size, n_worlds).mean(axis=1)
        mets = met_raw.reshape(pop_size, n_worlds, 6).mean(axis=1)

        bi = int(np.argmax(fits))
        if float(fits[bi]) > best_fit:
            best_fit = float(fits[bi])
            best_dna = pop[bi].copy()

        # Rank-normalized antithetic PGPE (exact Demo 11 / Gate-1 rule!)
        ranks = np.empty_like(fits)
        ranks[np.argsort(fits)] = np.linspace(-0.5, 0.5, pop_size, dtype=np.float32)
        r_pos, r_neg = ranks[0::2][:n_pairs], ranks[1::2][:n_pairs]
        grad_mu  = ((r_pos - r_neg)[:, None] * eps * sigma[None, :]).mean(axis=0)
        grad_sig = (0.5 * (r_pos + r_neg)[:, None] * (eps * eps - 1.0) * sigma[None, :]).mean(axis=0)
        if staged_b2a:
            grad_mu[312:532] *= 0.25  # L_phi conservation during closed-loop survival fine-tuning!

        prog = g / float(max(1, gens))
        lr = lr_base * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        vel = 0.78 * vel + lr * (grad_mu / (float(np.linalg.norm(grad_mu)) + 1e-8))
        vn = float(np.linalg.norm(vel))
        if vn > vel_cap:
            vel *= (vel_cap / vn)
        mu = np.clip(mu + vel, -6.0, 6.0)
        mu[630:] = 0.0

        sigma = sigma * np.exp(np.clip(0.05 * (grad_sig / (float(np.linalg.norm(grad_sig)) + 1e-8)), -0.15, 0.15))
        if staged_b2a:
            sigma[0:312]   = np.clip(sigma[0:312],   0.03, 0.22)
            sigma[312:532] = np.clip(sigma[312:532], 0.01, 0.07)
            sigma[532:630] = np.clip(sigma[532:630], 0.05, 0.40)
        else:
            sigma[:630] = np.clip(sigma[:630], 0.06, 0.70)
        sigma[630:] = 0.0

        if g % 20 == 0 or g == gens - 1:
            m = mets[bi]
            print(
                f"  [G2-GPU S{seed} g={g:03d} {time.time()-t0:5.1f}s] fit={fits[bi]:6.2f} (ctr={fits[0]:6.2f}) | "
                f"PassLo={100*m[0]:4.0f}% PassHi={100*m[1]:4.0f}% Prog={100*m[2]:4.0f}% Clf={100*m[3]:4.0f}% TO={100*m[4]:4.0f}% | Act={100*m[5]:4.0f}%",
                flush=True,
            )

    cands = np.stack([best_dna, mu.astype(np.float32)], axis=0)
    f_ev = np.zeros(2 * 16, dtype=np.float32)
    m_ev = np.zeros((2 * 16, 6), dtype=np.float32)
    lib.v7_gate2_gpu_eval(cands.ctypes.data_as(fp), f_ev.ctypes.data_as(fp), m_ev.ctypes.data_as(fp),
                          2, 16, int(seed * 777777 + 99999))
    f2 = f_ev.reshape(2, 16).mean(axis=1)
    m2 = m_ev.reshape(2, 16, 6).mean(axis=1)
    wi = int(np.argmax(f2))
    winner = cands[wi].copy()
    RES.mkdir(parents=True, exist_ok=True)
    out_bin = RES / f"champ_streamdna_v71_gate2_2560b_seed{seed}.bin"
    winner.tofile(out_bin)
    wm = m2[wi]
    print(
        f"  [SAVED G2 S{seed}] {out_bin.name} ({out_bin.stat().st_size} B) | fresh={f2[wi]:.2f} | "
        f"PassLo={100*wm[0]:.0f}% PassHi={100*wm[1]:.0f}% Prog={100*wm[2]:.0f}% Clf={100*wm[3]:.0f}% Act={100*wm[5]:.0f}%",
        flush=True,
    )
    return {"seed": seed, "fresh_fit": float(f2[wi]), "metrics": [float(x) for x in wm]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--pop", type=int, default=512)
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--staged-b2a", action="store_true")
    ap.add_argument("--init-prefix", type=str, default="champ_streamdna_v71_gate2_routeB_2560b_seed")
    args = ap.parse_args()
    lib = build_gpu_lib()
    summary = []
    for s in args.seeds:
        ip = (RES / f"{args.init_prefix}{s}.bin") if args.staged_b2a else None
        summary.append(evolve_seed(lib, s, args.gens, args.pop, args.worlds, init_path=ip, staged_b2a=args.staged_b2a))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "evo_v71_gate2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
