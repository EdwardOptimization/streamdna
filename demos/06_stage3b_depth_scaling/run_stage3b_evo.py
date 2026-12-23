#!/usr/bin/env python3
"""2-Stage Phylogenetic PGPE Evolution for Stage-3B Backprop-Free Depth Scaling Law (640 B DNA).

Evolves ONE universal 640 B (160-float) StreamBlock2D DNA ONLY at depth L = 6 on short/medium
noisy occluded paths (d = 3..6) in randomly orthogonally rotated 4D raw-pixel worlds (ZERO fixed colors,
ZERO hand-crafted V1 edge filters, ZERO sign priors!):
  - Gen 0: 16,384 symmetric zero-mean Cambrian founder screen (conserving naturally-evolved 160 B L_phi [0..39])
  - Stage 1 (gens 1..s1_gens): Conserve L_phi [0..39] while evolving 120 unlabeled StreamBlock2D floats [40..159]
  - Stage 2 (gens s1_gens+1..total_gens): Unfreeze ALL 160 floats (640 B) for joint phylogenetic co-adaptation!

After evolution, the 640 B DNA is FROZEN completely (ZERO retraining!) and audited across L = 1, 2, 4, 6, 8, 12
on BOTH seen lengths (d = 3..6) AND UNSEEN longer paths (d = 8..11)!
Both `full` (residual cortical sheet) and `nores` (gamma_res = 0 ablation) use the EXACT same protocol & budget.
"""
import ctypes
import math
import os
import sys
import time
import numpy as np

D = 192
PHI_SLICE = slice(0, 40)


def main():
    if len(sys.argv) < 4:
        print("Usage: run_stage3b_evo.py <full|nores> <seed> <total_gens> [lib_path] [phi_path] [out_dir]")
        sys.exit(1)

    mode = sys.argv[1]
    seed = int(sys.argv[2])
    total_gens = int(sys.argv[3])
    lib_path = sys.argv[4] if len(sys.argv) > 4 else "./libstage3b_cuda.so"
    phi_path = sys.argv[5] if len(sys.argv) > 5 else "results/04_stage25_evolved_mirror/champ_mirror_pure_seed303.bin"
    out_dir = sys.argv[6] if len(sys.argv) > 6 else "."

    assert mode in ("full", "nores")
    no_res = 1 if mode == "nores" else 0
    depth_L = 6  # Evolve ONLY at L = 6 on d = 3..6 -> zero-retrain test across L = 1, 2, 4, 6, 8, 12 & d = 8..11!
    s1_gens = int(total_gens * 0.70)

    lib = ctypes.CDLL(lib_path)
    lib.eval_stage3b_cuda.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]

    phi_init = np.fromfile(phi_path, dtype=np.float32)
    assert phi_init.size == 40

    rng = np.random.default_rng(seed * 10007 + (555 if no_res else 0))
    t0 = time.time()

    def eval_pop(pop_arr, base_seed, nw):
        pop_f32 = np.ascontiguousarray(pop_arr, dtype=np.float32)
        out = np.zeros(pop_f32.shape[0], dtype=np.float64)
        for i in range(0, pop_f32.shape[0], 512):
            sub = np.ascontiguousarray(pop_f32[i:i + 512])
            so = np.zeros(sub.shape[0], dtype=np.float64)
            lib.eval_stage3b_cuda(
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sub.shape[0], ctypes.c_uint64(base_seed),
                nw, depth_L, no_res, so.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            out[i:i + 512] = so
        return out

    # Gen 0: 32,768-genome 2-tier symmetric zero-mean Cambrian screen (ZERO sign priors!)
    n_pool = 32768
    pool = rng.normal(0.0, 1.0, size=(n_pool, D)).astype(np.float32)
    pool[:, 45:181] *= 0.65  # symmetric zero-mean hidden init
    pool[:, PHI_SLICE] = phi_init[None, :]
    f1 = eval_pop(pool, 510009 + seed * 313, 3)
    t128 = np.argsort(f1)[::-1][:128]
    f2 = eval_pop(pool[t128], 610011 + seed * 313, 12)
    founder = pool[t128[int(np.argmax(f2))]]
    mu = np.clip(founder.astype(np.float64), -3.0, 3.0)
    mu[PHI_SLICE] = phi_init.astype(np.float64)
    print(
        f"  [RTX5090 S3B-{mode} s={seed}] Gen-0 Cambrian Founder ({n_pool} draws, {time.time()-t0:.1f}s): "
        f"val12={np.max(f2):+6.3f} | g_res={0.5+0.5*math.tanh(mu[42]):.2f} nbr_mix={0.5+0.5*math.tanh(mu[44]):.2f}",
        flush=True,
    )

    sigma = np.full(D, 0.30, dtype=np.float64)
    sigma[PHI_SLICE] = 0.0
    m_adam = np.zeros(D, dtype=np.float64)
    v_adam = np.zeros(D, dtype=np.float64)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    pop_half = 64
    pop_n = pop_half * 2
    n_worlds = 8
    val_seed = 7877771 + seed * 131

    # Textbook top-25% elite logarithmic selection weights
    n_elite = pop_n // 4
    raw_u = np.array([math.log(n_elite + 0.5) - math.log(k + 1.0) for k in range(n_elite)] + [0.0] * (pop_n - n_elite))
    raw_u /= np.sum(raw_u)

    best_val = float(eval_pop(mu[None, :], val_seed, 16)[0])
    best_dna = mu.copy()

    for gen in range(1, total_gens + 1):
        if gen == s1_gens + 1:
            sigma[PHI_SLICE] = 0.04
            sigma = np.clip(sigma, 0.03, 0.20)
            m_adam[:] = 0.0
            v_adam[:] = 0.0
            print(f"  [S3B-{mode} s={seed}] === Stage-2 Joint Unfreeze (all 192 floats = 768 B) at gen {gen} ===", flush=True)

        if gen <= s1_gens:
            frac = (gen - 1) / max(1, s1_gens - 1)
            lr_mu = 0.11 * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            lr_sig = 0.04
            active_mask = np.ones(D, dtype=np.float64)
            active_mask[PHI_SLICE] = 0.0
        else:
            frac = (gen - s1_gens - 1) / max(1, total_gens - s1_gens - 1)
            lr_mu = 0.035 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            lr_sig = 0.02
            active_mask = np.ones(D, dtype=np.float64)

        eps_mat = rng.normal(0.0, 1.0, size=(pop_half, D)) * (sigma * active_mask)
        pop = np.vstack([mu + eps_mat, mu - eps_mat])
        deltas = np.vstack([eps_mat, -eps_mat])
        gen_seed = 1200003 + gen * 104729 + seed * 997
        fits = eval_pop(pop, gen_seed, n_worlds)

        desc = np.argsort(fits)[::-1]
        weights = np.zeros(pop_n, dtype=np.float64)
        weights[desc] = raw_u

        safe_sig = np.where(sigma > 1e-6, sigma, 1.0)
        g_mu = np.sum(weights[:, None] * deltas, axis=0) / (safe_sig * safe_sig) * active_mask

        m_adam = beta1 * m_adam + (1.0 - beta1) * g_mu
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g_mu * g_mu)
        t_step = gen if gen <= s1_gens else (gen - s1_gens)
        mu += lr_mu * ((m_adam / (1.0 - beta1 ** t_step)) / (np.sqrt(v_adam / (1.0 - beta2 ** t_step)) + eps)) * active_mask
        mu = np.clip(mu, -3.2, 3.2)

        g_sig = np.sum(weights[:, None] * ((deltas * deltas) / (safe_sig * safe_sig) - 1.0), axis=0) * active_mask
        sigma = sigma * np.exp(np.clip(lr_sig * g_sig, -0.15, 0.15))
        if gen <= s1_gens:
            sigma = np.clip(sigma, 0.04, 0.55)
            sigma[PHI_SLICE] = 0.0
        else:
            sigma = np.clip(sigma, 0.02, 0.22)
            sigma[PHI_SLICE] = np.clip(sigma[PHI_SLICE], 0.01, 0.07)

        if gen in (1, 20, 40, 80, 120, 160, 200, s1_gens, 270, total_gens):
            ti = int(np.argmax(fits))
            vf = eval_pop(np.vstack([mu, pop[ti]]), val_seed, 16)
            if vf[0] > best_val:
                best_val = float(vf[0])
                best_dna = mu.copy()
            if vf[1] > best_val:
                best_val = float(vf[1])
                best_dna = pop[ti].copy()
            d_phi = float(np.linalg.norm(best_dna[PHI_SLICE] - phi_init))
            print(
                f"  [RTX5090 S3B-{mode} s={seed}] gen {gen:3d}/{total_gens} | "
                f"mean={np.mean(fits):+6.3f} max={np.max(fits):+6.3f} | "
                f"val_mu={vf[0]:+6.3f} best_val={best_val:+6.3f} d_phi={d_phi:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    out_path = os.path.join(out_dir, f"champ_s3b_{mode}_seed{seed}.bin")
    best_dna.astype(np.float32).tofile(out_path)
    print(f"  [DONE S3B-{mode} s={seed}] Saved {out_path} (768 B) | best_val={best_val:+6.3f} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
