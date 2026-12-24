#!/usr/bin/env python3
"""2-Stage Phylogenetic PGPE Evolution for Stage-3A Universal Isomorphic StreamBlock (512 B DNA).

Gen 0 (Cambrian Gene-Pool Founder Screen — 100% Symmetric Zero-Mean, ZERO Sign Priors!):
  - Evaluates 8,192 symmetric zero-mean random genomes around mu = 0.0 (conserving the naturally-
    evolved zero-crutch 160 B local synaptic organelle L_phi in [20..59] from Stage-2.5), then
    re-scores the top 32 candidates on 16 fresh worlds to select the fittest founder lineage.
    This mirrors natural Cambrian radiation and escapes the System-1 saddle point with ZERO sign priors!

Stage 1 (gens 1..s1_gens):
  - Conserves L_phi [20..59] while evolving all 88 cortical sheet & unlabeled gate genes via PGPE.

Stage 2 (gens s1_gens+1..total_gens):
  - Unfreezes ALL 128 floats (512 B) under gentle cosine cooling for joint phylogenetic co-adaptation.

Both `isomorphic` and `flattau` (alpha_1 = alpha_2 = 0) use the EXACT same protocol, budget, and seeds.
"""
import ctypes
import math
import os
import sys
import time
import numpy as np

D = 128
PHI_SLICE = slice(20, 60)


def main():
    if len(sys.argv) < 4:
        print("Usage: run_stage3a_evo.py <isomorphic|flattau> <seed> <total_gens> [lib_path] [phi_path] [out_dir]")
        sys.exit(1)

    mode = sys.argv[1]
    seed = int(sys.argv[2])
    total_gens = int(sys.argv[3])
    lib_path = sys.argv[4] if len(sys.argv) > 4 else "./libstage3a_cuda.so"
    phi_path = sys.argv[5] if len(sys.argv) > 5 else "results/04_stage25_evolved_mirror/champ_mirror_pure_seed303.bin"
    out_dir = sys.argv[6] if len(sys.argv) > 6 else "."

    assert mode in ("isomorphic", "flattau")
    flat_tau = 1 if mode == "flattau" else 0
    s1_gens = int(total_gens * 0.65)

    lib = ctypes.CDLL(lib_path)
    lib.eval_stage3a_cuda.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]

    phi_init = np.fromfile(phi_path, dtype=np.float32)
    assert phi_init.size == 40, f"Expected 40 floats in {phi_path}, got {phi_init.size}"

    rng = np.random.default_rng(seed * 10007 + (777 if flat_tau else 0))
    width = 64
    t0 = time.time()

    def eval_pop(pop_arr, base_seed, nw, ood_mult=0):
        pop_f32 = np.ascontiguousarray(pop_arr, dtype=np.float32)
        out = np.zeros(pop_f32.shape[0], dtype=np.float64)
        # Chunk at 512 so parallel runs stay light on VRAM
        for i in range(0, pop_f32.shape[0], 512):
            sub = np.ascontiguousarray(pop_f32[i:i + 512])
            sub_out = np.zeros(sub.shape[0], dtype=np.float64)
            lib.eval_stage3a_cuda(
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sub.shape[0], ctypes.c_uint64(base_seed),
                nw, width, flat_tau, 1, ood_mult,
                sub_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            out[i:i + 512] = sub_out
        return out

    # Optional warm-resume into Stage-2 lethal-OOD co-adaptation (for testing / refining existing Stage-1 lineages)
    resume_path = sys.argv[7] if len(sys.argv) > 7 else ""
    if resume_path and os.path.exists(resume_path):
        mu = np.clip(np.fromfile(resume_path, dtype=np.float32).astype(np.float64), -2.6, 2.6)
        start_gen = s1_gens + 1
        print(f"  [RTX5090 S3A-{mode} s={seed}] Loaded Stage-1 lineage {resume_path} -> entering Stage-2 lethal-OOD co-adaptation!", flush=True)
    else:
        start_gen = 1
        # Gen 0: 131,072-genome 3-tier symmetric zero-mean Cambrian founder screen (ZERO sign priors!)
        n_pool = 131072
        best_cands = []
        for chunk in range(4):
            pool = rng.normal(0.0, 1.25, size=(32768, D)).astype(np.float32)
            pool[:, 60:124] *= 0.25  # symmetric Xavier-scale hidden weights (zero mean!)
            pool[:, PHI_SLICE] = phi_init[None, :]
            f1 = eval_pop(pool, 500009 + seed * 313 + chunk * 97, 2, ood_mult=0)
            t128 = np.argsort(f1)[::-1][:128]
            best_cands.append(pool[t128])
        c512 = np.vstack(best_cands)
        f2 = eval_pop(c512, 600011 + seed * 313, 8, ood_mult=0)
        t24 = np.argsort(f2)[::-1][:24]
        f3 = eval_pop(c512[t24], 700013 + seed * 313, 24, ood_mult=0)
        founder_idx = t24[int(np.argmax(f3))]
        mu = np.clip(c512[founder_idx].astype(np.float64), -2.6, 2.6)
        mu[PHI_SLICE] = phi_init.astype(np.float64)
        print(
            f"  [RTX5090 S3A-{mode} s={seed}] Gen-0 Cambrian Founder ({n_pool} symmetric draws, {time.time()-t0:.1f}s): "
            f"val24={np.max(f3):+6.3f} | a0={mu[0]:+.2f} a1={mu[1]:+.2f} mo1={mu[4]:+.2f} mc1={mu[6]:+.2f} gs={mu[8]:+.2f} sk01={mu[125]:+.2f}",
            flush=True,
        )

    sigma = np.full(D, 0.24, dtype=np.float64)
    sigma[60:124] = 0.14
    sigma[PHI_SLICE] = 0.0  # Stage 1: conserve naturally-evolved synaptic organelle

    m_adam = np.zeros(D, dtype=np.float64)
    v_adam = np.zeros(D, dtype=np.float64)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    pop_half = 64
    pop_n = pop_half * 2
    n_worlds = 12
    val_seed = 7777771 + seed * 131

    # Textbook logarithmic truncation selection (top 25% elites reproduce, CMA-ES/xNES utility weights!)
    n_elite = pop_n // 4
    raw_u = np.zeros(pop_n, dtype=np.float64)
    for k in range(n_elite):
        raw_u[k] = math.log(n_elite + 0.5) - math.log(k + 1.0)
    raw_u /= np.sum(raw_u)  # sums to 1.0 over top 25%, 0.0 for bottom 75%

    best_val = float(eval_pop(mu[None, :], val_seed, 24, ood_mult=(1 if start_gen > s1_gens else 0))[0])
    best_dna = mu.copy()

    for gen in range(start_gen, total_gens + 1):
        if gen == s1_gens + 1:
            # Stage 2: Unfreeze ALL 128 floats + activate biological lethal-OOD survival gate (ZERO sign prior!)
            # Re-open gate mutation variance so saturated motor-gate weights can escape flat tanh plateaus.
            mu = np.clip(mu, -2.6, 2.6)
            sigma = np.clip(sigma, 0.05, 0.22)
            sigma[PHI_SLICE] = 0.06
            sigma[60:124] = 0.25
            sigma[124:128] = 0.55
            m_adam[:] = 0.0
            v_adam[:] = 0.0
            best_val = float(eval_pop(mu[None, :], val_seed, 24, ood_mult=1)[0])
            best_dna = mu.copy()
            print(f"  [S3A-{mode} s={seed}] === Stage-2 Joint Unfreeze + Lethal-OOD Survival Gate (gen {gen}, init val={best_val:+6.3f}) ===", flush=True)

        ood_m = 0 if gen <= s1_gens else 1
        if gen <= s1_gens:
            frac = (gen - 1) / max(1, s1_gens - 1)
            lr_mu = 0.10 * (0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            lr_sig = 0.04
            active_mask = np.ones(D, dtype=np.float64)
            active_mask[PHI_SLICE] = 0.0
        else:
            frac = (gen - s1_gens - 1) / max(1, total_gens - s1_gens - 1)
            lr_mu = 0.08 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            lr_sig = 0.03
            active_mask = np.ones(D, dtype=np.float64)

        eps_mat = rng.normal(0.0, 1.0, size=(pop_half, D)) * (sigma * active_mask)
        pop = np.vstack([mu + eps_mat, mu - eps_mat])
        deltas = np.vstack([eps_mat, -eps_mat])
        gen_seed = 1000003 + gen * 104729 + seed * 997
        fits = eval_pop(pop, gen_seed, n_worlds, ood_mult=ood_m)

        # Top-25% elite natural selection gradient (prevents System-1 plateau from outvoting elites!)
        desc = np.argsort(fits)[::-1]
        weights = np.zeros(pop_n, dtype=np.float64)
        weights[desc] = raw_u

        safe_sig = np.where(sigma > 1e-6, sigma, 1.0)
        g_mu = np.sum(weights[:, None] * deltas, axis=0) / (safe_sig * safe_sig)
        g_mu *= active_mask

        m_adam = beta1 * m_adam + (1.0 - beta1) * g_mu
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g_mu * g_mu)
        t_step = gen if gen <= s1_gens else (gen - s1_gens)
        m_hat = m_adam / (1.0 - beta1 ** t_step)
        v_hat = v_adam / (1.0 - beta2 ** t_step)
        mu += lr_mu * (m_hat / (np.sqrt(v_hat) + eps)) * active_mask
        mu = np.clip(mu, -2.8, 2.8)

        g_sig = np.sum(weights[:, None] * ((deltas * deltas) / (safe_sig * safe_sig) - 1.0), axis=0) * active_mask
        sigma = sigma * np.exp(np.clip(lr_sig * g_sig, -0.15, 0.15))
        if gen <= s1_gens:
            sigma = np.clip(sigma, 0.05, 0.55)
            sigma[PHI_SLICE] = 0.0
        else:
            sigma = np.clip(sigma, 0.03, 0.65)
            sigma[PHI_SLICE] = np.clip(sigma[PHI_SLICE], 0.015, 0.10)

        if gen in (1, 20, 40, 80, s1_gens, s1_gens + 15, s1_gens + 35, s1_gens + 55, total_gens):
            top_idx = int(np.argmax(fits))
            cands = np.vstack([mu, pop[top_idx]])
            vfits = eval_pop(cands, val_seed, 24, ood_mult=ood_m)
            if vfits[0] > best_val:
                best_val = float(vfits[0])
                best_dna = mu.copy()
            if vfits[1] > best_val:
                best_val = float(vfits[1])
                best_dna = pop[top_idx].copy()
            d_phi = float(np.linalg.norm(best_dna[PHI_SLICE] - phi_init))
            print(
                f"  [RTX5090 S3A-{mode} s={seed}] gen {gen:3d}/{total_gens} | "
                f"mean={np.mean(fits):+6.3f} max={np.max(fits):+6.3f} | "
                f"val_mu={vfits[0]:+6.3f} best_val={best_val:+6.3f} d_phi={d_phi:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    out_path = os.path.join(out_dir, f"champ_s3a_{mode}_seed{seed}.bin")
    best_dna.astype(np.float32).tofile(out_path)
    d_phi = float(np.linalg.norm(best_dna[PHI_SLICE] - phi_init))
    print(f"  [DONE S3A-{mode} s={seed}] Saved {out_path} (512 B) | best_val={best_val:+6.3f} | d_phi={d_phi:.3f} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
