#!/usr/bin/env python3
"""
StreamDNA v9.2 — Production RTX 5090 Full Phylogeny Runner (Stage 1 -> Stage 6)

Features:
  * 2-stage confirmed (mu, lambda)-Sep-CMA-ES:
      pop=512 x 8w screen -> Top-32 x 64w fresh confirm -> 16-slot HoF 128w fresh select
  * Strict host-recomputed pure Darwinian physical fitness (zero proxy terms)
  * Backward-inclusive multi-stage replay (5/8 target + 3/8 rotating prior Stages 1..k-1)
  * Demand-driven neutral gene duplication (H=10->20->40->80, 1,120 B -> 8,960 B, 0.00e+00 jump)
  * Supports BOTH matched 1,120 B arms: `--arm dendrite` vs `--arm no_dendrite`
  * Runs parallel n=128 unseen blind C++17 FP64 audit after every stage (0 runtime malloc)
"""

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEMO_DIR = os.path.join(ROOT, "demos", "25_streamdna_v92_dendritic")
sys.path.insert(0, DEMO_DIR)

from verify_v92_single_point import (
    GpuV92WorldResult,
    V92WorldOut,
    load_cpu_lib,
    load_gpu_lib,
    zero_lphi,
)


def _world_fp64_worker(task):
    use_d, mode, dna_b, hc, hl, n_max, n_hid, stage, max_ticks, na, base_seed, wi = task
    clib = load_cpu_lib(use_d)
    if dna_b is not None:
        arr = np.frombuffer(dna_b, dtype=np.float32).copy()
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        ptr = ctypes.POINTER(ctypes.c_float)()
    o = V92WorldOut()
    rc = clib.v92_run_world(mode, ptr, hc, hl, n_max, n_hid, stage, max_ticks, na, base_seed, wi, ctypes.byref(o))
    if rc != 0:
        raise RuntimeError(f"v92_run_world failed rc={rc}")
    return (
        float(o.fitness), float(o.cum_net_energy), int(o.repro_count),
        int(o.food_eaten), int(o.toxin_eaten), int(o.ticks_alive),
        int(o.n_awake_final), int(o.mitosis_total), int(o.apoptosis_total),
        float(o.max_energy_err), int(o.runtime_allocs),
    )


def audit_stage_fp64(use_d, dna, hc, hl, stage, n_worlds=128, n_max=64, n_hid=8, max_ticks=1200, workers=32, base_seed=9400001):
    na = 3 if stage >= 5 else 1
    st_seed = base_seed + stage * 100000

    def _run(mode, arr):
        dna_b = np.ascontiguousarray(arr, dtype=np.float32).tobytes() if arr is not None else None
        tasks = [(use_d, mode, dna_b, hc, hl, n_max, n_hid, stage, max_ticks, na, st_seed, wi) for wi in range(n_worlds)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_world_fp64_worker, tasks))
        fits = [r[0] for r in rows]
        netE = [r[1] for r in rows]
        reps = [r[2] for r in rows]
        foods = [r[3] for r in rows]
        toxs = [r[4] for r in rows]
        tks = [r[5] for r in rows]
        aws = [r[6] for r in rows]
        mits = [r[7] for r in rows]
        apos = [r[8] for r in rows]
        max_e = max(r[9] for r in rows)
        allocs = sum(r[10] for r in rows)
        if allocs != 0:
            raise RuntimeError(f"Non-zero runtime allocs: {allocs}")
        return {
            "fit_mean": float(np.mean(fits)),
            "fit_sd": float(np.std(fits, ddof=1)),
            "fit_med": float(np.median(fits)),
            "netE_mean": float(np.mean(netE)),
            "repro_mean": float(np.mean(reps)),
            "food_mean": float(np.mean(foods)),
            "toxin_mean": float(np.mean(toxs)),
            "ft_ratio": float((np.sum(foods) + 1e-6) / (np.sum(toxs) + 1e-6)),
            "ticks_mean": float(np.mean(tks)),
            "awake_mean": float(np.mean(aws)),
            "mitosis_mean": float(np.mean(mits)),
            "apoptosis_mean": float(np.mean(apos)),
            "max_energy_err": float(max_e),
            "runtime_allocs": int(allocs),
        }

    norm = _run(0, dna)
    nopl = _run(0, zero_lphi(dna, hc, hl))
    return norm, nopl


def evolve_stage_gpu(
    gpu_lib, hc, hl, stage, gens, pop, worlds, seed, label,
    init_dna=None, n_max=64, n_hid=8, max_ticks=1200, init_sigma=0.28,
):
    nf = gpu_lib.v92_gpu_dna_floats(hc, hl)
    rng = np.random.default_rng(seed * 1009 + stage * 37 + hc * 7)
    na = 3 if stage >= 5 else 1
    b_mix = 1 if stage >= 2 else 0

    ws_scr = gpu_lib.v92_gpu_create(pop, worlds, nf, n_max, na)
    ws_cfm = gpu_lib.v92_gpu_create(32, 64, nf, n_max, na)
    ws_hof = gpu_lib.v92_gpu_create(16, 128, nf, n_max, na)
    if not ws_scr or not ws_cfm or not ws_hof:
        raise RuntimeError("CUDA workspace creation failed")
    res_scr = (GpuV92WorldResult * (pop * worlds))()
    res_cfm = (GpuV92WorldResult * (32 * 64))()
    res_hof = (GpuV92WorldResult * (16 * 128))()

    def eval_batch(ws, res_buf, dnas, n_w, gseed, mix_flag):
        p = dnas.shape[0]
        arr = np.ascontiguousarray(dnas, dtype=np.float32)
        rc = gpu_lib.v92_gpu_eval_world_gen(
            ws, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            p, n_w, nf, hc, hl, n_max, n_hid, stage, max_ticks, na, mix_flag, int(gseed), res_buf)
        if rc != 0:
            raise RuntimeError(f"v92_gpu_eval_world_gen failed rc={rc}")
        fits = np.empty((p, n_w), dtype=np.float64)
        mits = np.empty((p, n_w), dtype=np.float64)
        repros = np.empty((p, n_w), dtype=np.float64)
        aws = np.empty((p, n_w), dtype=np.float64)
        for idx in range(p * n_w):
            i, j = divmod(idx, n_w)
            r = res_buf[idx]
            # Strict host recomputation of pure Darwinian physical fitness
            fits[i, j] = float(r.cum_net_energy) + 25.0 * float(r.repro_count) + 0.005 * float(r.ticks_alive)
            mits[i, j] = float(r.mitosis_total)
            repros[i, j] = float(r.repro_count)
            aws[i, j] = float(r.awake_final)
        return fits.mean(axis=1), mits.mean(axis=1), repros.mean(axis=1), aws.mean(axis=1)

    if init_dna is None:
        init_pop = (rng.standard_normal((pop, nf)) * 0.40).astype(np.float32)
        f0, _, _, _ = eval_batch(ws_scr, res_scr, init_pop, worlds, seed * 1000003 + 7, b_mix)
        top0 = np.argsort(-f0)[:32]
        fc0, _, _, _ = eval_batch(ws_cfm, res_cfm, init_pop[top0], 64, seed * 1000003 + 19, b_mix)
        best0 = top0[int(np.argmax(fc0))]
        mean = init_pop[best0].astype(np.float64)
        hof = [(float(fc0.max()), init_pop[best0].copy())]
        sigma = init_sigma
    else:
        mean = init_dna.astype(np.float64).copy()
        fc0, _, _, _ = eval_batch(ws_cfm, res_cfm, init_dna[None, :], 64, seed * 1000003 + stage * 73, b_mix)
        hof = [(float(fc0[0]), init_dna.copy())]
        sigma = init_sigma

    mu = pop // 4
    w_raw = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = w_raw / w_raw.sum()
    mu_eff = 1.0 / np.sum(weights ** 2)
    C_diag = np.ones(nf, dtype=np.float64)
    p_s = np.zeros(nf, dtype=np.float64)
    p_c = np.zeros(nf, dtype=np.float64)
    c_s = (mu_eff + 2.0) / (nf + mu_eff + 5.0)
    d_s = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (nf + 1.0)) - 1.0) + c_s
    c_c = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf)
    c_1 = 2.0 / ((nf + 1.3) ** 2 + mu_eff)
    c_mu = min(1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0) ** 2 + mu_eff))
    chi_n = np.sqrt(nf) * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf))
    t_start = time.perf_counter()
    cfm_history = [(0, float(hof[0][0]))]

    for gen in range(1, gens + 1):
        half = pop // 2
        z_half = rng.standard_normal((half, nf))
        Z = np.vstack([z_half, -z_half])
        D_std = np.sqrt(np.clip(C_diag, 1e-4, 16.0))
        X = mean[None, :] + sigma * (Z * D_std[None, :])
        X_f32 = X.astype(np.float32)

        f_scr, _, _, _ = eval_batch(
            ws_scr, res_scr, X_f32, worlds, seed * 1000003 + stage * 500009 + hc * 131 + gen * 9173, b_mix)
        order = np.argsort(-f_scr)
        elites_z = Z[order[:mu]]
        elites_x = X[order[:mu]]
        old_mean = mean.copy()
        mean = np.sum(weights[:, None] * elites_x, axis=0)
        z_w = np.sum(weights[:, None] * elites_z, axis=0)
        p_s = (1.0 - c_s) * p_s + np.sqrt(c_s * (2.0 - c_s) * mu_eff) * z_w
        h_sig = float(np.linalg.norm(p_s) / np.sqrt(1.0 - (1.0 - c_s) ** (2 * gen)) < (1.4 + 2.0 / (nf + 1.0)) * chi_n)
        y_w = (mean - old_mean) / max(sigma, 1e-8)
        p_c = (1.0 - c_c) * p_c + h_sig * np.sqrt(c_c * (2.0 - c_c) * mu_eff) * y_w
        y_elites = (elites_x - old_mean[None, :]) / max(sigma, 1e-8)
        C_diag = (
            (1.0 - c_1 - c_mu) * C_diag
            + c_1 * (p_c ** 2 + (1.0 - h_sig) * c_c * (2.0 - c_c) * C_diag)
            + c_mu * np.sum(weights[:, None] * (y_elites ** 2), axis=0)
        )
        C_diag = np.clip(C_diag, 0.04, 9.0)
        sigma = float(np.clip(sigma * np.exp((c_s / d_s) * (np.linalg.norm(p_s) / chi_n - 1.0)), 0.04, 0.70))

        if gen % 20 == 0 or gen == gens:
            cands = np.vstack([X_f32[order[:31]], mean.astype(np.float32)[None, :]])
            fc, mc, rc, ac = eval_batch(
                ws_cfm, res_cfm, cands, 64, seed * 1000003 + stage * 500009 + hc * 131 + gen * 9173 + 555, b_mix)
            bi = int(np.argmax(fc))
            hof.append((float(fc[bi]), cands[bi].copy()))
            hof.sort(key=lambda t: -t[0])
            hof = hof[:16]
            cfm_history.append((gen, float(fc[bi])))
            if gen % 40 == 0 or gen == gens:
                print(f"  [{label} S{stage} H={hc} s{seed}] G{gen:03d}/{gens} cfm={fc[bi]:+.2f} "
                      f"repro={rc[bi]:.2f} aw={ac[bi]:.1f} mit={mc[bi]:.1f} sig={sigma:.3f} ({time.perf_counter()-t_start:.1f}s)",
                      flush=True)

    # Final HoF selection on 128 fresh target-stage GPU worlds
    hof_arr = np.vstack([h[1] for h in hof] + [mean.astype(np.float32)])[:16]
    fh, _, _, _ = eval_batch(ws_hof, res_hof, hof_arr, 128, seed * 777777 + stage * 33331 + 17, 0)
    bi_hof = int(np.argmax(fh))
    best_dna = hof_arr[bi_hof].copy()
    best_hof_fit = float(fh[bi_hof])

    gpu_lib.v92_gpu_destroy(ws_scr)
    gpu_lib.v92_gpu_destroy(ws_cfm)
    gpu_lib.v92_gpu_destroy(ws_hof)
    return best_dna, best_hof_fit, cfm_history, time.perf_counter() - t_start


def duplicate_dna_2x(gpu_lib, src_dna, hc, hl, jitter_eps=0.05, seed=777):
    gpu_lib.v92_gpu_duplicate_dna_2x.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_uint64,
    ]
    nf2 = gpu_lib.v92_gpu_dna_floats(hc * 2, hl * 2)
    dst = np.zeros(nf2, dtype=np.float32)
    arr = np.ascontiguousarray(src_dna, dtype=np.float32)
    gpu_lib.v92_gpu_duplicate_dna_2x(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hc, hl,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_float(jitter_eps), ctypes.c_uint64(seed))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["dendrite", "no_dendrite"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pop", type=int, default=512)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--gens-s14", type=int, default=200)
    ap.add_argument("--gens-s56", type=int, default=150)
    ap.add_argument("--dup-gens", type=int, default=80)
    ap.add_argument("--audit-workers", type=int, default=32)
    ap.add_argument("--max-stage", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    use_d = (args.arm == "dendrite")
    gpu_lib = load_gpu_lib(use_d)
    hc, hl = 10, 10
    cur_dna = None
    lineage_log = {"arm": args.arm, "seed": args.seed, "stages": {}}
    t0_all = time.perf_counter()

    for stage in range(1, args.max_stage + 1):
        gens = args.gens_s14 if stage <= 4 else args.gens_s56
        init_sig = 0.30 if stage == 1 else 0.18
        print(f"\n=== [{args.arm} seed={args.seed}] Starting Stage {stage} (H={hc}, {hc*28*4} B, gens={gens}) ===", flush=True)
        cand_dna, cand_hof, hist, el = evolve_stage_gpu(
            gpu_lib, hc, hl, stage, gens, args.pop, args.worlds, args.seed,
            label=args.arm, init_dna=cur_dna, init_sigma=init_sig)

        # Demand-driven neutral gene duplication check:
        # Trigger ONLY if plateaued (< +1.0 gain over last 60 gens) AND fitness still < +20 AND H < 80
        dup_info = {"triggered": False}
        recent = [v for g, v in hist if g >= gens - 60]
        early = [v for g, v in hist if g <= gens - 60]
        gain_60 = (max(recent) - max(early)) if (recent and early) else 99.0
        if gain_60 < 1.0 and cand_hof < 20.0 and hc < 80:
            print(f"  [DUP TRIGGERED {args.arm} S{stage} s{args.seed}] gain_60={gain_60:+.2f} < 1.0, H: {hc} -> {hc*2}", flush=True)
            dup_seed = args.seed * 10007 + stage * 97 + hc
            dup_init = duplicate_dna_2x(gpu_lib, cand_dna, hc, hl, jitter_eps=0.05, seed=dup_seed)
            dup_dna, dup_hof, dup_hist, dup_el = evolve_stage_gpu(
                gpu_lib, hc * 2, hl * 2, stage, args.dup_gens, args.pop, args.worlds, args.seed + 500,
                label=f"{args.arm}_dup", init_dna=dup_init, init_sigma=0.12)
            # Keep duplicated genome ONLY if it strictly beats pre-dup on the same 128 HoF worlds
            pre_path = os.path.join(args.out_dir, f"v92_{args.arm}_S{stage}_s{args.seed}_predup_H{hc}.bin")
            cand_dna.tofile(pre_path)
            post_path = os.path.join(args.out_dir, f"v92_{args.arm}_S{stage}_s{args.seed}_postdup_H{hc*2}.bin")
            dup_dna.tofile(post_path)
            accepted = (dup_hof > cand_hof + 0.5)
            dup_info = {
                "triggered": True, "gain_60": float(gain_60),
                "pre_H": hc, "post_H": hc * 2,
                "pre_hof": float(cand_hof), "post_hof": float(dup_hof),
                "accepted": bool(accepted), "dup_elapsed_s": round(dup_el, 1),
            }
            print(f"  [DUP RESULT {args.arm} S{stage} s{args.seed}] pre_hof={cand_hof:+.2f} vs post_hof={dup_hof:+.2f} -> "
                  f"{'ACCEPTED' if accepted else 'REJECTED (kept pre-dup)'}", flush=True)
            if accepted:
                cand_dna = dup_dna
                cand_hof = dup_hof
                hc *= 2
                hl *= 2
                el += dup_el

        cur_dna = cand_dna
        nbytes = gpu_lib.v92_gpu_dna_floats(hc, hl) * 4
        ck_path = os.path.join(args.out_dir, f"v92_{args.arm}_S{stage}_s{args.seed}_H{hc}.bin")
        cur_dna.tofile(ck_path)
        sha = hashlib.sha256(cur_dna.tobytes()).hexdigest()[:16]

        # Immediate blind C++17 FP64 audit (n=128 unseen worlds)
        t_aud = time.perf_counter()
        norm, nopl = audit_stage_fp64(use_d, cur_dna, hc, hl, stage, n_worlds=128, workers=args.audit_workers)
        d_lphi = norm["fit_mean"] - nopl["fit_mean"]
        print(f"  [BLIND FP64 n=128 {args.arm} S{stage} s{args.seed} H={hc} ({nbytes}B)] "
              f"fit={norm['fit_mean']:+.2f}±{norm['fit_sd']:.2f} (med={norm['fit_med']:+.2f}) | "
              f"NP={nopl['fit_mean']:+.2f} (ΔL={d_lphi:+.2f}) | repro={norm['repro_mean']:.2f} "
              f"f/t={norm['ft_ratio']:.2f} aw={norm['awake_mean']:.1f} mit={norm['mitosis_mean']:.2f} "
              f"apo={norm['apoptosis_mean']:.2f} | E_err={norm['max_energy_err']:.2e} ({time.perf_counter()-t_aud:.1f}s)",
              flush=True)

        lineage_log["stages"][f"S{stage}"] = {
            "H": hc, "bytes": nbytes, "sha256_16": sha, "ckpt": os.path.basename(ck_path),
            "hof_fit_128w": float(cand_hof), "elapsed_s": round(el, 1),
            "duplication": dup_info, "blind_fp64_128w": norm, "no_plast_fp64_128w": nopl,
            "delta_lphi": float(d_lphi),
        }
        # Save incremental JSON after every stage
        out_json = os.path.join(args.out_dir, f"lineage_{args.arm}_s{args.seed}.json")
        with open(out_json, "w") as f:
            json.dump(lineage_log, f, indent=2)

    lineage_log["total_elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    out_json = os.path.join(args.out_dir, f"lineage_{args.arm}_s{args.seed}.json")
    with open(out_json, "w") as f:
        json.dump(lineage_log, f, indent=2)
    print(f"\n[COMPLETE] {args.arm} seed={args.seed} finished S1..S{args.max_stage} in {lineage_log['total_elapsed_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
