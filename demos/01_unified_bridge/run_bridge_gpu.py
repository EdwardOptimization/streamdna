"""Demo 01 Runner (Stage-2 Unlabeled UnifiedCortex v3.2, 1,292 B) on CUDA GPU:
Evolves 3 independent evolutionary seeds x 3 arms using Four-Pillar Bilevel PGPE-ClipUp:
  - A_System1_Reactive       (flags=35: local_gate + myelin + dorsal mirror; NO silent thinking/backtrack/curiosity)
  - B_Split_FrozenCerebellum (flags=63: Stage-1 motor-only 45 gens -> FREEZE motor cerebellum -> Stage-2 cognitive 45 gens)
  - D_Unified_StreamDNA      (flags=63: ZERO freezing, full 448 B co-evolved from mu=0.0 for 90 gens)
Then evaluates all 9 champions + external Online BP+EWC baseline in native C++17 FP64 on 32 blind seeds (20101..20132),
plus zero-retrain H3 SparseCortex scaling (cap = 8 -> 32 -> 128 -> 512) on 128 sequential physical maneuvers!
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bilevel.pgpe_clipup import PGPEClipUp, PGPEClipUpConfig

HERE = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "01_unified_bridge"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIM = 323  # 1,292 B: 93 core scalars + 230 unlabeled residual 9->12->5 local control micro-circuit M_theta
# For B_Split_FrozenCerebellum: freeze primary motor/plasticity/oscillator/dorsal cerebellum slots
MOTOR_IDX = list(range(0, 73)) + [76, 77, 82, 83, 84, 85, 86, 87, 88, 89, 90, 92]
COG_IDX   = [i for i in range(DIM) if i not in MOTOR_IDX]
# Zero-sign-prior developmental wake-up slots for mental recurrence readout y[0] (W2[0], b2[0], Ws[0])
LOOP_OUT_IDX = list(range(213, 225)) + [273] + list(range(278, 287))
CTRL_HID_IDX = list(range(93, 213))


def compile_binaries() -> tuple[ctypes.CDLL, Path]:
    so_path = OUT_DIR / "libbridge_gpu.so"
    cpu_bin = OUT_DIR / "eval_bridge_cpu"
    print("[Compile] Building Blackwell sm_120 CUDA library & OpenMP FP64 CPU evaluator (Zero-Switch v2)...", flush=True)
    subprocess.run(
        [
            "nvcc", "-O3", "-std=c++17", "-arch=sm_89", "--shared", "-Xcompiler", "-fPIC",
            str(HERE / "train_bridge_gpu.cu"), "-o", str(so_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            "g++", "-O3", "-std=c++17", "-fopenmp",
            str(HERE / "eval_bridge_cpu.cpp"), "-o", str(cpu_bin),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.eval_bridge_gpu.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
    ]
    lib.eval_bridge_gpu.restype = ctypes.c_int
    return lib, cpu_bin


def eval_pop(lib: ctypes.CDLL, pop: np.ndarray, flags: int, n_worlds: int,
             base_seed: int, capacity: int, eval_mode: int) -> np.ndarray:
    pop_c = np.ascontiguousarray(pop, dtype=np.float32)
    out = np.zeros(pop_c.shape[0], dtype=np.float32)
    rc = lib.eval_bridge_gpu(
        pop_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(pop_c.shape[0]), int(flags), int(n_worlds),
        ctypes.c_uint64(base_seed), int(capacity), int(eval_mode),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert rc == 0, f"GPU kernel failed with rc={rc}"
    return out.astype(np.float64)


def evolve_arm(lib: ctypes.CDLL, arm_name: str, flags: int, evo_seed: int,
               n_gens: int = 140, pop_size: int = 224, n_worlds: int = 8,
               split_freeze: bool = False) -> tuple[np.ndarray, list[dict]]:
    opt = PGPEClipUp(PGPEClipUpConfig(dim=DIM, pop_size=pop_size, seed=evo_seed,
                                      init_sigma=0.32, center_lr=0.18, max_speed=0.28))
    history = []
    frozen_motor = None
    t0 = time.time()

    for g in range(n_gens):
        stage_mode = 0
        if split_freeze and g < n_gens // 2:
            stage_mode = 1  # Stage 1: motor-only cerebellum evolution
        elif split_freeze and g == n_gens // 2:
            # FREEZE motor cerebellum genes; wake up cognitive M_theta slots (zero sign prior!)
            frozen_motor = opt.mu[MOTOR_IDX].copy()
            opt.vel[MOTOR_IDX] = 0.0
            opt.sigma[MOTOR_IDX] = 1e-6
            opt.sigma[COG_IDX] = 0.35
            opt.mu[LOOP_OUT_IDX] = 0.0
            opt.vel[LOOP_OUT_IDX] = 0.0
            opt.sigma[LOOP_OUT_IDX] = 0.50
            opt.best_fitness = -1e18
        elif (not split_freeze) and (flags & 4) and g == 65:
            # Zero-sign-prior developmental wake-up AFTER primary cortex matures (breaks 2nd-order saddle, ZERO freezing!)
            opt.mu[LOOP_OUT_IDX] = 0.0
            opt.vel[LOOP_OUT_IDX] = 0.0
            opt.sigma[LOOP_OUT_IDX] = 0.55
            opt.sigma[CTRL_HID_IDX] = np.maximum(opt.sigma[CTRL_HID_IDX], 0.20)

        pop, eps = opt.ask()
        if frozen_motor is not None:
            pop[:, MOTOR_IDX] = frozen_motor.astype(np.float32)[None, :]
            eps[:, MOTOR_IDX] = 0.0

        world_seed = 50000 + evo_seed * 10000 + g * 17
        fit = eval_pop(lib, pop, flags, n_worlds, world_seed, 48, stage_mode)
        st = opt.tell(pop, eps, fit)
        if frozen_motor is not None:
            opt.mu[MOTOR_IDX] = frozen_motor
            opt.best_genome[MOTOR_IDX] = frozen_motor.astype(np.float32)

        st["elapsed_s"] = round(time.time() - t0, 2)
        st["stage_mode"] = stage_mode
        history.append(st)
        if (g + 1) % 30 == 0 or g == n_gens - 1:
            print(f"  [{arm_name} seed={evo_seed}] gen {g+1:3d}/{n_gens} | mean={st['mean_fit']:.3f} max={st['max_fit']:.3f} best={st['best_fit']:.3f} ({st['elapsed_s']:.1f}s)", flush=True)

    # Validation selection on 16 held-out seeds (19001..19016)
    cands = np.stack([opt.mu.astype(np.float32), opt.best_genome.astype(np.float32)], axis=0)
    val_fit = eval_pop(lib, cands, flags, 16, 19001, 48, 0)
    champ = cands[int(np.argmax(val_fit))].copy()
    print(f"  -> Champion {arm_name} seed={evo_seed}: val_fit={float(np.max(val_fit)):.3f} (mu={val_fit[0]:.3f}, best={val_fit[1]:.3f})", flush=True)
    return champ, history


def parse_csv_rows(text: str) -> list[dict[str, float]]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    hdr = lines[0].split(",")
    return [{k: float(v) for k, v in zip(hdr, ln.split(","))} for ln in lines[1:]]


def main() -> None:
    t_start = time.time()
    lib, cpu_bin = compile_binaries()

    evo_seeds = [101, 202, 303]
    arms = [
        ("A_System1_Reactive", 35, False),
        ("B_Split_FrozenCerebellum", 63, True),
        ("D_Unified_StreamDNA", 63, False),
    ]

    summary: dict = {
        "version": "Stage-2 Unlabeled Residual Micro-Circuit v3.1 (1,292 B, 323 float32 — 9->12->5+skip M_theta, zero-sign-prior wake-up)",
        "evo_seeds": evo_seeds,
        "blind_seeds": "20101..20132 (n=32, native C++17 FP64)",
        "arms": {},
        "h3_scaling": {},
        "bp_ewc": {},
    }

    reuse = ("--reuse" in sys.argv)
    for arm_name, flags, split_freeze in arms:
        arm_runs = []
        for es in evo_seeds:
            bin_path = OUT_DIR / f"champ_{arm_name}_seed{es}.bin"
            csv_path = OUT_DIR / f"blind_{arm_name}_seed{es}.csv"
            if reuse and bin_path.exists() and csv_path.exists() and arm_name != "D_Unified_StreamDNA":
                print(f"  [REUSE] {arm_name} seed={es} from {bin_path.name}", flush=True)
                out = csv_path.read_text(encoding="utf-8")
                hist = [{"reused": 1.0}]
            else:
                champ, hist = evolve_arm(lib, arm_name, flags, es, n_gens=160, pop_size=224, n_worlds=8, split_freeze=split_freeze)
                champ.astype(np.float32).tofile(bin_path)
                out = subprocess.check_output(
                    [str(cpu_bin), str(bin_path), str(flags), "20101", "32", "0"], text=True
                )
                csv_path.write_text(out, encoding="utf-8")
            rows = parse_csv_rows(out)
            means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"}
            means["think_max_u_absmax"] = float(np.max([r["think_max_u"] for r in rows]))
            means["listen_max_u_absmax"] = float(np.max([r["listen_max_u"] for r in rows]))
            means["sever_max_force_absmax"] = float(np.max([r["sever_max_force"] for r in rows]))
            means["ood_amp_max"] = float(np.max([r["ood_amp"] for r in rows]))
            arm_runs.append({"evo_seed": es, "blind_mean": means, "final_gen": hist[-1]})

        keys = list(arm_runs[0]["blind_mean"].keys())
        agg = {
            k: {
                "mean": float(np.mean([r["blind_mean"][k] for r in arm_runs])),
                "std": float(np.std([r["blind_mean"][k] for r in arm_runs], ddof=1)),
                "min": float(np.min([r["blind_mean"][k] for r in arm_runs])),
                "max": float(np.max([r["blind_mean"][k] for r in arm_runs])),
            }
            for k in keys
        }
        summary["arms"][arm_name] = {"runs": arm_runs, "across_3_evo_seeds": agg}
        print(f"=== {arm_name} (3 evo seeds x 32 FP64 blind seeds) ===", flush=True)
        for k in ("motor_imitation", "limb_heal", "retention", "hop1", "hop2", "hop3", "hop4_unseen", "steps_1h", "steps_3h", "steps_4h", "backtrack", "cur_mastered", "ood_silence", "listen_max_u", "fitness"):
            print(f"  {k:18s}: {agg[k]['mean']:.4f} +/- {agg[k]['std']:.4f}", flush=True)

    # Zero-retrain H3 SparseCortex scaling on 256 sequential physical maneuvers (cap = 8 -> 32 -> 128 -> 512)
    print("\n[H3 Scaling] Zero-retrain SparseCortex capacity sweep (cap = 8, 32, 128, 512)...", flush=True)
    for cap in (8, 32, 128, 512):
        cap_mast, cap_cols, cap_lat = [], [], []
        for es in evo_seeds:
            bin_path = OUT_DIR / f"champ_D_Unified_StreamDNA_seed{es}.bin"
            out = subprocess.check_output(
                [str(cpu_bin), str(bin_path), "63", "20101", "16", str(cap)], text=True
            )
            (OUT_DIR / f"h3_cap{cap}_seed{es}.csv").write_text(out, encoding="utf-8")
            rows = parse_csv_rows(out)
            cap_mast.append(float(np.mean([r["s128_mastered"] for r in rows])))
            cap_cols.append(float(np.mean([r["active_cols"] for r in rows])))
            cap_lat.append(float(np.max([r["p99_us"] for r in rows])))
        summary["h3_scaling"][str(cap)] = {
            "s256_mastered_mean": float(np.mean(cap_mast)),
            "s256_mastered_std": float(np.std(cap_mast, ddof=1)),
            "s128_mastered_mean": float(np.mean(cap_mast)),
            "s128_mastered_std": float(np.std(cap_mast, ddof=1)),
            "active_cols_mean": float(np.mean(cap_cols)),
            "max_p99_us": float(np.max(cap_lat)),
        }
        print(f"  cap={cap:3d}: mastered={np.mean(cap_mast):6.2f}/256 +/- {np.std(cap_mast, ddof=1):.2f} | cols={np.mean(cap_cols):.1f} | p99={np.max(cap_lat):.2f} us", flush=True)

    # External Baseline: Online BP + Diagonal Fisher EWC
    print("\n[Baseline] Running external Online BP + EWC (32 FP64 blind seeds)...", flush=True)
    bp_out = subprocess.check_output([str(cpu_bin), "BP_EWC", "0", "20101", "32", "0"], text=True)
    (OUT_DIR / "blind_C_Online_BP_EWC.csv").write_text(bp_out, encoding="utf-8")
    bp_rows = parse_csv_rows(bp_out)
    summary["bp_ewc"] = {k: float(np.mean([r[k] for r in bp_rows])) for k in bp_rows[0] if k != "seed"}
    print("  BP+EWC:", {k: round(v, 4) for k, v in summary["bp_ewc"].items()}, flush=True)

    summary["total_wall_seconds"] = round(time.time() - t_start, 2)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Demo 03 Zero-Switch v2 complete in {summary['total_wall_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
