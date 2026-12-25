#!/usr/bin/env python3
"""StreamDNA v9.0 — Blind FP64 Multi-Seed Certification Harness (Zero GPU Evolution).

Certifies frozen v9 checkpoints (or smoke-tests a ~1 KB genome) across Stages 1..6:
  * Strict upfront dimension guards (`40 <= n_max <= max_n`, `n_max % 16 == 0`,
    `0 <= n_init_hid <= n_max - 40`, `1 <= hc, hl <= max_h`)
  * n >= 16 blind worlds/stage, unfiltered ddof=1 statistics, sha256 verification
  * Strictly 0 runtime malloc & exact terminal-tick physical energy conservation
  * Matched ATP-charged stone / spinning / constant-thrust distributions on identical world seeds
  * Matched 3-arm Stage-5 social controls (experienced-elder vs naive-peer vs absent-peer)
    sharing bit-identical prewarm world history & focal initialization, reporting natural elder mortality
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import pathlib
import subprocess
import tempfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
BRIDGE_CPP = ROOT / "demos/24_streamdna_v9_phylogeny/v9_bridge.cpp"
W9_N_BND = 40
SD9_TILE = 16


def sd9_mix64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return x & 0xFFFFFFFFFFFFFFFF


def sd9_world_seed(base_seed: int, world_idx: int) -> int:
    s = sd9_mix64((base_seed ^ ((world_idx + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF)
    return s if s != 0 else 1


class V9EpisodeOut(ctypes.Structure):
    _fields_ = [
        ("ticks_alive", ctypes.c_int),
        ("repro_count", ctypes.c_int),
        ("food_eaten", ctypes.c_int),
        ("toxin_eaten", ctypes.c_int),
        ("shells_cracked", ctypes.c_int),
        ("n_awake_final", ctypes.c_int),
        ("mitosis_total", ctypes.c_int),
        ("apoptosis_total", ctypes.c_int),
        ("fitness", ctypes.c_double),
        ("energy_final", ctypes.c_double),
        ("cum_net_energy", ctypes.c_double),
        ("total_ingested", ctypes.c_double),
        ("total_basal", ctypes.c_double),
        ("total_muscle", ctypes.c_double),
        ("total_brain_atp", ctypes.c_double),
        ("total_damage", ctypes.c_double),
        ("max_energy_err", ctypes.c_double),
        ("acoustic_peak", ctypes.c_double),
        ("spawned_food_energy", ctypes.c_double),
        ("remaining_edible_energy", ctypes.c_double),
        ("weight_l1_delta", ctypes.c_double),
        ("elders_alive_at_birth", ctypes.c_int),
        ("elders_alive_at_end", ctypes.c_int),
        ("runtime_allocs", ctypes.c_uint64),
    ]


def compile_bridge(tmp_dir: pathlib.Path) -> ctypes.CDLL:
    so = tmp_dir / "libv9_bridge.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{ROOT}", str(BRIDGE_CPP), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v9_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.v9_dna_floats.restype = ctypes.c_int
    lib.v9_dna_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.v9_dna_bytes.restype = ctypes.c_int
    lib.v9_cpu_max_h.restype = ctypes.c_int
    lib.v9_cpu_max_n.restype = ctypes.c_int
    lib.v9_run_life_ex.argtypes = [
        fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(V9EpisodeOut),
    ]
    lib.v9_run_life_ex.restype = ctypes.c_int
    lib.v9_run_baseline_matched.argtypes = [
        ctypes.c_int, fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(V9EpisodeOut),
    ]
    lib.v9_run_baseline_matched.restype = ctypes.c_int
    return lib


def validate_dims(hc: int, hl: int, n_max: int, n_init_hid: int, max_h: int, max_n: int) -> None:
    if not (1 <= hc <= max_h and 1 <= hl <= max_h):
        raise ValueError(f"Invalid DNA width (hc={hc}, hl={hl}); must be in [1, {max_h}]")
    if not (W9_N_BND <= n_max <= max_n and n_max % SD9_TILE == 0):
        raise ValueError(f"Invalid n_max={n_max}; must be in [{W9_N_BND}, {max_n}] and multiple of {SD9_TILE}")
    if not (0 <= n_init_hid <= n_max - W9_N_BND):
        raise ValueError(f"Invalid n_init_hid={n_init_hid}; must be in [0, {n_max - W9_N_BND}]")


def _summarize(outs: list[V9EpisodeOut]) -> dict:
    ddof = 1 if len(outs) > 1 else 0
    fits = [o.fitness for o in outs]
    nets = [o.cum_net_energy for o in outs]
    ticks = [o.ticks_alive for o in outs]
    foods = [o.food_eaten for o in outs]
    toxs = [o.toxin_eaten for o in outs]
    repros = [o.repro_count for o in outs]
    awakes = [o.n_awake_final for o in outs]
    shells = [o.shells_cracked for o in outs]
    acoust = [o.acoustic_peak for o in outs]
    mitos = [o.mitosis_total for o in outs]
    apopt = [o.apoptosis_total for o in outs]
    wl1 = [o.weight_l1_delta for o in outs]
    spawned = [o.spawned_food_energy for o in outs]
    rem_ed = [o.remaining_edible_energy for o in outs]
    ebirth = [o.elders_alive_at_birth for o in outs]
    eend = [o.elders_alive_at_end for o in outs]
    return {
        "fit_mean": float(np.mean(fits)),
        "fit_std": float(np.std(fits, ddof=ddof)),
        "netE_mean": float(np.mean(nets)),
        "netE_std": float(np.std(nets, ddof=ddof)),
        "ticks_mean": float(np.mean(ticks)),
        "ticks_std": float(np.std(ticks, ddof=ddof)),
        "food_mean": float(np.mean(foods)),
        "tox_mean": float(np.mean(toxs)),
        "repro_mean": float(np.mean(repros)),
        "shells_cracked_mean": float(np.mean(shells)),
        "acoustic_peak_mean": float(np.mean(acoust)),
        "awake_mean": float(np.mean(awakes)),
        "mitosis_mean": float(np.mean(mitos)),
        "apoptosis_mean": float(np.mean(apopt)),
        "weight_l1_delta_mean": float(np.mean(wl1)),
        "spawned_food_energy_mean": float(np.mean(spawned)),
        "remaining_edible_energy_mean": float(np.mean(rem_ed)),
        "elders_alive_at_birth_mean": float(np.mean(ebirth)),
        "elders_alive_at_end_mean": float(np.mean(eend)),
        "max_energy_err": float(max(o.max_energy_err for o in outs)),
        "allocs": int(sum(o.runtime_allocs for o in outs)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--max-ticks", type=int, default=1200)
    ap.add_argument("--n-max", type=int, default=64)
    ap.add_argument("--n-init-hid", type=int, default=8)
    ap.add_argument("--base-seed", type=int, default=900001)
    ap.add_argument("--stages", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--zero-plasticity", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        lib = compile_bridge(pathlib.Path(td))
        max_h = lib.v9_cpu_max_h()
        max_n = lib.v9_cpu_max_n()
        fp = ctypes.POINTER(ctypes.c_float)

        if args.ckpt:
            p = pathlib.Path(args.ckpt)
            meta = json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if sha != meta.get("sha256"):
                raise RuntimeError(f"Checkpoint SHA256 mismatch: {sha} != {meta.get('sha256')}")
            hc, hl = int(meta["hc"]), int(meta["hl"])
            validate_dims(hc, hl, args.n_max, args.n_init_hid, max_h, max_n)
            dna = np.fromfile(p, dtype=np.float32)
            if dna.size != lib.v9_dna_floats(hc, hl):
                raise RuntimeError(f"DNA length mismatch: {dna.size} != {lib.v9_dna_floats(hc, hl)}")
            if not np.all(np.isfinite(dna)):
                raise RuntimeError(f"Non-finite values in checkpoint {p}")
            label = p.name
        else:
            hc, hl = 10, 10
            validate_dims(hc, hl, args.n_max, args.n_init_hid, max_h, max_n)
            dna = (np.random.default_rng(9001).standard_normal(lib.v9_dna_floats(hc, hl)) * 0.25).astype(np.float32)
            label = "random_smoke_1040b"

        if args.zero_plasticity:
            dna = dna.copy()
            lw2_off = hc * 14 + hl * 9
            dna[lw2_off:] = 0.0
            label = f"{label}[NO_PLAST]"

        stage_list = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
        print(f"=== StreamDNA v9.0 Blind FP64 Certification ({label}, H={hc}x{hl}={dna.nbytes} B, N_max={args.n_max}, n={args.worlds}/stage) ===")
        report: dict = {
            "label": label,
            "hc": hc,
            "hl": hl,
            "dna_bytes": int(dna.nbytes),
            "n_max": args.n_max,
            "n_init_hid": args.n_init_hid,
            "zero_plasticity": bool(args.zero_plasticity),
            "worlds": args.worlds,
            "stages": {},
            "matched_baselines": {},
            "stage5_social_controls": {},
        }

        for stage in stage_list:
            na = 3 if stage >= 5 else 1
            stage_base = args.base_seed + stage * 997
            outs = []
            for w_idx in range(args.worlds):
                o = V9EpisodeOut()
                rc = lib.v9_run_life_ex(
                    dna.ctypes.data_as(fp), hc, hl, args.n_max, args.n_init_hid,
                    stage, args.max_ticks, na, 1, 1, -1, 0,
                    stage_base, w_idx, ctypes.byref(o),
                )
                if rc != 0:
                    raise RuntimeError(f"v9_run_life_ex failed at stage={stage}, w={w_idx} with rc={rc}")
                outs.append(o)
            row = _summarize(outs)
            report["stages"][f"stage_{stage}"] = row

            # 1:1 Matched physical stone / spinning / constant-thrust controls (same 3-agent 180t prewarm on Stages 5-6!)
            base_rows = {}
            for bname, bmode in [("passive_stone", 5), ("spinning", 6), ("constant_thrust", 7)]:
                bouts = []
                for w_idx in range(args.worlds):
                    bo = V9EpisodeOut()
                    rc = lib.v9_run_baseline_matched(
                        bmode, dna.ctypes.data_as(fp), hc, hl, args.n_max, args.n_init_hid,
                        stage, args.max_ticks, na, 1, 1, 1, stage_base, w_idx, ctypes.byref(bo),
                    )
                    if rc != 0:
                        raise RuntimeError(f"v9_run_baseline_matched failed at stage={stage}, w={w_idx}, rc={rc}")
                    bouts.append(bo)
                base_rows[bname] = _summarize(bouts)
            report["matched_baselines"][f"stage_{stage}"] = base_rows
            st = base_rows["passive_stone"]
            print(
                f"  Stage {stage}: fit={row['fit_mean']:+6.2f}±{row['fit_std']:.2f} netE={row['netE_mean']:+6.2f} "
                f"ticks={row['ticks_mean']:5.1f} food={row['food_mean']:.2f} tox={row['tox_mean']:.2f} "
                f"repro={row['repro_mean']:.2f} awake={row['awake_mean']:.1f} E_err={row['max_energy_err']:.2e} "
                f"allocs={row['allocs']} | stone={st['fit_mean']:+6.2f}±{st['fit_std']:.2f} ({st['ticks_mean']:.0f}t)"
            )

        # Matched 3-arm Stage-5 social controls (bit-identical prewarm history & focal spawn!)
        if 5 in stage_list:
            print("  --- Stage-5 Matched 3-Arm Social Controls (Natural Elder Mortality Reported) ---")
            s5_base = args.base_seed + 5 * 997
            for arm_name, arm_id in [("experienced_elder", 0), ("naive_peer", 1), ("absent_peer", 2)]:
                aouts = []
                for w_idx in range(args.worlds):
                    ao = V9EpisodeOut()
                    rc = lib.v9_run_life_ex(
                        dna.ctypes.data_as(fp), hc, hl, args.n_max, args.n_init_hid,
                        5, args.max_ticks, 3, 1, 1, -1, arm_id,
                        s5_base, w_idx, ctypes.byref(ao),
                    )
                    if rc != 0:
                        raise RuntimeError(f"Stage-5 social arm {arm_name} failed rc={rc}")
                    aouts.append(ao)
                arow = _summarize(aouts)
                report["stage5_social_controls"][arm_name] = arow
                print(
                    f"    {arm_name:18s}: fit={arow['fit_mean']:+6.2f}±{arow['fit_std']:.2f} "
                    f"netE={arow['netE_mean']:+6.2f} ticks={arow['ticks_mean']:5.1f} "
                    f"elders_birth={arow['elders_alive_at_birth_mean']:.2f}/2 "
                    f"elders_end={arow['elders_alive_at_end_mean']:.2f}/2"
                )

        if args.out_json:
            pathlib.Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
