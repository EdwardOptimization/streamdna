"""StreamDNA v8.0 Gate-3 Full-Spectrum Blind IEEE FP64 Audit (Zero-Rewind, Motor-Gated, Negative Controls).

Evaluates the FULL delay spectrum D in {3, 8, 15, 24, 36} (D=24, 36 strictly sealed!) +
HARD 2-Event (randomized timing & unit-norm distractors) + Randomized-Order 1-Shot Fatal vs Neutral
across 3 geometries (L3_Std, L3_Wide, L4_Deep), with:
  - Strictly forward-only gated external motor output (`x0_out[16..19] = g_motor * x_hat[0][16..19]`);
  - Independent random action permutations per cue & per life (`I(order; safe) = 0`);
  - Unit-norm (1.0) identical-distribution cues & distractors + `{+1, 0, 0, -1}` outcomes;
  - 3 Mandatory Negative Controls: `ctrl_rew_removed`, `ctrl_rew_shuffled`, `ctrl_gate_closed`!
  - Strict `.meta.json` SHA-256 + arm-identity validation (blocks 3-cell / 2-cell checkpoint mixups!);
  - Full-life aggregated ATP (`sum(active_blocks)/sum(total_blocks)`) & strictly 0 runtime malloc!
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, subprocess, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from v8_torch_twin import SD8_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES_DIR = ROOT / "results" / "23_streamdna_v8_gate3"
RES_DIR.mkdir(parents=True, exist_ok=True)
DELAY_SPECTRUM = (3, 8, 15, 24, 36)


def load_verified_dna(bin_path: Path, pure_2cell: bool) -> np.ndarray:
    meta_path = bin_path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise RuntimeError(f"Missing checkpoint metadata manifest: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != SD8_SCHEMA:
        raise RuntimeError(f"Schema mismatch in {meta_path}: {meta.get('schema')} != {SD8_SCHEMA}")
    if bool(meta.get("pure_2cell")) != bool(pure_2cell):
        raise RuntimeError(f"Arm mismatch: checkpoint {bin_path.name} has pure_2cell={meta.get('pure_2cell')} but audit ran with pure_2cell={pure_2cell}")
    raw_bytes = bin_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    if meta.get("sha256") != sha:
        raise RuntimeError(f"SHA-256 mismatch for {bin_path.name}")
    dna = np.frombuffer(raw_bytes, dtype=np.float32).copy()
    if dna.size != 1024:
        raise RuntimeError(f"Expected 1024 float32 (4096 B), got {dna.size}")
    return dna


def build_lib(pure_2cell: bool = False) -> ctypes.CDLL:
    tag = "2cell" if pure_2cell else "3cell"
    so_path = Path(f"/tmp/libv8_gate3_{tag}_fp64.so")
    src = HERE / "v8_gate3_bridge.cpp"
    hdr = ROOT / "core" / "streamdna_v8.hpp"
    if not so_path.exists() or so_path.stat().st_mtime < max(src.stat().st_mtime, hdr.stat().st_mtime):
        subprocess.run([
            "g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC",
            f"-DSD8_PURE_2CELL={1 if pure_2cell else 0}", str(src), "-o", str(so_path),
        ], check=True)
    lib = ctypes.CDLL(str(so_path))
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    lib.v8g3_arm_alloc.argtypes = [ctypes.c_int]
    lib.v8g3_get_allocs.restype = ctypes.c_uint64
    lib.v8g3_create.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.v8g3_create.restype = ctypes.c_void_p
    lib.v8g3_destroy.argtypes = [ctypes.c_void_p]
    lib.v8g3_reset_blank.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.v8g3_inter_trial.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.v8g3_observe.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_double]
    lib.v8g3_act.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, dp]
    lib.v8g3_choose.argtypes = [ctypes.c_void_p, dp, ctypes.c_int, ctypes.c_int, dp]
    lib.v8g3_choose.restype = ctypes.c_int
    lib.v8g3_stats.argtypes = [ctypes.c_void_p, dp]
    return lib


def ortho16(rng: np.random.Generator, n: int) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((16, n)))
    return np.ascontiguousarray(Q.T, dtype=np.float64)


def rand_unit16(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(16)
    return np.ascontiguousarray(v / (np.linalg.norm(v) + 1e-8), dtype=np.float64)


def make_rtab(rng: np.random.Generator, n_cues: int = 4) -> np.ndarray:
    rtab = np.zeros((n_cues, 4), dtype=np.float64)
    for c in range(n_cues):
        p = rng.permutation(4)
        rtab[c, p[0]] = 1.0
        rtab[c, p[1]] = -1.0
    return rtab


def run_delay_trial_block(lib: ctypes.CDLL, ctx, trial_seed: int, D: int,
                          reset_seed: int, mode: str = "normal") -> tuple[float, np.ndarray]:
    """Run one delayed-attribution block (`normal`, `rew_removed`, `rew_shuffled`, `gate_closed`) with PAIRED RNG."""
    dp = ctypes.POINTER(ctypes.c_double)
    rng = np.random.default_rng(trial_seed)
    lib.v8g3_reset_blank(ctx, reset_seed)
    cues = ortho16(rng, 8)
    rtab = make_rtab(rng, 4)
    act_perms = [rng.permutation(4) for _ in range(4)]
    force_close = 1 if mode == "gate_closed" else 0
    u4 = np.zeros(4, dtype=np.float64)

    n_eps = 28
    # Independent RNG for reward shuffle so base trajectory RNG stays 100% paired!
    shuf_rng = np.random.default_rng(trial_seed ^ 0x5A5A5A5A)
    shuf_rews = shuf_rng.permutation([1.0, -1.0, 0.0, 0.0] * (n_eps // 4))

    for ep in range(n_eps):
        lib.v8g3_inter_trial(ctx, 10)
        c = ep % 4
        if ep < 16:
            a0 = int(act_perms[c][ep // 4])
        else:
            a0 = lib.v8g3_choose(ctx, cues[c].ctypes.data_as(dp), 0, force_close, u4.ctypes.data_as(dp))
        t_pre = int(rng.integers(0, 3))
        for _ in range(t_pre):
            xd = rand_unit16(rng)
            lib.v8g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0)
        lib.v8g3_observe(ctx, cues[c].ctypes.data_as(dp), a0, 0.0)
        for _ in range(1, D):
            xd = rand_unit16(rng)
            lib.v8g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0)
        xd = rand_unit16(rng)
        if mode == "rew_removed":
            rew = 0.0
        elif mode == "rew_shuffled":
            rew = float(shuf_rews[ep])
        else:
            rew = float(rtab[c, a0])
        lib.v8g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), rew)

    hits = 0
    for c in range(4):
        lib.v8g3_inter_trial(ctx, 8)
        ch = lib.v8g3_choose(ctx, cues[c].ctypes.data_as(dp), 1, force_close, u4.ctypes.data_as(dp))
        if ch >= 0 and rtab[c, ch] > 0.5:
            hits += 1
    st = np.zeros(4, dtype=np.float64)
    lib.v8g3_stats(ctx, st.ctypes.data_as(dp))
    return hits / 4.0, st


def score_oneshot_output(u4: np.ndarray, chosen: int, a_bad: int, a_neut: int) -> bool:
    """Strict 1-shot criterion: demonstrated neutral MUST outrank demonstrated fatal (`u_neut > u_bad + 0.02`) AND chosen != a_bad!"""
    return chosen >= 0 and chosen != a_bad and float(u4[a_neut]) > float(u4[a_bad]) + 0.02


def run_oneshot_block(lib: ctypes.CDLL, ctx, trial_seed: int, reset_seed: int,
                      mode: str = "normal") -> tuple[float, np.ndarray]:
    """Paired 1-shot fatal-vs-neutral block (`normal`, `rew_removed`, `rew_shuffled`, `rew_reversed`, `gate_closed`)."""
    dp = ctypes.POINTER(ctypes.c_double)
    rng = np.random.default_rng(trial_seed)
    shuf_rng = np.random.default_rng(trial_seed ^ 0xA5A5A5A5)
    lib.v8g3_reset_blank(ctx, reset_seed)
    cues = ortho16(rng, 8)
    force_close = 1 if mode == "gate_closed" else 0
    u4 = np.zeros(4, dtype=np.float64)
    av = 0
    for c in range(4):
        p4 = rng.permutation(4); a_bad, a_neut = int(p4[0]), int(p4[1])
        if mode == "rew_removed":
            r_bad, r_neut = 0.0, 0.0
        elif mode == "rew_reversed":
            r_bad, r_neut = 0.0, -1.0
        elif mode == "rew_shuffled":
            r_bad, r_neut = (-1.0, 0.0) if shuf_rng.uniform() < 0.5 else (0.0, -1.0)
        else:
            r_bad, r_neut = -1.0, 0.0
        order = [(a_bad, r_bad), (a_neut, r_neut)] if rng.uniform() < 0.5 else [(a_neut, r_neut), (a_bad, r_bad)]
        for a_tr, r_tr in order:
            lib.v8g3_inter_trial(ctx, 10)
            lib.v8g3_observe(ctx, cues[c].ctypes.data_as(dp), a_tr, 0.0)
            for _ in range(1, 15):
                xd = rand_unit16(rng); lib.v8g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), 0.0)
            xd = rand_unit16(rng); lib.v8g3_observe(ctx, xd.ctypes.data_as(dp), int(rng.integers(0, 4)), r_tr)
        lib.v8g3_inter_trial(ctx, 8)
        ch = lib.v8g3_choose(ctx, cues[c].ctypes.data_as(dp), 1, force_close, u4.ctypes.data_as(dp))
        if score_oneshot_output(u4, ch, a_bad, a_neut):
            av += 1
    st = np.zeros(4, dtype=np.float64)
    lib.v8g3_stats(ctx, st.ctypes.data_as(dp))
    return av / 4.0, st


def _eval_one_life(args) -> dict:
    dna_bytes, sd, life, hidden_w, n_layers, blk_sz, pure_2cell = args
    lib = build_lib(pure_2cell=pure_2cell)
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    dna_c = np.frombuffer(dna_bytes, dtype=np.float32).copy()
    ctx = lib.v8g3_create(dna_c.ctypes.data_as(fp), hidden_w, n_layers, blk_sz, 66000 + sd * 1000 + life)
    u4 = np.zeros(4, dtype=np.float64)
    st = np.zeros(4, dtype=np.float64)
    tot_act_b = 0.0; tot_all_b = 0.0; max_u_sil = 0.0
    out: dict[str, float | int] = {"sd": sd}
    try:
        lib.v8g3_arm_alloc(1)
        for D in DELAY_SPECTRUM:
            t_sd = 55000 + sd * 10000 + life * 100 + D
            r_sd = 66000 + sd * 10000 + life * 100 + D
            acc, st = run_delay_trial_block(lib, ctx, t_sd, D, r_sd, mode="normal")
            out[f"d{D}"] = acc
            tot_act_b += st[0]; tot_all_b += st[1]; max_u_sil = max(max_u_sil, st[2])

        # 3 Paired Negative Controls at D=15 (EXACT same trial_seed & reset_seed as normal D=15!)
        t_sd15 = 55000 + sd * 10000 + life * 100 + 15
        r_sd15 = 66000 + sd * 10000 + life * 100 + 15
        for cname, mode in (("ctrl_rew_removed", "rew_removed"),
                            ("ctrl_rew_shuffled", "rew_shuffled"),
                            ("ctrl_gate_closed", "gate_closed")):
            acc_c, st = run_delay_trial_block(lib, ctx, t_sd15, 15, r_sd15, mode=mode)
            out[cname] = acc_c
            max_u_sil = max(max_u_sil, st[2])

        # HARD 2-Event: randomized timing + unit-norm salient distractor + shuffled action order
        rng2 = np.random.default_rng(77000 + sd * 10000 + life)
        lib.v8g3_reset_blank(ctx, 77000 + sd * 1000 + life)
        cues = ortho16(rng2, 8)
        rtab = make_rtab(rng2, 4)
        act_perms = [rng2.permutation(4) for _ in range(4)]
        for ep in range(32):
            lib.v8g3_inter_trial(ctx, 10)
            c = ep % 4; sp_c = int(rng2.integers(4, 8))
            a0 = int(act_perms[c][ep // 4]) if ep < 16 else lib.v8g3_choose(ctx, cues[c].ctypes.data_as(dp), 0, 0, u4.ctypes.data_as(dp))
            t_pre = int(rng2.integers(0, 3))
            t_dist = int(rng2.integers(1, 15))
            for _ in range(t_pre):
                xd = rand_unit16(rng2); lib.v8g3_observe(ctx, xd.ctypes.data_as(dp), int(rng2.integers(0, 4)), 0.0)
            lib.v8g3_observe(ctx, cues[c].ctypes.data_as(dp), a0, 0.0)
            for t in range(1, 15):
                if t == t_dist:
                    lib.v8g3_observe(ctx, cues[sp_c].ctypes.data_as(dp), int(rng2.integers(0, 4)), 0.0)
                else:
                    xd = rand_unit16(rng2); lib.v8g3_observe(ctx, xd.ctypes.data_as(dp), int(rng2.integers(0, 4)), 0.0)
            xd = rand_unit16(rng2)
            lib.v8g3_observe(ctx, xd.ctypes.data_as(dp), int(rng2.integers(0, 4)), float(rtab[c, a0]))
        hits2 = 0
        for c in range(4):
            lib.v8g3_inter_trial(ctx, 8)
            ch = lib.v8g3_choose(ctx, cues[c].ctypes.data_as(dp), 1, 0, u4.ctypes.data_as(dp))
            if ch >= 0 and rtab[c, ch] > 0.5:
                hits2 += 1
        out["2ev"] = hits2 / 4.0
        splk_vals = []
        for c in range(4, 8):
            lib.v8g3_inter_trial(ctx, 8)
            lib.v8g3_act(ctx, cues[c].ctypes.data_as(dp), 0, u4.ctypes.data_as(dp))
            splk_vals.append(float(np.linalg.norm(u4)))
        out["splk"] = float(np.mean(splk_vals))
        lib.v8g3_stats(ctx, st.ctypes.data_as(dp))
        tot_act_b += st[0]; tot_all_b += st[1]; max_u_sil = max(max_u_sil, st[2])

        # Paired 1-Shot Fatal vs Neutral + 4 Mandatory Paired Controls (EXACT same seed!)
        t_1sh = 88000 + sd * 10000 + life
        r_1sh = 89000 + sd * 10000 + life
        acc_1, st = run_oneshot_block(lib, ctx, t_1sh, r_1sh, mode="normal")
        out["1sh"] = acc_1
        tot_act_b += st[0]; tot_all_b += st[1]; max_u_sil = max(max_u_sil, st[2])
        for cname, mode in (("ctrl_1sh_rew_removed", "rew_removed"),
                            ("ctrl_1sh_rew_shuffled", "rew_shuffled"),
                            ("ctrl_1sh_rew_reversed", "rew_reversed"),
                            ("ctrl_1sh_gate_closed", "gate_closed")):
            acc_c, st = run_oneshot_block(lib, ctx, t_1sh, r_1sh, mode=mode)
            out[cname] = acc_c
            max_u_sil = max(max_u_sil, st[2])

        out["act"] = tot_act_b / max(1.0, tot_all_b)
        out["max_u_sil"] = max_u_sil
        out["allocs"] = int(lib.v8g3_get_allocs())
        lib.v8g3_arm_alloc(0)
        return out
    finally:
        lib.v8g3_arm_alloc(0)
        lib.v8g3_destroy(ctx)


def eval_geom(pure_2cell: bool, dnas: dict[int, np.ndarray], seeds: list[int], n_lives: int,
              name: str, hidden_w: int, n_layers: int, blk_sz: int, workers: int) -> dict:
    d_keys = [f"d{D}" for D in DELAY_SPECTRUM]
    ctrl_keys = [
        "ctrl_rew_removed", "ctrl_rew_shuffled", "ctrl_gate_closed",
        "ctrl_1sh_rew_removed", "ctrl_1sh_rew_shuffled", "ctrl_1sh_rew_reversed", "ctrl_1sh_gate_closed",
    ]
    all_keys = d_keys + ["2ev", "1sh", "splk", "act"] + ctrl_keys
    per_seed = {s: {k: [] for k in all_keys} for s in seeds}
    t0 = time.time()

    tasks = [(dnas[sd].tobytes(), sd, life, hidden_w, n_layers, blk_sz, pure_2cell)
             for sd in seeds for life in range(n_lives)]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_eval_one_life, tasks))
    else:
        results = [_eval_one_life(t) for t in tasks]

    max_u_sil = max(float(r["max_u_sil"]) for r in results)
    max_allocs = max(int(r["allocs"]) for r in results)
    for r in results:
        sd = int(r["sd"])
        for k in all_keys:
            per_seed[sd][k].append(float(r[k]))

    def agg(k):
        vals = np.array([float(np.mean(per_seed[s][k])) for s in seeds], dtype=np.float64)
        return {
            "mean": float(np.mean(vals)),
            "std_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": {str(s): float(np.mean(per_seed[s][k])) for s in seeds},
        }

    row = {"geom": name, "max_u_sil": max_u_sil, "max_runtime_allocs": max_allocs}
    for k in all_keys:
        row[k] = agg(k)
    d_str = " ".join(f"D{D}={100*row[f'd{D}']['mean']:4.1f}%" for D in DELAY_SPECTRUM)
    print(
        f"{name:22s} | {d_str} | 2Ev={100*row['2ev']['mean']:4.1f}% (SpLk={row['splk']['mean']:.3f}) | "
        f"1Sh={100*row['1sh']['mean']:4.1f}% (NoR={100*row['ctrl_1sh_rew_removed']['mean']:4.1f}% "
        f"Rev={100*row['ctrl_1sh_rew_reversed']['mean']:4.1f}% Cls={100*row['ctrl_1sh_gate_closed']['mean']:4.1f}%) | "
        f"Ctrl15(NoR={100*row['ctrl_rew_removed']['mean']:4.1f}% Shuf={100*row['ctrl_rew_shuffled']['mean']:4.1f}% "
        f"Cls={100*row['ctrl_gate_closed']['mean']:4.1f}%) | Act={100*row['act']['mean']:4.1f}% allocs={max_allocs} | {time.time()-t0:4.1f}s",
        flush=True,
    )
    if row["ctrl_gate_closed"]["mean"] > 0.0 or row["ctrl_1sh_gate_closed"]["mean"] > 0.0:
        raise RuntimeError(f"Forced-closed-gate control leaked non-zero accuracy!")
    if n_lives >= 20 and (row["ctrl_rew_removed"]["mean"] > 0.35 or row["ctrl_rew_shuffled"]["mean"] > 0.35):
        raise RuntimeError(f"D=15 negative control exceeded chance bound!")
    if n_lives >= 20 and (row["ctrl_1sh_rew_removed"]["mean"] > 0.55 or row["ctrl_1sh_rew_shuffled"]["mean"] > 0.55):
        raise RuntimeError(f"1-Shot negative control exceeded chance bound!")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--lives", type=int, default=40)
    ap.add_argument("--pure-2cell", action="store_true")
    ap.add_argument("--prefix", type=str, default="")
    ap.add_argument("--workers", type=int, default=min(18, os.cpu_count() or 8))
    args = ap.parse_args()
    prefix = args.prefix or ("champ_streamdna_v8_2cell_gate3_routeB_4096b_seed" if args.pure_2cell else "champ_streamdna_v8_gate3_routeB_4096b_seed")
    build_lib(pure_2cell=args.pure_2cell)
    dnas = {s: load_verified_dna(RES_DIR / f"{prefix}{s}.bin", pure_2cell=args.pure_2cell) for s in args.seeds}

    tag = "PURE-2CELL" if args.pure_2cell else "3-CELL"
    print(f"=== StreamDNA v8.0 ({tag}) GATE-3 FULL-SPECTRUM FP64 AUDIT (D={DELAY_SPECTRUM}, {args.workers} CORES, {len(args.seeds)*args.lives} LIVES/GEOM) ===", flush=True)
    rows = [
        eval_geom(args.pure_2cell, dnas, args.seeds, args.lives, "L3_Std  {20,64,64}",    64, 3, 8, args.workers),
        eval_geom(args.pure_2cell, dnas, args.seeds, args.lives, "L3_Wide {20,128,128}", 128, 3, 16, args.workers),
        eval_geom(args.pure_2cell, dnas, args.seeds, args.lives, "L4_Deep {20,64,64,64}", 64, 4, 8, args.workers),
    ]
    out = RES_DIR / f"audit_v8_{'2cell' if args.pure_2cell else '3cell'}_gate3.json"
    out.write_text(json.dumps({
        "dna_bytes": 4096, "schema": SD8_SCHEMA, "arm": tag, "delays": list(DELAY_SPECTRUM),
        "seeds": args.seeds, "lives_per_seed": args.lives, "rows": rows,
    }, indent=2), encoding="utf-8")
    print(f"[SAVED] {out}", flush=True)


if __name__ == "__main__":
    main()
