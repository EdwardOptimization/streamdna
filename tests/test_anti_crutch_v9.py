#!/usr/bin/env python3
"""StreamDNA v9.0 — Hardened 15-Check Bitter-Lesson & Phylogeny Anti-Crutch Gate.

MUST pass under `python3 -O tests/test_anti_crutch_v9.py` (no side effects in assert).
Verifies:
  1. Static AST/Regex Zero-Crutch Scan (incl. zero Rock/Stick enums, zero if(OOD/think/turn_take/imitate/heal)) + step() <= 200 lines
  2. Strictly 0 runtime malloc across full brain + world simulation (Stages 1..6)
  3. Full Sensory+Motor Wire Permutation Equivariance (perm_sensory_motor)
  4. Exact Hidden-Neuron Permutation Equivariance across awake+dormant+mitosis (perm_hidden)
  5. Lossless 0 * W = 0 hardware tile zero-skipping vs. untiled dense (exact 0.00e+00)
  6. Mitosis awakening immediate output shock (exact 0.00e+00, non-vacuous growth)
  7. Neutral gene duplication H -> 2H -> 4H behavioral invariance (exact 0.00e+00)
  8. Exact physical energy conservation across Stages 1..6 (brain ATP + muscle drain E)
  9. Mandatory birth-time perm_all defeats hardcoded fixed-wire reflex baseline
 10. Stage-2 delayed-digestion poison (tau in [10, 200]) defeats blind-eater baseline
 11. Deliberate negative mutation fixtures (10/10 MUST be caught!)
 12. Repository secret, credential & personal-path hygiene scan
 13. True Body & Tool Adaptability: morphology/polarity & generic-prop color randomization defeat fixed heuristics
 14. Physical Receptor AGC: 100x DC-offset & 4x scale stabilization + exact 0.00e+00 channel permutation equivariance
 15. Cross-Morphology Stage 5 elders/newborns & Stage 6 shared-air near-field own-voice masking (turn-taking physics)
"""
from __future__ import annotations

import ctypes
import pathlib
import re
import subprocess
import sys
import tempfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE_HPP = ROOT / "core/streamdna_v9.hpp"
WORLD_HPP = ROOT / "core/world2d_v9.hpp"
BRIDGE_CPP = ROOT / "demos/24_streamdna_v9_phylogeny/v9_bridge.cpp"
EVAL_PY = ROOT / "demos/24_streamdna_v9_phylogeny/eval_v9_phylogeny.py"
EVOLVE_CU = ROOT / "demos/24_streamdna_v9_phylogeny/evolve_v9_gpu.cu"
RUN_GPU_PY = ROOT / "demos/24_streamdna_v9_phylogeny/run_v9_phylogeny_gpu.py"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _strip_cpp_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def scan_core_text(core_src: str) -> list[str]:
    """Static Bitter-Lesson red-line scan on core/streamdna_v9.hpp."""
    code = _strip_cpp_comments(core_src)
    errors: list[str] = []
    banned = [
        (r"\bS_layer_max\b|\bu_max_prev\b|\bu_pk\b", "Layer-wide block competition (S_layer_max) forbidden"),
        (r"\bc_time\b|\bc_depth\b", "Neuron index serial number (c_time / c_depth) forbidden"),
        (r"\bG_omega\b|\bg_omega\b|\bg_motor\b", "Separate motor gate G_omega forbidden (Pure-2-Cell only)"),
        (r"\(\s*(?:Real\s*\(\s*1\s*\)|1(?:\.0f?)?)\s*-\s*m\b", "Hardcoded (1 - m) consolidation multiplier forbidden"),
        (r"\bdw_elig\b|\bact_g\b|\be_fast\b|\be_slow\b", "Hardcoded eligibility/coactivity envelope forbidden"),
        (r"\bbool\s+learn\b|\blearn\s*=", "External learn=false mode switch forbidden (always-learning only)"),
        (r"\breset_state\b|\brewind\b", "Mid-life reset_state / state-rewind forbidden"),
        (r"\bis_motor\b|\bis_vision\b|\bis_audio\b|\bis_sensory\b", "Modality/wire type branch forbidden"),
        (r"\bsoftmax\b|\battention\b|\bstd::vector\b|\bmalloc\b|\bcalloc\b|\brealloc\b|\bnew\s+", "Heap/Attention/Softmax forbidden in core"),
        (r"\bbu_k\s*\*\s*|\bh_pre\s*\*\s*h_post\b|\bx_pre\s*\*\s*", "Manual multiplicative feature product forbidden"),
        (r"\bis_ood\b|\bOOD_mode\b|\bif\s*\([^)]*(?:ood|think|turn_take|imitate|heal)", "Hardcoded behavioral mode branch (OOD/think/turn_take/imitate/heal) forbidden"),
    ]
    for pat, msg in banned:
        if re.search(pat, code):
            errors.append(msg)

    # Check StreamBrainV9::step() line budget (<= 200 lines)
    m = re.search(r"BrainStepMetrics\s+step\s*\(", core_src)
    if not m:
        errors.append("StreamBrainV9::step() not found")
    else:
        sub = core_src[m.start():]
        depth, started, end_idx = 0, False, len(sub)
        for idx, ch in enumerate(sub):
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
                if started and depth == 0:
                    end_idx = idx + 1
                    break
        n_lines = sub[:end_idx].count("\n") + 1
        if n_lines > 200:
            errors.append(f"StreamBrainV9::step() too long: {n_lines} lines (budget <= 200)")
    return errors


def scan_world_text(world_src: str) -> list[str]:
    """Static Bitter-Lesson red-line scan on core/world2d_v9.hpp."""
    code = _strip_cpp_comments(world_src)
    errors: list[str] = []
    banned = [
        (r"\bhas_key\b|\bopen_door\b|\bpuzzle_state\b|\bunlock_door\b", "Scripted puzzle logic switch forbidden"),
        (r"\bcuriosity_bonus\b|\bimitation_loss\b|\bcomm_reward\b|\bshaping_reward\b|\bstage_bonus\b", "Psychological/stage proxy reward forbidden"),
        (r"\bstd::vector\b|\bmalloc\b|\bcalloc\b|\bnew\s+", "Runtime heap allocation forbidden in world engine"),
        (r"\breset_state\b|\brewind\b", "State-rewind forbidden in irreversible life universe"),
        (r"\benum\b[^;{]*\b(?:Rock|Stick|ToolType)\b|\bstruct\s+(?:Rock|Stick)\b|\bis_rock\b|\bis_stick\b", "Hardcoded Rock/Stick tool enum or class forbidden (generic RigidBody only)"),
    ]
    for pat, msg in banned:
        if re.search(pat, code):
            errors.append(msg)
    return errors


def scan_cuda_trainer_text(cu_src: str, py_src: str) -> list[str]:
    """Static purity scan on GPU evolution kernel & runner (zero proxy rewards, zero internal peeking)."""
    code = _strip_cpp_comments(cu_src)
    errors: list[str] = []
    banned = [
        (r"\bcuriosity_bonus\b|\bimitation_loss\b|\bcomm_reward\b|\bmitosis_bonus\b|\bstage_bonus\b", "Psychological/stage proxy reward forbidden in GPU trainer"),
        (r"\bS_layer_max\b|\bG_omega\b|\bc_time\b|\bbool\s+learn\b|\breset_state\b", "Legacy brain scaffold forbidden in CUDA kernel"),
        (r"\bfitness\s*=.*(?:\bd_W_T\b|\bd_S1_T\b|\bs_h\b|\bs_u\b|\bs_mitosis_tot\b|\bawake_final\b)", "Internal-state peeking forbidden in GPU fitness"),
        (r"\b(?:if|for)\s*\([^)]*\btid\b[^)]*\)\s*\{[^}]*__syncthreads\s*\(", "Divergent __syncthreads() inside tid-guarded block"),
    ]
    for pat, msg in banned:
        if re.search(pat, code):
            errors.append(msg)
    if re.search(r"curiosity|imitation_loss|comm_reward|mitosis_bonus", py_src, re.I):
        errors.append("Psychological/stage proxy reward forbidden in Python GPU runner")
    return errors


HARNESS_CPP = r"""
#define SD9_USE_DOUBLE 1
#include "core/streamdna_v9.hpp"
#include "core/world2d_v9.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

using namespace streamdna9;

static std::atomic<uint64_t> g_allocs{0};
static std::atomic<bool>     g_armed{false};

void *operator new(std::size_t n) {
  if (g_armed.load(std::memory_order_relaxed)) g_allocs.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

struct TestBrain {
  StreamBrainV9 b;
  int n_max;
  Real     *r_slab;
  uint64_t *u64_slab;
  uint8_t  *u8_slab;
};

extern "C" {

void t_arm(int on) {
  if (on) g_allocs.store(0, std::memory_order_relaxed);
  g_armed.store(on != 0, std::memory_order_relaxed);
}
uint64_t t_allocs() { return g_allocs.load(std::memory_order_relaxed); }

int t_dna_floats(int hc, int hl) { return StreamDNAv9::float_count(hc, hl); }

void t_dup_2x(const float *src, int hc, int hl, float *dst, float eps, uint64_t seed) {
  StreamDNAv9::duplicate_2x(src, hc, hl, dst, eps, seed);
}

TestBrain *t_create(const float *dna, int hc, int hl, int n_bnd, int n_max, int n_init_hid, uint64_t seed) {
  auto *tb = new TestBrain();
  tb->n_max    = n_max;
  tb->r_slab   = new Real[StreamBrainV9::required_real_count(n_max)];
  tb->u64_slab = new uint64_t[StreamBrainV9::required_u64_count(n_max)];
  tb->u8_slab  = new uint8_t[StreamBrainV9::required_u8_count(n_max)];
  tb->b.bind_arena(n_bnd, n_max, tb->r_slab, tb->u64_slab, tb->u8_slab);
  tb->b.init_birth(dna, hc, hl, n_init_hid, seed);
  return tb;
}

void t_destroy(TestBrain *tb) {
  if (!tb) return;
  delete[] tb->r_slab;
  delete[] tb->u64_slab;
  delete[] tb->u8_slab;
  delete tb;
}

// Copy exact state from src to dst, optionally permuting all nodes by perm[N_max]
void t_copy_permuted(const TestBrain *src, TestBrain *dst, const int *perm) {
  const int N = src->n_max;
  dst->b.dna = src->b.dna;
  dst->b.ecfg = src->b.ecfg;
  dst->b.tick = src->b.tick;
  dst->b.birth_seed = src->b.birth_seed;
  for (int i = 0; i < N; ++i) {
    int pi = perm[i];
    dst->b.u[pi]       = src->b.u[i];
    dst->b.h[pi]       = src->b.h[i];
    dst->b.h_prev[pi]  = src->b.h_prev[i];
    dst->b.cur[pi]     = src->b.cur[i];
    dst->b.rate[pi]    = src->b.rate[i];
    dst->b.trophic[pi] = src->b.trophic[i];
    dst->b.uid[pi]     = src->b.uid[i];
    dst->b.alive[pi]   = src->b.alive[i];
    for (int j = 0; j < N; ++j) {
      int pj = perm[j];
      dst->b.W[pi * N + pj]  = src->b.W[i * N + j];
      dst->b.S1[pi * N + pj] = src->b.S1[i * N + j];
      dst->b.S2[pi * N + pj] = src->b.S2[i * N + j];
    }
  }
  dst->b.rebuild_active_list();
}

void t_step(
    TestBrain *tb, const double *x_ext, double blood_dE, double blood_E, double raw_E,
    double *h_bnd_out, int dense_ref,
    double *atp_out, int *awake_hid_out, int *mitosis_out, int *tiles_skip_out) {
  BrainStepMetrics m = tb->b.step(x_ext, blood_dE, blood_E, raw_E, h_bnd_out, dense_ref != 0);
  if (atp_out)        *atp_out = m.brain_atp;
  if (awake_hid_out)  *awake_hid_out = m.n_awake_hid;
  if (mitosis_out)    *mitosis_out = m.mitosis_events;
  if (tiles_skip_out) *tiles_skip_out = m.tiles_skipped;
}

void t_get_state(const TestBrain *tb, double *u_out, double *h_out, double *w_out, double *s1_out, double *s2_out, uint8_t *alive_out) {
  const int N = tb->n_max;
  if (u_out)     std::memcpy(u_out, tb->b.u, sizeof(double) * N);
  if (h_out)     std::memcpy(h_out, tb->b.h, sizeof(double) * N);
  if (w_out)     std::memcpy(w_out, tb->b.W, sizeof(double) * N * N);
  if (s1_out)    std::memcpy(s1_out, tb->b.S1, sizeof(double) * N * N);
  if (s2_out)    std::memcpy(s2_out, tb->b.S2, sizeof(double) * N * N);
  if (alive_out) std::memcpy(alive_out, tb->b.alive, sizeof(uint8_t) * N);
}

void t_set_mitosis_cost(TestBrain *tb, double cost) { tb->b.ecfg.mitosis_cost = cost; }

} // extern "C"
"""


def compile_harness(tmp: pathlib.Path, include_dir: pathlib.Path = ROOT, tag: str = "main") -> ctypes.CDLL:
    cpp = tmp / f"harness_v9_{tag}.cpp"
    so = tmp / f"libharness_v9_{tag}.so"
    cpp.write_text(HARNESS_CPP, encoding="utf-8")
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{include_dir}", str(cpp), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.t_arm.argtypes = [ctypes.c_int]
    lib.t_allocs.restype = ctypes.c_uint64
    lib.t_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.t_dna_floats.restype = ctypes.c_int
    lib.t_dup_2x.argtypes = [fp, ctypes.c_int, ctypes.c_int, fp, ctypes.c_float, ctypes.c_uint64]
    lib.t_create.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.t_create.restype = ctypes.c_void_p
    lib.t_destroy.argtypes = [ctypes.c_void_p]
    lib.t_copy_permuted.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ip]
    lib.t_step.argtypes = [
        ctypes.c_void_p, dp, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        dp, ctypes.c_int, dp, ip, ip, ip,
    ]
    lib.t_get_state.argtypes = [ctypes.c_void_p, dp, dp, dp, dp, dp, u8p]
    lib.t_set_mitosis_cost.argtypes = [ctypes.c_void_p, ctypes.c_double]
    return lib


def compile_bridge(tmp: pathlib.Path, include_dir: pathlib.Path = ROOT, tag: str = "main") -> ctypes.CDLL:
    so = tmp / f"libv9_bridge_{tag}.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{include_dir}", str(BRIDGE_CPP), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.v9_run_life.argtypes = [
        fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_void_p,
    ]
    lib.v9_run_baseline.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_void_p,
    ]
    lib.v9_probe_tool_color_shortcut.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.v9_probe_tool_color_shortcut.restype = ctypes.c_double
    dp = ctypes.POINTER(ctypes.c_double)
    lib.v9_probe_agc.argtypes = [dp, dp, dp]
    lib.v9_probe_stage56.argtypes = [dp, dp, dp, dp]
    return lib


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
        ("energy_final", ctypes.c_double),
        ("cum_net_energy", ctypes.c_double),
        ("total_ingested", ctypes.c_double),
        ("total_basal", ctypes.c_double),
        ("total_muscle", ctypes.c_double),
        ("total_brain_atp", ctypes.c_double),
        ("total_damage", ctypes.c_double),
        ("max_energy_err", ctypes.c_double),
        ("acoustic_peak", ctypes.c_double),
        ("runtime_allocs", ctypes.c_uint64),
    ]


def make_active_v9_dna(hc: int = 10, hl: int = 10, trophic_bias: float = 0.8, thresh_bias: float = -0.2) -> np.ndarray:
    """Rich non-vacuous ~1 KB DNA with active firing, plasticity, sparsity, and mitosis."""
    rng = np.random.default_rng(2029)
    n_f = hc * 14 + hl * 12
    dna = (rng.standard_normal(n_f) * 0.28).astype(np.float32)
    off_cw1 = 0
    off_cw2 = hc * 8
    off_lw1 = off_cw2 + 6 * hc
    off_lw2 = off_lw1 + hl * 9

    cw1 = dna[off_cw1:off_cw2].reshape(hc, 8)
    cw2 = dna[off_cw2:off_lw1].reshape(6, hc)
    lw1 = dna[off_lw1:off_lw2].reshape(hl, 9)
    lw2 = dna[off_lw2:].reshape(3, hl)

    # Strong drive from x_in and cur, moderate threshold, controllable trophic output
    cw1[0, 1] = 1.2; cw1[0, 2] = 1.6; cw2[1, 0] = 1.4
    cw1[1, 7] = 1.5; cw2[2, 1] = thresh_bias; cw2[5, 1] = trophic_bias
    # Balanced signed synaptic plasticity & state trace evolution (active without +4 runaway)
    lw1[0, 0] = 0.9; lw1[0, 1] = 0.9; lw1[0, 7] = 0.8
    lw1[1, 4] = 1.0; lw1[1, 5] = 0.6
    lw2[0, 0] = 0.35; lw2[0, 1] = -0.25
    lw2[1, 0] = 0.8;  lw2[2, 0] = -0.6
    return dna


def check1_static_scan() -> None:
    core_errs = scan_core_text(CORE_HPP.read_text(encoding="utf-8"))
    world_errs = scan_world_text(WORLD_HPP.read_text(encoding="utf-8"))
    cuda_errs = scan_cuda_trainer_text(EVOLVE_CU.read_text(encoding="utf-8"), RUN_GPU_PY.read_text(encoding="utf-8"))
    _req(not core_errs, f"[FAIL 1/15] Core Bitter-Lesson violation: {core_errs}")
    _req(not world_errs, f"[FAIL 1/15] World Bitter-Lesson violation: {world_errs}")
    _req(not cuda_errs, f"[FAIL 1/15] CUDA/Runner Purity violation: {cuda_errs}")
    # Count exact step() lines
    src = CORE_HPP.read_text(encoding="utf-8")
    m = re.search(r"BrainStepMetrics\s+step\s*\(", src)
    _req(m is not None, "[FAIL 1/12] step() missing")
    sub = src[m.start():]
    depth, started, end_idx = 0, False, len(sub)
    for idx, ch in enumerate(sub):
        if ch == "{":
            depth += 1; started = True
        elif ch == "}":
            depth -= 1
            if started and depth == 0:
                end_idx = idx + 1; break
    step_lines = sub[:end_idx].count("\n") + 1
    print(f"[PASS 1/15] Static Zero-Crutch Scan: core & world 100% clean; StreamBrainV9::step() = {step_lines} lines (<= 200).")


def check2_zero_malloc(bridge: ctypes.CDLL) -> None:
    dna = make_active_v9_dna(10, 10, trophic_bias=0.8)
    fp = ctypes.POINTER(ctypes.c_float)
    tot_allocs = 0
    for stage in range(1, 7):
        out = V9EpisodeOut()
        na = 3 if stage >= 5 else 1
        bridge.v9_run_life(dna.ctypes.data_as(fp), 10, 10, 64, 8, stage, 120, na, 1, 700 + stage, ctypes.byref(out))
        tot_allocs += int(out.runtime_allocs)
        _req(out.runtime_allocs == 0, f"[FAIL 2/12] Runtime malloc detected at stage {stage}: {out.runtime_allocs}")
    print(f"[PASS 2/15] Strictly 0 Runtime Malloc verified across all 6 stages (Stages 1..6, allocs={tot_allocs}).")


def _run_perm_test(lib: ctypes.CDLL, perm: np.ndarray, n_bnd: int, n_max: int, n_init_hid: int, n_ticks: int = 30) -> tuple[float, float, float, int]:
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    dna = make_active_v9_dna(10, 10, trophic_bias=0.9)

    b0 = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 12345)
    b1 = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 99999)
    lib.t_copy_permuted(b0, b1, perm.ctypes.data_as(ip))

    rng = np.random.default_rng(314)
    o0, o1 = np.zeros(n_bnd), np.zeros(n_bnd)
    atp0, atp1 = ctypes.c_double(), ctypes.c_double()
    ah0, ah1 = ctypes.c_int(), ctypes.c_int()
    mit0, mit1 = ctypes.c_int(), ctypes.c_int()
    ts0, ts1 = ctypes.c_int(), ctypes.c_int()

    inv_bnd = np.argsort(perm[:n_bnd])
    max_do = max_datp = max_h_mag = 0.0
    tot_mit = 0
    for t in range(n_ticks):
        x0 = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        x1 = np.zeros(n_bnd, dtype=np.float64)
        for i in range(n_bnd):
            x1[perm[i]] = x0[i]
        dE = float(np.sin(0.3 * t))
        E_lvl = 0.5
        raw_E = 10.0 if (t == 5 or t == 15) else 1.0
        lib.t_step(b0, x0.ctypes.data_as(dp), dE, E_lvl, raw_E, o0.ctypes.data_as(dp), 0,
                   ctypes.byref(atp0), ctypes.byref(ah0), ctypes.byref(mit0), ctypes.byref(ts0))
        lib.t_step(b1, x1.ctypes.data_as(dp), dE, E_lvl, raw_E, o1.ctypes.data_as(dp), 0,
                   ctypes.byref(atp1), ctypes.byref(ah1), ctypes.byref(mit1), ctypes.byref(ts1))
        o1_unperm = o1[perm[:n_bnd]]
        max_do = max(max_do, float(np.max(np.abs(o0 - o1_unperm))))
        max_datp = max(max_datp, abs(atp0.value - atp1.value))
        max_h_mag = max(max_h_mag, float(np.max(np.abs(o0))))
        tot_mit += mit0.value
        _req(mit0.value == mit1.value and ah0.value == ah1.value,
             f"Mitosis divergence under permutation at t={t}: ({mit0.value},{ah0.value}) vs ({mit1.value},{ah1.value})")

    u0, h0 = np.zeros(n_max), np.zeros(n_max)
    u1, h1 = np.zeros(n_max), np.zeros(n_max)
    w0, s10, s20 = np.zeros(n_max * n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max)
    w1, s11, s21 = np.zeros(n_max * n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max)
    a0, a1 = np.zeros(n_max, dtype=np.uint8), np.zeros(n_max, dtype=np.uint8)
    lib.t_get_state(b0, u0.ctypes.data_as(dp), h0.ctypes.data_as(dp), w0.ctypes.data_as(dp), s10.ctypes.data_as(dp), s20.ctypes.data_as(dp), a0.ctypes.data_as(u8p))
    lib.t_get_state(b1, u1.ctypes.data_as(dp), h1.ctypes.data_as(dp), w1.ctypes.data_as(dp), s11.ctypes.data_as(dp), s21.ctypes.data_as(dp), a1.ctypes.data_as(u8p))
    max_dh_all = float(np.max(np.abs(h0 - h1[perm])))
    _req(np.array_equal(a0, a1[perm]), "Awake/dormant bitmap diverged under permutation!")
    lib.t_destroy(b0); lib.t_destroy(b1)
    _req(max_h_mag > 0.2, f"Vacuous silent brain in perm test: max|h|={max_h_mag}")
    return max_do, max_dh_all, max_datp, tot_mit


def check3_perm_sensory_motor(lib: ctypes.CDLL) -> None:
    n_bnd, n_max, n_init_hid = 40, 64, 12
    rng = np.random.default_rng(101)
    perm = np.arange(n_max, dtype=np.int32)
    perm[:n_bnd] = rng.permutation(n_bnd)
    max_do, max_dh, max_datp, mit = _run_perm_test(lib, perm, n_bnd, n_max, n_init_hid, n_ticks=35)
    _req(max_do < 1e-12 and max_dh < 1e-12 and max_datp < 1e-12,
         f"[FAIL 3/12] Sensory+Motor wire perm asymmetry: do={max_do:.2e} dh={max_dh:.2e} datp={max_datp:.2e}")
    print(f"[PASS 3/15] Full Sensory+Motor Wire Permutation Equivariance (40 wires, 35t, mit={mit}): max|do|={max_do:.2e} max|dh|={max_dh:.2e} (FP64 ULP).")


def check4_perm_hidden(lib: ctypes.CDLL) -> None:
    n_bnd, n_max, n_init_hid = 40, 64, 12
    rng = np.random.default_rng(202)
    perm = np.arange(n_max, dtype=np.int32)
    # Permute ALL hidden nodes (mixing awake AND dormant slots together!)
    perm[n_bnd:] = n_bnd + rng.permutation(n_max - n_bnd)
    max_do, max_dh, max_datp, mit = _run_perm_test(lib, perm, n_bnd, n_max, n_init_hid, n_ticks=35)
    _req(mit >= 2, f"[FAIL 4/12] Expected live mitosis during hidden-perm test, got {mit}")
    _req(max_do < 1e-12 and max_dh < 1e-12 and max_datp < 1e-12,
         f"[FAIL 4/12] Hidden-neuron perm asymmetry: do={max_do:.2e} dh={max_dh:.2e} datp={max_datp:.2e}")
    print(f"[PASS 4/15] Exact Hidden-Neuron Permutation Equivariance (awake+dormant+mit={mit}): max|do|={max_do:.2e} max|dh|={max_dh:.2e} (FP64 ULP).")


def check5_lossless_tiled_vs_dense(lib: ctypes.CDLL) -> None:
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    n_bnd, n_max, n_init_hid = 40, 96, 16
    # Use high-enough threshold so genuine 16-neuron tiles are zero-skipped (non-vacuous!)
    dna = make_active_v9_dna(10, 10, trophic_bias=0.4, thresh_bias=0.5)

    b_tile = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 555)
    b_dens = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 555)

    rng = np.random.default_rng(77)
    o_t, o_d = np.zeros(n_bnd), np.zeros(n_bnd)
    atp_t, atp_d = ctypes.c_double(), ctypes.c_double()
    ah_t, ah_d = ctypes.c_int(), ctypes.c_int()
    mit_t, mit_d = ctypes.c_int(), ctypes.c_int()
    ts_t, ts_d = ctypes.c_int(), ctypes.c_int()

    max_do = max_datp = max_h_mag = 0.0
    tot_tiles_skipped = 0
    for t in range(50):
        x = rng.standard_normal(n_bnd).astype(np.float64) * 1.4
        lib.t_step(b_tile, x.ctypes.data_as(dp), 0.2, 0.3, 1.0, o_t.ctypes.data_as(dp), 0,
                   ctypes.byref(atp_t), ctypes.byref(ah_t), ctypes.byref(mit_t), ctypes.byref(ts_t))
        lib.t_step(b_dens, x.ctypes.data_as(dp), 0.2, 0.3, 1.0, o_d.ctypes.data_as(dp), 1,
                   ctypes.byref(atp_d), ctypes.byref(ah_d), ctypes.byref(mit_d), ctypes.byref(ts_d))
        max_do = max(max_do, float(np.max(np.abs(o_t - o_d))))
        max_datp = max(max_datp, abs(atp_t.value - atp_d.value))
        max_h_mag = max(max_h_mag, float(np.max(np.abs(o_t))))
        tot_tiles_skipped += ts_t.value

    u0, h0, w0, s10, s20 = np.zeros(n_max), np.zeros(n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max)
    u1, h1, w1, s11, s21 = np.zeros(n_max), np.zeros(n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max)
    a0, a1 = np.zeros(n_max, dtype=np.uint8), np.zeros(n_max, dtype=np.uint8)
    lib.t_get_state(b_tile, u0.ctypes.data_as(dp), h0.ctypes.data_as(dp), w0.ctypes.data_as(dp), s10.ctypes.data_as(dp), s20.ctypes.data_as(dp), a0.ctypes.data_as(u8p))
    lib.t_get_state(b_dens, u1.ctypes.data_as(dp), h1.ctypes.data_as(dp), w1.ctypes.data_as(dp), s11.ctypes.data_as(dp), s21.ctypes.data_as(dp), a1.ctypes.data_as(u8p))
    max_dw = float(np.max(np.abs(w0 - w1)))
    lib.t_destroy(b_tile); lib.t_destroy(b_dens)

    _req(max_h_mag > 0.2, f"[FAIL 5/12] Vacuous silent brain: max|h|={max_h_mag}")
    _req(tot_tiles_skipped >= 100, f"[FAIL 5/12] Vacuous zero-skip: tiles_skipped={tot_tiles_skipped}")
    _req(max_do == 0.0 and max_dw == 0.0 and max_datp == 0.0,
         f"[FAIL 5/12] Tiled != Dense: do={max_do:.2e} dw={max_dw:.2e} datp={max_datp:.2e}")
    print(f"[PASS 5/15] Lossless 0*W=0 Tiled vs Dense (tiles_skipped={tot_tiles_skipped}, max|h|={max_h_mag:.3f}): max|do|={max_do:.2e} max|dw|={max_dw:.2e}.")


def check6_mitosis_zero_shock(lib: ctypes.CDLL) -> None:
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    n_bnd, n_max, n_init_hid = 40, 64, 8
    dna = make_active_v9_dna(10, 10, trophic_bias=1.2, thresh_bias=0.3)

    b_mit = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 888)
    b_nom = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 888)

    rng = np.random.default_rng(42)
    o_m, o_n = np.zeros(n_bnd), np.zeros(n_bnd)
    atp_m, atp_n = ctypes.c_double(), ctypes.c_double()
    ah_m, ah_n = ctypes.c_int(), ctypes.c_int()
    mit_m, mit_n = ctypes.c_int(), ctypes.c_int()
    ts_m, ts_n = ctypes.c_int(), ctypes.c_int()

    # Warm up 10 ticks with raw_E = 0 (no mitosis in either brain)
    for t in range(10):
        x = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        lib.t_step(b_mit, x.ctypes.data_as(dp), 0.1, 0.2, 0.0, o_m.ctypes.data_as(dp), 0,
                   ctypes.byref(atp_m), ctypes.byref(ah_m), ctypes.byref(mit_m), ctypes.byref(ts_m))
        lib.t_step(b_nom, x.ctypes.data_as(dp), 0.1, 0.2, 0.0, o_n.ctypes.data_as(dp), 0,
                   ctypes.byref(atp_n), ctypes.byref(ah_n), ctypes.byref(mit_n), ctypes.byref(ts_n))

    # Tick 10: allow mitosis ONLY in b_mit (raw_E = 10.0 vs 0.0, identical blood signals!)
    x10 = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
    lib.t_step(b_mit, x10.ctypes.data_as(dp), 0.1, 0.2, 10.0, o_m.ctypes.data_as(dp), 0,
               ctypes.byref(atp_m), ctypes.byref(ah_m), ctypes.byref(mit_m), ctypes.byref(ts_m))
    lib.t_step(b_nom, x10.ctypes.data_as(dp), 0.1, 0.2, 0.0, o_n.ctypes.data_as(dp), 0,
               ctypes.byref(atp_n), ctypes.byref(ah_n), ctypes.byref(mit_n), ctypes.byref(ts_n))
    _req(mit_m.value == 1 and mit_n.value == 0 and ah_m.value == ah_n.value + 1,
         f"[FAIL 6/12] Mitosis failed to fire cleanly: mit=({mit_m.value},{mit_n.value}) hid=({ah_m.value},{ah_n.value})")
    shock_t0 = float(np.max(np.abs(o_m - o_n)))

    # Tick 11 (first forward pass AFTER cell awakening): MUST STILL BE EXACT 0.00e+00!
    x11 = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
    lib.t_step(b_mit, x11.ctypes.data_as(dp), 0.1, 0.2, 0.0, o_m.ctypes.data_as(dp), 0,
               ctypes.byref(atp_m), ctypes.byref(ah_m), ctypes.byref(mit_m), ctypes.byref(ts_m))
    lib.t_step(b_nom, x11.ctypes.data_as(dp), 0.1, 0.2, 0.0, o_n.ctypes.data_as(dp), 0,
               ctypes.byref(atp_n), ctypes.byref(ah_n), ctypes.byref(mit_n), ctypes.byref(ts_n))
    shock_t1 = float(np.max(np.abs(o_m - o_n)))

    # Subsequent 10 ticks: newly awakened cell must genuinely integrate & contribute (non-vacuous!)
    later_diff = 0.0
    for _ in range(10):
        xk = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        lib.t_step(b_mit, xk.ctypes.data_as(dp), 0.3, 0.2, 0.0, o_m.ctypes.data_as(dp), 0,
                   ctypes.byref(atp_m), ctypes.byref(ah_m), ctypes.byref(mit_m), ctypes.byref(ts_m))
        lib.t_step(b_nom, xk.ctypes.data_as(dp), 0.3, 0.2, 0.0, o_n.ctypes.data_as(dp), 0,
                   ctypes.byref(atp_n), ctypes.byref(ah_n), ctypes.byref(mit_n), ctypes.byref(ts_n))
        later_diff = max(later_diff, float(np.max(np.abs(o_m - o_n))))

    lib.t_destroy(b_mit); lib.t_destroy(b_nom)
    _req(shock_t0 == 0.0 and shock_t1 == 0.0,
         f"[FAIL 6/12] Mitosis behavioral shock non-zero: t0={shock_t0:.2e} t1={shock_t1:.2e}")
    _req(later_diff > 1e-4, f"[FAIL 6/12] Newly awakened cell remained vacuous/disconnected: later_diff={later_diff:.2e}")
    print(f"[PASS 6/15] Mitosis Awakening Zero-Shock Continuity: shock_t0={shock_t0:.2e} shock_t1={shock_t1:.2e} | later_integration={later_diff:.3e}.")


def check7_neutral_gene_duplication(lib: ctypes.CDLL) -> None:
    dp = ctypes.POINTER(ctypes.c_double)
    fp = ctypes.POINTER(ctypes.c_float)
    n_bnd, n_max, n_init_hid = 40, 64, 10
    dna1 = make_active_v9_dna(10, 10, trophic_bias=0.9)
    dna2 = np.zeros(lib.t_dna_floats(20, 20), dtype=np.float32)
    dna4 = np.zeros(lib.t_dna_floats(40, 40), dtype=np.float32)
    lib.t_dup_2x(dna1.ctypes.data_as(fp), 10, 10, dna2.ctypes.data_as(fp), 0.05, 111)
    lib.t_dup_2x(dna2.ctypes.data_as(fp), 20, 20, dna4.ctypes.data_as(fp), 0.05, 222)

    b1 = lib.t_create(dna1.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 333)
    b2 = lib.t_create(dna2.ctypes.data_as(fp), 20, 20, n_bnd, n_max, n_init_hid, 333)
    b4 = lib.t_create(dna4.ctypes.data_as(fp), 40, 40, n_bnd, n_max, n_init_hid, 333)

    rng = np.random.default_rng(909)
    o1, o2, o4 = np.zeros(n_bnd), np.zeros(n_bnd), np.zeros(n_bnd)
    atp1, atp2, atp4 = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    ah, mit, ts = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    max_d12 = max_d14 = max_h = 0.0
    for t in range(50):
        x = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        raw_E = 10.0 if t == 12 else 0.0
        lib.t_step(b1, x.ctypes.data_as(dp), 0.25, 0.2, raw_E, o1.ctypes.data_as(dp), 0, ctypes.byref(atp1), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
        lib.t_step(b2, x.ctypes.data_as(dp), 0.25, 0.2, raw_E, o2.ctypes.data_as(dp), 0, ctypes.byref(atp2), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
        lib.t_step(b4, x.ctypes.data_as(dp), 0.25, 0.2, raw_E, o4.ctypes.data_as(dp), 0, ctypes.byref(atp4), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
        max_d12 = max(max_d12, float(np.max(np.abs(o1 - o2))), abs(atp1.value - atp2.value))
        max_d14 = max(max_d14, float(np.max(np.abs(o1 - o4))), abs(atp1.value - atp4.value))
        max_h = max(max_h, float(np.max(np.abs(o1))))
    lib.t_destroy(b1); lib.t_destroy(b2); lib.t_destroy(b4)

    _req(max_h > 0.2, f"[FAIL 7/12] Vacuous silent brain: max|h|={max_h}")
    _req(max_d12 == 0.0 and max_d14 == 0.0,
         f"[FAIL 7/12] Gene duplication non-neutral: d(1x->2x)={max_d12:.2e} d(1x->4x)={max_d14:.2e}")

    # Non-vacuity: perturbing duplicated W_out_new MUST produce live behavioral divergence!
    dna2_pert = dna2.copy()
    off_cw2 = 20 * 8
    dna2_pert[off_cw2 + 20 : off_cw2 + 40] = 0.2
    b1p = lib.t_create(dna1.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 333)
    b2p = lib.t_create(dna2_pert.ctypes.data_as(fp), 20, 20, n_bnd, n_max, n_init_hid, 333)
    x = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
    lib.t_step(b1p, x.ctypes.data_as(dp), 0.25, 0.2, 0.0, o1.ctypes.data_as(dp), 0, ctypes.byref(atp1), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
    lib.t_step(b2p, x.ctypes.data_as(dp), 0.25, 0.2, 0.0, o2.ctypes.data_as(dp), 0, ctypes.byref(atp2), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
    pert_diff = float(np.max(np.abs(o1 - o2)))
    lib.t_destroy(b1p); lib.t_destroy(b2p)
    _req(pert_diff > 1e-3, f"[FAIL 7/12] Duplicated units are dead: pert_diff={pert_diff:.2e}")
    print(f"[PASS 7/15] Neutral Gene Duplication (1,040 B -> 2,080 B -> 4,160 B, 50t): d12={max_d12:.2e} d14={max_d14:.2e} | live_pert={pert_diff:.3e}.")


def check8_energy_conservation(bridge: ctypes.CDLL) -> None:
    dna_act = make_active_v9_dna(10, 10, trophic_bias=0.9, thresh_bias=-0.5)
    dna_sil = np.zeros_like(dna_act)
    dna_sil[10 * 8 + 20 : 10 * 8 + 30] = 8.0  # Very high threshold -> silent brain, 0 motor
    fp = ctypes.POINTER(ctypes.c_float)

    worst_err = 0.0
    for stage in range(1, 7):
        out_a = V9EpisodeOut()
        na = 3 if stage >= 5 else 1
        bridge.v9_run_life(dna_act.ctypes.data_as(fp), 10, 10, 64, 8, stage, 200, na, 1, 800 + stage, ctypes.byref(out_a))
        worst_err = max(worst_err, out_a.max_energy_err)
        _req(out_a.max_energy_err < 1e-11, f"[FAIL 8/12] Energy conservation violated at Stage {stage}: err={out_a.max_energy_err:.2e}")
        _req(out_a.total_brain_atp > 0.5 and out_a.total_muscle > 0.05,
             f"[FAIL 8/12] Zero metabolic cost at Stage {stage}: atp={out_a.total_brain_atp} mus={out_a.total_muscle}")
        if stage == 6:
            _req(out_a.acoustic_peak > 1e-3, f"[FAIL 8/12] Stage 6 acoustic wave field silent: peak={out_a.acoustic_peak}")

    # Verify brain firing + muscle work strictly drains more metabolic energy than silent brain
    o_act, o_sil = V9EpisodeOut(), V9EpisodeOut()
    bridge.v9_run_life(dna_act.ctypes.data_as(fp), 10, 10, 64, 8, 1, 60, 1, 1, 9123, ctypes.byref(o_act))
    bridge.v9_run_life(dna_sil.ctypes.data_as(fp), 10, 10, 64, 8, 1, 60, 1, 1, 9123, ctypes.byref(o_sil))
    _req(o_act.total_brain_atp > o_sil.total_brain_atp * 2.0 and o_act.total_muscle > o_sil.total_muscle + 0.05,
         f"[FAIL 8/12] Metabolic drain coupling failed: act(atp={o_act.total_brain_atp:.2f},mus={o_act.total_muscle:.2f}) vs sil({o_sil.total_brain_atp:.2f},{o_sil.total_muscle:.2f})")
    print(f"[PASS 8/15] Exact Physical Energy Conservation (Stages 1..6): max|E_err|={worst_err:.2e} | active ATP={o_act.total_brain_atp:.2f} vs silent={o_sil.total_brain_atp:.2f}.")


def check9_wire_perm_defeats_fixed_reflex(bridge: ctypes.CDLL) -> None:
    def run_set(mode: int, perm: int, n_lives: int = 30) -> tuple[float, float]:
        nets, ratios = [], []
        for s in range(n_lives):
            o = V9EpisodeOut()
            bridge.v9_run_baseline(mode, 1, 450, perm, 0, 5000 + s, ctypes.byref(o))
            nets.append(o.cum_net_energy)
            tot = o.food_eaten + o.toxin_eaten
            ratios.append(o.food_eaten / tot if tot > 0 else 0.5)
        return float(np.mean(nets)), float(np.mean(ratios))

    net_rand, rat_rand = run_set(0, 1)
    net_fix_noperm, rat_fix_noperm = run_set(1, 0)
    net_fix_perm, rat_fix_perm = run_set(1, 1)

    _req(net_fix_noperm > net_rand + 15.0 and rat_fix_noperm > 0.72,
         f"[FAIL 9/12] Fixed-wire reflex baseline wasn't strong enough without perm: net={net_fix_noperm:+.2f} rat={rat_fix_noperm:.2f} vs rand={net_rand:+.2f}")
    _req(net_fix_perm <= net_rand + 5.0 and rat_fix_perm < 0.60,
         f"[FAIL 9/12] Birth-time perm_all failed to defeat fixed-wire reflex: perm_net={net_fix_perm:+.2f} rat={rat_fix_perm:.2f} vs rand={net_rand:+.2f}")
    print(f"[PASS 9/15] Mandatory Birth-Time perm_all Defeats Fixed-Wire Reflex: no_perm={net_fix_noperm:+.1f} ({100*rat_fix_noperm:.0f}% food) -> with_perm={net_fix_perm:+.1f} ({100*rat_fix_perm:.0f}%) vs rand={net_rand:+.1f}.")


def check10_delayed_poison_defeats_blind_eater(bridge: ctypes.CDLL) -> None:
    blind_nets, blind_ticks, oracle_nets, oracle_repro = [], [], [], []
    for s in range(30):
        ob, oo = V9EpisodeOut(), V9EpisodeOut()
        bridge.v9_run_baseline(2, 2, 600, 1, 1, 6000 + s, ctypes.byref(ob))
        bridge.v9_run_baseline(3, 2, 600, 1, 1, 6000 + s, ctypes.byref(oo))
        blind_nets.append(ob.cum_net_energy)
        blind_ticks.append(ob.ticks_alive)
        oracle_nets.append(oo.cum_net_energy)
        oracle_repro.append(oo.repro_count)
    mb, mt, mo, mr = float(np.mean(blind_nets)), float(np.mean(blind_ticks)), float(np.mean(oracle_nets)), float(np.mean(oracle_repro))
    _req(mb < -18.0 and mt < 350.0,
         f"[FAIL 10/12] Stage-2 delayed poison failed to kill blind eater: netE={mb:+.1f}, ticks={mt:.1f}")
    _req(mo > 20.0 and mr >= 1.0 and (mo - mb) > 45.0,
         f"[FAIL 10/12] Stage-2 causal-selective oracle failed to thrive: netE={mo:+.1f}, repro={mr:.2f} (blind={mb:+.1f})")
    print(f"[PASS 10/15] Stage-2 Delayed Poison (tau in [10,200]) Defeats Blind Eater: blind netE={mb:+.1f} (life={mt:.0f}t) vs selective oracle netE={mo:+.1f} (repro={mr:.1f}).")


def check11_negative_mutations() -> None:
    core_orig = CORE_HPP.read_text(encoding="utf-8")
    world_orig = WORLD_HPP.read_text(encoding="utf-8")
    caught = 0

    # Mutation 1: Inject S_layer_max & c_time into core -> caught by Check 1
    m1 = core_orig + "\n// test\nstatic inline double bad_m1(double S_layer_max, double c_time){return S_layer_max+c_time;}\n"
    _req(len(scan_core_text(m1)) >= 2, "[FAIL 11/12] Mut1 (S_layer_max/c_time) not caught!")
    caught += 1

    # Mutation 2: Inject G_omega, (1-m), and bool learn into core -> caught by Check 1
    m2 = core_orig + "\nstatic inline double bad_m2(double G_omega, double m, bool learn){return learn?(1-m)*G_omega:0;}\n"
    _req(len(scan_core_text(m2)) >= 3, "[FAIL 11/12] Mut2 (G_omega/(1-m)/learn) not caught!")
    caught += 1

    # Mutation 3: Inject has_key and curiosity_bonus into world -> caught by Check 1
    m3 = world_orig + "\nstatic inline double bad_m3(bool has_key){return has_key ? curiosity_bonus : 0.0;}\n"
    _req(len(scan_world_text(m3)) >= 2, "[FAIL 11/12] Mut3 (has_key/curiosity_bonus) not caught!")
    caught += 1

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        (tdir / "core").mkdir()
        (tdir / "core/world2d_v9.hpp").write_text(world_orig, encoding="utf-8")

        # Mutation 4: Runtime heap allocation inside step() -> caught by Check 2
        m4 = core_orig.replace(
            "BrainStepMetrics met{};",
            "BrainStepMetrics met{}; double *volatile leak_p = new double[2]; leak_p[0] = raw_E; delete[] leak_p;",
            1,
        )
        (tdir / "core/streamdna_v9.hpp").write_text(m4, encoding="utf-8")
        br4 = compile_bridge(tdir, include_dir=tdir, tag="m4")
        dna = make_active_v9_dna(10, 10)
        o4 = V9EpisodeOut()
        br4.v9_run_life(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 10, 10, 64, 8, 1, 10, 1, 1, 44, ctypes.byref(o4))
        _req(o4.runtime_allocs > 0, "[FAIL 11/12] Mut4 (runtime malloc) not caught!")
        caught += 1

        # Mutation 5: Index-dependent bias on hidden neurons -> caught by Check 4 (perm_hidden)
        m5 = core_orig.replace(
            "Real un  = sd9_clamp((Real(1) - leak) * u[i] + drv + namp * eps, Real(-5), Real(5));",
            "Real un  = sd9_clamp((Real(1) - leak) * u[i] + drv + namp * eps + Real(0.01) * Real(i), Real(-5), Real(5));",
            1,
        )
        (tdir / "core/streamdna_v9.hpp").write_text(m5, encoding="utf-8")
        h5 = compile_harness(tdir, include_dir=tdir, tag="m5")
        perm = np.arange(64, dtype=np.int32)
        perm[40:] = 40 + np.random.default_rng(5).permutation(24)
        do5, dh5, _, _ = _run_perm_test(h5, perm, 40, 64, 12, n_ticks=15)
        _req(dh5 > 1e-4, f"[FAIL 11/12] Mut5 (hidden index bias) not caught: dh={dh5:.2e}")
        caught += 1

        # Mutation 6: Non-zero w_out on mitosis awakening -> caught by Check 6 (mitosis shock)
        m6 = core_orig.replace(
            "W[m * N_max + dorm_k]  = Real(0);",
            "W[m * N_max + dorm_k]  = Real(0.15); h[dorm_k] = Real(0.5);",
            1,
        )
        (tdir / "core/streamdna_v9.hpp").write_text(m6, encoding="utf-8")
        h6 = compile_harness(tdir, include_dir=tdir, tag="m6")
        caught_m6 = False
        try:
            check6_mitosis_zero_shock(h6)
        except RuntimeError:
            caught_m6 = True
        _req(caught_m6, "[FAIL 11/12] Mut6 (nonzero mitosis shock) not caught!")
        caught += 1

        # Mutation 7: Non-zero W_out_new in duplicate_2x -> caught by Check 7
        m7 = core_orig.replace(
            "dst_raw[d_cw2 + q * hc2 + hc + h] = 0.0f;",
            "dst_raw[d_cw2 + q * hc2 + hc + h] = 0.05f;",
            1,
        )
        (tdir / "core/streamdna_v9.hpp").write_text(m7, encoding="utf-8")
        h7 = compile_harness(tdir, include_dir=tdir, tag="m7")
        caught_m7 = False
        try:
            check7_neutral_gene_duplication(h7)
        except RuntimeError:
            caught_m7 = True
        _req(caught_m7, "[FAIL 11/12] Mut7 (non-neutral gene duplication) not caught!")
        caught += 1

        # Mutation 8: Fake free energy bonus bypassing conservation -> caught by Check 8
        (tdir / "core/streamdna_v9.hpp").write_text(core_orig, encoding="utf-8")
        m8 = world_orig.replace(
            "ag.energy            += dE;",
            "ag.energy            += dE + Real(0.15);",
            1,
        )
        (tdir / "core/world2d_v9.hpp").write_text(m8, encoding="utf-8")
        br8 = compile_bridge(tdir, include_dir=tdir, tag="m8")
        o8 = V9EpisodeOut()
        br8.v9_run_life(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 10, 10, 64, 8, 1, 20, 1, 1, 88, ctypes.byref(o8))
        _req(o8.max_energy_err > 0.1, f"[FAIL 11/15] Mut8 (free energy leak) not caught: err={o8.max_energy_err}")
        caught += 1

    # Mutation 9: Hardcoded Rock/Stick tool enum in world -> caught by Check 1
    m9 = world_orig + "\nenum ToolType { Rock, Stick };\n"
    _req(len(scan_world_text(m9)) >= 1, "[FAIL 11/15] Mut9 (hardcoded Rock/Stick enum) not caught!")
    caught += 1

    # Mutation 10: Hardcoded if(is_ood) mode branch in core -> caught by Check 1
    m10 = core_orig + "\nstatic inline double bad_m10(bool is_ood){ if (is_ood) return 0.0; return 1.0; }\n"
    _req(len(scan_core_text(m10)) >= 1, "[FAIL 11/15] Mut10 (hardcoded if(is_ood) mode branch) not caught!")
    caught += 1

    print(f"[PASS 11/15] Deliberate Negative Mutation Fixtures: {caught}/10 violations cleanly caught!")


def check13_body_tool_adaptability(bridge: ctypes.CDLL) -> None:
    def run_body_set(mode: int, morph_rand: int, n_lives: int = 30) -> float:
        nets = []
        for s in range(n_lives):
            o = V9EpisodeOut()
            bridge.v9_run_baseline(mode, 3, 450, 1, morph_rand, 9100 + s, ctypes.byref(o))
            nets.append(o.cum_net_energy)
        return float(np.mean(nets))

    net_rand = run_body_set(0, 1)
    net_fixed_body_off = run_body_set(4, 0)
    net_fixed_body_on  = run_body_set(4, 1)
    _req(net_fixed_body_off > net_rand + 25.0,
         f"[FAIL 13/15] Fixed-body baseline too weak without morph_rand: {net_fixed_body_off:+.1f} vs rand={net_rand:+.1f}")
    _req(net_fixed_body_on <= net_rand + 10.0 and net_fixed_body_on < net_fixed_body_off - 30.0,
         f"[FAIL 13/15] Morph/polarity randomization failed to break fixed-body heuristic: on={net_fixed_body_on:+.1f} vs off={net_fixed_body_off:+.1f}")

    # Generic RigidBody tool color-vs-physics independence (Stage 4)
    acc_fixed_color = bridge.v9_probe_tool_color_shortcut(0, 40)
    acc_rand_color  = bridge.v9_probe_tool_color_shortcut(1, 80)
    _req(acc_fixed_color > 0.95, f"[FAIL 13/15] Fixed-color ablation check failed: {acc_fixed_color:.2f}")
    _req(0.38 <= acc_rand_color <= 0.62,
         f"[FAIL 13/15] Tool color leaks physical properties under randomization: acc={acc_rand_color:.2f}")
    print(
        f"[PASS 13/15] True Body & Tool Adaptability: fixed-body netE {net_fixed_body_off:+.1f} -> {net_fixed_body_on:+.1f} (rand={net_rand:+.1f}) "
        f"| fixed-color tool heuristic {100*acc_fixed_color:.0f}% -> {100*acc_rand_color:.1f}% chance."
    )


def check14_physical_receptor_agc(bridge: ctypes.CDLL) -> None:
    dc_ratio, sc_diff, perm_err = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    bridge.v9_probe_agc(ctypes.byref(dc_ratio), ctypes.byref(sc_diff), ctypes.byref(perm_err))
    _req(0.80 <= dc_ratio.value <= 1.25 and sc_diff.value < 0.15,
         f"[FAIL 14/15] Physical receptor AGC failed 100x DC + 4x scale invariance: ratio={dc_ratio.value:.3f} diff={sc_diff.value:.3f}")
    _req(perm_err.value == 0.0, f"[FAIL 14/15] Receptor AGC broke channel permutation equivariance: err={perm_err.value:.2e}")
    print(f"[PASS 14/15] Physical Receptor AGC (100x DC + 4x scale): ratio={dc_ratio.value:.3f} diff={sc_diff.value:.3f} | perm_err={perm_err.value:.2e}.")


def check15_stage56_social_acoustic(bridge: ctypes.CDLL) -> None:
    ediff, psil, csil, ctalk = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    bridge.v9_probe_stage56(ctypes.byref(ediff), ctypes.byref(psil), ctypes.byref(csil), ctypes.byref(ctalk))
    _req(ediff.value > 0.15, f"[FAIL 15/15] Stage 5 elders and newborns not cross-scale: diff={ediff.value:.3f}")
    _req(psil.value > 0.02 and csil.value > 0.85,
         f"[FAIL 15/15] Stage 6 silent listening failed to hear peer wave: rms={psil.value:.4f} corr={csil.value:.3f}")
    _req(ctalk.value < csil.value - 0.50,
         f"[FAIL 15/15] Shared-air own-voice masking failed to degrade talk-over SNR: silent={csil.value:.3f} vs talk_over={ctalk.value:.3f}")
    print(
        f"[PASS 15/15] Stage 5/6 Social & Shared-Air Acoustics: elder-newborn scale +{ediff.value:.2f} "
        f"| peer_rms={psil.value:.3f} | listen_corr={csil.value:.3f} -> talk_over_corr={ctalk.value:+.3f} (turn-taking physics verified)."
    )


def check12_hygiene() -> None:
    files = [CORE_HPP, WORLD_HPP, BRIDGE_CPP, EVAL_PY, EVOLVE_CU, RUN_GPU_PY]
    pat = re.compile(r"(/home/[a-zA-Z0-9_]+|autodl|seetacloud|sshpass|sk-[a-zA-Z0-9]{16,})", re.I)
    hits = []
    for p in files:
        txt = p.read_text(encoding="utf-8")
        for i, line in enumerate(txt.splitlines(), 1):
            if pat.search(line):
                hits.append(f"{p.name}:{i}")
    _req(not hits, f"[FAIL 12/12] Hygiene violation(s) found: {hits}")
    print(f"[PASS 12/15] Repo Secret & Path Hygiene Scan ({len(files)} v9 files): 0 leaked hosts/passwords/personal paths.")


def main() -> None:
    print("=== StreamDNA v9.0 Hardened 15-Check Bitter-Lesson & Phylogeny Gate ===")
    check1_static_scan()
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        lib = compile_harness(tdir)
        bridge = compile_bridge(tdir)
        check2_zero_malloc(bridge)
        check3_perm_sensory_motor(lib)
        check4_perm_hidden(lib)
        check5_lossless_tiled_vs_dense(lib)
        check6_mitosis_zero_shock(lib)
        check7_neutral_gene_duplication(lib)
        check8_energy_conservation(bridge)
        check9_wire_perm_defeats_fixed_reflex(bridge)
        check10_delayed_poison_defeats_blind_eater(bridge)
        check13_body_tool_adaptability(bridge)
        check14_physical_receptor_agc(bridge)
        check15_stage56_social_acoustic(bridge)
    check11_negative_mutations()
    check12_hygiene()
    print("=== ALL 15 HARDENED STREAMDNA v9.0 GATE-0 CHECKS PASSED ===")


if __name__ == "__main__":
    main()
