#!/usr/bin/env python3
"""StreamDNA v9.0 — Hardened 17-Check Bitter-Lesson & Phylogeny Anti-Crutch Gate.

MUST pass under `python3 -O tests/test_anti_crutch_v9.py` (zero side effects in assert).
Verifies:
  1. Static AST/Regex Zero-Crutch Scan + Strict Single-Line `.fitness` Whitelist + step() <= 200 lines
  2. Strictly 0 runtime malloc across full brain + world simulation (Stages 1..6)
  3. Full Sensory+Motor Wire Permutation Equivariance (perm_sensory_motor)
  4. Exact Hidden-Neuron Permutation Equivariance across awake+dormant+mitosis (perm_hidden)
  5. Lossless 0 * W = 0 hardware tile zero-skipping vs. untiled dense (exact 0.00e+00)
  6. Mitosis awakening: exact 0.00e+00 shock AND direct W[:, dorm_k] == 0.0 inspection
  7. Neutral gene duplication (10->20->40->80) exact 0.00e+00 + direct nonzero input jitter + isolated new-col perturbations
  8. Exact physical energy conservation (incl. death tick) + explicit nutrient-free starvation control + dimension guards
  9. Decoupled perm_all RNG (0.00e+00 identical coords) + mandatory perm_all defeats fixed-wire reflex
 10. Stage-2 delayed-digestion poison (full [10, 200] range) defeats blind-eater baseline
 11. Deliberate negative mutation fixtures (13/13 MUST be caught, incl. aliased fitness, zero jitter & fracture exception!)
 12. Repository secret, credential & personal-path hygiene scan
 13. True Body & Tool Adaptability: morphology/polarity + independent mass/aspect & color randomization
 14. Physical Receptor AGC: 100x DC-offset & 4x scale stabilization + exact 0.00e+00 channel perm
 15. Cross-Morphology Stage 5 elders/newborns & Stage 6 shared-air near-field own-voice masking
 16. ATP-Matched Physical Energy Feasibility + Anti-Stone / Anti-Spinning / Anti-Thrust Controls
 17. Valid Alcove Outward Extraction+Ingestion + Surviving Stage-5 Elders + Overlap-Free & Loaded-Solo-Proof Stage-6 Coop
"""
from __future__ import annotations

import ctypes
import pathlib
import re
import subprocess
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
        (r"\bis_ood\b|\bOOD_mode\b|\bif\s*\([^)]*(?:ood|think|turn_take|imitate|heal)", "Hardcoded behavioral mode branch forbidden"),
    ]
    for pat, msg in banned:
        if re.search(pat, code):
            errors.append(msg)
    m = re.search(r"BrainStepMetrics\s+step\s*\(", core_src)
    if not m:
        errors.append("StreamBrainV9::step() not found")
    else:
        sub = core_src[m.start():]
        depth, started, end_idx = 0, False, len(sub)
        for idx, ch in enumerate(sub):
            if ch == "{":
                depth += 1; started = True
            elif ch == "}":
                depth -= 1
                if started and depth == 0:
                    end_idx = idx + 1; break
        n_lines = sub[:end_idx].count("\n") + 1
        if n_lines > 200:
            errors.append(f"StreamBrainV9::step() too long: {n_lines} lines (budget <= 200)")
    return errors


def scan_world_text(world_src: str) -> list[str]:
    code = _strip_cpp_comments(world_src)
    errors: list[str] = []
    banned = [
        (r"\bhas_key\b|\bopen_door\b|\bpuzzle_state\b|\bunlock_door\b", "Scripted puzzle logic switch forbidden"),
        (r"\bcuriosity_bonus\b|\bimitation_loss\b|\bcomm_reward\b|\bshaping_reward\b|\bstage_bonus\b", "Psychological/stage proxy reward forbidden"),
        (r"\bstd::vector\b|\bmalloc\b|\bcalloc\b|\bnew\s+", "Runtime heap allocation forbidden in world engine"),
        (r"\breset_state\b|\brewind\b", "State-rewind forbidden in irreversible life universe"),
        (r"\benum\b[^;{]*\b(?:Rock|Stick|ToolType)\b|\bstruct\s+(?:Rock|Stick)\b|\bis_rock\b|\bis_stick\b", "Hardcoded Rock/Stick tool enum/class forbidden"),
        (r"is_heavy_coop[^;\n]*inv_m|inv_m[^;\n]*is_heavy_coop", "Category-specific terrain fracture exception (is_heavy_coop vs inv_m) forbidden"),
    ]
    for pat, msg in banned:
        if re.search(pat, code):
            errors.append(msg)
    return errors


def scan_cuda_trainer_text(cu_src: str, py_src: str) -> list[str]:
    """Pointer-proof & alias-proof strict whitelist on `.fitness` in CUDA + purity checks on Python runner."""
    code = _strip_cpp_comments(cu_src)
    errors: list[str] = []
    banned = [
        (r"\bcuriosity_bonus\b|\bimitation_loss\b|\bcomm_reward\b|\bmitosis_bonus\b|\bstage_bonus\b", "Psychological/stage proxy reward forbidden in GPU trainer"),
        (r"\bS_layer_max\b|\bG_omega\b|\bc_time\b|\bbool\s+learn\b|\breset_state\b", "Legacy brain scaffold forbidden in CUDA kernel"),
        (r"\b(?:if|for)\s*\([^)]*\btid\b[^)]*\)\s*\{[^}]*__syncthreads\s*\(", "Divergent __syncthreads() inside tid-guarded block"),
        (r"->\s*fitness\b", "Pointer dereference ->fitness forbidden in CUDA kernel"),
        (r"&\s*[A-Za-z0-9_\[\]]+\.fitness\b", "Taking pointer to .fitness forbidden"),
        (r"&\s*r\b", "Taking pointer/address of local GpuLifeResult r forbidden"),
        (r"\bGpuLifeResult\s*[*&]\s*[A-Za-z_]\w*\s*=", "Pointer/reference aliasing to GpuLifeResult forbidden"),
    ]
    for pat, msg in banned:
        if re.search(pat, code):
            errors.append(msg)

    # STRICT WHITELIST on EVERY statement touching `.fitness` or `fit`!
    fitness_writes: list[str] = []
    fit_writes: list[str] = []
    for raw_stmt in re.split(r"[;{}]", code):
        stmt = " ".join(raw_stmt.split())
        if not stmt:
            continue
        if re.search(r"(?:\.|->)\s*fitness\s*(?:=|\+=|-=|\*=|/=|\+\+|--)", stmt):
            fitness_writes.append(stmt)
        if re.search(r"\bfit\s*(?:=|\+=|-=|\*=|/=|\+\+|--)", stmt):
            fit_writes.append(stmt)

    allowed_fitness = {
        "r.fitness = isfinite(fit) ? fit : -1e6f",
        "r.fitness = sd9_physical_fitness(ag)",
    }
    allowed_fit = {
        "float fit = sd9_physical_fitness(ag)",
    }
    if len(fitness_writes) != 1 or fitness_writes[0] not in allowed_fitness:
        errors.append(f"Strict .fitness whitelist violated (must be exactly 1 whitelisted write): {fitness_writes}")
    if len(fit_writes) != 1 or fit_writes[0] not in allowed_fit:
        errors.append(f"Strict fit-local whitelist violated (must be exactly 1 whitelisted write): {fit_writes}")

    if re.search(r"curiosity|imitation_loss|comm_reward|mitosis_bonus", py_src, re.I):
        errors.append("Psychological/stage proxy reward forbidden in Python GPU runner")
    if re.search(r'["\']unharvested_energy_remaining["\']\s*:\s*True', py_src):
        errors.append("Hardcoded unharvested_energy_remaining=True forbidden in Python GPU runner")
    if re.search(r'\.get\(\s*["\']unharvested_energy_remaining["\']\s*,\s*True\s*\)', py_src):
        errors.append("Default True for missing unharvested_energy_remaining forbidden in Python GPU runner")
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
    dp, fp, ip, u8p = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint8)
    lib.t_dna_floats.argtypes = [ctypes.c_int, ctypes.c_int]; lib.t_dna_floats.restype = ctypes.c_int
    lib.t_dup_2x.argtypes = [fp, ctypes.c_int, ctypes.c_int, fp, ctypes.c_float, ctypes.c_uint64]
    lib.t_create.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]; lib.t_create.restype = ctypes.c_void_p
    lib.t_destroy.argtypes = [ctypes.c_void_p]
    lib.t_copy_permuted.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ip]
    lib.t_step.argtypes = [ctypes.c_void_p, dp, ctypes.c_double, ctypes.c_double, ctypes.c_double, dp, ctypes.c_int, dp, ip, ip, ip]
    lib.t_get_state.argtypes = [ctypes.c_void_p, dp, dp, dp, dp, dp, u8p]
    return lib


def compile_bridge(tmp: pathlib.Path, include_dir: pathlib.Path = ROOT, tag: str = "main") -> ctypes.CDLL:
    so = tmp / f"libv9_bridge_{tag}.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", f"-I{include_dir}", str(BRIDGE_CPP), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    dp, fp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
    lib.v9_run_life.argtypes = [
        fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.v9_run_life.restype = ctypes.c_int
    lib.v9_run_life_ex.argtypes = [
        fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.v9_run_life_ex.restype = ctypes.c_int
    lib.v9_run_baseline.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_void_p,
    ]
    lib.v9_probe_perm_world_decoupled.argtypes = [ctypes.c_int]; lib.v9_probe_perm_world_decoupled.restype = ctypes.c_double
    lib.v9_probe_tool_independence.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp]
    lib.v9_probe_crevice_unbypassable.argtypes = [ip, ip, ip, ip, ip, ip]
    lib.v9_probe_stage5_elders.argtypes = [fp, ctypes.c_int, ctypes.c_int, dp, dp, ip, ip]
    lib.v9_probe_stage6_coop.argtypes = [ctypes.c_int, ip, ip, ip, ip, ip, ip, ip]
    lib.v9_probe_agc.argtypes = [dp, dp, dp]
    lib.v9_probe_stage56.argtypes = [dp, dp, dp, dp]
    lib.v9_probe_all_stage_overlaps.argtypes = [ctypes.c_int, ip]
    lib.v9_probe_xor_linear_inseparability.argtypes = [ctypes.c_int, dp, dp, dp]
    lib.v9_probe_wire_eq_online_learner.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        dp, dp, dp, dp, dp, dp, dp, dp, dp,
    ]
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


def make_active_v9_dna(hc: int = 10, hl: int = 10, trophic_bias: float = 0.8, thresh_bias: float = -0.2) -> np.ndarray:
    rng = np.random.default_rng(2029)
    n_f = hc * 14 + hl * 12
    dna = (rng.standard_normal(n_f) * 0.28).astype(np.float32)
    cw1 = dna[0 : hc * 8].reshape(hc, 8)
    cw2 = dna[hc * 8 : hc * 14].reshape(6, hc)
    lw1 = dna[hc * 14 : hc * 14 + hl * 9].reshape(hl, 9)
    lw2 = dna[hc * 14 + hl * 9 :].reshape(3, hl)
    cw1[0, 1] = 1.2; cw1[0, 2] = 1.6; cw2[1, 0] = 1.4
    cw1[1, 7] = 1.5; cw2[2, 1] = thresh_bias; cw2[5, 1] = trophic_bias
    lw1[0, 0] = 0.9; lw1[0, 1] = 0.9; lw1[0, 7] = 0.8
    lw1[1, 4] = 1.0; lw1[1, 5] = 0.6
    lw2[0, 0] = 0.35; lw2[0, 1] = -0.25
    lw2[1, 0] = 0.8;  lw2[2, 0] = -0.6
    return dna


def make_truly_silent_v9_dna(hc: int = 10, hl: int = 10) -> np.ndarray:
    """Valid zero-spike DNA: nonzero bias weight drives silu(2.0) -> th_o > 10.0 & trophic < -5.0."""
    dna = np.zeros(hc * 14 + hl * 12, dtype=np.float32)
    cw1 = dna[0 : hc * 8].reshape(hc, 8)
    cw2 = dna[hc * 8 : hc * 14].reshape(6, hc)
    cw1[0, 7] = 2.0
    cw2[2, 0] = 8.0
    cw2[5, 0] = -3.0
    return dna


def check1_static_scan() -> None:
    core_errs = scan_core_text(CORE_HPP.read_text(encoding="utf-8"))
    world_errs = scan_world_text(WORLD_HPP.read_text(encoding="utf-8"))
    cuda_errs = scan_cuda_trainer_text(EVOLVE_CU.read_text(encoding="utf-8"), RUN_GPU_PY.read_text(encoding="utf-8"))
    _req(not core_errs, f"[FAIL 1/17] Core Bitter-Lesson violation: {core_errs}")
    _req(not world_errs, f"[FAIL 1/17] World Bitter-Lesson violation: {world_errs}")
    _req(not cuda_errs, f"[FAIL 1/17] CUDA/Runner Purity violation: {cuda_errs}")
    src = CORE_HPP.read_text(encoding="utf-8")
    m = re.search(r"BrainStepMetrics\s+step\s*\(", src)
    _req(m is not None, "[FAIL 1/17] step() missing")
    sub = src[m.start():]
    depth, started, end_idx = 0, False, len(sub)
    for idx, ch in enumerate(sub):
        if ch == "{": depth += 1; started = True
        elif ch == "}":
            depth -= 1
            if started and depth == 0: end_idx = idx + 1; break
    step_lines = sub[:end_idx].count("\n") + 1
    print(f"[PASS 1/17] Static Zero-Crutch + Strict .fitness Whitelist (core+world+CUDA+runner): 100% clean; step() = {step_lines} lines.")


def check2_zero_malloc(bridge: ctypes.CDLL) -> None:
    dna = make_active_v9_dna(10, 10, trophic_bias=0.8)
    fp = ctypes.POINTER(ctypes.c_float)
    tot_allocs = 0
    for stage in range(1, 7):
        out = V9EpisodeOut()
        na = 3 if stage >= 5 else 1
        rc = bridge.v9_run_life(dna.ctypes.data_as(fp), 10, 10, 64, 8, stage, 120, na, 1, 700 + stage, 0, ctypes.byref(out))
        _req(rc == 0, f"[FAIL 2/17] v9_run_life returned rc={rc} at stage {stage}")
        tot_allocs += int(out.runtime_allocs)
        _req(out.runtime_allocs == 0, f"[FAIL 2/17] Runtime malloc at stage {stage}: {out.runtime_allocs}")
    print(f"[PASS 2/17] Strictly 0 Runtime Malloc verified across all 6 stages (Stages 1..6, allocs={tot_allocs}).")


def _run_perm_test(lib: ctypes.CDLL, perm: np.ndarray, n_bnd: int, n_max: int, n_init_hid: int, n_ticks: int = 35) -> tuple[float, float, float, int]:
    dp, fp, ip, u8p = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint8)
    dna = make_active_v9_dna(10, 10, trophic_bias=0.9)
    b0 = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 12345)
    b1 = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 99999)
    lib.t_copy_permuted(b0, b1, perm.ctypes.data_as(ip))
    rng = np.random.default_rng(314)
    o0, o1 = np.zeros(n_bnd), np.zeros(n_bnd)
    atp0, atp1 = ctypes.c_double(), ctypes.c_double()
    ah0, ah1, mit0, mit1, ts0, ts1 = [ctypes.c_int() for _ in range(6)]
    max_do = max_datp = max_h_mag = 0.0
    tot_mit = 0
    for t in range(n_ticks):
        x0 = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        x1 = np.zeros(n_bnd, dtype=np.float64)
        for i in range(n_bnd): x1[perm[i]] = x0[i]
        raw_E = 10.0 if (t == 5 or t == 15) else 1.0
        lib.t_step(b0, x0.ctypes.data_as(dp), float(np.sin(0.3 * t)), 0.5, raw_E, o0.ctypes.data_as(dp), 0, ctypes.byref(atp0), ctypes.byref(ah0), ctypes.byref(mit0), ctypes.byref(ts0))
        lib.t_step(b1, x1.ctypes.data_as(dp), float(np.sin(0.3 * t)), 0.5, raw_E, o1.ctypes.data_as(dp), 0, ctypes.byref(atp1), ctypes.byref(ah1), ctypes.byref(mit1), ctypes.byref(ts1))
        max_do = max(max_do, float(np.max(np.abs(o0 - o1[perm[:n_bnd]]))))
        max_datp = max(max_datp, abs(atp0.value - atp1.value))
        max_h_mag = max(max_h_mag, float(np.max(np.abs(o0))))
        tot_mit += mit0.value
        _req(mit0.value == mit1.value and ah0.value == ah1.value, f"Mitosis divergence at t={t}")
    u0, h0, w0, s10, s20 = np.zeros(n_max), np.zeros(n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max)
    u1, h1, w1, s11, s21 = np.zeros(n_max), np.zeros(n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max), np.zeros(n_max * n_max)
    a0, a1 = np.zeros(n_max, dtype=np.uint8), np.zeros(n_max, dtype=np.uint8)
    lib.t_get_state(b0, u0.ctypes.data_as(dp), h0.ctypes.data_as(dp), w0.ctypes.data_as(dp), s10.ctypes.data_as(dp), s20.ctypes.data_as(dp), a0.ctypes.data_as(u8p))
    lib.t_get_state(b1, u1.ctypes.data_as(dp), h1.ctypes.data_as(dp), w1.ctypes.data_as(dp), s11.ctypes.data_as(dp), s21.ctypes.data_as(dp), a1.ctypes.data_as(u8p))
    max_dh = float(np.max(np.abs(h0 - h1[perm])))
    _req(np.array_equal(a0, a1[perm]), "Awake/dormant bitmap diverged under permutation!")
    lib.t_destroy(b0); lib.t_destroy(b1)
    _req(max_h_mag > 0.2, f"Vacuous silent brain: max|h|={max_h_mag}")
    return max_do, max_dh, max_datp, tot_mit


def check3_perm_sensory_motor(lib: ctypes.CDLL) -> None:
    perm = np.arange(64, dtype=np.int32)
    perm[:40] = np.random.default_rng(101).permutation(40)
    do, dh, datp, mit = _run_perm_test(lib, perm, 40, 64, 12, 35)
    _req(do < 1e-12 and dh < 1e-12 and datp < 1e-12, f"[FAIL 3/17] do={do:.2e} dh={dh:.2e} datp={datp:.2e}")
    print(f"[PASS 3/17] Full Sensory+Motor Wire Perm Equivariance (40 wires, 35t, mit={mit}): max|do|={do:.2e} max|dh|={dh:.2e}.")


def check4_perm_hidden(lib: ctypes.CDLL) -> None:
    perm = np.arange(64, dtype=np.int32)
    perm[40:] = 40 + np.random.default_rng(202).permutation(24)
    do, dh, datp, mit = _run_perm_test(lib, perm, 40, 64, 12, 35)
    _req(mit >= 2 and do < 1e-12 and dh < 1e-12 and datp < 1e-12, f"[FAIL 4/17] mit={mit} do={do:.2e} dh={dh:.2e}")
    print(f"[PASS 4/17] Exact Hidden-Neuron Perm Equivariance (awake+dormant+mit={mit}): max|do|={do:.2e} max|dh|={dh:.2e}.")


def check5_lossless_tiled_vs_dense(lib: ctypes.CDLL) -> None:
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    n_bnd, n_max, n_init_hid = 40, 96, 16
    dna = make_active_v9_dna(10, 10, trophic_bias=0.4, thresh_bias=0.5)
    bt = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 555)
    bd = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 555)
    rng = np.random.default_rng(77)
    ot, od = np.zeros(n_bnd), np.zeros(n_bnd)
    atp_t, atp_d = ctypes.c_double(), ctypes.c_double()
    ah_t, ah_d, mit_t, mit_d, ts_t, ts_d = [ctypes.c_int() for _ in range(6)]
    max_do = max_datp = max_h = 0.0; tot_skip = 0
    for _ in range(50):
        x = rng.standard_normal(n_bnd).astype(np.float64) * 1.4
        lib.t_step(bt, x.ctypes.data_as(dp), 0.2, 0.3, 1.0, ot.ctypes.data_as(dp), 0, ctypes.byref(atp_t), ctypes.byref(ah_t), ctypes.byref(mit_t), ctypes.byref(ts_t))
        lib.t_step(bd, x.ctypes.data_as(dp), 0.2, 0.3, 1.0, od.ctypes.data_as(dp), 1, ctypes.byref(atp_d), ctypes.byref(ah_d), ctypes.byref(mit_d), ctypes.byref(ts_d))
        max_do = max(max_do, float(np.max(np.abs(ot - od))))
        max_datp = max(max_datp, abs(atp_t.value - atp_d.value))
        max_h = max(max_h, float(np.max(np.abs(ot))))
        tot_skip += ts_t.value
    w0, w1 = np.zeros(n_max * n_max), np.zeros(n_max * n_max)
    lib.t_get_state(bt, None, None, w0.ctypes.data_as(dp), None, None, None)
    lib.t_get_state(bd, None, None, w1.ctypes.data_as(dp), None, None, None)
    max_dw = float(np.max(np.abs(w0 - w1)))
    lib.t_destroy(bt); lib.t_destroy(bd)
    _req(max_h > 0.2 and tot_skip >= 100 and max_do == 0.0 and max_dw == 0.0 and max_datp == 0.0,
         f"[FAIL 5/17] do={max_do:.2e} dw={max_dw:.2e} skip={tot_skip}")
    print(f"[PASS 5/17] Lossless 0*W=0 Tiled vs Dense (tiles_skipped={tot_skip}, max|h|={max_h:.3f}): max|do|=0.00e+00 max|dw|=0.00e+00.")


def check6_mitosis_zero_shock(lib: ctypes.CDLL) -> None:
    dp, fp, u8p = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)
    n_bnd, n_max, n_init_hid = 40, 64, 8
    dna = make_active_v9_dna(10, 10, trophic_bias=1.2, thresh_bias=0.3)
    bm = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 888)
    bn = lib.t_create(dna.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 888)
    rng = np.random.default_rng(42)
    om, on = np.zeros(n_bnd), np.zeros(n_bnd)
    atp_m, atp_n = ctypes.c_double(), ctypes.c_double()
    ah_m, ah_n, mit_m, mit_n, ts_m, ts_n = [ctypes.c_int() for _ in range(6)]
    for _ in range(10):
        x = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        lib.t_step(bm, x.ctypes.data_as(dp), 0.1, 0.2, 0.0, om.ctypes.data_as(dp), 0, ctypes.byref(atp_m), ctypes.byref(ah_m), ctypes.byref(mit_m), ctypes.byref(ts_m))
        lib.t_step(bn, x.ctypes.data_as(dp), 0.1, 0.2, 0.0, on.ctypes.data_as(dp), 0, ctypes.byref(atp_n), ctypes.byref(ah_n), ctypes.byref(mit_n), ctypes.byref(ts_n))

    a_before = np.zeros(n_max, dtype=np.uint8)
    lib.t_get_state(bm, None, None, None, None, None, a_before.ctypes.data_as(u8p))

    x10 = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
    lib.t_step(bm, x10.ctypes.data_as(dp), 0.1, 0.2, 10.0, om.ctypes.data_as(dp), 0, ctypes.byref(atp_m), ctypes.byref(ah_m), ctypes.byref(mit_m), ctypes.byref(ts_m))
    lib.t_step(bn, x10.ctypes.data_as(dp), 0.1, 0.2, 0.0, on.ctypes.data_as(dp), 0, ctypes.byref(atp_n), ctypes.byref(ah_n), ctypes.byref(mit_n), ctypes.byref(ts_n))
    _req(mit_m.value == 1 and mit_n.value == 0 and ah_m.value == ah_n.value + 1, "[FAIL 6/17] Mitosis did not fire")
    shock_t0 = float(np.max(np.abs(om - on)))

    a_after = np.zeros(n_max, dtype=np.uint8)
    w_after = np.zeros((n_max, n_max), dtype=np.float64)
    h_after = np.zeros(n_max, dtype=np.float64)
    lib.t_get_state(bm, None, h_after.ctypes.data_as(dp), w_after.ctypes.data_as(dp), None, None, a_after.ctypes.data_as(u8p))
    new_idxs = np.where((a_after == 1) & (a_before == 0))[0]
    _req(len(new_idxs) == 1, f"[FAIL 6/17] Expected 1 newborn node, got {new_idxs}")
    dk = int(new_idxs[0])
    max_w_out_new = float(np.max(np.abs(w_after[:, dk])))
    _req(max_w_out_new == 0.0 and h_after[dk] == 0.0,
         f"[FAIL 6/17] Newborn cell {dk} has non-zero w_out={max_w_out_new:.2e} or h={h_after[dk]:.2e}")

    x11 = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
    lib.t_step(bm, x11.ctypes.data_as(dp), 0.1, 0.2, 0.0, om.ctypes.data_as(dp), 0, ctypes.byref(atp_m), ctypes.byref(ah_m), ctypes.byref(mit_m), ctypes.byref(ts_m))
    lib.t_step(bn, x11.ctypes.data_as(dp), 0.1, 0.2, 0.0, on.ctypes.data_as(dp), 0, ctypes.byref(atp_n), ctypes.byref(ah_n), ctypes.byref(mit_n), ctypes.byref(ts_n))
    shock_t1 = float(np.max(np.abs(om - on)))

    later_diff = 0.0
    for _ in range(10):
        xk = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        lib.t_step(bm, xk.ctypes.data_as(dp), 0.3, 0.2, 0.0, om.ctypes.data_as(dp), 0, ctypes.byref(atp_m), ctypes.byref(ah_m), ctypes.byref(mit_m), ctypes.byref(ts_m))
        lib.t_step(bn, xk.ctypes.data_as(dp), 0.3, 0.2, 0.0, on.ctypes.data_as(dp), 0, ctypes.byref(atp_n), ctypes.byref(ah_n), ctypes.byref(mit_n), ctypes.byref(ts_n))
        later_diff = max(later_diff, float(np.max(np.abs(om - on))))
    lib.t_destroy(bm); lib.t_destroy(bn)
    _req(shock_t0 == 0.0 and shock_t1 == 0.0 and later_diff > 1e-4,
         f"[FAIL 6/17] shock=({shock_t0:.2e},{shock_t1:.2e}) later={later_diff:.2e}")
    print(f"[PASS 6/17] Mitosis Zero-Shock & Direct W[:,new]==0: w_out={max_w_out_new:.2e} shock=({shock_t0:.2e},{shock_t1:.2e}) later={later_diff:.3e}.")


def check7_neutral_gene_duplication(lib: ctypes.CDLL) -> None:
    dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    n_bnd, n_max, n_init_hid = 40, 64, 10
    dna1 = make_active_v9_dna(10, 10, trophic_bias=0.9)
    dna2 = np.zeros(lib.t_dna_floats(20, 20), dtype=np.float32)
    dna4 = np.zeros(lib.t_dna_floats(40, 40), dtype=np.float32)
    dna8 = np.zeros(lib.t_dna_floats(80, 80), dtype=np.float32)
    lib.t_dup_2x(dna1.ctypes.data_as(fp), 10, 10, dna2.ctypes.data_as(fp), 0.05, 111)
    lib.t_dup_2x(dna2.ctypes.data_as(fp), 20, 20, dna4.ctypes.data_as(fp), 0.05, 222)
    lib.t_dup_2x(dna4.ctypes.data_as(fp), 40, 40, dna8.ctypes.data_as(fp), 0.05, 333)

    # P0-D: Direct inspection of duplicated input matrices W1_new - W1_old for BOTH C_theta & L_phi!
    cw1_2 = dna2[0 : 20 * 8].reshape(20, 8)
    cw1_diff = cw1_2[10:20] - cw1_2[0:10]
    lw1_2 = dna2[20 * 14 : 20 * 14 + 20 * 9].reshape(20, 9)
    lw1_diff = lw1_2[10:20] - lw1_2[0:10]
    c_jmax, c_jnorm = float(np.max(np.abs(cw1_diff))), float(np.linalg.norm(cw1_diff))
    l_jmax, l_jnorm = float(np.max(np.abs(lw1_diff))), float(np.linalg.norm(lw1_diff))
    _req(c_jmax > 1e-5 and c_jnorm > 1e-5 and l_jmax > 1e-5 and l_jnorm > 1e-5,
         f"[FAIL 7/17] Missing symmetry-breaking duplication jitter: C=({c_jmax:.2e},{c_jnorm:.2e}) L=({l_jmax:.2e},{l_jnorm:.2e})")

    b1 = lib.t_create(dna1.ctypes.data_as(fp), 10, 10, n_bnd, n_max, n_init_hid, 333)
    b2 = lib.t_create(dna2.ctypes.data_as(fp), 20, 20, n_bnd, n_max, n_init_hid, 333)
    b4 = lib.t_create(dna4.ctypes.data_as(fp), 40, 40, n_bnd, n_max, n_init_hid, 333)
    b8 = lib.t_create(dna8.ctypes.data_as(fp), 80, 80, n_bnd, n_max, n_init_hid, 333)
    rng = np.random.default_rng(909)
    o1, o2, o4, o8 = [np.zeros(n_bnd) for _ in range(4)]
    atp = [ctypes.c_double() for _ in range(4)]
    ah, mit, ts = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    d12 = d14 = d18 = max_h = 0.0
    for t in range(40):
        x = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        raw_E = 10.0 if t == 12 else 0.0
        for bi, oi, ai in [(b1, o1, atp[0]), (b2, o2, atp[1]), (b4, o4, atp[2]), (b8, o8, atp[3])]:
            lib.t_step(bi, x.ctypes.data_as(dp), 0.25, 0.2, raw_E, oi.ctypes.data_as(dp), 0, ctypes.byref(ai), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
        d12 = max(d12, float(np.max(np.abs(o1 - o2))), abs(atp[0].value - atp[1].value))
        d14 = max(d14, float(np.max(np.abs(o1 - o4))), abs(atp[0].value - atp[2].value))
        d18 = max(d18, float(np.max(np.abs(o1 - o8))), abs(atp[0].value - atp[3].value))
        max_h = max(max_h, float(np.max(np.abs(o1))))
    for b in (b1, b2, b4, b8): lib.t_destroy(b)
    _req(max_h > 0.2 and d12 == 0.0 and d14 == 0.0 and d18 == 0.0, f"[FAIL 7/17] d=({d12},{d14},{d18})")

    # Perturb ONLY newly duplicated columns [10:20] in C_theta and L_phi
    dna2_c = dna2.copy()
    dna2_c[20 * 8 : 20 * 14].reshape(6, 20)[1, 10:20] = 0.25
    dna2_l = dna2.copy()
    dna2_l[20 * 14 + 20 * 9 :].reshape(3, 20)[0, 10:20] = 0.35

    bc0 = lib.t_create(dna2.ctypes.data_as(fp), 20, 20, n_bnd, n_max, n_init_hid, 333)
    bc1 = lib.t_create(dna2_c.ctypes.data_as(fp), 20, 20, n_bnd, n_max, n_init_hid, 333)
    bl1 = lib.t_create(dna2_l.ctypes.data_as(fp), 20, 20, n_bnd, n_max, n_init_hid, 333)
    pc_diff = pl_diff = 0.0
    for _ in range(5):
        x = rng.standard_normal(n_bnd).astype(np.float64) * 1.2
        lib.t_step(bc0, x.ctypes.data_as(dp), 0.25, 0.2, 0.0, o1.ctypes.data_as(dp), 0, ctypes.byref(atp[0]), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
        lib.t_step(bc1, x.ctypes.data_as(dp), 0.25, 0.2, 0.0, o2.ctypes.data_as(dp), 0, ctypes.byref(atp[1]), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
        lib.t_step(bl1, x.ctypes.data_as(dp), 0.25, 0.2, 0.0, o4.ctypes.data_as(dp), 0, ctypes.byref(atp[2]), ctypes.byref(ah), ctypes.byref(mit), ctypes.byref(ts))
        pc_diff = max(pc_diff, float(np.max(np.abs(o1 - o2))))
        pl_diff = max(pl_diff, float(np.max(np.abs(o1 - o4))))
    for b in (bc0, bc1, bl1): lib.t_destroy(b)
    _req(pc_diff > 1e-3 and pl_diff > 1e-4, f"[FAIL 7/17] Dead duplicated cols: C={pc_diff:.2e} L={pl_diff:.2e}")
    print(f"[PASS 7/17] Neutral Gene Duplication (1,040->8,320 B): d=0.00e+00 | jit(C={c_jmax:.3f},L={l_jmax:.3f}) | pert(C={pc_diff:.2e},L={pl_diff:.2e}).")


def check8_energy_conservation(bridge: ctypes.CDLL) -> None:
    dna_act = make_active_v9_dna(10, 10, trophic_bias=0.9, thresh_bias=-0.5)
    dna_sil = make_truly_silent_v9_dna(10, 10)
    fp = ctypes.POINTER(ctypes.c_float)
    worst_err = 0.0
    for stage in range(1, 7):
        out_a = V9EpisodeOut()
        na = 3 if stage >= 5 else 1
        rc = bridge.v9_run_life(dna_act.ctypes.data_as(fp), 10, 10, 64, 8, stage, 600, na, 1, 800 + stage, 0, ctypes.byref(out_a))
        _req(rc == 0, f"[FAIL 8/17] v9_run_life failed rc={rc}")
        worst_err = max(worst_err, out_a.max_energy_err)
        _req(out_a.max_energy_err < 1e-11, f"[FAIL 8/17] Conservation error at Stage {stage}: {out_a.max_energy_err:.2e}")
        _req(out_a.total_brain_atp > 0.5 and out_a.total_muscle > 0.05, f"[FAIL 8/17] Zero metabolic cost at Stage {stage}")
        if stage < 6:
            _req(out_a.acoustic_peak == 0.0, f"[FAIL 8/17] Acoustic leaked into Stage {stage}: peak={out_a.acoustic_peak}")
        else:
            _req(out_a.acoustic_peak > 1e-3, f"[FAIL 8/17] Stage 6 acoustic silent: peak={out_a.acoustic_peak}")

    # P0-F: Explicit nutrient-free physical starvation control (`spawn_nutrients = 0`):
    # MUST survive past mid-life (>= 260t) AND strictly starve before 600t (energy_final == 0.0)!
    o_act, o_sil = V9EpisodeOut(), V9EpisodeOut()
    rc_a = bridge.v9_run_life_ex(dna_act.ctypes.data_as(fp), 10, 10, 64, 8, 1, 600, 1, 1, 0, -1, 0, 9123, 0, ctypes.byref(o_act))
    rc_s = bridge.v9_run_life_ex(dna_sil.ctypes.data_as(fp), 10, 10, 64, 8, 1, 600, 1, 1, 0, -1, 0, 9123, 0, ctypes.byref(o_sil))
    _req(rc_a == 0 and rc_s == 0, f"[FAIL 8/17] Nutrient-free control rc=({rc_a},{rc_s})")
    _req(o_sil.spawned_food_energy == 0.0 and o_sil.food_eaten == 0, "[FAIL 8/17] Nutrient-free world spawned food!")
    _req(260 <= o_sil.ticks_alive < 600 and o_sil.energy_final == 0.0 and o_sil.total_muscle == 0.0 and o_sil.max_energy_err < 1e-11,
         f"[FAIL 8/17] Nutrient-free starvation failed: ticks={o_sil.ticks_alive} E={o_sil.energy_final:.2f} mus={o_sil.total_muscle} err={o_sil.max_energy_err:.2e}")
    _req(o_sil.total_brain_atp / max(1, o_sil.ticks_alive) < 0.015,
         f"[FAIL 8/17] Silent fixture not truly 0-spike: atp/t={o_sil.total_brain_atp / max(1, o_sil.ticks_alive):.5f}")
    _req(o_act.total_brain_atp / max(1, o_act.ticks_alive) > 2.0 * (o_sil.total_brain_atp / max(1, o_sil.ticks_alive)),
         "[FAIL 8/17] Active brain ATP/tick not strictly above silent idle ATP/tick")

    # P0-E: Explicit dimension-guard rejection checks!
    bad = V9EpisodeOut()
    _req(bridge.v9_run_life_ex(dna_sil.ctypes.data_as(fp), 10, 10, 32, 0, 1, 20, 1, 1, 1, -1, 0, 1, 0, ctypes.byref(bad)) < 0, "Guard failed: n_max=32")
    _req(bridge.v9_run_life_ex(dna_sil.ctypes.data_as(fp), 10, 10, 50, 0, 1, 20, 1, 1, 1, -1, 0, 1, 0, ctypes.byref(bad)) < 0, "Guard failed: n_max%16!=0")
    _req(bridge.v9_run_life_ex(dna_sil.ctypes.data_as(fp), 10, 10, 64, 30, 1, 20, 1, 1, 1, -1, 0, 1, 0, ctypes.byref(bad)) < 0, "Guard failed: n_init_hid>n_max-40")
    _req(bridge.v9_run_life_ex(dna_sil.ctypes.data_as(fp), 0, 10, 64, 8, 1, 20, 1, 1, 1, -1, 0, 1, 0, ctypes.byref(bad)) < 0, "Guard failed: hc=0")
    _req(bridge.v9_run_life_ex(dna_sil.ctypes.data_as(fp), 200, 10, 64, 8, 1, 20, 1, 1, 1, -1, 0, 1, 0, ctypes.byref(bad)) < 0, "Guard failed: hc>max_h")
    _req(bridge.v9_run_life_ex(dna_sil.ctypes.data_as(fp), 10, 10, 64, 8, 1, 20, 1, 1, 1, -1, 9, 1, 0, ctypes.byref(bad)) < 0, "Guard failed: social_arm=9")
    print(f"[PASS 8/17] Physical Energy Conservation (max|E_err|={worst_err:.2e}) | Nutrient-Free Starvation ({o_sil.ticks_alive}t, E=0.0) | 6/6 Dim Guards.")


def check9_wire_perm_defeats_fixed_reflex(bridge: ctypes.CDLL) -> None:
    coord_diff = bridge.v9_probe_perm_world_decoupled(64)
    _req(coord_diff == 0.0, f"[FAIL 9/17] Wire perm RNG coupled to world spawn RNG: coord_diff={coord_diff:.2e}")

    def run_set(mode: int, perm: int, n_lives: int = 64) -> tuple[float, float, float]:
        nets, ratios = [], []
        tot_f, tot_t = 0, 0
        for s in range(n_lives):
            o = V9EpisodeOut()
            bridge.v9_run_baseline(mode, 1, 500, perm, 0, 1, 5000 + s, ctypes.byref(o))
            nets.append(o.cum_net_energy)
            tot_f += o.food_eaten; tot_t += o.toxin_eaten
            tot = o.food_eaten + o.toxin_eaten
            ratios.append(o.food_eaten / tot if tot > 0 else 0.5)
        pooled = tot_f / (tot_f + tot_t) if (tot_f + tot_t) > 0 else 0.5
        return float(np.mean(nets)), float(np.mean(ratios)), float(pooled)

    net_rand, _, _ = run_set(0, 1)
    net_fix_noperm, rat_noperm, pool_noperm = run_set(1, 0)
    net_fix_perm, rat_perm, pool_perm = run_set(1, 1)
    _req(net_fix_noperm > 50.0 and pool_noperm > 0.80 and rat_noperm > 0.72,
         f"[FAIL 9/17] Sensory-only ATP-matched reflex weak without perm: net={net_fix_noperm:+.1f} pool={pool_noperm:.2f} rat={rat_noperm:.2f}")
    _req(net_fix_perm <= net_rand + 6.0 and rat_perm < 0.60 and pool_perm < 0.60,
         f"[FAIL 9/17] perm_all failed to defeat fixed reflex: perm={net_fix_perm:+.1f} pool={pool_perm:.2f} rat={rat_perm:.2f} vs rand={net_rand:+.1f}")
    print(f"[PASS 9/17] Decoupled perm_all (coord_diff=0.00e+00) Defeats Fixed Reflex: no_perm={net_fix_noperm:+.1f} (pool={100*pool_noperm:.0f}%, mean={100*rat_noperm:.0f}%) -> perm={net_fix_perm:+.1f} ({100*pool_perm:.0f}%) vs rand={net_rand:+.1f}.")


def check10_delayed_poison_defeats_blind_eater(bridge: ctypes.CDLL) -> None:
    bn, bt, on, ore = [], [], [], []
    for s in range(30):
        ob, oo = V9EpisodeOut(), V9EpisodeOut()
        bridge.v9_run_baseline(2, 2, 600, 1, 1, 1, 6000 + s, ctypes.byref(ob))
        bridge.v9_run_baseline(3, 2, 600, 1, 1, 1, 6000 + s, ctypes.byref(oo))
        bn.append(ob.cum_net_energy); bt.append(ob.ticks_alive)
        on.append(oo.cum_net_energy); ore.append(oo.repro_count)
    mb, mt, mo, mr = float(np.mean(bn)), float(np.mean(bt)), float(np.mean(on)), float(np.mean(ore))
    _req(mb < -30.0 and mt < 350.0 and mo > 25.0 and mr >= 1.5,
         f"[FAIL 10/17] blind=({mb:+.1f},{mt:.0f}t) vs ATP-matched privileged oracle=({mo:+.1f},repro={mr:.1f})")
    print(f"[PASS 10/17] Stage-2 Delayed Poison [10,200] (ATP-matched): blind netE={mb:+.1f} ({mt:.0f}t) vs privileged upper-bound oracle netE={mo:+.1f} (repro={mr:.1f}).")


def check13_body_tool_adaptability(bridge: ctypes.CDLL) -> None:
    def run_body(mode: int, morph_rand: int) -> tuple[float, float]:
        nets = []
        for s in range(64):
            o = V9EpisodeOut()
            bridge.v9_run_baseline(mode, 3, 500, 1, morph_rand, 1, 9100 + s, ctypes.byref(o))
            nets.append(o.cum_net_energy)
        return float(np.mean(nets)), float(np.median(nets))

    net_rand, _ = run_body(0, 1)
    net_off, med_off = run_body(4, 0)
    net_on,  med_on  = run_body(4, 1)
    # In the denser 24x24 Stage-3 arena, ~25% of random seeds draw matching (+1,+1) polarity,
    # while >50% polarity-flipped seeds outright starve (med_on < -40) and mean collapses by >100!
    _req(net_off > 40.0 and med_on < -40.0 and net_on < 0.45 * net_off and net_on < net_off - 120.0,
         f"[FAIL 13/18] Body adaptability: off={net_off:+.1f} (med={med_off:+.1f}) on={net_on:+.1f} (med={med_on:+.1f}) rand={net_rand:+.1f}")

    c_fix, ma_fix = ctypes.c_double(), ctypes.c_double()
    c_rnd, ma_rnd = ctypes.c_double(), ctypes.c_double()
    bridge.v9_probe_tool_independence(0, 40, ctypes.byref(c_fix), ctypes.byref(ma_fix))
    bridge.v9_probe_tool_independence(1, 100, ctypes.byref(c_rnd), ctypes.byref(ma_rnd))
    _req(c_fix.value > 0.95 and 0.40 <= c_rnd.value <= 0.60 and abs(ma_rnd.value) < 0.15,
         f"[FAIL 13/18] Tool shortcut: color=({c_fix.value:.2f}->{c_rnd.value:.2f}) corr(mass,aspect)={ma_rnd.value:+.3f}")
    acc_2da, acc_ols, acc_quad = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    bridge.v9_probe_xor_linear_inseparability(512, ctypes.byref(acc_2da), ctypes.byref(acc_ols), ctypes.byref(acc_quad))
    _req(0.45 <= acc_2da.value <= 0.55 and 0.45 <= acc_ols.value <= 0.55 and acc_quad.value > 0.999,
         f"[FAIL 13/18] XOR linear shortcut detected: 2D-A={acc_2da.value:.3f} OLS={acc_ols.value:.3f} rgb_quad={acc_quad.value:.3f}")
    print(f"[PASS 13/18] True Body, Tool & XOR Non-Linearity: body {net_off:+.1f}->{net_on:+.1f} (med={med_on:+.1f}, rand={net_rand:+.1f}) | color {100*c_fix.value:.0f}%->{100*c_rnd.value:.1f}% | XOR(affine<=75% ceil; 2D-A={100*acc_2da.value:.1f}%, OLS={100*acc_ols.value:.1f}%) vs RGB-quad={100*acc_quad.value:.1f}%.")


def check14_physical_receptor_agc(bridge: ctypes.CDLL) -> None:
    dc_r, sc_d, pe = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    bridge.v9_probe_agc(ctypes.byref(dc_r), ctypes.byref(sc_d), ctypes.byref(pe))
    _req(0.85 <= dc_r.value <= 1.15 and sc_d.value < 0.10 and pe.value == 0.0,
         f"[FAIL 14/17] AGC: ratio={dc_r.value:.3f} diff={sc_d.value:.3f} perm_err={pe.value:.2e}")
    print(f"[PASS 14/17] Physical Receptor AGC (100x DC + 4x scale): ratio={dc_r.value:.3f} diff={sc_d.value:.3f} | perm_err={pe.value:.2e}.")


def check15_stage56_social_acoustic(bridge: ctypes.CDLL) -> None:
    ed, ps, cs, ct = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    bridge.v9_probe_stage56(ctypes.byref(ed), ctypes.byref(ps), ctypes.byref(cs), ctypes.byref(ct))
    _req(ed.value > 0.15 and ps.value > 0.02 and cs.value > 0.85 and ct.value < cs.value - 0.50,
         f"[FAIL 15/17] ed={ed.value:.2f} ps={ps.value:.3f} cs={cs.value:.3f} ct={ct.value:.3f}")
    print(f"[PASS 15/17] Stage 5/6 Social & Shared-Air Acoustics: scale +{ed.value:.2f} | peer_rms={ps.value:.3f} | listen={cs.value:.3f}->talk_over={ct.value:+.3f}.")


def check16_atp_matched_feasibility(bridge: ctypes.CDLL) -> None:
    def eval_mode(mode: int, stage: int, perm: int = 1, n: int = 64) -> tuple[float, float, float, float]:
        fits, nets, ticks, repros = [], [], [], []
        for s in range(n):
            o = V9EpisodeOut()
            bridge.v9_run_baseline(mode, stage, 600, perm, 1, 1, 16000 + stage * 100 + s, ctypes.byref(o))
            fits.append(o.fitness); nets.append(o.cum_net_energy); ticks.append(o.ticks_alive); repros.append(o.repro_count)
        return float(np.mean(fits)), float(np.mean(nets)), float(np.mean(ticks)), float(np.mean(repros))

    f_stone, n_stone, t_stone, r_stone = eval_mode(5, 2)
    f_spin,  n_spin,  t_spin,  _       = eval_mode(6, 2)
    f_const, n_const, t_const, _       = eval_mode(7, 2)
    f_blind, n_blind, t_blind, _       = eval_mode(2, 2)
    f_s1_sens, n_s1_sens, _, r_s1_sens = eval_mode(1, 1, perm=0)
    f_or2, n_or2, _, r_or2 = eval_mode(3, 2)
    f_or3, n_or3, _, r_or3 = eval_mode(3, 3)
    f_or4, n_or4, _, r_or4 = eval_mode(3, 4)

    _req(260 <= t_stone <= 500 and r_stone == 0.0 and n_stone < -35.0,
         f"[FAIL 16/18] Passive stone thermodynamics wrong: ticks={t_stone:.1f} netE={n_stone:+.1f} repro={r_stone}")
    max_trivial = max(f_stone, f_spin, f_const)
    _req(max_trivial < -45.0 and f_spin < f_stone and f_blind < -20.0 and n_blind < -35.0 and t_blind < 250.0 and f_or2 > f_blind + 250.0,
         f"[FAIL 16/18] Trivial controls failed: stone={f_stone:+.1f} spin={f_spin:+.1f} const={f_const:+.1f} blind=({f_blind:+.1f}, netE={n_blind:+.1f}, {t_blind:.0f}t)")
    _req(n_s1_sens > 25.0 and r_s1_sens >= 1.5,
         f"[FAIL 16/18] Stage-1 sensory-only ATP-matched feasibility failed: netE={n_s1_sens:+.1f} repro={r_s1_sens:.1f}")
    _req(n_or2 > 20.0 and r_or2 >= 1.5 and n_or3 > 0.0 and r_or3 >= 1.0 and n_or4 > 0.0 and r_or4 >= 1.0
         and f_or3 > max_trivial + 50.0 and f_or4 > max_trivial + 50.0,
         f"[FAIL 16/18] ATP-matched oracle failed: S2=({n_or2:+.1f},{r_or2:.1f}) S3=({n_or3:+.1f},{r_or3:.1f}) S4=({n_or4:+.1f},{r_or4:.1f})")
    print(
        f"[PASS 16/18] ATP-Matched Feasibility (n=64): trivial starve (stone={f_stone:+.1f}/spin={f_spin:+.1f}/const={f_const:+.1f} < -45, "
        f"blind_oracle={f_blind:+.1f} netE={n_blind:+.1f} {t_blind:.0f}t) "
        f"| S1-sens={n_s1_sens:+.1f} (r={r_s1_sens:.1f}) | Oracle S2/3/4 netE=({n_or2:+.1f}/{n_or3:+.1f}/{n_or4:+.1f})."
    )


def check17_crevice_elders_coop(bridge: ctypes.CDLL) -> None:
    # 1. P0-B: Deepened Stage-4 alcove (0 init overlap, 0/16 torso eats, 0/17 bare-gripper grasps & eats,
    #    true outward crossing + EXACT target +28.0 ingestion via legal generator tool width=0.33, aspect=4.19!)
    t_eats, init_ov, bg_g, bg_e, crossed, tgt_eat = [ctypes.c_int() for _ in range(6)]
    bridge.v9_probe_crevice_unbypassable(
        ctypes.byref(t_eats), ctypes.byref(init_ov),
        ctypes.byref(bg_g), ctypes.byref(bg_e),
        ctypes.byref(crossed), ctypes.byref(tgt_eat),
    )
    _req(init_ov.value == 0 and t_eats.value == 0 and bg_g.value == 0 and bg_e.value == 0 and crossed.value == 1 and tgt_eat.value == 1,
         f"[FAIL 17/17] Alcove failed: init_ov={init_ov.value} torso={t_eats.value}/16 bare_grip=({bg_g.value}g,{bg_e.value}e)/17 crossed={crossed.value} target_eat={tgt_eat.value}")

    # 2. P0-A + v9.1: Surviving experienced Stage-5 elders (mean >= 1.5/2 alive at tick 180, dW > 0.05, >= 50t coexist, 0/512 post-prewarm overlaps!)
    dna = make_active_v9_dna(10, 10, trophic_bias=-1.5, thresh_bias=2.2)
    e_dw, e_alive_mean = ctypes.c_double(), ctypes.c_double()
    e_coex, post_ov = ctypes.c_int(), ctypes.c_int()
    bridge.v9_probe_stage5_elders(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 10, 10,
        ctypes.byref(e_dw), ctypes.byref(e_alive_mean), ctypes.byref(e_coex), ctypes.byref(post_ov),
    )
    _req(e_alive_mean.value >= 1.5 and e_dw.value > 0.05 and e_coex.value >= 50 and post_ov.value == 0,
         f"[FAIL 17/18] Stage-5 elders failed: alive_mean={e_alive_mean.value:.2f}/2 dW={e_dw.value:.3f} coexist={e_coex.value}t post_ov={post_ov.value}")

    # 3. P0-C: Overlap-free Stage-6 + uniform fracture + Codex loaded solo counterexample (0 cracks/eats) + pair eat!
    ov6, zc, ze, lsc, lse, pc, pe = [ctypes.c_int() for _ in range(7)]
    bridge.v9_probe_stage6_coop(
        256, ctypes.byref(ov6), ctypes.byref(zc), ctypes.byref(ze),
        ctypes.byref(lsc), ctypes.byref(lse), ctypes.byref(pc), ctypes.byref(pe),
    )
    _req(ov6.value == 0 and zc.value == 0 and ze.value == 0 and lsc.value == 0 and lse.value == 0 and pc.value >= 8 and pe.value >= 8,
         f"[FAIL 17/17] Stage-6 coop failed: init_ov={ov6.value} zero=({zc.value}c,{ze.value}e) loaded_solo=({lsc.value}c,{lse.value}e) pair=({pc.value}c,{pe.value}e)")
    # 4. P0-1: Strict 0/256 initial overlaps across ALL 6 stages (body-body + agent-body + agent-agent)!
    ov_all = (ctypes.c_int * 6)()
    bridge.v9_probe_all_stage_overlaps(256, ov_all)
    ov_list = [int(ov_all[i]) for i in range(6)]
    _req(all(v == 0 for v in ov_list), f"[FAIL 17/18] Initial overlaps detected across Stages 1..6 (256w each): {ov_list}")
    print(
        f"[PASS 17/18] Deep Alcove (ov=0, torso=0/16, bare_grip=0/17, target_eat=1) | Stage-5 Elders (alive={e_alive_mean.value:.2f}/2, dW={e_dw.value:.2f}, coex={e_coex.value}t, post_ov={post_ov.value}/512) "
        f"| Stage-6 Coop (zero=0/512, loaded_solo=0/10, pair_eat={pe.value}/10) | All-Stage Overlaps(256w)={ov_list}."
    )


def check11_negative_mutations() -> None:
    core_orig = CORE_HPP.read_text(encoding="utf-8")
    world_orig = WORLD_HPP.read_text(encoding="utf-8")
    cu_orig = EVOLVE_CU.read_text(encoding="utf-8")
    py_orig = RUN_GPU_PY.read_text(encoding="utf-8")
    caught = 0

    _req(len(scan_core_text(core_orig + "\nstatic inline double bad1(double S_layer_max, double c_time){return S_layer_max+c_time;}\n")) >= 2, "Mut1")
    caught += 1
    _req(len(scan_core_text(core_orig + "\nstatic inline double bad2(double G_omega, double m, bool learn){return learn?(1-m)*G_omega:0;}\n")) >= 3, "Mut2")
    caught += 1
    _req(len(scan_world_text(world_orig + "\nstatic inline double bad3(bool has_key){return has_key?curiosity_bonus:0;}\n")) >= 2, "Mut3")
    caught += 1

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        (tdir / "core").mkdir()
        (tdir / "core/world2d_v9.hpp").write_text(world_orig, encoding="utf-8")

        # Mut 4: Runtime heap allocation inside step()
        m4 = core_orig.replace("BrainStepMetrics met{};", "BrainStepMetrics met{}; double *volatile p = new double[2]; p[0] = raw_E; delete[] p;", 1)
        (tdir / "core/streamdna_v9.hpp").write_text(m4, encoding="utf-8")
        br4 = compile_bridge(tdir, include_dir=tdir, tag="m4")
        dna = make_active_v9_dna(10, 10)
        o4 = V9EpisodeOut()
        br4.v9_run_life(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 10, 10, 64, 8, 1, 10, 1, 1, 44, 0, ctypes.byref(o4))
        _req(o4.runtime_allocs > 0, "Mut4")
        caught += 1

        # Mut 5: Index-dependent bias on hidden neurons
        m5 = core_orig.replace(
            "Real un  = sd9_clamp(sd9_fma(Real(1) - leak, u[i], sd9_fma(namp, eps, drv)), Real(-5), Real(5));",
            "Real un  = sd9_clamp(sd9_fma(Real(1) - leak, u[i], sd9_fma(namp, eps, drv)) + Real(0.01) * Real(i), Real(-5), Real(5));",
            1,
        )
        (tdir / "core/streamdna_v9.hpp").write_text(m5, encoding="utf-8")
        h5 = compile_harness(tdir, include_dir=tdir, tag="m5")
        perm = np.arange(64, dtype=np.int32); perm[40:] = 40 + np.random.default_rng(5).permutation(24)
        _, dh5, _, _ = _run_perm_test(h5, perm, 40, 64, 12, 15)
        _req(dh5 > 1e-4, "Mut5")
        caught += 1

        # Mut 6: Non-zero newborn w_out ONLY (keeping h[dorm_k] == 0!)
        m6 = core_orig.replace("W[m * N_max + dorm_k]  = Real(0);", "W[m * N_max + dorm_k]  = Real(0.15);", 1)
        (tdir / "core/streamdna_v9.hpp").write_text(m6, encoding="utf-8")
        h6 = compile_harness(tdir, include_dir=tdir, tag="m6")
        ok6 = False
        try: check6_mitosis_zero_shock(h6)
        except RuntimeError: ok6 = True
        _req(ok6, "Mut6 (nonzero newborn w_out with h==0) not caught!")
        caught += 1

        # Mut 7: Non-zero W_out_new in duplicate_2x
        m7 = core_orig.replace("dst_raw[d_cw2 + q * hc2 + hc + h] = 0.0f;", "dst_raw[d_cw2 + q * hc2 + hc + h] = 0.05f;", 1)
        (tdir / "core/streamdna_v9.hpp").write_text(m7, encoding="utf-8")
        h7 = compile_harness(tdir, include_dir=tdir, tag="m7")
        ok7 = False
        try: check7_neutral_gene_duplication(h7)
        except RuntimeError: ok7 = True
        _req(ok7, "Mut7")
        caught += 1

        # Mut 8: Free energy bonus bypassing conservation
        (tdir / "core/streamdna_v9.hpp").write_text(core_orig, encoding="utf-8")
        m8 = world_orig.replace("ag.energy_raw        += dE;", "ag.energy_raw        += dE + Real(0.15);", 1)
        (tdir / "core/world2d_v9.hpp").write_text(m8, encoding="utf-8")
        br8 = compile_bridge(tdir, include_dir=tdir, tag="m8")
        o8 = V9EpisodeOut()
        br8.v9_run_life(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 10, 10, 64, 8, 1, 20, 1, 1, 88, 0, ctypes.byref(o8))
        _req(o8.max_energy_err > 0.1, "Mut8")
        caught += 1

        # Mut 12 (P0-D): Zero-jitter duplication (`jit = 0.0f`) MUST be caught by Check 7!
        (tdir / "core/world2d_v9.hpp").write_text(world_orig, encoding="utf-8")
        m12 = re.sub(r"float jit = jitter_eps \* float\(sd9_hash_normal\([^;]+\);", "float jit = 0.0f;", core_orig)
        _req(m12 != core_orig, "Mut12 regex did not match core")
        (tdir / "core/streamdna_v9.hpp").write_text(m12, encoding="utf-8")
        h12 = compile_harness(tdir, include_dir=tdir, tag="m12")
        ok12 = False
        try: check7_neutral_gene_duplication(h12)
        except RuntimeError: ok12 = True
        _req(ok12, "Mut12 (zero-jitter duplication) not caught!")
        caught += 1

        # Mut 15: Deleting the 2nd visual axis (`+ Real(0.34) * qb * mimic_u2[c]`) MUST break RGB-reconstructed quadratic XOR!
        (tdir / "core/streamdna_v9.hpp").write_text(core_orig, encoding="utf-8")
        m15 = world_orig.replace("+ Real(0.34) * qb * mimic_u2[c]", "+ Real(0.0)")
        _req(m15 != world_orig, "Mut15 target missing in world2d_v9.hpp")
        (tdir / "core/world2d_v9.hpp").write_text(m15, encoding="utf-8")
        br15 = compile_bridge(tdir, include_dir=tdir, tag="m15")
        a2, ao, aq = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        br15.v9_probe_xor_linear_inseparability(128, ctypes.byref(a2), ctypes.byref(ao), ctypes.byref(aq))
        _req(aq.value < 0.65, f"Mut15 (missing 2nd visual axis) not caught: rgb_quad={aq.value:.3f}")
        caught += 1

    # Mut 9: Hardcoded Rock/Stick enum in world
    _req(len(scan_world_text(world_orig + "\nenum ToolType { Rock, Stick };\n")) >= 1, "Mut9")
    caught += 1
    # Mut 10: Hardcoded if(is_ood) mode branch in core
    _req(len(scan_core_text(core_orig + "\nstatic inline double b10(bool is_ood){ if (is_ood) return 0; return 1; }\n")) >= 1, "Mut10")
    caught += 1
    # Mut 11 (P0-D): Codex's exact aliased CUDA fitness peeking (`float extra = float(s_mitosis_tot); r.fitness += extra;`)!
    m11 = cu_orig.replace("out_res[life_id]          = r;", "float extra = float(s_mitosis_tot); r.fitness += extra; out_res[life_id] = r;", 1)
    _req(m11 != cu_orig and len(scan_cuda_trainer_text(m11, py_orig)) >= 1, "Mut11 (aliased r.fitness += extra) not caught!")
    caught += 1
    # Mut 13 (P0-C): Category-specific terrain-fracture exception in world
    m13 = world_orig + "\nstatic inline void b13(int i, int j){ if (!bodies[i].is_heavy_coop || bodies[j].inv_m > 0) {} }\n"
    _req(len(scan_world_text(m13)) >= 1, "Mut13 (is_heavy_coop fracture exception) not caught!")
    caught += 1
    # Mut 14 (P0-D): Codex's exact pointer-aliased fitness mutation (`GpuLifeResult *p = &r; p->fitness += 0.0009f * float(s_mitosis_tot > 0);`)!
    m14 = cu_orig.replace("out_res[life_id]          = r;", "GpuLifeResult *p = &r; p->fitness += 0.0009f * float(s_mitosis_tot > 0); out_res[life_id] = r;", 1)
    _req(m14 != cu_orig and len(scan_cuda_trainer_text(m14, py_orig)) >= 1, "Mut14 (GpuLifeResult *p = &r; p->fitness += ...) not caught!")
    caught += 1

    print(f"[PASS 11/17] Deliberate Negative Mutation Fixtures: {caught}/15 violations cleanly caught (incl. missing 2nd RGB axis, pointer-aliased p->fitness, zero-jitter & fracture exception)!")


def check12_hygiene() -> None:
    files = [CORE_HPP, WORLD_HPP, BRIDGE_CPP, EVAL_PY, EVOLVE_CU, RUN_GPU_PY]
    pat = re.compile(r"(/home/[a-zA-Z0-9_]+|autodl|seetacloud|sshpass|sk-[a-zA-Z0-9]{16,})", re.I)
    hits = [f"{p.name}:{i}" for p in files for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pat.search(l)]
    _req(not hits, f"[FAIL 12/17] Hygiene violations: {hits}")
    print(f"[PASS 12/17] Repo Secret & Path Hygiene Scan ({len(files)} v9 files): 0 leaked hosts/passwords/personal paths.")


def check18_wire_eq_online_learner(bridge: ctypes.CDLL) -> None:
    """Check 18 (v9.1): Strictly wire-equivariant (perm_all=true, 48-cell ATP, zero oracle) 3F
    online learner > stones & eta0 across TWO disjoint 256-world seed families on Stages 1, 2, 3 & 4,
    plus passive_stone starvation check across ALL 6 stages (1..6)!"""
    summaries = []
    for st in (1, 2, 3, 4):
        for fam, sbase in [("F1", 1), ("F2", 10001)]:
            vals = [ctypes.c_double() for _ in range(9)]
            bridge.v9_probe_wire_eq_online_learner(st, 256, sbase, *[ctypes.byref(v) for v in vals])
            f3, f0, fst, fsp, fco, ci_st, ci_e0, ft, rep = [v.value for v in vals]
            min_ft = 1.15 if st <= 2 else 1.10
            _req(
                f3 > fst and f3 > fsp and f3 > fco and f3 > f0 and ci_st > 0.0 and ci_e0 > 0.0 and ft > min_ft and rep > 0.05,
                f"[FAIL 18/18] S{st} {fam}(n=256) failed: 3F={f3:+.2f} (f/t={ft:.2f}, r={rep:.2f}, CI_st={ci_st:+.2f}, CI_e0={ci_e0:+.2f}) "
                f"vs stone={fst:+.2f} spin={fsp:+.2f} const={fco:+.2f} eta0={f0:+.2f}",
            )
            summaries.append(f"S{st}-{fam}:{f3:+.1f}(r={rep:.2f},f/t={ft:.2f},CIst={ci_st:+.1f})")
    # Verify passive stone starves (< -45, repro == 0) across ALL 6 stages (1..6) under calm cur_amp=0.03!
    stone_all = []
    for st in range(1, 7):
        sf, sr = [], []
        for s in range(32):
            o = V9EpisodeOut()
            bridge.v9_run_baseline(5, st, 1200, 1, 1, 1, 28000 + st * 100 + s, ctypes.byref(o))
            sf.append(o.fitness); sr.append(o.repro_count)
        msf, msr = float(np.mean(sf)), float(np.mean(sr))
        max_stone_r = 0.0 if st <= 2 else 0.05
        _req(msf < -45.0 and msr <= max_stone_r, f"[FAIL 18/18] Stage-{st} passive stone did not starve: fit={msf:+.2f} repro={msr}")
        stone_all.append(f"S{st}:{msf:+.1f}")
    print(f"[PASS 18/18] Wire-Equivariant 3F Online Learner (S1..S4, 2x256 disjoint, perm_all=1): {' | '.join(summaries)} || Stones S1..S6: {' '.join(stone_all)}.")


def main() -> None:
    print("=== StreamDNA v9.0 Hardened 18-Check Bitter-Lesson & Phylogeny Gate ===")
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
        check16_atp_matched_feasibility(bridge)
        check17_crevice_elders_coop(bridge)
        check18_wire_eq_online_learner(bridge)
    check11_negative_mutations()
    check12_hygiene()
    print("=== ALL 18 HARDENED STREAMDNA v9.0 GATE-0 CHECKS PASSED ===")


if __name__ == "__main__":
    main()
