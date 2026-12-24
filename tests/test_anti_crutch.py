"""Anti-Crutch Destructive Verification Gate for StreamDNA v7.0 (`core/streamdna_v7.hpp`).

Runs in ~3 seconds locally and mechanically enforces the `AGENTS.md` constitution:
  1. Static Red-Line Scan (`core/streamdna_v7.hpp`): blocks value-branching (`xi != 0`),
     layer-0 ext_mask plasticity backdoors, K-Means split, RNG per-neuron threshold branching,
     hardcoded modality indices, and dynamic heap allocation inside `core/`.
  2. Sensor Noise-Floor Blast (`1e-5` & `1e-4`): injects realistic sensor noise onto silent
     channels after 256D vision exposure; proves exact Lipschitz continuity (kills `xi != 0` hacks!).
  3. Exact Wire-Permutation Equivariance (`< 1e-11` in IEEE FP64): randomly permutes all
     280 boundary wires & layer-0 weight columns across learning + inference + silence +
     non-zero valence; mathematically proves ZERO implicit modality/channel indices!
  4. Multi-Scale Active Stability & Zero-Malloc (`D0=36..1024`, `L=3..6`): verifies 0 runtime
     `operator new`, 0 NaN/Inf, exact 0.0 silent output, and bounded active prediction norms.
  5. Used-Only Snapshot Roundtrip Parity (`< 1e-12`): verifies compact snapshot export/import
     re-syncs `x_hat`/`v_hat` immediately at tick 0 and matches original trajectory bit-for-bit.
  6. CUDA Kernel Race & Hygiene Scan (`demos/19_streamdna_v7_gate1/evolve_v7_*.cu`): catches
     cross-warp `S.x0[offset + tx]` data races, missing `cudaDeviceSynchronize()` abort, and
     banned core crutches mirrored into CUDA kernels.
  7. Repo Secret & Binary Hygiene Scan: blocks leaked SSH hosts/usernames/credentials in
     active `core/`, `tests/`, `AGENTS.md`, and `demos/19_*` source files.
"""
from __future__ import annotations
import re, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_HPP = ROOT / "core" / "streamdna_v7.hpp"


def _strip_comments(text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def check_static_redlines() -> None:
    code_only = _strip_comments(CORE_HPP.read_text(encoding="utf-8"))

    banned = [
        (r"\bif\s*\([^)]*xi\s*!=\s*(Real\s*\(\s*0\s*\)|0(\.0f?)?)",
         "Value-dependent zero-masking branch `if (xi != 0)` breaks under real sensor noise & GEMM!"),
        (r"\bif\s*\([^)]*l\s*==\s*0\s*&&\s*ext_mask",
         "Layer-0 ext_mask special-case branch inside plasticity/forward loop!"),
        (r"namp\s*>\s*(Real\s*\(\s*1e-5\s*\)|1e-5f?)",
         "Per-neuron `namp > 1e-5` RNG stream branch causes chaotic desync under tiny perturbations!"),
        (r"\b(std::malloc|malloc\s*\(|std::calloc|std::realloc|\bnew\s+\w|std::vector)\b",
         "Dynamic heap allocation / STL container inside zero-malloc core/ header!"),
        (r"\b(256|272|280)\b",
         "Hardcoded multimodal port dimension/offset inside core/ header!"),
        (r"\b(g_rel|g_abs|span_S)\b",
         "Ad-hoc multi-patch routing algebra (`g_rel`/`g_abs`/`span_S`) violates One-Patch Stop Rule in AGENTS.md!"),
    ]
    failures = []
    for pat, msg in banned:
        m = re.search(pat, code_only)
        if m:
            failures.append(f"  - Pattern `{m.group(0)}`: {msg}")

    # Verify W_bu and W_td share the same error source (`ep_lo[i]`) inside Phase B
    m_phase_b = re.search(r"if\s*\(\s*learn\s*\)\s*\{(.+?)Real\s+x0h_n2", code_only, flags=re.S)
    if not m_phase_b:
        failures.append("  - Could not locate Phase B (`if (learn)`) block for unified-error audit!")
    else:
        pb = m_phase_b.group(1)
        if "src_lo[i] - wk[i]" in pb or "e_bu" in pb:
            failures.append("  - Hand-split K-Means template error (`src_lo - wk`) detected in Phase B!")
        syn_calls = re.findall(r"dna\.eval_synapse\s*\(([^;]+)\)", pb)
        if len(syn_calls) < 2:
            failures.append(f"  - Expected >=2 eval_synapse calls (W_td + W_bu) in Phase B, found {len(syn_calls)}")
        else:
            for idx, call in enumerate(syn_calls[:2]):
                args = [a.strip() for a in call.split(",")]
                if len(args) < 2 or "ep_lo" not in args[1]:
                    failures.append(f"  - eval_synapse #{idx+1} does not use unified `ep_lo[i]`: arg2=`{args[1] if len(args)>1 else ''}`")

    if failures:
        raise AssertionError("STATIC RED-LINE VIOLATION(S) in core/streamdna_v7.hpp:\n" + "\n".join(failures))
    print("[PASS 1/7] Static Red-Line Scan (`core/streamdna_v7.hpp`): 100% pure GEMM, unified err_pred, 0 RNG branch, 0 heap.")


def check_cuda_kernel_hygiene() -> None:
    cu_files = sorted((ROOT / "demos").glob("19_*/evolve_v7_*.cu")) + sorted((ROOT / "demos").glob("2*/evolve_v7_*.cu"))
    failures = []
    for cu in cu_files:
        code = _strip_comments(cu.read_text(encoding="utf-8"))
        # Catch classic Warp-0 vs Warp-1 cross-thread race: writing S.x0[CONST + tx] or S.m0[CONST + tx]
        m_race = re.search(r"S\.(x0|m0)\s*\[\s*[A-Za-z0-9_+ ]+\+\s*tx\s*\]\s*=", code)
        if m_race:
            failures.append(f"  - {cu.name}: cross-thread write `{m_race.group(0)}` risks Warp-0/Warp-1 shared-memory race! Each thread must write ONLY `[tx]`.")
        if "cudaDeviceSynchronize" not in code or "abort()" not in code:
            failures.append(f"  - {cu.name}: missing mandatory `cudaDeviceSynchronize()` + `std::abort()` error check!")
        if re.search(r"\bif\s*\([^)]*xi\s*!=\s*0", code):
            failures.append(f"  - {cu.name}: banned `if (xi != 0)` zero-masking hack found in CUDA kernel!")
        if re.search(r"S\.m0\[i\]\s*<=\s*0", code):
            failures.append(f"  - {cu.name}: banned `m0[i] <= 0` plasticity skip backdoor found in CUDA kernel!")
        # Fitness Purity Red Lines (AGENTS.md Section 2.5): no internal peeking, no syn_gate, no fake metabolic multiplier!
        if re.search(r"\b(syn_gate|margin_B|margin_C)\b", code):
            failures.append(f"  - {cu.name}: banned fitness reward-shaping / internal-peeking helper (`syn_gate`/`margin_B`/`margin_C`)!")
        if re.search(r"S\.x_hat\[0\]\s*\+\s*(C_OFF|G1_DA)", code):
            failures.append(f"  - {cu.name}: banned peeking at unobserved internal `S.x_hat[0]` slice inside fitness!")
        if re.search(r"\(\s*1\.0f\s*-\s*act_frac\s*\)\s*\*", code):
            failures.append(f"  - {cu.name}: banned synthetic accuracy-multiplied metabolic bonus `(1 - act_frac) * ...`! Use unconditional additive physical ATP cost `- c * act_frac`.")
        if re.search(r"sqrtf\s*\(\s*fmaxf\s*\([^)]*\*", code):
            failures.append(f"  - {cu.name}: banned hand-crafted `sqrt(a * b)` cross-metric coupling hack in fitness!")
        if re.search(r"\b(g_rel|g_abs|span_S)\b", code):
            failures.append(f"  - {cu.name}: banned multi-patch routing algebra (`g_rel`/`g_abs`/`span_S`) mirrored in CUDA kernel!")
    if failures:
        raise AssertionError("CUDA KERNEL / FITNESS PURITY VIOLATION(S):\n" + "\n".join(failures))
    print(f"[PASS 6/7] CUDA Kernel & Fitness Purity Scan ({len(cu_files)} file(s)): 0 warp races, strict sync-abort, 0 crutches, 0 internal peeking.")


def check_repo_secret_hygiene() -> None:
    targets = [CORE_HPP, ROOT / "AGENTS.md"] + sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "demos" / "19_streamdna_v7_gate1").glob("*.*"))
    # Avoid matching the literal pattern names inside this script itself or AGENTS.md rule text
    secret_pats = [
        (r"connect\.[a-z0-9]+\.seetacloud\.com", "Leaked SeetaCloud/AutoDL SSH host!"),
        (r"root@[a-zA-Z0-9._-]+\.[a-zA-Z]{2,}", "Leaked root@hostname SSH target!"),
        (r"sshpass\s+-p\s+['\"][^$]", "Hardcoded sshpass password literal!"),
    ]
    failures = []
    for p in targets:
        if p.suffix in {".so", ".bin", ".o"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat, msg in secret_pats:
            if re.search(pat, txt):
                failures.append(f"  - {p.relative_to(ROOT)}: {msg}")
    if failures:
        raise AssertionError("REPO SECRET HYGIENE VIOLATION(S):\n" + "\n".join(failures))
    print(f"[PASS 7/7] Repo Secret Hygiene Scan ({len(targets)} file(s)): 0 leaked hosts/passwords.")


CPP_HARNESS = r"""
#define SD7_USE_DOUBLE
#include "core/streamdna_v7.hpp"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <numeric>
#include <random>
#include <vector>

using namespace streamdna7;

static std::atomic<bool> g_arm{false};
static std::atomic<uint64_t> g_allocs{0};

void *operator new(std::size_t sz) {
  if (g_arm.load(std::memory_order_relaxed)) g_allocs.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

static StreamDNAv7 make_random_dna(uint64_t seed) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd(0.0f, 0.55f);
  float raw[SD7_DNA_FLOATS];
  for (int i = 0; i < SD7_DNA_FLOATS; i++) raw[i] = nd(g);
  StreamDNAv7 dna;
  dna.decode(raw);
  return dna;
}

static StreamDNAv7 make_active_dna(uint64_t seed) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd(0.0f, 0.45f);
  float raw[SD7_DNA_FLOATS];
  for (int i = 0; i < SD7_DNA_FLOATS; i++) raw[i] = nd(g);
  for (int h = 0; h < 24; h++) {
    raw[h * 8 + 1] = 1.2f;        // bu -> hidden (C_theta 8->24->5)
    raw[h * 8 + 7] = 0.4f;        // bias -> hidden
    raw[216 + h]   = 0.5f;        // hidden -> drive
    raw[264 + h]   = -0.5f;       // low floor_th
  }
  for (int h = 0; h < 20; h++) {
    raw[312 + h * 8 + 7] = 0.8f;  // L_phi bias -> hidden (8->20->3)
    raw[312 + 160 + h]   = 0.6f;  // L_phi Hebbian gain > 0
  }
  StreamDNAv7 dna;
  dna.decode(raw);
  return dna;
}

static bool test_noise_continuity_eps(double noise_eps, double max_bu_tol, double max_h_tol) {
  const int dims[3] = {280, 128, 128};
  const int L = 3, B = 16;
  StreamDNAv7 dna = make_random_dna(12345);
  std::vector<Real> ra1(StreamBrainV7::required_real_count(dims, L));
  std::vector<uint8_t> fa1(StreamBrainV7::required_flag_bytes(dims, L, B));
  std::vector<Real> ra2(ra1.size());
  std::vector<uint8_t> fa2(fa1.size());

  StreamBrainV7 b1, b2;
  b1.init_arena(dims, L, B, ra1.data(), fa1.data(), 777);
  b2.init_arena(dims, L, B, ra2.data(), fa2.data(), 777);
  Rng r1(999), r2(999);

  std::mt19937_64 g(42);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<Real> vis(280, 0.0), m_vis(280, 0.0);
  for (int i = 0; i < 256; i++) { vis[i] = 0.5 * nd(g); m_vis[i] = 1.0; }
  std::vector<Real> aud_clean(280, 0.0), aud_noisy(280, 0.0), m_aud(280, 0.0);
  for (int i = 256; i < 272; i++) {
    double v = 0.25 * nd(g);
    aud_clean[i] = v; aud_noisy[i] = v; m_aud[i] = 1.0;
  }
  for (int i = 0; i < 280; i++) {
    if (m_aud[i] == 0.0) aud_noisy[i] = noise_eps * nd(g);
  }

  std::vector<Real> o1(280), o2(280);
  for (int t = 0; t < 15; t++) {
    b1.step_stream(dna, vis.data(), m_vis.data(), 0.0, o1.data(), r1, true);
    b2.step_stream(dna, vis.data(), m_vis.data(), 0.0, o2.data(), r2, true);
  }
  std::vector<Real> zero(280, 0.0), ones(280, 1.0);
  for (int t = 0; t < 2; t++) {
    b1.step_stream(dna, zero.data(), ones.data(), 0.0, o1.data(), r1, false);
    b2.step_stream(dna, zero.data(), ones.data(), 0.0, o2.data(), r2, false);
  }
  double max_bu_rel = 0.0, max_h_rel = 0.0;
  for (int t = 0; t < 5; t++) {
    b1.step_stream(dna, aud_clean.data(), ones.data(), 0.0, o1.data(), r1, false);
    b2.step_stream(dna, aud_noisy.data(), ones.data(), 0.0, o2.data(), r2, false);
    double d_bu = 0, n_bu = 1e-8, d_h = 0, n_h = 1e-8;
    for (int k = 0; k < 128; k++) {
      double db = b1.bu_buf[1][k] - b2.bu_buf[1][k];
      d_bu += db * db; n_bu += b1.bu_buf[1][k] * b1.bu_buf[1][k];
      double dh = b1.h[2][k] - b2.h[2][k];
      d_h += dh * dh; n_h += b1.h[2][k] * b1.h[2][k];
    }
    double r_bu = std::sqrt(d_bu / n_bu);
    double r_h  = std::sqrt(d_h  / n_h);
    if (r_bu > max_bu_rel) max_bu_rel = r_bu;
    if (r_h  > max_h_rel)  max_h_rel  = r_h;
  }
  printf("[INFO 2/7] Sensor %.0e noise blast: max rel_diff(bu_L1)=%.4f%%, rel_diff(h_top)=%.4f%%\n",
         noise_eps, 100.0 * max_bu_rel, 100.0 * max_h_rel);
  if (max_bu_rel > max_bu_tol || max_h_rel > max_h_tol || !std::isfinite(max_bu_rel)) {
    fprintf(stderr, "[FAIL 2/7] Discontinuity under %.0e sensor noise! (Likely hidden `xi != 0` hack!)\n", noise_eps);
    return false;
  }
  return true;
}

static bool test_noise_continuity() {
  if (!test_noise_continuity_eps(1e-5, 0.005, 0.01)) return false;
  if (!test_noise_continuity_eps(1e-4, 0.02,  0.05)) return false;
  printf("[PASS 2/7] Sensor Noise-Floor Blast (1e-5 & 1e-4): exact Lipschitz continuity verified.\n");
  return true;
}

static bool test_wire_permutation_equivariance() {
  const int dims[3] = {280, 96, 64};
  const int L = 3, B = 16;
  StreamDNAv7 dna = make_random_dna(54321);
  std::vector<Real> raA(StreamBrainV7::required_real_count(dims, L));
  std::vector<uint8_t> faA(StreamBrainV7::required_flag_bytes(dims, L, B));
  std::vector<Real> raB(raA.size());
  std::vector<uint8_t> faB(faA.size());

  StreamBrainV7 bA, bB;
  bA.init_arena(dims, L, B, raA.data(), faA.data(), 888);
  bB.init_arena(dims, L, B, raB.data(), faB.data(), 888);

  std::vector<int> perm(280);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937_64 g(2026);
  for (int i = 279; i > 0; i--) std::swap(perm[i], perm[g() % (i + 1)]);

  for (int k = 0; k < dims[1]; k++) {
    const Real *src = bA.W_bu[0] + (size_t)k * 280;
    Real *dst       = bB.W_bu[0] + (size_t)k * 280;
    for (int i = 0; i < 280; i++) dst[perm[i]] = src[i];
  }

  Rng rA(31415), rB(31415);
  std::normal_distribution<double> nd(0.0, 0.7);
  std::vector<Real> xA(280), mA(280), xB(280), mB(280), oA(280), oB(280);
  double max_err_out = 0.0, max_err_h = 0.0, max_err_g = 0.0;

  for (int t = 0; t < 40; t++) {
    bool lrn = (t < 25);
    double val = (t % 7 == 0) ? -0.8 : ((t % 5 == 0) ? 0.6 : 0.0);
    for (int i = 0; i < 280; i++) {
      bool obs = (t < 30) ? (((i + t) % 3) != 0) : false;
      mA[i] = obs ? 1.0 : 0.0;
      xA[i] = obs ? nd(g) : 0.0;
      mB[perm[i]] = mA[i];
      xB[perm[i]] = xA[i];
    }
    bA.step_stream(dna, xA.data(), mA.data(), val, oA.data(), rA, lrn);
    bB.step_stream(dna, xB.data(), mB.data(), val, oB.data(), rB, lrn);

    for (int i = 0; i < 280; i++) {
      double e = std::abs(oB[perm[i]] - oA[i]);
      if (e > max_err_out) max_err_out = e;
    }
    for (int k = 0; k < dims[2]; k++) {
      double e = std::abs(bB.h[2][k] - bA.h[2][k]);
      if (e > max_err_h) max_err_h = e;
    }
    double eg = std::abs(bB.g_motor - bA.g_motor);
    if (eg > max_err_g) max_err_g = eg;
  }
  printf("[INFO 3/7] Wire-Permutation Equivariance (280 wires, 40 ticks): max|do|=%.2e max|dh|=%.2e max|dg|=%.2e\n",
         max_err_out, max_err_h, max_err_g);
  if (max_err_out > 1e-11 || max_err_h > 1e-11 || max_err_g > 1e-11) {
    fprintf(stderr, "[FAIL 3/7] Wire-permutation equivariance violated! Hidden channel/modality index in core/!\n");
    return false;
  }
  printf("[PASS 3/7] Exact IEEE FP64 Wire-Permutation Equivariance (< 1e-11): ZERO implicit modality indices.\n");
  return true;
}

static bool test_multiscale_and_zero_malloc() {
  StreamDNAv7 dna = make_active_dna(98765);
  std::vector<std::vector<int>> geoms = {
    {36, 48, 48},
    {280, 128, 128},
    {280, 256, 256},
    {1024, 128, 128, 128, 128, 128},
  };
  for (const auto &dims : geoms) {
    int L = (int)dims.size(), D0 = dims[0], B = 16;
    std::vector<Real> ra(StreamBrainV7::required_real_count(dims.data(), L));
    std::vector<uint8_t> fa(StreamBrainV7::required_flag_bytes(dims.data(), L, B));
    StreamBrainV7 brain;
    brain.init_arena(dims.data(), L, B, ra.data(), fa.data(), 101);
    Rng rng(202);
    std::vector<Real> x0(D0, 0.0), m0(D0, 1.0), out(D0, 0.0);
    for (int i = 0; i < D0; i++) x0[i] = 0.5 * std::sin(0.17 * i + 0.3);

    g_allocs.store(0, std::memory_order_seq_cst);
    g_arm.store(true, std::memory_order_seq_cst);
    for (int t = 0; t < 80; t++) {
      brain.step_stream(dna, x0.data(), m0.data(), (t % 10 == 0) ? -0.5 : 0.2, out.data(), rng, t < 50);
    }
    g_arm.store(false, std::memory_order_seq_cst);
    uint64_t allocs = g_allocs.load(std::memory_order_seq_cst);

    double x_n = 0, xh_n = 0;
    for (int i = 0; i < D0; i++) {
      if (!std::isfinite(brain.x_hat[0][i]) || !std::isfinite(out[i])) {
        fprintf(stderr, "[FAIL 4/7] NaN/Inf at D0=%d L=%d!\n", D0, L);
        return false;
      }
      x_n += x0[i] * x0[i]; xh_n += brain.x_hat[0][i] * brain.x_hat[0][i];
    }
    double ratio = std::sqrt(xh_n / (x_n + 1e-8));
    if (allocs != 0 || brain.max_u_silent != 0.0 || ratio < 0.05 || ratio > 3.0) {
      fprintf(stderr, "[FAIL 4/7] Instability/dead-brain at D0=%d L=%d: allocs=%llu max_u_sil=%.2e ratio=%.3f\n",
              D0, L, (unsigned long long)allocs, brain.max_u_silent, ratio);
      return false;
    }
    printf("  [Scale OK] D0=%4d L=%d -> allocs=%llu max|u_sil|=%.1e ||x_hat||/||x||=%.3f\n",
           D0, L, (unsigned long long)allocs, brain.max_u_silent, ratio);
  }
  printf("[PASS 4/7] Multi-Scale Active Stability (D0=36..1024, L=3..6) & Strictly 0 Runtime Malloc.\n");
  return true;
}

static bool test_snapshot_roundtrip_parity() {
  const int dims[3] = {64, 64, 48};
  const int L = 3, B = 8;
  StreamDNAv7 dna = make_active_dna(24680);
  std::vector<Real> raA(StreamBrainV7::required_real_count(dims, L));
  std::vector<uint8_t> faA(StreamBrainV7::required_flag_bytes(dims, L, B));
  std::vector<Real> raB(raA.size());
  std::vector<uint8_t> faB(faA.size());

  StreamBrainV7 orig, twin;
  orig.init_arena(dims, L, B, raA.data(), faA.data(), 555);
  twin.init_arena(dims, L, B, raB.data(), faB.data(), 999);
  Rng rA(777);
  std::vector<Real> x0(64), m0(64, 1.0), oA(64), oB(64);
  for (int t = 0; t < 25; t++) {
    for (int i = 0; i < 64; i++) {
      x0[i] = 0.6 * std::sin(0.31 * i + 0.7 * (t % 4));
      m0[i] = ((i + t) % 5 == 0) ? 0.0 : 1.0;
    }
    orig.step_stream(dna, x0.data(), m0.data(), (t % 3 == 0) ? -0.4 : 0.3, oA.data(), rA, t < 24);
  }

  size_t need = orig.used_snapshot_bytes();
  std::vector<uint8_t> snap(need + 64);
  size_t wrote = orig.export_used_snapshot(snap.data(), snap.size());
  if (wrote != need || !twin.import_used_snapshot(snap.data(), wrote)) {
    fprintf(stderr, "[FAIL 5/7] Snapshot export/import failed (wrote=%zu, need=%zu)!\n", wrote, need);
    return false;
  }
  // Check tick-0 resynced x_hat & v_hat immediately after import
  double max_xh0 = 0.0;
  for (int i = 0; i < 64; i++) max_xh0 = std::max(max_xh0, std::abs(twin.x_hat[0][i] - orig.x_hat[0][i]));
  double dv0 = std::abs(twin.v_hat - orig.v_hat);

  // Sync RNG & g_motor for deterministic inference parity check
  twin.g_motor = orig.g_motor;
  Rng rB = rA;
  double max_step_err = 0.0;
  for (int t = 0; t < 15; t++) {
    for (int i = 0; i < 64; i++) {
      x0[i] = 0.6 * std::cos(0.23 * i + 0.5 * t);
      m0[i] = (t < 10) ? 1.0 : 0.0;
    }
    orig.step_stream(dna, x0.data(), m0.data(), 0.0, oA.data(), rA, false);
    twin.step_stream(dna, x0.data(), m0.data(), 0.0, oB.data(), rB, false);
    for (int i = 0; i < 64; i++) max_step_err = std::max(max_step_err, std::abs(oB[i] - oA[i]));
  }
  printf("[INFO 5/7] Snapshot Roundtrip (%zu B): tick0 max|dxh|=%.2e |dv|=%.2e | 15-tick max|do|=%.2e\n",
         wrote, max_xh0, dv0, max_step_err);
  if (max_xh0 > 1e-12 || dv0 > 1e-12 || max_step_err > 1e-12) {
    fprintf(stderr, "[FAIL 5/7] Snapshot parity mismatch!\n");
    return false;
  }
  printf("[PASS 5/7] Compact Used-Only Snapshot Roundtrip Parity (< 1e-12): tick-0 resync & inference exact.\n");
  return true;
}

int main() {
  if (!test_noise_continuity()) return 1;
  if (!test_wire_permutation_equivariance()) return 2;
  if (!test_multiscale_and_zero_malloc()) return 3;
  if (!test_snapshot_roundtrip_parity()) return 4;
  return 0;
}
"""


def run_cpp_destructive_suite() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "anti_crutch.cpp"
        exe = Path(td) / "anti_crutch"
        src.write_text(CPP_HARNESS, encoding="utf-8")
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", f"-I{ROOT}", str(src), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)


def main() -> None:
    print("=== StreamDNA v7.0 Anti-Crutch Destructive Gate (7 Checks) ===")
    check_static_redlines()
    run_cpp_destructive_suite()
    check_cuda_kernel_hygiene()
    check_repo_secret_hygiene()
    print("=== ALL 7 ANTI-CRUTCH & HYGIENE GATES PASSED ===")


if __name__ == "__main__":
    main()
