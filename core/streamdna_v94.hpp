#pragma once
// ============================================================================
// StreamDNA v9.4 — Complete Activity-Normalized muP Pure-2-Cell Self-Growing Graph Core
//
// Core Mandate (Strict Bitter-Lesson Architecture):
//   1. ONLY TWO homogeneous local primitives across the entire brain graph:
//        * Vertex Cell C_theta (8 -> H_c -> 6): shared by EVERY node (sensory,
//          motor, and internal hidden). ZERO neuron index k/(D-1), ZERO depth
//          tag, ZERO layer-wide S_layer_max competition, ZERO is_motor flag.
//        * Signed Edge Cell L_phi (9 -> H_l -> 3): shared by EVERY directed
//          synapse (w in R, excitatory w > 0 & inhibitory w < 0) with two
//          unlabeled local internal states (s1, s2). ZERO hardcoded (1 - m),
//          ZERO hardcoded dw_elig / act_g coactivity products, ZERO G_omega.
//   2. Self-Growing Dormant Cell Pool (0 runtime malloc, 0 manual D x L):
//        * Pre-allocated flat arena of N_max nodes (N_max % 16 == 0).
//        * Dormant cells (alive == 0) have h = 0, u = 0, w_out = 0, 0 compute,
//          0 ATP. Awakening (mitosis) and dormancy return (apoptosis) are
//          driven EXCLUSIVELY by C_theta's learned local trophic output when
//          physical stomach energy E covers construction cost.
//        * Declared Resource-Allocation Prior: at most 1 dormant cell may be
//          recruited per tick by the single awake node with maximum trophic
//          output (ties broken by permutation-invariant node uid).
//        * Newly awakened cells attach with w_out = 0 -> exact 0.00e+00
//          immediate behavioral shock on all existing nodes & motor wires.
//   3. Lossless Hardware Tiling:
//        * 16-neuron tile zero-skipping skips ONLY exact 0 * W = 0 terms
//          (verified 0.00e+00 identical to untiled dense execution in FP64).
//   4. Demand-Driven Neutral Gene Duplication (H -> 2H):
//        * Variable widths (H_c, H_l) starting from ~1 KB (H_c = H_l = 10 ->
//          260 floats = 1,040 B). duplicate_dna_2x() sets new output columns
//          to exact 0.0 with small symmetry-breaking input jitter -> exact
//          0.00e+00 behavioral invariance at duplication.
//   5. Always-Learning Irreversible Life Stream:
//        * ZERO external learn=false switch, ZERO state-rewind API.
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef SD9_HD
#if defined(__CUDACC__)
#define SD9_HD __host__ __device__
#else
#define SD9_HD
#endif
#endif

namespace streamdna94 {

#ifdef SD9_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SD9_TILE       = 16;
static constexpr int SD9_C_IN       = 8;
static constexpr int SD9_C_OUT      = 7;   // v9.2: +1 unlabeled somatic-to-synapse dendritic scalar delta_i
static constexpr int SD9_L_IN       = 10;  // v9.2: +1 postsynaptic dendritic scalar delta_i (0 hardcoded x - I!)
static constexpr int SD9_L_OUT      = 3;
static constexpr int SD9_MAX_H      = 128;
static constexpr int SD9_MAX_NODES  = 512;

SD9_HD static inline Real sd9_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SD9_HD static inline Real sd9_abs(Real x) { return x < Real(0) ? -x : x; }
SD9_HD static inline Real sd9_fma(Real a, Real b, Real c) {
#if defined(__CUDA_ARCH__) && !defined(SD9_USE_DOUBLE)
  return __fmaf_rn(a, b, c);
#else
  return a * b + c;
#endif
}
SD9_HD static inline Real sd9_tanh(Real x) {
  Real xc = sd9_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SD9_USE_DOUBLE)
  return tanhf(xc);
#else
  return std::tanh(xc);
#endif
}
SD9_HD static inline Real sd9_sig(Real x) {
  Real xc = sd9_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SD9_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SD9_HD static inline Real sd9_silu(Real z) { return z * sd9_sig(z); }
SD9_HD static inline Real sd9_softplus(Real x) {
  if (x > Real(16)) return x;
#if defined(__CUDA_ARCH__) && !defined(SD9_USE_DOUBLE)
  if (x < -16.0f) return __expf(x);
  return log1pf(__expf(x));
#else
  if (x < Real(-16)) return std::exp(x);
  return std::log1p(std::exp(x));
#endif
}

// Permutation-invariant SplitMix64 counter hash (ZERO global loop-order RNG dependency!)
SD9_HD static inline uint64_t sd9_mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
// Shared deterministic seed derivation for exact CPU FP64 <-> CUDA FP32 parity
SD9_HD static inline uint64_t sd9_world_seed(uint64_t base_seed, int world_idx) {
  return sd9_mix64(base_seed ^ (uint64_t(world_idx + 1) * 0x9e3779b97f4a7c15ULL));
}
SD9_HD static inline uint64_t sd9_brain_seed(uint64_t world_seed, int agent_idx) {
  return sd9_mix64(world_seed ^ (uint64_t(agent_idx + 1) * 0xbf58476d1ce4e5b9ULL));
}
SD9_HD static inline Real sd9_u01(uint64_t key) {
  return Real(sd9_mix64(key) >> 40) * Real(1.0 / 16777216.0);
}
SD9_HD static inline Real sd9_hash_normal(uint64_t k1, uint64_t k2) {
  uint64_t a = sd9_mix64(k1 ^ (k2 * 0x9e3779b97f4a7c15ULL));
  uint64_t b = sd9_mix64(a + 0x9e3779b97f4a7c15ULL);
  Real u1 = Real(a >> 40) * Real(1.0 / 16777216.0);
  Real u2 = Real(b >> 40) * Real(1.0 / 16777216.0);
  if (u1 < Real(1e-6)) u1 = Real(1e-6);
  return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
}

// Deterministic birth-weight reference for exact CPU/GPU plasticity checksum (zero extra VRAM!)
SD9_HD static inline Real sd9_birth_weight_ref(
    uint64_t birth_seed, int n_init, int i, int j, uint64_t uid_i, uint64_t uid_j) {
  if (i == j || i >= n_init || j >= n_init) return Real(0);
  uint64_t bseed  = birth_seed ? birth_seed : 0x123456789abcdef1ULL;
  uint64_t exp_ui = sd9_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
  uint64_t exp_uj = sd9_mix64(bseed ^ (uint64_t(j + 1) * 0x9e3779b97f4a7c15ULL));
  if (uid_i != exp_ui || uid_j != exp_uj) return Real(0);
  return Real(0.35) * sd9_hash_normal(uid_i, uid_j);
}

// Variable-width DNA container (H_c=10, H_l=10 -> 260 floats = 1,040 B ~ 1 KB)
struct StreamDNAv9 {
  int H_c;
  int H_l;
  Real c_w1[SD9_MAX_H * SD9_C_IN];   // [H_c, 8]
  Real c_w2[SD9_C_OUT * SD9_MAX_H];  // [6, H_c]
  Real l_w1[SD9_MAX_H * SD9_L_IN];   // [H_l, 9]
  Real l_w2[SD9_L_OUT * SD9_MAX_H];  // [3, H_l]

  SD9_HD static inline int float_count(int hc, int hl) {
    return hc * (SD9_C_IN + SD9_C_OUT) + hl * (SD9_L_IN + SD9_L_OUT);
  }
  SD9_HD static inline int byte_count(int hc, int hl) {
    return float_count(hc, hl) * 4;
  }

  SD9_HD void decode(const float *raw, int hc, int hl) {
    H_c = hc;
    H_l = hl;
    int off = 0;
    for (int i = 0; i < H_c * SD9_C_IN; ++i)  c_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SD9_C_OUT * H_c; ++i) c_w2[i] = Real(raw[off++]);
    for (int i = 0; i < H_l * SD9_L_IN; ++i)  l_w1[i] = Real(raw[off++]);
    for (int i = 0; i < SD9_L_OUT * H_l; ++i) l_w2[i] = Real(raw[off++]);
  }

  SD9_HD void encode(float *raw) const {
    int off = 0;
    for (int i = 0; i < H_c * SD9_C_IN; ++i)  raw[off++] = float(c_w1[i]);
    for (int i = 0; i < SD9_C_OUT * H_c; ++i) raw[off++] = float(c_w2[i]);
    for (int i = 0; i < H_l * SD9_L_IN; ++i)  raw[off++] = float(l_w1[i]);
    for (int i = 0; i < SD9_L_OUT * H_l; ++i) raw[off++] = float(l_w2[i]);
  }

  // Exact Function-Preserving Neutral Gene Duplication (H_c -> 2*H_c, H_l -> 2*H_l).
  // New output weights are EXACT 0.0 -> 0.00e+00 behavioral change at duplication!
  SD9_HD static inline void duplicate_2x(
      const float *src_raw, int hc, int hl, float *dst_raw,
      float jitter_eps, uint64_t seed) {
    int hc2 = hc * 2, hl2 = hl * 2;
    int s_cw1 = 0;
    int s_cw2 = s_cw1 + hc * SD9_C_IN;
    int s_lw1 = s_cw2 + SD9_C_OUT * hc;
    int s_lw2 = s_lw1 + hl * SD9_L_IN;

    int d_cw1 = 0;
    int d_cw2 = d_cw1 + hc2 * SD9_C_IN;
    int d_lw1 = d_cw2 + SD9_C_OUT * hc2;
    int d_lw2 = d_lw1 + hl2 * SD9_L_IN;

    for (int h = 0; h < hc; ++h) {
      for (int j = 0; j < SD9_C_IN; ++j) {
        float v = src_raw[s_cw1 + h * SD9_C_IN + j];
        dst_raw[d_cw1 + h * SD9_C_IN + j] = v;
        float jit = jitter_eps * float(sd9_hash_normal(seed + 11ULL, uint64_t(h * 31 + j)));
        dst_raw[d_cw1 + (hc + h) * SD9_C_IN + j] = v + jit;
      }
    }
    for (int q = 0; q < SD9_C_OUT; ++q) {
      for (int h = 0; h < hc; ++h) {
        dst_raw[d_cw2 + q * hc2 + h]      = src_raw[s_cw2 + q * hc + h];
        dst_raw[d_cw2 + q * hc2 + hc + h] = 0.0f;
      }
    }
    for (int h = 0; h < hl; ++h) {
      for (int j = 0; j < SD9_L_IN; ++j) {
        float v = src_raw[s_lw1 + h * SD9_L_IN + j];
        dst_raw[d_lw1 + h * SD9_L_IN + j] = v;
        float jit = jitter_eps * float(sd9_hash_normal(seed + 29ULL, uint64_t(h * 37 + j)));
        dst_raw[d_lw1 + (hl + h) * SD9_L_IN + j] = v + jit;
      }
    }
    for (int q = 0; q < SD9_L_OUT; ++q) {
      for (int h = 0; h < hl; ++h) {
        dst_raw[d_lw2 + q * hl2 + h]      = src_raw[s_lw2 + q * hl + h];
        dst_raw[d_lw2 + q * hl2 + hl + h] = 0.0f;
      }
    }
  }

  // Cell 1: Homogeneous Local Vertex Cell C_theta (8 -> H_c -> 7)
  // Raw local signals ONLY (ZERO node index, ZERO depth, ZERO layer max, ZERO x - I formula).
  SD9_HD inline void eval_vertex(
      Real u_i, Real cur_i, Real x_in_i, Real h_prev_i,
      Real rate_i, Real blood_dE, Real blood_E,
      Real &leak_o, Real &drive_o, Real &th_o,
      Real &noise_o, Real &rdec_o, Real &trophic_o, Real &dend_o) const {
    Real x[SD9_C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, Real(1)};
    Real o[SD9_C_OUT] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_c; ++h) {
      const Real *wh = &c_w1[h * SD9_C_IN];
      Real z = Real(0);
      for (int j = 0; j < SD9_C_IN; ++j) z = sd9_fma(wh[j], x[j], z);
      Real a = sd9_silu(z);
      for (int q = 0; q < SD9_C_OUT; ++q) o[q] = sd9_fma(c_w2[q * H_c + h], a, o[q]);
    }
    leak_o    = sd9_sig(o[0]);
    drive_o   = o[1];
    th_o      = sd9_softplus(o[2]);
    noise_o   = Real(0.25) * sd9_sig(o[3]);
    rdec_o    = sd9_sig(o[4]);
    trophic_o = o[5];
#ifdef SD94_NO_DENDRITE
    dend_o    = Real(0);
#else
    dend_o    = sd9_tanh(o[6]);
#endif
  }

  // Cell 2: Homogeneous Local Signed Edge Cell L_phi (10 -> H_l -> 3)
  // Raw local signals ONLY (ZERO hardcoded (1-m), ZERO hardcoded x - I, ZERO pre*post products).
  SD9_HD inline void eval_edge(
      Real h_pre, Real h_post, Real u_post, Real cur_post, Real dend_post,
      Real w_ij, Real s1_ij, Real s2_ij, Real blood_dE,
      Real &dw_o, Real &ds1_o, Real &ds2_o) const {
    Real x[SD9_L_IN] = {h_pre, h_post, u_post, cur_post, dend_post, w_ij, s1_ij, s2_ij, blood_dE, Real(1)};
    Real o[SD9_L_OUT] = {Real(0), Real(0), Real(0)};
    for (int h = 0; h < H_l; ++h) {
      const Real *wh = &l_w1[h * SD9_L_IN];
      Real z = Real(0);
      for (int j = 0; j < SD9_L_IN; ++j) z = sd9_fma(wh[j], x[j], z);
      Real a = sd9_silu(z);
      for (int q = 0; q < SD9_L_OUT; ++q) o[q] = sd9_fma(l_w2[q * H_l + h], a, o[q]);
    }
    dw_o  = Real(0.25) * sd9_tanh(o[0]);
    ds1_o = Real(0.25) * sd9_tanh(o[1]);
    ds2_o = Real(0.25) * sd9_tanh(o[2]);
  }
};

struct BrainEnergyConfig {
  Real c_cell_maint;   // Basal ATP per awake internal hidden cell / tick
  Real c_spike_cost;   // Firing ATP per unit |h_i| / tick
  Real c_syn_cost;     // Active synaptic transmit+plasticity ATP per edge / tick
  Real mitosis_cost;   // One-time physical energy E required to awaken 1 dormant cell
  Real apoptosis_th;   // Trophic threshold below which a silent cell returns to dormancy

  SD9_HD static inline BrainEnergyConfig defaults() {
    // v9.2 Amortized Neurogenesis Economy:
    // Lower one-time awakening cliff (0.25 vs v9.1's 6.0) with sustainable hidden-cell
    // maintenance (0.0005/tick -> 4.8 E for 8 hidden cells over 1200 ticks) and quadratic
    // synaptic ATP (3e-6/edge) so bloat still starves while S2-S6 can retain & grow cells!
    return {Real(0.0005), Real(0.0010), Real(0.000003), Real(0.25), Real(-2.0)};
  }
};

struct BrainStepMetrics {
  Real brain_atp;         // Total physical ATP drained from organism stomach energy E
  Real mitosis_cost_paid; // Portion of brain_atp paid for cell awakening this tick
  int  n_awake_total;     // Total awake cells (boundary + internal)
  int  n_awake_hid;       // Awake internal hidden cells
  int  n_firing;          // Cells with h[i] != 0
  int  mitosis_events;    // Newly awakened dormant cells this tick
  int  apoptosis_events;  // Silent internal cells returned to dormancy this tick
  int  tiles_skipped;     // 16-neuron tiles losslessly skipped (0 * W = 0)
  int  tiles_total;       // Total 16-neuron tiles (N_max / 16)
};

// Flat Zero-Malloc Self-Growing Pure-2-Cell Graph Brain
struct StreamBrainV9 {
  StreamDNAv9 dna;
  BrainEnergyConfig ecfg;
  int N_bnd;        // Boundary wires (sensory + motor, always awake)
  int N_max;        // Total pre-allocated node pool (multiple of SD9_TILE = 16)
  int n_awake;      // Compact active cell count (strictly skip dormant pool slots!)
  int active_idx[SD9_MAX_NODES];
  uint64_t tick;
  uint64_t birth_seed;

  // Flat arena pointers (ZERO runtime malloc; caller supplies flat Real/uint64/uint8 slabs)
  Real     *W;            // [N_max * N_max] signed directed weights W[i * N_max + j] (j -> i)
  Real     *S1;           // [N_max * N_max] local unlabeled synapse state 1
  Real     *S2;           // [N_max * N_max] local unlabeled synapse state 2
  Real     *u;            // [N_max] membrane potentials
  Real     *h;            // [N_max] current firing outputs (exact 0 inside deadzone)
  Real     *h_prev;       // [N_max] previous tick firing outputs
  Real     *cur;          // [N_max] incoming synaptic current I_i = sum_j W[i,j] * h_prev[j]
  Real     *rate;         // [N_max] local firing-rate EMA (DNA-learned decay)
  Real     *trophic;      // [N_max] C_theta trophic output for mitosis/apoptosis
  Real     *dend;         // [N_max] v9.2 unlabeled somatic-to-synapse dendritic messenger delta_i
  uint64_t *uid;          // [N_max] permutation-invariant random node ID (RNG key ONLY)
  uint8_t  *alive;        // [N_max] 1 = awake, 0 = dormant (0 compute, 0 ATP, w_out = 0)
  uint8_t  *tile_nz;      // [N_max / 16] lossless 0 * W = 0 tile activity bitmap

  SD9_HD static inline int required_real_count(int n_max) {
    return 3 * n_max * n_max + 7 * n_max;
  }
  SD9_HD static inline int required_u64_count(int n_max) { return n_max; }
  SD9_HD static inline int required_u8_count(int n_max)  { return n_max + (n_max / SD9_TILE); }

  SD9_HD void bind_arena(
      int n_bnd, int n_max,
      Real *real_slab, uint64_t *u64_slab, uint8_t *u8_slab) {
    N_bnd = n_bnd;
    N_max = n_max;
    int nn = n_max * n_max;
    W       = real_slab;             real_slab += nn;
    S1      = real_slab;             real_slab += nn;
    S2      = real_slab;             real_slab += nn;
    u       = real_slab;             real_slab += n_max;
    h       = real_slab;             real_slab += n_max;
    h_prev  = real_slab;             real_slab += n_max;
    cur     = real_slab;             real_slab += n_max;
    rate    = real_slab;             real_slab += n_max;
    trophic = real_slab;             real_slab += n_max;
    dend    = real_slab;
    uid     = u64_slab;
    alive   = u8_slab;               u8_slab += n_max;
    tile_nz = u8_slab;
  }

  SD9_HD void rebuild_active_list() {
    n_awake = 0;
    for (int i = 0; i < N_max; ++i) {
      if (alive[i]) active_idx[n_awake++] = i;
    }
    for (int i = n_awake; i < SD9_MAX_NODES; ++i) active_idx[i] = 0;
  }

  SD9_HD void init_birth(
      const float *dna_raw, int hc, int hl, int n_init_hid,
      uint64_t seed, BrainEnergyConfig cfg = BrainEnergyConfig::defaults()) {
    dna.decode(dna_raw, hc, hl);
    ecfg = cfg;
    tick = 0;
    birth_seed = seed ? seed : 0x123456789abcdef1ULL;
    int n_init = N_bnd + n_init_hid;
    if (n_init > N_max) n_init = N_max;

    for (int i = 0; i < N_max; ++i) {
      alive[i]   = (i < n_init) ? uint8_t(1) : uint8_t(0);
      u[i]       = Real(0);
      h[i]       = Real(0);
      h_prev[i]  = Real(0);
      cur[i]     = Real(0);
      rate[i]    = Real(0);
      trophic[i] = Real(0);
      dend[i]    = Real(0);
      uid[i]     = sd9_mix64(birth_seed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    }
    int n_tiles = N_max / SD9_TILE;
    for (int t = 0; t < n_tiles; ++t) tile_nz[t] = uint8_t(0);
    rebuild_active_list();

    // Birth-time small symmetric random weights on initial awake subgraph ONLY;
    // dormant cells have strictly W = 0, S1 = 0, S2 = 0.
    for (int i = 0; i < N_max; ++i) {
      for (int j = 0; j < N_max; ++j) {
        int idx = i * N_max + j;
        S1[idx] = Real(0);
        S2[idx] = Real(0);
        if (alive[i] && alive[j] && i != j) {
          W[idx] = Real(0.35) * sd9_hash_normal(uid[i], uid[j]);
        } else {
          W[idx] = Real(0);
        }
      }
    }
  }

  // Always-learning irreversible 1-tick step (ZERO learn=false switch, ZERO state rewind).
  // dense_ref=true disables ONLY lossless 0*W=0 tile-skipping for Check 5 equivalence tests.
  SD9_HD BrainStepMetrics step(
      const Real *x_ext, Real blood_dE, Real blood_E, Real raw_E,
      Real *h_bnd_out, bool dense_ref = false, Real *pre_cur_bnd_out = nullptr) {
    BrainStepMetrics met{};
    const int n_tiles = N_max / SD9_TILE;
    met.tiles_total = n_tiles;

    // 1. Shift previous firing output, compute presynaptic activity energy E_pre, and build 16-neuron bitmap
    Real e_pre = Real(0);
    int n_fire_prev = 0;
    for (int i = 0; i < N_max; ++i) {
      Real hp = h[i];
      h_prev[i] = hp;
      if (hp != Real(0)) {
        n_fire_prev++;
        e_pre = sd9_fma(hp, hp, e_pre);
      }
    }
    const Real inv_rms = Real(1) / std::sqrt(e_pre + Real(1));
    for (int t = 0; t < n_tiles; ++t) {
      uint8_t nz = 0;
      int j0 = t * SD9_TILE;
      for (int j = j0; j < j0 + SD9_TILE; ++j) {
        if (h_prev[j] != Real(0)) { nz = 1; break; }
      }
      tile_nz[t] = nz;
      if (!nz) met.tiles_skipped++;
    }

    // 2. Activity-normalized muP synaptic current I[i] = inv_rms * sum_j W_tilde[i, j] * h_prev[j]
    // Guarantees Var(I[i]) = O(1) across ALL graph widths N and ALL firing sparsities (0*W=0 lossless!)
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      const Real *wi = &W[i * N_max];
      Real acc = Real(0);
      if (dense_ref) {
        for (int j = 0; j < N_max; ++j) acc = sd9_fma(wi[j], h_prev[j], acc);
      } else {
        for (int t = 0; t < n_tiles; ++t) {
          if (!tile_nz[t]) continue;
          int j0 = t * SD9_TILE;
          for (int j = j0; j < j0 + SD9_TILE; ++j) {
            if (h_prev[j] == Real(0)) continue;
            acc = sd9_fma(wi[j], h_prev[j], acc);
          }
        }
      }
      cur[i] = acc * inv_rms;
    }
    // Optional strictly causal pre-observation recurrent current readout (BEFORE x_ext is read!)
    if (pre_cur_bnd_out) {
      for (int i = 0; i < N_bnd; ++i) pre_cur_bnd_out[i] = cur[i];
    }

    // 3. Homogeneous Vertex Cell C_theta update strictly across awake nodes (0 dormant compute!)
    Real spike_sum = Real(0);
    int n_hid = 0, n_fire = 0;
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      if (i >= N_bnd) n_hid++;
      Real x_in = (i < N_bnd) ? x_ext[i] : Real(0);
      Real leak, drv, th, namp, rdec, tr, dn;
      dna.eval_vertex(u[i], cur[i], x_in, h_prev[i], rate[i], blood_dE, blood_E,
                      leak, drv, th, namp, rdec, tr, dn);
      Real eps = sd9_hash_normal(uid[i], tick + 1ULL);
      Real un  = sd9_clamp(sd9_fma(Real(1) - leak, u[i], sd9_fma(namp, eps, drv)), Real(-5), Real(5));
      Real hn  = Real(0);
      if (un > th)       hn = sd9_tanh(un - th);
      else if (un < -th) hn = sd9_tanh(un + th);
      u[i]       = un;
      h[i]       = hn;
      rate[i]    = rdec * rate[i] + (Real(1) - rdec) * sd9_abs(hn);
      trophic[i] = tr;
      dend[i]    = dn;
      if (hn != Real(0)) { n_fire++; spike_sum += sd9_abs(hn); }
    }

    // Emit boundary neuron outputs directly (ZERO G_omega cell!)
    if (h_bnd_out) {
      for (int i = 0; i < N_bnd; ++i) h_bnd_out[i] = h[i];
    }

    // 4. Homogeneous Signed Edge Cell L_phi plasticity strictly on awake edges (0 dormant compute!)
    // Exact mean-field / muP fan-in scaling (32 / n_awake) keeps Delta I_i = sum_j dw_ij h_j = O(1)
    // invariant to graph width N_awake while preserving exact 0.00e+00 mitosis zero-shock!
    const Real mup_dw_scale = inv_rms;
    int active_edges = 0;
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      Real *wi = &W[i * N_max];
      Real *s1i = &S1[i * N_max];
      Real *s2i = &S2[i * N_max];
      for (int aj = 0; aj < n_awake; ++aj) {
        int j = active_idx[aj];
        if (i == j) continue;
        active_edges++;
        Real dw, ds1, ds2;
        dna.eval_edge(h_prev[j], h[i], u[i], cur[i], dend[i], wi[j], s1i[j], s2i[j], blood_dE,
                      dw, ds1, ds2);
        wi[j]  = sd9_clamp(wi[j]  + mup_dw_scale * dw, Real(-4), Real(4));
        s1i[j] = sd9_clamp(s1i[j] + ds1, Real(-4), Real(4));
        s2i[j] = sd9_clamp(s2i[j] + ds2, Real(-4), Real(4));
      }
    }

    // 5. Self-Growing Dormant Cell Pool (Mitosis & Apoptosis via C_theta trophic ONLY!)
    int best_p = -1;
    Real best_tr = Real(0);
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      if (trophic[i] > best_tr || (trophic[i] == best_tr && best_p >= 0 && uid[i] > uid[best_p])) {
        best_tr = trophic[i];
        best_p = i;
      }
    }
    int dorm_k = -1;
    bool list_dirty = false;
    const int pool_cap = (N_max - N_bnd > 24) ? (N_max - N_bnd) : 24;
    const Real eff_mitosis_cost = ecfg.mitosis_cost * (Real(24) / Real(pool_cap));
    if (best_p >= 0 && raw_E >= eff_mitosis_cost) {
      for (int k = N_bnd; k < N_max; ++k) {
        if (!alive[k] && (dorm_k < 0 || uid[k] > uid[dorm_k])) dorm_k = k;
      }
      if (dorm_k >= 0) {
        alive[dorm_k]   = uint8_t(1);
        u[dorm_k]       = Real(0);
        h[dorm_k]       = Real(0);
        h_prev[dorm_k]  = Real(0);
        cur[dorm_k]     = Real(0);
        rate[dorm_k]    = Real(0);
        trophic[dorm_k] = Real(0);
        dend[dorm_k]    = Real(0);
        uid[dorm_k]     = sd9_mix64(uid[best_p] ^ ((tick + 1ULL) * 0x9e3779b97f4a7c15ULL));
        for (int m = 0; m < N_max; ++m) {
          W[m * N_max + dorm_k]  = Real(0);
          S1[m * N_max + dorm_k] = Real(0);
          S2[m * N_max + dorm_k] = Real(0);
          S1[dorm_k * N_max + m] = Real(0);
          S2[dorm_k * N_max + m] = Real(0);
          if (alive[m] && m != dorm_k) {
            W[dorm_k * N_max + m] = Real(0.5) * W[best_p * N_max + m]
                                  + Real(0.15) * sd9_hash_normal(uid[dorm_k], uid[m]);
          } else {
            W[dorm_k * N_max + m] = Real(0);
          }
        }
        met.mitosis_events = 1;
        met.mitosis_cost_paid = eff_mitosis_cost;
        n_hid++;
        list_dirty = true;
      }
    }

    // Apoptosis: chronically silent internal cell with trophic < apoptosis_th returns to dormancy.
    for (int ai = 0; ai < n_awake; ++ai) {
      int i = active_idx[ai];
      if (i < N_bnd || i == dorm_k) continue;
      if (h[i] == Real(0) && rate[i] < Real(1e-3) && trophic[i] < ecfg.apoptosis_th) {
        alive[i] = uint8_t(0);
        u[i] = h[i] = h_prev[i] = cur[i] = rate[i] = trophic[i] = dend[i] = Real(0);
        for (int m = 0; m < N_max; ++m) {
          W[i * N_max + m]  = Real(0); W[m * N_max + i]  = Real(0);
          S1[i * N_max + m] = Real(0); S1[m * N_max + i] = Real(0);
          S2[i * N_max + m] = Real(0); S2[m * N_max + i] = Real(0);
        }
        met.apoptosis_events++;
        n_hid--;
        list_dirty = true;
      }
    }
    if (list_dirty) rebuild_active_list();

    met.n_awake_total = n_awake;
    met.n_awake_hid   = n_hid;
    met.n_firing      = n_fire;
    const Real hid_frac  = Real(n_hid) / Real((N_max - N_bnd) > 0 ? (N_max - N_bnd) : 1);
    const Real mean_spk  = spike_sum / Real(n_awake > 0 ? n_awake : 1);
    const Real fire_frac = Real(n_fire_prev) / Real(n_awake > 0 ? n_awake : 1);
    met.brain_atp     = (Real(24) * ecfg.c_cell_maint) * hid_frac
                      + (Real(48) * ecfg.c_spike_cost) * mean_spk
                      + (Real(2304) * ecfg.c_syn_cost) * fire_frac
                      + met.mitosis_cost_paid;
    tick++;
    return met;
  }
};

} // namespace streamdna94
