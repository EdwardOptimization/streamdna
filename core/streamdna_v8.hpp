#pragma once
// ============================================================================
// StreamDNA v8.0 — Zero-Crutch Grand-Unification Core (4,096 B = 1,024 float32)
//
// Strictly Bitter-Lesson minimal homogeneous core with EXPLICITLY DECLARED MVP priors:
//   1. ZERO manual multiplicative features (`C_theta` sees raw local signals only).
//   2. Declared MVP Prior A (Local Synaptic Coactivity Traces): symmetric per-synapse EMA
//      `E_f, E_s` driven by `co = h[l+1][k] * src_lo[i]` with 100% DNA-learned decays
//      `dec_f, dec_s in (0, 1)` (ZERO hardcoded tau/lambda constants).
//   3. Declared MVP Prior B (Smooth Activity+Valence Plasticity Envelope):
//      `act_g = tanh(|x_pre| + tanh(|valence|) * (|e_f| + |e_s|))` preserves exact O(Active)
//      zero-skip on neutral `valence == 0` ticks while `L_phi` learns signed update rules
//      across `W_bu`, `W_td`, and `W_val` with ONE unified step scaling.
//   4. Forward pass (`Phase A`) NEVER branches on `learn` or `block_used`
//      (0.00e+00 identical 1-tick forward outputs for learn=true/false) and draws RNG
//      unconditionally (ZERO `free_factor` threshold discontinuity).
//   5. Built-in Scaffold-Removal Control Arm (`SD8_PURE_2CELL=1`): ablates both explicit
//      `(1 - m)` consolidation multiplier AND separate `G_omega` (absorbed into `C_theta`).
//
// Exact 4,096 B (1,024 float32) DNA layout:
//   * C_theta (10 -> 32 -> 8 = 576 floats, 2,304 B)  [0..575]
//   * L_phi   (10 -> 24 -> 3 = 312 floats, 1,248 B)  [576..887]
//   * G_omega ( 6 -> 16 -> 1 = 112 floats,   448 B)  [888..999]
//   * Pad     ( 24 floats = 0,                96 B)  [1000..1023]
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef SD8_HD
#if defined(__CUDACC__)
#define SD8_HD __host__ __device__
#else
#define SD8_HD
#endif
#endif

#ifndef SD8_PURE_2CELL
#define SD8_PURE_2CELL 0
#endif

namespace streamdna8 {

#ifdef SD8_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SD8_MAX_LAYERS = 32;
static constexpr int SD8_DNA_FLOATS = 1024;
static constexpr int SD8_DNA_BYTES  = SD8_DNA_FLOATS * 4;
static constexpr int SD8_C_OFF      = 0;
static constexpr int SD8_L_OFF      = 576;
static constexpr int SD8_G_OFF      = 888;
static constexpr int SD8_PAD_OFF    = 1000;

SD8_HD static inline Real sd8_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
SD8_HD static inline Real sd8_abs(Real x) { return x < Real(0) ? -x : x; }
SD8_HD static inline Real sd8_tanh(Real x) { return std::tanh(sd8_clamp(x, Real(-16), Real(16))); }
SD8_HD static inline Real sd8_sig(Real x) {
  Real xc = sd8_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SD8_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SD8_HD static inline Real sd8_silu(Real z) { return z * sd8_sig(z); }
SD8_HD static inline Real sd8_relu_tanh(Real x) { return x > Real(0) ? sd8_tanh(x) : Real(0); }

struct Rng {
  uint64_t s;
  SD8_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SD8_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SD8_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  SD8_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

struct StreamDNAv8 {
  Real c_theta[576]; // Neuron cell  (10->32->8): 320 + 256 = 576 floats
  Real l_phi[312];   // Synapse cell (10->24->3): 240 +  72 = 312 floats
  Real g_omega[112]; // Motor gate   ( 6->16->1):  96 +  16 = 112 floats

  SD8_HD void decode(const float *raw) {
    for (int i = 0; i < 576; i++) c_theta[i] = Real(raw[SD8_C_OFF + i]);
    for (int i = 0; i < 312; i++) l_phi[i]   = Real(raw[SD8_L_OFF + i]);
    for (int i = 0; i < 112; i++) g_omega[i] = Real(raw[SD8_G_OFF + i]);
  }

  // Micro-Circuit 1: Universal Local Neuron Cell C_theta (10 -> 32 -> 8)
  // Raw local signals ONLY (ZERO manual multiplicative features!).
  // Outputs: leak, drive, rel_th, flr_th, noise, edec_f, edec_s, local_gate
  SD8_HD inline void eval_neuron(
      Real u_k, Real bu_k, Real td_k, Real rate_k, Real h_prev_k,
      Real r_layer, Real v_hat, Real c_depth, Real c_time,
      Real &leak_out, Real &drive_out, Real &rel_th_out, Real &floor_th_out,
      Real &noise_out, Real &edec_f_out, Real &edec_s_out, Real &lgate_out) const {
    Real x[10] = {u_k, bu_k, td_k, rate_k, h_prev_k, r_layer, v_hat, c_depth, c_time, Real(1)};
    Real o[8] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    for (int h = 0; h < 32; h++) {
      const Real *wh = &c_theta[h * 10];
      Real z = Real(0);
      for (int j = 0; j < 10; j++) z += wh[j] * x[j];
      Real a = sd8_silu(z);
      for (int q = 0; q < 8; q++) o[q] += c_theta[320 + q * 32 + h] * a;
    }
    leak_out     = sd8_sig(o[0]);
    drive_out    = o[1];
    rel_th_out   = sd8_sig(o[2]);
    floor_th_out = sd8_relu_tanh(o[3]);
    noise_out    = sd8_relu_tanh(o[4]);
    edec_f_out   = sd8_sig(o[5]); // 100% DNA-learned trace retention in (0, 1)
    edec_s_out   = sd8_sig(o[6]); // 100% DNA-learned trace retention in (0, 1)
    lgate_out    = o[7];          // neuron-local motor gate logit (used in Pure 2-Cell arm)
  }

  // Micro-Circuit 2: Universal Local Plasticity Cell L_phi (10 -> 24 -> 3)
  // Declared MVP structural prior: smooth non-negative envelope `act_g` enables exact O(Active)
  // zero-skip when `valence == 0`; `L_phi` learns the signed immediate & delayed update rules.
  SD8_HD inline void eval_synapse(
      Real x_pre, Real err_local, Real y_pred, Real w, Real m,
      Real r_layer, Real valence, Real e_fast, Real e_slow,
      Real &dw, Real &dm) const {
    Real x[10] = {x_pre, err_local, y_pred, w, m, r_layer, valence, e_fast, e_slow, Real(1)};
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 24; h++) {
      const Real *wh = &l_phi[h * 10];
      Real z = Real(0);
      for (int j = 0; j < 10; j++) z += wh[j] * x[j];
      Real a = sd8_silu(z);
      o0 += l_phi[240 + h] * a;
      o1 += l_phi[264 + h] * a;
      o2 += l_phi[288 + h] * a;
    }
    Real act_g = sd8_tanh(sd8_abs(x_pre) + sd8_tanh(sd8_abs(valence)) * (sd8_abs(e_fast) + sd8_abs(e_slow)));
    Real dw_raw = act_g * (sd8_tanh(o0) - sd8_relu_tanh(o1) * w);
#if SD8_PURE_2CELL
    dw = dw_raw; // Scaffold-removal arm: L_phi learns consolidation purely from (w, m, e_fast, e_slow)
#else
    dw = (Real(1) - m) * dw_raw;
#endif
    dm = act_g * sd8_tanh(o2);
  }

  // Micro-Circuit 3: Continuous Branchless Motor Gate G_omega (6 -> 16 -> 1)
  SD8_HD inline Real eval_gate(Real r_0, Real norm_x0_hat, Real norm_htop,
                               Real delta_htop, Real v_hat) const {
    Real x[6] = {r_0, norm_x0_hat, norm_htop, delta_htop, v_hat, Real(1)};
    Real o = Real(0);
    for (int h = 0; h < 16; h++) {
      const Real *wh = &g_omega[h * 6];
      Real z = Real(0);
      for (int j = 0; j < 6; j++) z += wh[j] * x[j];
      o += g_omega[96 + h] * sd8_silu(z);
    }
    return sd8_relu_tanh(o);
  }
};

struct SnapshotHeaderV8 {
  uint32_t magic, version, n_layers, block_size;
  uint32_t dims[SD8_MAX_LAYERS];
};

struct StreamBrainV8 {
  int n_layers, block_size;
  int dims[SD8_MAX_LAYERS], n_blocks[SD8_MAX_LAYERS];

  Real *u[SD8_MAX_LAYERS], *h[SD8_MAX_LAYERS], *h_prev[SD8_MAX_LAYERS], *u_next[SD8_MAX_LAYERS];
  Real *rel_th_buf[SD8_MAX_LAYERS], *flr_th_buf[SD8_MAX_LAYERS], *leak_buf[SD8_MAX_LAYERS];
  Real *edec_f_buf[SD8_MAX_LAYERS], *edec_s_buf[SD8_MAX_LAYERS], *rate[SD8_MAX_LAYERS];
  Real *x_hat[SD8_MAX_LAYERS], *x_pred[SD8_MAX_LAYERS], *err_pred[SD8_MAX_LAYERS];
  Real *bu_buf[SD8_MAX_LAYERS], *td_buf[SD8_MAX_LAYERS];
  Real  layer_res[SD8_MAX_LAYERS];

  // Synaptic weights, metaplasticity, and symmetric local EMA eligibility traces (E_f, E_s)
  Real *W_bu[SD8_MAX_LAYERS], *M_bu[SD8_MAX_LAYERS], *W_td[SD8_MAX_LAYERS], *M_td[SD8_MAX_LAYERS];
  Real *E_f[SD8_MAX_LAYERS], *E_s[SD8_MAX_LAYERS];
  Real *W_val, *M_val, *E_val_f, *E_val_s;

  uint8_t *block_active[SD8_MAX_LAYERS], *block_active_prev[SD8_MAX_LAYERS];
  uint8_t *block_used[SD8_MAX_LAYERS], *block_elig[SD8_MAX_LAYERS];

  Real g_motor, v_hat, v_hat_prev, last_r0, max_u_silent;
  uint64_t ticks, active_blocks_sum, total_blocks_sum;

  SD8_HD static size_t required_real_count(const int *layer_dims, int L) {
    size_t n = 0;
    for (int l = 0; l < L; l++) n += (size_t)layer_dims[l] * 15;
    for (int l = 0; l + 1 < L; l++) n += (size_t)layer_dims[l + 1] * (size_t)layer_dims[l] * 6;
    return n + (size_t)layer_dims[L - 1] * 4;
  }
  SD8_HD static size_t required_flag_bytes(const int *layer_dims, int L, int B) {
    size_t n = 0;
    for (int l = 0; l < L; l++) n += (size_t)((layer_dims[l] + B - 1) / B) * 4;
    return n;
  }

  SD8_HD void init_arena(const int *layer_dims, int L, int B,
                  Real *real_arena, uint8_t *flag_arena, uint64_t body_seed) {
    n_layers = L; block_size = B;
    Rng rng(body_seed ^ 0x72b3c5d7ULL);
    Real *rp = real_arena; uint8_t *fp = flag_arena;
    for (int l = 0; l < L; l++) {
      int D = layer_dims[l]; dims[l] = D; n_blocks[l] = (D + B - 1) / B;
      u[l] = rp; rp += D;          h[l] = rp; rp += D;          h_prev[l] = rp; rp += D;
      u_next[l] = rp; rp += D;     rel_th_buf[l] = rp; rp += D; flr_th_buf[l] = rp; rp += D;
      leak_buf[l] = rp; rp += D;   edec_f_buf[l] = rp; rp += D; edec_s_buf[l] = rp; rp += D;
      rate[l] = rp; rp += D;       x_hat[l] = rp; rp += D;      x_pred[l] = rp; rp += D;
      err_pred[l] = rp; rp += D;   bu_buf[l] = rp; rp += D;     td_buf[l] = rp; rp += D;
      block_active[l] = fp; fp += n_blocks[l];      block_active_prev[l] = fp; fp += n_blocks[l];
      block_used[l]   = fp; fp += n_blocks[l];      block_elig[l]        = fp; fp += n_blocks[l];
      std::memset(u[l], 0, (size_t)D * 15 * sizeof(Real));
      std::memset(block_active[l], 0, (size_t)n_blocks[l] * 4);
      layer_res[l] = Real(0);
      W_bu[l] = M_bu[l] = W_td[l] = M_td[l] = E_f[l] = E_s[l] = nullptr;
    }
    for (int l = 0; l + 1 < L; l++) {
      int D_lo = dims[l], D_hi = dims[l + 1]; size_t n_w = (size_t)D_hi * (size_t)D_lo;
      W_bu[l] = rp; rp += n_w; M_bu[l] = rp; rp += n_w;
      W_td[l] = rp; rp += n_w; M_td[l] = rp; rp += n_w;
      E_f[l]  = rp; rp += n_w; E_s[l]  = rp; rp += n_w;
      std::memset(M_bu[l], 0, n_w * 5 * sizeof(Real));
      for (int k = 0; k < D_hi; k++) {
        Real *wk = W_bu[l] + (size_t)k * (size_t)D_lo; Real n2 = Real(0);
        for (int i = 0; i < D_lo; i++) { Real v = rng.normal(); wk[i] = v; n2 += v * v; }
        Real inv = Real(1) / std::sqrt(n2 + Real(1e-8));
        for (int i = 0; i < D_lo; i++) wk[i] *= inv;
      }
    }
    int D_top = dims[L - 1];
    W_val = rp; rp += D_top; M_val = rp; rp += D_top; E_val_f = rp; rp += D_top; E_val_s = rp; rp += D_top;
    std::memset(W_val, 0, (size_t)D_top * 4 * sizeof(Real));
    g_motor = v_hat = v_hat_prev = max_u_silent = Real(0); last_r0 = Real(1);
    ticks = active_blocks_sum = total_blocks_sum = 0;
  }

  SD8_HD void project_topdown(Real *const *h_src, uint8_t *const *act_src, Real **out_hat) const {
    for (int l = 0; l + 1 < n_layers; l++) {
      int D_lo = dims[l], D_hi = dims[l + 1], NB_hi = n_blocks[l + 1];
      Real *xh = out_hat[l]; std::memset(xh, 0, (size_t)D_lo * sizeof(Real));
      for (int b = 0; b < NB_hi; b++) {
        if (!act_src[l + 1][b]) continue;
        int k0 = b * block_size, k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
        for (int k = k0; k < k1; k++) {
          Real hk = h_src[l + 1][k]; if (hk <= Real(0)) continue;
          const Real *wk = W_td[l] + (size_t)k * (size_t)D_lo;
          for (int i = 0; i < D_lo; i++) xh[i] += hk * wk[i];
        }
      }
    }
    std::memset(out_hat[n_layers - 1], 0, (size_t)dims[n_layers - 1] * sizeof(Real));
  }

  SD8_HD void compute_pred_residuals(const Real *x0_eff, const Real *ext_mask) {
    for (int l = 0; l + 1 < n_layers; l++) {
      int D_lo = dims[l]; const Real *src = (l == 0) ? x0_eff : h[l];
      Real num2 = Real(0), den2 = Real(0);
      for (int i = 0; i < D_lo; i++) {
        Real m_i = (l == 0 && ext_mask != nullptr) ? ext_mask[i] : Real(1);
        Real di = m_i * (src[i] - x_pred[l][i]);
        err_pred[l][i] = di; num2 += di * di; den2 += m_i * src[i] * src[i];
      }
      layer_res[l] = std::sqrt(num2 + Real(1e-8)) / (std::sqrt(den2 + Real(1e-8)) + Real(0.15));
    }
    layer_res[n_layers - 1] = layer_res[n_layers - 2];
  }

  SD8_HD Real predict_valence(const Real *h_top, const uint8_t *act_top) const {
    int D_top = dims[n_layers - 1], NB_top = n_blocks[n_layers - 1]; Real acc = Real(0);
    for (int b = 0; b < NB_top; b++) {
      if (!act_top[b]) continue;
      int k0 = b * block_size, k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
      for (int k = k0; k < k1; k++) if (h_top[k] > Real(0)) acc += W_val[k] * h_top[k];
    }
    return sd8_clamp(acc, Real(-4), Real(4));
  }

  // ==========================================================================
  // ONE Synchronized Continuous-Time Tick (Compact <= 220 lines, ZERO crutches!)
  // ==========================================================================
  SD8_HD Real step_stream(const StreamDNAv8 &dna,
                   const Real *x0_ext, const Real *ext_mask, Real valence,
                   Real *x0_out, Rng &rng, bool learn,
                   Real *const *ext_noise = nullptr) {
    const int D0 = dims[0];
    for (int l = 1; l < n_layers; l++) {
      std::memcpy(h_prev[l], h[l], (size_t)dims[l] * sizeof(Real));
      std::memcpy(block_active_prev[l], block_active[l], (size_t)n_blocks[l]);
    }
    v_hat_prev = v_hat;
    Real *x0_bu = bu_buf[0];
    for (int i = 0; i < D0; i++) x0_bu[i] = ((ext_mask != nullptr) ? ext_mask[i] : Real(1)) * x0_ext[i];

    project_topdown(h_prev, block_active_prev, x_pred);

    Real free_factor = Real(1) - g_motor;
    Real top_delta2 = Real(0), top_norm2 = Real(0), top_lgate_sum = Real(0);

    // Phase A: Pure forward cortical dynamics — NEVER branches on `learn` or `block_used`!
    for (int l = 1; l < n_layers; l++) {
      int D_lo = dims[l - 1], D = dims[l], NB = n_blocks[l];
      const Real *src_lo = (l == 1) ? x0_bu : h[l - 1];
      Real *bu = bu_buf[l], *td = td_buf[l];
      if (l + 1 < n_layers) std::memcpy(td, x_pred[l], (size_t)D * sizeof(Real));
      else                  std::memset(td, 0, (size_t)D * sizeof(Real));
      Real c_depth = (n_layers > 2) ? (Real(l - 1) / Real(n_layers - 2)) : Real(0.5);
      Real rl_prev = layer_res[l - 1];

      Real bu_n2 = Real(0);
      for (int k = 0; k < D; k++) {
        const Real *wk = W_bu[l - 1] + (size_t)k * (size_t)D_lo; Real dot = Real(0);
        for (int i = 0; i < D_lo; i++) dot += wk[i] * src_lo[i];
        bu[k] = dot; bu_n2 += dot * dot;
      }
      Real inv_bu_rms = Real(1) / std::sqrt(bu_n2 / Real(D) + Real(1e-4));
      for (int k = 0; k < D; k++) bu[k] *= inv_bu_rms;

      Real S_layer_max = Real(0);
      for (int b = 0; b < NB; b++) {
        int k0 = b * block_size, k1 = (k0 + block_size < D) ? (k0 + block_size) : D;
        Real pos_n2 = Real(0);
        for (int k = k0; k < k1; k++) {
          Real c_time = (D > 1) ? (Real(k) / Real(D - 1)) : Real(0.5);
          Real lk, drv, rth, fth, namp, edf, eds, lgt;
          dna.eval_neuron(u[l][k], bu[k], td[k], rate[l][k], h_prev[l][k], rl_prev,
                          v_hat_prev, c_depth, c_time, lk, drv, rth, fth, namp, edf, eds, lgt);
          Real z_n = (ext_noise != nullptr && ext_noise[l] != nullptr) ? ext_noise[l][k] : rng.normal();
          Real eps_n = free_factor * namp * z_n;
          Real un = sd8_clamp((Real(1) - lk) * u[l][k] + drv + eps_n, Real(-5), Real(5));
          u_next[l][k] = un; rel_th_buf[l][k] = rth; flr_th_buf[l][k] = fth;
          leak_buf[l][k] = lk; edec_f_buf[l][k] = edf; edec_s_buf[l][k] = eds;
          if (l == n_layers - 1) top_lgate_sum += lgt;
          if (un > Real(0)) pos_n2 += un * un;
        }
        Real S_b = std::sqrt(pos_n2 / Real(k1 - k0));
        if (S_b > S_layer_max) S_layer_max = S_b;
      }

      for (int b = 0; b < NB; b++) {
        int k0 = b * block_size, k1 = (k0 + block_size < D) ? (k0 + block_size) : D;
        Real pos_n2 = Real(0), rth_sum = Real(0), fth_sum = Real(0);
        for (int k = k0; k < k1; k++) {
          Real un = u_next[l][k]; if (un > Real(0)) pos_n2 += un * un;
          rth_sum += rel_th_buf[l][k]; fth_sum += flr_th_buf[l][k];
        }
        Real inv_cnt = Real(1) / Real(k1 - k0);
        Real g_b = std::sqrt(pos_n2 * inv_cnt) - (rth_sum * inv_cnt * S_layer_max + fth_sum * inv_cnt);
        Real blk_h2 = Real(0);
        for (int k = k0; k < k1; k++) {
          Real un = u_next[l][k];
          Real hr = (g_b > Real(0) && un > Real(0)) ? (g_b * un) : Real(0);
          rel_th_buf[l][k] = hr; blk_h2 += hr * hr;
        }
        uint8_t act = 0;
        Real inv_n = (blk_h2 > Real(0)) ? (Real(1) / (Real(0.25) + std::sqrt(blk_h2 + Real(1e-8)))) : Real(0);
        for (int k = k0; k < k1; k++) {
          Real hn = rel_th_buf[l][k] * inv_n;
          if (l == n_layers - 1) { Real dh = hn - h[l][k]; top_delta2 += dh * dh; top_norm2 += hn * hn; }
          u[l][k] = u_next[l][k]; h[l][k] = hn;
          Real ra = Real(0.10) * leak_buf[l][k];
          rate[l][k] = (Real(1) - ra) * rate[l][k] + ra * hn;
          if (hn > Real(0)) act = 1;
        }
        block_active[l][b] = act;
        if (act) active_blocks_sum++;
        total_blocks_sum++;
      }
    }

    project_topdown(h, block_active, x_hat);
    compute_pred_residuals(x0_ext, ext_mask);
    last_r0 = layer_res[0];
    v_hat = predict_valence(h[n_layers - 1], block_active[n_layers - 1]);

    // Phase B: Unified local plasticity across W_td, W_bu, and W_val (ZERO special cases!)
    if (learn) {
      Real val_on = sd8_abs(valence);
      for (int l = 0; l + 1 < n_layers; l++) {
        int D_lo = dims[l], D_hi = dims[l + 1], NB_hi = n_blocks[l + 1];
        Real rl = layer_res[l], td_n2 = Real(0), bu_n2 = Real(0), ep_n2 = Real(0);
        const Real *ep_lo = err_pred[l], *xp_lo = x_pred[l];
        for (int i = 0; i < D_lo; i++) ep_n2 += ep_lo[i] * ep_lo[i];
        Real inv_ep = Real(1) / std::sqrt(ep_n2 + Real(1e-2));
        for (int b = 0; b < NB_hi; b++) {
          int k0 = b * block_size, k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
          if (block_active_prev[l + 1][b]) for (int k = k0; k < k1; k++) td_n2 += h_prev[l + 1][k] * h_prev[l + 1][k];
          if (block_active[l + 1][b])      for (int k = k0; k < k1; k++) bu_n2 += h[l + 1][k] * h[l + 1][k];
        }
        Real td_step = Real(0.50) / (Real(1) + std::sqrt(td_n2 + Real(1e-4)));
        Real bu_step = Real(0.50) / (Real(1) + std::sqrt(bu_n2 + Real(1e-4)));
        for (int b = 0; b < NB_hi; b++) {
          bool do_el = (val_on > Real(0) && block_elig[l + 1][b] != 0);
          bool do_td = (block_active_prev[l + 1][b] != 0) || do_el;
          bool do_bu = (block_active[l + 1][b] != 0) || do_el;
          if (!do_td && !do_bu) continue;
          block_used[l + 1][b] = 1;
          int k0 = b * block_size, k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
          for (int k = k0; k < k1; k++) {
            size_t row = (size_t)k * D_lo;
            const Real *ef = E_f[l] + row, *es = E_s[l] + row;
            if (do_td) {
              Real hpk = h_prev[l + 1][k], *wt = W_td[l] + row, *mt = M_td[l] + row;
              for (int i = 0; i < D_lo; i++) {
                if (hpk <= Real(0) && (!do_el || (sd8_abs(ef[i]) + sd8_abs(es[i]) <= Real(0)))) continue;
                Real dw, dm; dna.eval_synapse(hpk, ep_lo[i], xp_lo[i], wt[i], mt[i], rl, valence, ef[i], es[i], dw, dm);
                wt[i] = sd8_clamp(wt[i] + td_step * dw, Real(-3.5), Real(3.5));
                mt[i] = sd8_clamp(mt[i] + Real(0.15) * dm, Real(0), Real(0.96));
              }
            }
            if (do_bu) {
              Real hk = h[l + 1][k], *wb = W_bu[l] + row, *mb = M_bu[l] + row;
              for (int i = 0; i < D_lo; i++) {
                if (hk <= Real(0) && (!do_el || (sd8_abs(ef[i]) + sd8_abs(es[i]) <= Real(0)))) continue;
                Real dw, dm; dna.eval_synapse(hk, ep_lo[i] * inv_ep, xp_lo[i] * inv_ep, wb[i], mb[i], rl, valence, ef[i], es[i], dw, dm);
                wb[i] = sd8_clamp(wb[i] + bu_step * dw, Real(-3.5), Real(3.5));
                mb[i] = sd8_clamp(mb[i] + Real(0.15) * dm, Real(0), Real(0.96));
              }
            }
          }
        }
      }
      int top = n_layers - 1, D_top = dims[top], NB_top = n_blocks[top];
      Real v_n2 = Real(0);
      for (int b = 0; b < NB_top; b++) if (block_active_prev[top][b]) {
        int k0 = b * block_size, k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
        for (int k = k0; k < k1; k++) v_n2 += h_prev[top][k] * h_prev[top][k];
      }
      Real v_step = Real(0.50) / (Real(1) + std::sqrt(v_n2 + Real(1e-4)));
      Real v_err = valence - v_hat_prev;
      for (int b = 0; b < NB_top; b++) {
        bool do_el = (val_on > Real(0) && block_elig[top][b] != 0);
        if (!block_active_prev[top][b] && !do_el) continue;
        block_used[top][b] = 1;
        int k0 = b * block_size, k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
        for (int k = k0; k < k1; k++) {
          Real hpk = h_prev[top][k], ef = E_val_f[k], es = E_val_s[k];
          if (hpk <= Real(0) && (!do_el || (sd8_abs(ef) + sd8_abs(es) <= Real(0)))) continue;
          Real dw, dm; dna.eval_synapse(hpk, v_err, v_hat_prev, W_val[k], M_val[k], layer_res[top], valence, ef, es, dw, dm);
          W_val[k] = sd8_clamp(W_val[k] + v_step * dw, Real(-4), Real(4));
          M_val[k] = sd8_clamp(M_val[k] + Real(0.15) * dm, Real(0), Real(0.96));
        }
      }
    }

    // Identical symmetric EMA eligibility trace update (100% DNA-learned dec_f, dec_s in (0, 1))
    for (int l = 0; l + 1 < n_layers; l++) {
      int D_lo = dims[l], D_hi = dims[l + 1], NB_hi = n_blocks[l + 1];
      const Real *src_lo = (l == 0) ? x0_bu : h[l];
      for (int b = 0; b < NB_hi; b++) {
        if (!block_active[l + 1][b] && !block_elig[l + 1][b]) continue;
        int k0 = b * block_size, k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
        uint8_t has_e = 0;
        for (int k = k0; k < k1; k++) {
          Real hk = h[l + 1][k], df = edec_f_buf[l + 1][k], ds = edec_s_buf[l + 1][k];
          size_t row = (size_t)k * D_lo; Real *ef = E_f[l] + row, *es = E_s[l] + row;
          for (int i = 0; i < D_lo; i++) {
            Real co = hk * src_lo[i];
            ef[i] = sd8_clamp(df * ef[i] + (Real(1) - df) * co, Real(-2), Real(2));
            es[i] = sd8_clamp(ds * es[i] + (Real(1) - ds) * co, Real(-2), Real(2));
            if (sd8_abs(ef[i]) + sd8_abs(es[i]) > Real(0)) has_e = 1;
          }
          if (l + 2 == n_layers) {
            E_val_f[k] = sd8_clamp(df * E_val_f[k] + (Real(1) - df) * hk, Real(-2), Real(2));
            E_val_s[k] = sd8_clamp(ds * E_val_s[k] + (Real(1) - ds) * hk, Real(-2), Real(2));
            if (sd8_abs(E_val_f[k]) + sd8_abs(E_val_s[k]) > Real(0)) has_e = 1;
          }
        }
        block_elig[l + 1][b] = has_e;
      }
    }

#if SD8_PURE_2CELL
    g_motor = sd8_relu_tanh(top_lgate_sum / Real(dims[n_layers - 1]));
#else
    Real x0h_n2 = Real(0); for (int i = 0; i < D0; i++) x0h_n2 += x_hat[0][i] * x_hat[0][i];
    g_motor = dna.eval_gate(last_r0, std::sqrt(x0h_n2 / Real(D0) + Real(1e-8)),
                            std::sqrt(top_norm2 / Real(dims[n_layers - 1]) + Real(1e-8)),
                            std::sqrt(top_delta2 / (top_norm2 + Real(1e-6))), v_hat);
#endif
    Real out_max = Real(0);
    for (int i = 0; i < D0; i++) {
      Real yi = g_motor * x_hat[0][i];
      if (x0_out != nullptr) x0_out[i] = yi;
      Real ay = sd8_abs(yi); if (ay > out_max) out_max = ay;
    }
    if (g_motor == Real(0) && out_max > max_u_silent) max_u_silent = out_max;
    ticks++;
    return last_r0;
  }

  SD8_HD size_t used_snapshot_bytes() const {
    size_t sz = sizeof(SnapshotHeaderV8);
    for (int l = 1; l < n_layers; l++) sz += (size_t)n_blocks[l];
    for (int l = 0; l + 1 < n_layers; l++) {
      int D_lo = dims[l], D_hi = dims[l + 1], NB_hi = n_blocks[l + 1];
      for (int b = 0; b < NB_hi; b++) {
        if (!block_used[l + 1][b]) continue;
        int k0 = b * block_size, k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
        sz += (size_t)(k1 - k0) * ((size_t)D_lo * 4 + 1) * sizeof(Real);
      }
    }
    int top = n_layers - 1, D_top = dims[top], NB_top = n_blocks[top];
    for (int b = 0; b < NB_top; b++) {
      if (!block_used[top][b]) continue;
      int k0 = b * block_size, k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
      sz += (size_t)(k1 - k0) * 2 * sizeof(Real);
    }
    return sz;
  }

  SD8_HD size_t export_used_snapshot(uint8_t *dst, size_t cap) const {
    if (used_snapshot_bytes() > cap) return 0;
    uint8_t *p = dst;
    SnapshotHeaderV8 hdr{0x53443831u, 81u, (uint32_t)n_layers, (uint32_t)block_size, {}};
    for (int l = 0; l < n_layers; l++) hdr.dims[l] = (uint32_t)dims[l];
    std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
    for (int l = 1; l < n_layers; l++) { std::memcpy(p, block_used[l], (size_t)n_blocks[l]); p += n_blocks[l]; }
    for (int l = 0; l + 1 < n_layers; l++) {
      int D_lo = dims[l], D_hi = dims[l + 1], NB_hi = n_blocks[l + 1];
      for (int b = 0; b < NB_hi; b++) {
        if (!block_used[l + 1][b]) continue;
        int k0 = b * block_size, k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
        size_t wb = (size_t)(k1 - k0) * (size_t)D_lo * sizeof(Real), rb = (size_t)(k1 - k0) * sizeof(Real);
        std::memcpy(p, W_bu[l] + (size_t)k0 * D_lo, wb); p += wb;
        std::memcpy(p, M_bu[l] + (size_t)k0 * D_lo, wb); p += wb;
        std::memcpy(p, W_td[l] + (size_t)k0 * D_lo, wb); p += wb;
        std::memcpy(p, M_td[l] + (size_t)k0 * D_lo, wb); p += wb;
        std::memcpy(p, rate[l + 1] + k0, rb); p += rb;
      }
    }
    int top = n_layers - 1, D_top = dims[top], NB_top = n_blocks[top];
    for (int b = 0; b < NB_top; b++) {
      if (!block_used[top][b]) continue;
      int k0 = b * block_size, k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
      size_t vb = (size_t)(k1 - k0) * sizeof(Real);
      std::memcpy(p, W_val + k0, vb); p += vb; std::memcpy(p, M_val + k0, vb); p += vb;
    }
    return (size_t)(p - dst);
  }

  SD8_HD bool import_used_snapshot(const uint8_t *src, size_t len) {
    if (len < sizeof(SnapshotHeaderV8)) return false;
    SnapshotHeaderV8 hdr{}; std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != 0x53443831u || hdr.version != 81u || (int)hdr.n_layers != n_layers || (int)hdr.block_size != block_size) return false;
    for (int l = 0; l < n_layers; l++) if ((int)hdr.dims[l] != dims[l]) return false;
    // Clear ALL synaptic & transient state first so unused blocks never retain body-seed noise
    for (int l = 0; l < n_layers; l++) {
      std::memset(u[l], 0, (size_t)dims[l] * 15 * sizeof(Real));
      std::memset(block_active[l], 0, (size_t)n_blocks[l] * 4);
      layer_res[l] = Real(0);
    }
    for (int l = 0; l + 1 < n_layers; l++) {
      size_t n_w = (size_t)dims[l + 1] * (size_t)dims[l];
      std::memset(W_bu[l], 0, n_w * 6 * sizeof(Real));
    }
    std::memset(W_val, 0, (size_t)dims[n_layers - 1] * 4 * sizeof(Real));
    const uint8_t *p = src + sizeof(hdr);
    for (int l = 1; l < n_layers; l++) { std::memcpy(block_used[l], p, (size_t)n_blocks[l]); p += n_blocks[l]; }
    for (int l = 0; l + 1 < n_layers; l++) {
      int D_lo = dims[l], D_hi = dims[l + 1], NB_hi = n_blocks[l + 1];
      for (int b = 0; b < NB_hi; b++) {
        if (!block_used[l + 1][b]) continue;
        int k0 = b * block_size, k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
        size_t wb = (size_t)(k1 - k0) * (size_t)D_lo * sizeof(Real), rb = (size_t)(k1 - k0) * sizeof(Real);
        std::memcpy(W_bu[l] + (size_t)k0 * D_lo, p, wb); p += wb;
        std::memcpy(M_bu[l] + (size_t)k0 * D_lo, p, wb); p += wb;
        std::memcpy(W_td[l] + (size_t)k0 * D_lo, p, wb); p += wb;
        std::memcpy(M_td[l] + (size_t)k0 * D_lo, p, wb); p += wb;
        std::memcpy(rate[l + 1] + k0, p, rb); p += rb;
      }
    }
    int top = n_layers - 1, D_top = dims[top], NB_top = n_blocks[top];
    for (int b = 0; b < NB_top; b++) {
      if (!block_used[top][b]) continue;
      int k0 = b * block_size, k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
      size_t vb = (size_t)(k1 - k0) * sizeof(Real);
      std::memcpy(W_val + k0, p, vb); p += vb; std::memcpy(M_val + k0, p, vb); p += vb;
    }
    project_topdown(h, block_active, x_hat);
    v_hat = predict_valence(h[n_layers - 1], block_active[n_layers - 1]);
    v_hat_prev = v_hat;
    g_motor = Real(0);
    last_r0 = Real(1);
    return true;
  }
};

} // namespace streamdna8
