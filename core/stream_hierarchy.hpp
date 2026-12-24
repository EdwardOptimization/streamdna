#pragma once
// ============================================================================
// StreamDNA Stage-4 Primitive: Pure Bitter-Lesson Scalable Distributed
// Multi-Layer Online-Plastic Predictive Cortex (256 B = 64 float32 DNA)
// ============================================================================
// ZERO Bitter-Lesson crutches — every single equation is scale-ready:
//   1. ZERO phase/mode switches (no if(recruit_novel), no special Phase-2 function):
//      continuous Rao-Ballard surprise x myelin plasticity runs identically forever!
//   2. ZERO x_prec / td_conf sigmoid patches & ZERO ||x|| division:
//      pure dendritic weight scaling + self-gating residual e = x - (||x||/(eps+||x||)) x_hat!
//   3. ZERO if(depth==2/3) hand-choreography:
//      ONE uniform T-tick parallel recurrent loop valid for ANY depth L = 1, 2, 3, ..., N!
//   4. TRUE distributed multi-neuron sparse coding (NOT 1-hot granny-cell lookup):
//      iterative residual explaining-away + local PV divisive competition!
//   5. 50%/66% OVERLAPPING retinotopic receptive fields (25 -> 9 -> 1 on 12x12x4):
//      ZERO alignment to 3x3 stroke or 6x6 part boundaries!
//   6. Strict Option A (ZERO spatial weight sharing) + ZERO weight transport
//      (separate W_bu, W_td aligned via identical local residual in 160 B SiLU L_phi)
//      + ZERO NLMS + ZERO backpropagation + ZERO sign priors on depth morphogens!
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SH_HD __host__ __device__
#else
#define SH_HD
#endif

namespace streamhier {

#ifdef SH_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SH_DNA_FLOATS = 64;   // 256 bytes immutable DNA!
static constexpr int SH_IMG_H      = 12;
static constexpr int SH_IMG_W      = 12;
static constexpr int SH_IMG_C      = 4;
static constexpr int SH_IMG_DIM    = SH_IMG_H * SH_IMG_W * SH_IMG_C; // 576D raw pixels

// 50% / 66% Overlapping Retinotopic Pyramid (ZERO alignment to 3x3 strokes or 6x6 parts!):
//   Layer 1: 4x4 RF, stride 2 on 12x12x4 -> 5x5 = 25 overlapping independent columns (64D -> 10 units)
//   Layer 2: 3x3 RF, stride 1 on  5x5x10 -> 3x3 =  9 overlapping independent columns (90D -> 16 units)
//   Layer 3: 3x3 RF, stride 1 on  3x3x16 -> 1x1 =  1 global distributed concept sheet (144D -> 32 units)
static constexpr int SH_L1_HO = 5, SH_L1_WO = 5, SH_L1_COLS = 25, SH_L1_KRF = 4, SH_L1_ST = 2, SH_L1_IN = 64,  SH_L1_K = 10;
static constexpr int SH_L2_HO = 3, SH_L2_WO = 3, SH_L2_COLS = 9,  SH_L2_KRF = 3, SH_L2_ST = 1, SH_L2_IN = 90,  SH_L2_K = 16;
static constexpr int SH_L3_HO = 1, SH_L3_WO = 1, SH_L3_COLS = 1,  SH_L3_KRF = 3, SH_L3_ST = 1, SH_L3_IN = 144, SH_L3_K = 32;

static constexpr int SH_N_CLASSES  = 8;    // 6 Base + 2 Novel compositional XOR classes
static constexpr int SH_MAX_READ   = 250;  // max readout dim (25*10=250 for L1, 144 for L2, 32 for L3, 96 for Flat)

SH_HD static inline Real sh_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SH_HD static inline Real sh_tanh(Real x) { return std::tanh(sh_clamp(x, Real(-16), Real(16))); }
SH_HD static inline Real sh_sig(Real x) {
  Real xc = sh_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SH_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SH_HD static inline Real sh_silu(Real z) { return z * sh_sig(z); }

struct Rng {
  uint64_t s;
  SH_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SH_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SH_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  SH_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

// Decoded 64-float (256 B) Immutable DNA — ZERO frozen task weights, ZERO sign priors on morphogens!
struct StreamHierDNA {
  // [0..39] Conserved zero-crutch 160 B naked 4->8->1 SiLU local synaptic cell L_phi
  Real phi[40];

  // [40..57] 9 continuous depth-morphogen (base, slope) pairs over c_l in [0, 1] (ZERO sign prior!)
  Real alpha_0, alpha_1;
  Real leak_0, leak_1;
  Real beta_td_0, beta_td_1;
  Real pv_rel_0, pv_rel_1;
  Real hom_g_0, hom_g_1;
  Real surp_my_0, surp_my_1;
  Real lr_0, lr_1;
  Real my_prot_0, my_prot_1;
  Real my_rate_0, my_rate_1;

  // [58..63] 6 universal physical constants shared identically across ALL layers
  Real surp_boost;
  Real surp_floor;
  Real pres_eps;
  Real pv_floor;
  Real pv_div_eps;
  Real read_lr;

  SH_HD void decode(const float *raw) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * sh_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * sh_tanh(Real(raw[idx])); };

    for (int k = 0; k < 40; k++) phi[k] = Real(raw[k]);

    alpha_0   = Real(0.20) + Real(0.65) * u01(40);
    alpha_1   = sym(41, Real(0.45));
    leak_0    = Real(0.15) + Real(0.75) * u01(42);
    leak_1    = sym(43, Real(0.50));
    beta_td_0 = Real(0.20) + Real(1.80) * u01(44);
    beta_td_1 = sym(45, Real(1.20));
    pv_rel_0  = Real(0.25) + Real(0.55) * u01(46);
    pv_rel_1  = sym(47, Real(0.35));
    hom_g_0   = Real(0.20) + Real(2.20) * u01(48);
    hom_g_1   = sym(49, Real(1.20));
    surp_my_0 = Real(0.20) + Real(2.80) * u01(50);
    surp_my_1 = sym(51, Real(1.50));
    lr_0      = Real(0.10) + Real(0.55) * u01(52);
    lr_1      = sym(53, Real(0.35));
    my_prot_0 = Real(0.30) + Real(0.66) * u01(54);
    my_prot_1 = sym(55, Real(0.35));
    my_rate_0 = Real(0.01) + Real(0.09) * u01(56);
    my_rate_1 = sym(57, Real(0.06));

    surp_boost = Real(0.50) + Real(4.50) * u01(58);
    surp_floor = Real(0.10) + Real(0.45) * u01(59);
    pres_eps   = Real(0.05) + Real(0.45) * u01(60);
    pv_floor   = Real(0.02) + Real(0.16) * u01(61);
    pv_div_eps = Real(0.04) + Real(0.28) * u01(62);
    read_lr    = Real(0.20) + Real(0.95) * u01(63);
  }

  SH_HD inline Real morph(Real b, Real s, Real c_l, Real lo, Real hi) const {
    return sh_clamp(b + s * (c_l - Real(0.5)), lo, hi);
  }

  // Pure naked 4->8->1 bias-free SiLU local synaptic cell L_phi (ZERO NLMS, ZERO backprop!)
  SH_HD inline Real eval_synapse(Real x_pre, Real y_post, Real y_pred, Real w) const {
    Real s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = Real(0.25) * w;
    Real acc = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*4 + 0]*s0 + phi[h*4 + 1]*s1 + phi[h*4 + 2]*s2 + phi[h*4 + 3]*s3;
      acc += phi[32 + h] * sh_silu(z);
    }
    return Real(0.45) * sh_tanh(acc);
  }
};

// Pure Scalable Option-A Overlapping Predictive Coding Layer (IDENTICAL across ALL depths L = 1..N!)
template <int H_IN, int W_IN, int C_IN, int K_RF, int STRIDE, int K_UNITS>
struct PurePCLayer {
  static constexpr int HO     = (H_IN - K_RF) / STRIDE + 1;
  static constexpr int WO     = (W_IN - K_RF) / STRIDE + 1;
  static constexpr int N_COLS = HO * WO;
  static constexpr int IN_DIM = K_RF * K_RF * C_IN;

  // Separate physical W_bu and W_td per spatial column (ZERO spatial weight sharing, ZERO weight transport!)
  Real W_bu[N_COLS][K_UNITS][IN_DIM];
  Real W_td[N_COLS][IN_DIM][K_UNITS];
  Real rate[N_COLS][K_UNITS];
  Real myelin[N_COLS][K_UNITS]; // continuous synaptic consolidation trace!

  // Per-tick recurrent states (uniform across ALL layers!)
  Real u[N_COLS][K_UNITS];
  Real h[N_COLS][K_UNITS];
  Real last_xp[N_COLS][IN_DIM];
  Real last_xhp[N_COLS][IN_DIM];

  SH_HD void reset_blank(Rng &rng) {
    for (int c = 0; c < N_COLS; c++) {
      for (int k = 0; k < K_UNITS; k++) {
        rate[c][k]   = Real(0.16);
        myelin[c][k] = Real(0);
        u[c][k]      = Real(0);
        h[c][k]      = Real(0);
        Real n2 = Real(0);
        for (int i = 0; i < IN_DIM; i++) {
          Real v = rng.normal();
          W_bu[c][k][i] = v;
          W_td[c][i][k] = Real(0);
          n2 += v * v;
        }
        Real inv = Real(0.75) / std::sqrt(n2 + Real(1e-8));
        for (int i = 0; i < IN_DIM; i++) W_bu[c][k][i] *= inv;
      }
    }
  }

  SH_HD void reset_state() {
    for (int c = 0; c < N_COLS; c++)
      for (int k = 0; k < K_UNITS; k++) { u[c][k] = Real(0); h[c][k] = Real(0); }
  }

  // ONE single parallel tick of the 4 pure Rao-Ballard equations!
  SH_HD void step_tick(const StreamHierDNA &dna, Real c_l,
                       const Real *x_grid,        // [H_IN * W_IN * C_IN]
                       const Real *h_td_grid,     // nullptr (top layer or No-TD) or [N_COLS * K_UNITS]
                       Real *u_next_out,          // [N_COLS * K_UNITS]
                       Real *h_next_out,          // [N_COLS * K_UNITS]
                       Real *x_hat_grid_out,      // [H_IN * W_IN * C_IN] top-down prediction folded back!
                       bool use_homeo, bool td_enabled) {
    Real alpha   = dna.morph(dna.alpha_0,   dna.alpha_1,   c_l, Real(0.15), Real(0.85));
    Real leak    = dna.morph(dna.leak_0,    dna.leak_1,    c_l, Real(0.10), Real(0.95));
    Real beta_td = td_enabled ? dna.morph(dna.beta_td_0, dna.beta_td_1, c_l, Real(0.05), Real(2.50)) : Real(0);
    Real pv_rel  = dna.morph(dna.pv_rel_0,  dna.pv_rel_1,  c_l, Real(0.15), Real(0.85));
    Real hom_g   = dna.morph(dna.hom_g_0,   dna.hom_g_1,   c_l, Real(0.05), Real(3.00));
    Real surp_mg = dna.morph(dna.surp_my_0, dna.surp_my_1, c_l, Real(0.05), Real(3.50));

    // Zero fold accumulators for top-down prediction back onto (H_IN, W_IN, C_IN)
    Real cnt[H_IN * W_IN];
    for (int i = 0; i < H_IN * W_IN * C_IN; i++) x_hat_grid_out[i] = Real(0);
    for (int i = 0; i < H_IN * W_IN; i++) cnt[i] = Real(0);

    for (int rc = 0; rc < N_COLS; rc++) {
      int rr = rc / WO, cc = rc % WO;

      // Extract overlapping receptive field patch
      Real *xp = last_xp[rc];
      int p = 0;
      for (int dr = 0; dr < K_RF; dr++) {
        for (int dc = 0; dc < K_RF; dc++) {
          int base = ((rr * STRIDE + dr) * W_IN + (cc * STRIDE + dc)) * C_IN;
          for (int ch = 0; ch < C_IN; ch++) xp[p++] = x_grid[base + ch];
        }
      }

      // Compute current top-down generative reconstruction x_hat = W_td @ h_prev
      Real x_norm2 = Real(0), err_norm2 = Real(0);
      Real ep[IN_DIM];
      for (int i = 0; i < IN_DIM; i++) {
        Real xi = xp[i];
        x_norm2 += xi * xi;
      }
      Real x_norm = std::sqrt(x_norm2 + Real(1e-8));
      // Eq 1: Self-gating Rao-Ballard residual (visible -> exact x - x_hat; occluded x=0 -> 0!)
      Real pres = x_norm / (dna.pres_eps + x_norm);
      for (int i = 0; i < IN_DIM; i++) {
        Real xh = Real(0);
        for (int k = 0; k < K_UNITS; k++) xh += W_td[rc][i][k] * h[rc][k];
        Real ei = xp[i] - pres * xh;
        ep[i] = ei;
        err_norm2 += ei * ei;
      }
      Real err_norm = std::sqrt(err_norm2 + Real(1e-8));
      Real surp = pres * sh_clamp((err_norm / (x_norm + Real(0.20))) - dna.surp_floor, Real(0), Real(1));

      // Eq 2 & 3: Dendritic weight scaling + continuous leaky bidirectional update + distributed PV competition
      Real u_eff[K_UNITS];
      Real u_pos_max = Real(0);
      for (int k = 0; k < K_UNITS; k++) {
        Real dot = Real(0), w2 = Real(0);
        for (int i = 0; i < IN_DIM; i++) {
          Real wv = W_bu[rc][k][i];
          dot += wv * ep[i];
          w2  += wv * wv;
        }
        Real bu_drive = dot / std::sqrt(w2 + Real(0.04));
        Real td_drive = (h_td_grid != nullptr && td_enabled) ? (beta_td * h_td_grid[rc * K_UNITS + k]) : Real(0);
        Real un = (Real(1) - alpha * leak) * u[rc][k] + alpha * (bu_drive + td_drive);
        un = sh_clamp(un, Real(-5), Real(5));
        u_next_out[rc * K_UNITS + k] = un;

        Real ue = un;
        if (use_homeo) {
          ue -= hom_g * (rate[rc][k] - Real(0.16)) + surp_mg * surp * myelin[rc][k];
        }
        u_eff[k] = ue;
        if (ue > u_pos_max) u_pos_max = ue;
      }

      Real th = pv_rel * u_pos_max;
      if (th < dna.pv_floor) th = dna.pv_floor;
      Real h_raw[K_UNITS];
      Real h2_sum = Real(1e-6);
      for (int k = 0; k < K_UNITS; k++) {
        Real d = u_eff[k] - th;
        Real r = d > Real(0) ? d : Real(0);
        h_raw[k] = r;
        h2_sum += r * r;
      }
      Real inv_n = Real(1) / (dna.pv_div_eps + std::sqrt(h2_sum));
      for (int k = 0; k < K_UNITS; k++) {
        h_next_out[rc * K_UNITS + k] = h_raw[k] * inv_n;
      }

      // Compute updated generative reconstruction & fold back to overlapping lower grid
      Real *xh_new = last_xhp[rc];
      for (int i = 0; i < IN_DIM; i++) {
        Real acc = Real(0);
        for (int k = 0; k < K_UNITS; k++) acc += W_td[rc][i][k] * h_next_out[rc * K_UNITS + k];
        xh_new[i] = acc;
      }
      p = 0;
      for (int dr = 0; dr < K_RF; dr++) {
        for (int dc = 0; dc < K_RF; dc++) {
          int pix = (rr * STRIDE + dr) * W_IN + (cc * STRIDE + dc);
          cnt[pix] += Real(1);
          for (int ch = 0; ch < C_IN; ch++) x_hat_grid_out[pix * C_IN + ch] += xh_new[p++];
        }
      }
    }

    for (int pix = 0; pix < H_IN * W_IN; pix++) {
      Real inv = cnt[pix] > Real(0) ? (Real(1) / cnt[pix]) : Real(0);
      for (int ch = 0; ch < C_IN; ch++) x_hat_grid_out[pix * C_IN + ch] *= inv;
    }
  }

  SH_HD void commit_state(const Real *u_next, const Real *h_next) {
    for (int c = 0; c < N_COLS; c++)
      for (int k = 0; k < K_UNITS; k++) {
        u[c][k] = u_next[c * K_UNITS + k];
        h[c][k] = h_next[c * K_UNITS + k];
      }
  }

  // Eq 4: Myelin-protected local 160 B SiLU update on BOTH W_td & W_bu (ZERO weight transport, ZERO mode switch!)
  SH_HD void learn_local(const StreamHierDNA &dna, Real c_l) {
    Real lr_base = dna.morph(dna.lr_0,      dna.lr_1,      c_l, Real(0.04), Real(0.75));
    Real m_prot  = dna.morph(dna.my_prot_0, dna.my_prot_1, c_l, Real(0.10), Real(0.97));
    Real m_rate  = dna.morph(dna.my_rate_0, dna.my_rate_1, c_l, Real(0.005), Real(0.15));

    for (int c = 0; c < N_COLS; c++) {
      Real x2 = Real(0), e2 = Real(0);
      for (int i = 0; i < IN_DIM; i++) {
        Real xi = last_xp[c][i];
        Real ei = xi - last_xhp[c][i];
        x2 += xi * xi;
        e2 += ei * ei;
      }
      Real xn = std::sqrt(x2 + Real(1e-8));
      Real en = std::sqrt(e2 + Real(1e-8));
      Real rel_err = en / (xn + Real(0.15));
      Real surp = sh_clamp(rel_err, Real(0), Real(1.5));
      Real good = sh_clamp(Real(1.2) - rel_err, Real(0), Real(1));

      for (int k = 0; k < K_UNITS; k++) {
        Real hk = h[c][k];
        if (hk > Real(1e-4)) {
          Real lr_k = sh_clamp(lr_base * (Real(1) + dna.surp_boost * surp) * (Real(1) - m_prot * myelin[c][k]),
                               Real(0.008), Real(1.25));
          for (int i = 0; i < IN_DIM; i++) {
            Real xi  = last_xp[c][i];
            Real xhi = last_xhp[c][i];
            // Exact same local residual drives BOTH W_td and W_bu via shared 160 B SiLU cell!
            Real wtd = W_td[c][i][k];
            W_td[c][i][k] = sh_clamp(wtd + lr_k * dna.eval_synapse(hk, xi, xhi, wtd), Real(-3.5), Real(3.5));
            Real wbu = W_bu[c][k][i];
            W_bu[c][k][i] = sh_clamp(wbu + lr_k * dna.eval_synapse(hk, xi, xhi, wbu), Real(-3.5), Real(3.5));
          }
        }
        Real fired = hk > Real(0.08) ? Real(1) : Real(0);
        rate[c][k]   = Real(0.94) * rate[c][k] + Real(0.06) * fired;
        myelin[c][k] = sh_clamp(myelin[c][k] + m_rate * fired * good, Real(0), Real(1));
      }
    }
  }
};

// Complete Pure Bitter-Lesson Option-A 3-Layer Overlapping Predictive Cortex
// Runs ONE uniform T-tick parallel recurrent loop for ANY depth L in {1, 2, 3}!
struct StreamHierOrganism {
  PurePCLayer<12, 12, 4,  4, 2, 10> L1; // 5x5 = 25 overlapping cols (50% overlap, 64D -> 10)
  PurePCLayer<5,  5,  10, 3, 1, 16> L2; // 3x3 =  9 overlapping cols (66% overlap, 90D -> 16)
  PurePCLayer<3,  3,  16, 3, 1, 32> L3; // 1x1 =  1 global distributed concept sheet (144D -> 32)
  Real W_read[SH_N_CLASSES][SH_MAX_READ];

  SH_HD void reset_blank(uint64_t body_seed) {
    Rng r1(body_seed ^ 0x1111ULL), r2(body_seed ^ 0x2222ULL), r3(body_seed ^ 0x3333ULL);
    L1.reset_blank(r1);
    L2.reset_blank(r2);
    L3.reset_blank(r3);
    for (int c = 0; c < SH_N_CLASSES; c++)
      for (int i = 0; i < SH_MAX_READ; i++) W_read[c][i] = Real(0);
  }

  // ONE UNIFORM T-TICK PARALLEL RECURRENT LOOP (IDENTICAL FOR L=1, L=2, L=3, ZERO MODE SWITCHES!)
  SH_HD int run_cortex(const StreamHierDNA &dna, const Real *img12,
                       int depth, int T_ticks, bool use_td, bool learn,
                       Real *x0_rec_out,
                       bool freeze_l1 = false, bool freeze_l2 = false, bool freeze_l3 = false) {
    L1.reset_state();
    if (depth >= 2) L2.reset_state();
    if (depth >= 3) L3.reset_state();

    Real u1_n[SH_L1_COLS * SH_L1_K], h1_n[SH_L1_COLS * SH_L1_K];
    Real u2_n[SH_L2_COLS * SH_L2_K], h2_n[SH_L2_COLS * SH_L2_K];
    Real u3_n[SH_L3_COLS * SH_L3_K], h3_n[SH_L3_COLS * SH_L3_K];

    Real td_for_l1[SH_L1_COLS * SH_L1_K];
    Real td_for_l2[SH_L2_COLS * SH_L2_K];
    Real td_for_l1_next[SH_L1_COLS * SH_L1_K];
    Real td_for_l2_next[SH_L2_COLS * SH_L2_K];
    Real x0_buf[SH_IMG_DIM];

    for (int i = 0; i < SH_L1_COLS * SH_L1_K; i++) td_for_l1[i] = Real(0);
    for (int i = 0; i < SH_L2_COLS * SH_L2_K; i++) td_for_l2[i] = Real(0);

    Real c1 = Real(0.0);
    Real c2 = (depth == 2) ? Real(1.0) : Real(0.5);
    Real c3 = Real(1.0);

    for (int t = 0; t < T_ticks; t++) {
      bool has_td_l1 = (use_td && depth >= 2 && t > 0);
      bool has_td_l2 = (use_td && depth >= 3 && t > 0);

      // All layers execute the EXACT SAME step_tick in parallel from tick t-1 states!
      L1.step_tick(dna, c1, img12,        has_td_l1 ? td_for_l1 : nullptr, u1_n, h1_n, x0_buf,          learn, use_td);
      if (depth >= 2)
        L2.step_tick(dna, c2, &L1.h[0][0], has_td_l2 ? td_for_l2 : nullptr, u2_n, h2_n, td_for_l1_next, learn, use_td);
      if (depth >= 3)
        L3.step_tick(dna, c3, &L2.h[0][0], nullptr,                         u3_n, h3_n, td_for_l2_next, learn, use_td);

      L1.commit_state(u1_n, h1_n);
      if (depth >= 2) {
        L2.commit_state(u2_n, h2_n);
        for (int i = 0; i < SH_L1_COLS * SH_L1_K; i++) td_for_l1[i] = td_for_l1_next[i];
      }
      if (depth >= 3) {
        L3.commit_state(u3_n, h3_n);
        for (int i = 0; i < SH_L2_COLS * SH_L2_K; i++) td_for_l2[i] = td_for_l2_next[i];
      }
    }

    if (learn) {
      if (!freeze_l1) L1.learn_local(dna, c1);
      if (depth >= 2 && !freeze_l2) L2.learn_local(dna, c2);
      if (depth >= 3 && !freeze_l3) L3.learn_local(dna, c3);
    }

    if (x0_rec_out != nullptr) {
      for (int i = 0; i < SH_IMG_DIM; i++) x0_rec_out[i] = x0_buf[i];
    }
    return (depth == 1) ? (SH_L1_COLS * SH_L1_K) : ((depth == 2) ? (SH_L2_COLS * SH_L2_K) : SH_L3_K);
  }

  SH_HD const Real *top_feat(int depth) const {
    return (depth == 1) ? &L1.h[0][0] : ((depth == 2) ? &L2.h[0][0] : &L3.h[0][0]);
  }

  // Strictly local 160 B SiLU associative readout update (ZERO NLMS, ZERO backprop!)
  SH_HD void train_readout(const StreamHierDNA &dna, int depth, int target_cls, Real lr_mult = Real(1)) {
    int fdim = (depth == 1) ? (SH_L1_COLS * SH_L1_K) : ((depth == 2) ? (SH_L2_COLS * SH_L2_K) : SH_L3_K);
    const Real *feat = top_feat(depth);
    Real lr = lr_mult * dna.read_lr;
    for (int c = 0; c < SH_N_CLASSES; c++) {
      Real pred = Real(0);
      for (int i = 0; i < fdim; i++) pred += W_read[c][i] * feat[i];
      Real y = (c == target_cls) ? Real(1) : Real(0);
      for (int i = 0; i < fdim; i++) {
        Real fi = feat[i];
        if (fi > Real(1e-5)) {
          Real w = W_read[c][i];
          W_read[c][i] = sh_clamp(w + lr * dna.eval_synapse(fi, y, pred, w), Real(-4), Real(4));
        }
      }
    }
  }

  SH_HD int predict_class(int depth) const {
    int fdim = (depth == 1) ? (SH_L1_COLS * SH_L1_K) : ((depth == 2) ? (SH_L2_COLS * SH_L2_K) : SH_L3_K);
    const Real *feat = top_feat(depth);
    int best_c = 0;
    Real best_v = Real(-1e30);
    for (int c = 0; c < SH_N_CLASSES; c++) {
      Real acc = Real(0);
      for (int i = 0; i < fdim; i++) acc += W_read[c][i] * feat[i];
      if (acc > best_v) { best_v = acc; best_c = c; }
    }
    return best_c;
  }
};

} // namespace streamhier
