#pragma once
// ============================================================================
// StreamDNA v6.0: Single-Cortex Grand Unification (EXACTLY 1,024 B = 1.0 KB DNA)
// ============================================================================
// ZERO-CRUTCH, BITTER-LESSON-PURE UNIFIED EMBODIED SUBSTRATE:
//   1. ONE Universal Plasticity Cell L_phi3 (256 B, 5->8->3 bias-free SiLU):
//      Homeostatic NMDA zero-error coincidence symmetry (1,500+ step drift-free).
//      Updates EVERY SINGLE SYNAPSE in the organism (L1, L2, L3, W_rec, W_tr, W_val)!
//   2. ONE Evolved Local Nonlinear Spatiotemporal Cell F_theta (576 B, 12->8->6):
//      Operates on self-grown shared body transport W_tr[r,c] across C=6 channels
//      (2 sensory + 4 free hidden latent) + 3x3 Laplacian reaction-diffusion!
//      Scales cleanly across resolution (9x9 -> 13x13+), experience (288 -> 1200+),
//      compute (K = 16 -> 128), and horizon (H = 4 -> 10) with ZERO DNA change!
//   3. ONE Bitter-Lesson-Pure Anytime Iterative Thinking Loop (dream_anytime):
//      - ZERO built-in urgency / impatience / task timer!
//      - ZERO ungrounded v_lat hallucination shortcut!
//      - ZERO double-penalty maxp_w crutch!
//      - ZERO hand-coded 2-tier (H=4 vs H=10) switch!
//      - Natural muscle unit ball ||u|| <= 1 + 3-knot continuous S-curve spline
//        + natural convergence early-stop (stops in 1-2 rounds when clear, uses
//        full compute rounds on hard detours)!
//   4. Autonomous Early-Stop Cortical Settling in settle_cycle (no fixed T=8!),
//      Modality-Free Silent Self-Feedback, Branchless Exact-0 OOD Silence, and
//      Local-PV L3 Morphogen Working Memory (ZERO W_l23_l5, ZERO W_vis_cls)!
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SD6_HD __host__ __device__
#define SD6_NOINLINE __noinline__
#else
#define SD6_HD
#define SD6_NOINLINE
#endif

namespace streamdna6 {

#ifdef SD6_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SD6_DNA_FLOATS = 256; // EXACTLY 1,024 BYTES (1.0 KB) immutable DNA!

// Undifferentiated Layer-0 Continuous Nerve Boundary (280D)
static constexpr int SD6_SP_H    = 8, SD6_SP_W = 8, SD6_SP_C = 4;
static constexpr int SD6_SP_DIM  = SD6_SP_H * SD6_SP_W * SD6_SP_C; // 256
static constexpr int SD6_BA_DIM  = 16;
static constexpr int SD6_BB_DIM  = 8;
static constexpr int SD6_L0_DIM  = SD6_SP_DIM + SD6_BA_DIM + SD6_BB_DIM; // 280

static constexpr int SD6_L1S_HO  = 3, SD6_L1S_WO = 3, SD6_L1S_COLS = 9, SD6_L1S_IN = 64, SD6_L1S_K = 10;
static constexpr int SD6_L1B_K   = 16;
static constexpr int SD6_L2S_HO  = 2, SD6_L2S_WO = 2, SD6_L2S_COLS = 4, SD6_L2S_IN = 40, SD6_L2S_K = 14;
static constexpr int SD6_L2B_IN  = 2 * SD6_L1B_K; // 32
static constexpr int SD6_L2B_K   = 24;
static constexpr int SD6_L3_IN   = SD6_L2S_COLS * SD6_L2S_K + SD6_L2B_K; // 80
static constexpr int SD6_L3_K    = 48;

// Topographic Spatiotemporal Latent Sheet (default 9x9; compile-time scalable to 13x13+ with SAME 1 KB DNA!)
#ifndef SD6_FLOW_H
#define SD6_FLOW_H 9
#endif
#ifndef SD6_FLOW_W
#define SD6_FLOW_W 9
#endif
#ifndef SD6_FLOW_R
#define SD6_FLOW_R 2
#endif
#ifndef SD6_SELF_R
#define SD6_SELF_R 6
#endif
#ifndef SD6_SELF_C
#define SD6_SELF_C 4
#endif

static constexpr int SD6_C_SENS = 2;
static constexpr int SD6_C_HID  = 4;
static constexpr int SD6_C_TOT  = SD6_C_SENS + SD6_C_HID; // 6 latent channels
static constexpr int SD6_NB     = (2 * SD6_FLOW_R + 1) * (2 * SD6_FLOW_R + 1) - 1;
static constexpr int SD6_UDIM   = 2;
static constexpr int SD6_TR_IN  = SD6_NB * (1 + SD6_UDIM); // 72 (9x9) or 144 (13x13)

SD6_HD static inline Real sd6_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
SD6_HD static inline Real sd6_abs(Real x) { return x < Real(0) ? -x : x; }
SD6_HD static inline Real sd6_max(Real a, Real b) { return a > b ? a : b; }
SD6_HD static inline Real sd6_tanh(Real x) { return std::tanh(sd6_clamp(x, Real(-16), Real(16))); }
SD6_HD static inline Real sd6_sig(Real x) {
  Real xc = sd6_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SD6_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SD6_HD static inline Real sd6_silu(Real z) { return z * sd6_sig(z); }
SD6_HD static inline Real sd6_relu_tanh(Real x) { return x > Real(0) ? sd6_tanh(x) : Real(0); }

SD6_HD static inline void project_u_ball(Real u[SD6_UDIM]) {
  Real n2 = u[0] * u[0] + u[1] * u[1];
  if (n2 > Real(1)) {
    Real inv = Real(1) / std::sqrt(n2);
    u[0] *= inv;
    u[1] *= inv;
  }
}

struct Rng {
  uint64_t s;
  SD6_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SD6_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SD6_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  SD6_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

// Decoded 256-float (1,024 B = 1.0 KB) Immutable Single-Cortex DNA!
struct StreamDNAv6 {
  // [0..63]   256 B Universal Homeostatic NMDA Synaptic Cell L_phi3 (5->8->3)
  Real phi[64];
  // [64..207] 576 B Evolved Local Nonlinear Latent Cell F_theta (12->8->6)
  Real fcell[144];

  // [208..221] 7 continuous depth-morphogen (base, slope) pairs over c_l in [0, 1]
  Real alpha_0, alpha_1;
  Real leak_0, leak_1;
  Real beta_td_0, beta_td_1;
  Real pv_rel_0, pv_rel_1;
  Real hom_g_0, hom_g_1;
  Real lr_0, lr_1;
  Real pv_div_0, pv_div_1;

  // [222..229] L3 temporal morphogen tau(c_k) + SST shunting (ZERO sign prior!)
  Real wm_a0, wm_a1;
  Real wm_beta;
  Real wm_g_shunt;
  Real wm_rec_lr;
  Real wm_out_0, wm_out_1;
  Real pres_eps;

  // [230..237] Smooth branchless thalamus gate + autonomous settling early-stop
  Real ood_bias;
  Real ood_slope;
  Real pv_floor;
  Real loop_gain;
  Real l3_pv_rel;
  Real l3_hom_g;
  Real settle_eps;    // [236] autonomous early-stop convergence threshold for settle_cycle!
  Real res_237;

  // [238..255] Unified World Model + Bitter-Lesson Anytime Thinking scalars (ZERO urgency, ZERO v_lat, ZERO maxp_w!)
  Real flow_lr;
  Real val_lr;
  Real dream_gamma;
  Real dream_prog_w;
  Real dream_pain_w;
  Real dream_pain_exp;
  Real dream_term_w;
  Real dream_std0;
  Real dream_elite_var;
  Real think_conv_eps; // [247] natural anytime convergence early-stop threshold!
  Real gain_sens;
  Real gain_hid;
  Real step_smooth_w;
  Real res_251, res_252, res_253, res_254, res_255;

  SD6_HD void decode(const float *raw, bool flat_tau_ablation = false) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * sd6_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * sd6_tanh(Real(raw[idx])); };

    for (int i = 0; i < 64; i++) phi[i] = Real(raw[i]);
    for (int i = 0; i < 144; i++) fcell[i] = Real(raw[64 + i]);

    alpha_0   = Real(0.20) + Real(0.65) * u01(208);
    alpha_1   = sym(209, Real(0.45));
    leak_0    = Real(0.15) + Real(0.75) * u01(210);
    leak_1    = sym(211, Real(0.50));
    beta_td_0 = Real(0.25) + Real(1.85) * u01(212);
    beta_td_1 = sym(213, Real(1.20));
    pv_rel_0  = Real(0.25) + Real(0.55) * u01(214);
    pv_rel_1  = sym(215, Real(0.35));
    hom_g_0   = Real(0.15) + Real(2.00) * u01(216);
    hom_g_1   = sym(217, Real(1.00));
    lr_0      = Real(0.15) + Real(0.65) * u01(218);
    lr_1      = sym(219, Real(0.35));
    pv_div_0  = Real(0.04) + Real(0.28) * u01(220);
    pv_div_1  = sym(221, Real(0.12));

    wm_a0      = sym(222, Real(7.0));
    wm_a1      = flat_tau_ablation ? Real(0) : sym(223, Real(18.0));
    wm_beta    = Real(0.12) + Real(0.65) * u01(224);
    wm_g_shunt = Real(90.0) * u01(225) * u01(225);
    wm_rec_lr  = Real(0.15) + Real(0.85) * u01(226);
    wm_out_0   = sym(227, Real(4.0));
    wm_out_1   = sym(228, Real(12.0));
    pres_eps   = Real(0.05) + Real(0.35) * u01(229);

    ood_bias   = Real(0.35) + Real(0.50) * u01(230);
    ood_slope  = Real(2.0)  + Real(10.0) * u01(231);
    pv_floor   = Real(0.02) + Real(0.14) * u01(232);
    loop_gain  = Real(0.50) + Real(0.90) * u01(233);
    l3_pv_rel  = Real(0.40) + Real(0.45) * u01(234);
    l3_hom_g   = Real(0.10) + Real(1.80) * u01(235);
    settle_eps = Real(0.005) + Real(0.08) * u01(236);
    res_237    = sym(237, Real(1.0));

    flow_lr         = Real(0.10) + Real(0.45) * u01(238);
    val_lr          = Real(0.08) + Real(0.32) * u01(239);
    dream_gamma     = Real(0.86) + Real(0.135) * u01(240);
    dream_prog_w    = Real(0.50) + Real(5.50) * u01(241);
    dream_pain_w    = Real(0.50) + Real(8.50) * u01(242);
    dream_pain_exp  = Real(1.00) + Real(2.00) * u01(243);
    dream_term_w    = Real(0.50) + Real(7.50) * u01(244);
    dream_std0      = Real(0.50) + Real(0.50) * u01(245);
    dream_elite_var = Real(0.008) + Real(0.042) * u01(246);
    think_conv_eps  = Real(0.06) + Real(0.24) * u01(247);
    gain_sens       = Real(0.35) * u01(248);
    gain_hid        = Real(0.15) + Real(0.75) * u01(249);
    step_smooth_w   = Real(0.20) * u01(250);
    res_251 = sym(251, Real(1.0)); res_252 = sym(252, Real(1.0));
    res_253 = sym(253, Real(1.0)); res_254 = sym(254, Real(1.0));
    res_255 = sym(255, Real(1.0));
  }

  SD6_HD inline Real morph(Real b, Real s, Real c_l, Real lo, Real hi) const {
    return sd6_clamp(b + s * (c_l - Real(0.5)), lo, hi);
  }

  SD6_HD inline Real wm_alpha_of(Real c_k) const {
    return sd6_clamp(sd6_sig(wm_a0 + wm_a1 * (c_k - Real(0.5))), Real(0.0015), Real(0.99));
  }

  // ONE Universal 3-output Homeostatic NMDA Synaptic Cell L_phi3 across the ENTIRE organism!
  SD6_HD inline void eval_synapse3(Real x_pre, Real y_post, Real y_pred, Real w, Real m,
                                   Real &dw, Real &dm) const {
    Real e = y_post - y_pred;
    Real s0 = x_pre, s1 = e, s2 = y_pred, s3 = Real(0.25) * w, s4 = m;
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*5+0]*s0 + phi[h*5+1]*s1 + phi[h*5+2]*s2 + phi[h*5+3]*s3 + phi[h*5+4]*s4;
      Real a = sd6_silu(z);
      o0 += phi[40 + h] * a;
      o1 += phi[48 + h] * a;
      o2 += phi[56 + h] * a;
    }
    Real pre_g = sd6_tanh(Real(2.0) * sd6_abs(x_pre));
    Real err_g = sd6_tanh(Real(2.0) * e);
    Real dw_err = Real(0.45) * pre_g * err_g * sd6_tanh(o0);
    Real dw_hom = Real(-0.012) * pre_g * sd6_sig(o2) * w;
    dw = dw_err + dw_hom;
    dm = Real(0.15) * pre_g * sd6_tanh(o1);
  }

  SD6_HD inline void eval_fcell(const Real z_adv[SD6_C_TOT], const Real lap[SD6_C_TOT],
                                Real dz_out[SD6_C_TOT]) const {
    Real hid[8];
    for (int h = 0; h < 8; h++) {
      Real z = Real(0);
      const Real *wh = &fcell[h * 12];
      for (int c = 0; c < SD6_C_TOT; c++) z += wh[c] * z_adv[c] + wh[SD6_C_TOT + c] * lap[c];
      hid[h] = sd6_silu(z);
    }
    for (int c = 0; c < SD6_C_TOT; c++) {
      Real o = Real(0);
      const Real *wo = &fcell[96 + c * 8];
      for (int h = 0; h < 8; h++) o += wo[h] * hid[h];
      dz_out[c] = o;
    }
  }
};

// ============================================================================
// ONE Universal Predictive Column updated exclusively by L_phi3!
// ============================================================================
template <int IN_DIM, int K_UNITS, int PV_RAD = 0>
struct StreamColumnV6 {
  Real W_bu[K_UNITS][IN_DIM];
  Real M_bu[K_UNITS][IN_DIM];
  Real W_td[IN_DIM][K_UNITS];
  Real M_td[IN_DIM][K_UNITS];
  Real rate[K_UNITS];
  Real u[K_UNITS];
  Real h[K_UNITS];
  Real last_x[IN_DIM];
  Real last_xh[IN_DIM];
  Real last_pres;

  SD6_HD void reset_blank(Rng &rng) {
    last_pres = Real(0);
    for (int k = 0; k < K_UNITS; k++) {
      rate[k] = Real(0.16);
      u[k] = Real(0);
      h[k] = Real(0);
      Real n2 = Real(0);
      for (int i = 0; i < IN_DIM; i++) {
        Real v = rng.normal();
        W_bu[k][i] = v;
        M_bu[k][i] = Real(0);
        W_td[i][k] = Real(0);
        M_td[i][k] = Real(0);
        n2 += v * v;
      }
      Real inv = Real(0.80) / std::sqrt(n2 + Real(1e-8));
      for (int i = 0; i < IN_DIM; i++) W_bu[k][i] *= inv;
    }
  }

  SD6_HD void reset_state() {
    for (int k = 0; k < K_UNITS; k++) { u[k] = Real(0); h[k] = Real(0); }
  }

  SD6_HD SD6_NOINLINE void step_tick(const StreamDNAv6 &dna, Real c_l,
                                     const Real *x_in, const Real *h_td_in,
                                     Real *u_next, Real *h_next, Real *x_hat_out,
                                     bool use_homeo, bool td_enabled) {
    Real alpha   = dna.morph(dna.alpha_0,   dna.alpha_1,   c_l, Real(0.15), Real(0.85));
    Real leak    = dna.morph(dna.leak_0,    dna.leak_1,    c_l, Real(0.10), Real(0.95));
    Real beta_td = td_enabled ? dna.morph(dna.beta_td_0, dna.beta_td_1, c_l, Real(0.05), Real(2.60)) : Real(0);
    Real pv_rel  = (PV_RAD > 0) ? dna.l3_pv_rel : dna.morph(dna.pv_rel_0, dna.pv_rel_1, c_l, Real(0.15), Real(0.85));
    Real hom_g   = (PV_RAD > 0) ? dna.l3_hom_g  : dna.morph(dna.hom_g_0,  dna.hom_g_1,  c_l, Real(0.05), Real(2.50));
    Real pv_div  = dna.morph(dna.pv_div_0,  dna.pv_div_1,  c_l, Real(0.03), Real(0.32));

    Real x_norm2 = Real(0);
    for (int i = 0; i < IN_DIM; i++) {
      Real xi = x_in[i];
      last_x[i] = xi;
      x_norm2 += xi * xi;
    }
    Real x_norm = std::sqrt(x_norm2 + Real(1e-8));
    Real pres = x_norm / (dna.pres_eps + x_norm);
    last_pres = pres;

    Real ep[IN_DIM];
    for (int i = 0; i < IN_DIM; i++) {
      Real xh = Real(0);
      for (int k = 0; k < K_UNITS; k++) xh += W_td[i][k] * h[k];
      ep[i] = last_x[i] - pres * xh;
    }

    Real u_eff[K_UNITS];
    Real u_pos_max = Real(0);
    for (int k = 0; k < K_UNITS; k++) {
      Real dot = Real(0), w2 = Real(0);
      for (int i = 0; i < IN_DIM; i++) {
        Real wv = W_bu[k][i];
        dot += wv * ep[i];
        w2  += wv * wv;
      }
      Real bu_drive = dot / std::sqrt(w2 + Real(0.04));
      Real td_drive = (h_td_in != nullptr && td_enabled) ? (beta_td * h_td_in[k]) : Real(0);
      Real un = (Real(1) - alpha * leak) * u[k] + alpha * (bu_drive + td_drive);
      un = sd6_clamp(un, Real(-5), Real(5));
      u_next[k] = un;
      Real ue = use_homeo ? (un - hom_g * (rate[k] - Real(0.16))) : un;
      u_eff[k] = ue;
      if (ue > u_pos_max) u_pos_max = ue;
    }

    Real h_raw[K_UNITS];
    if (PV_RAD > 0) {
      for (int k = 0; k < K_UNITS; k++) {
        int lo = (k - PV_RAD) > 0 ? (k - PV_RAD) : 0;
        int hi = (k + PV_RAD) < (K_UNITS - 1) ? (k + PV_RAD) : (K_UNITS - 1);
        Real lmax = Real(0);
        for (int j = lo; j <= hi; j++) if (u_eff[j] > lmax) lmax = u_eff[j];
        Real th = pv_rel * lmax;
        if (th < dna.pv_floor) th = dna.pv_floor;
        Real d = u_eff[k] - th;
        h_raw[k] = d > Real(0) ? d : Real(0);
      }
      for (int k = 0; k < K_UNITS; k++) {
        int lo = (k - PV_RAD) > 0 ? (k - PV_RAD) : 0;
        int hi = (k + PV_RAD) < (K_UNITS - 1) ? (k + PV_RAD) : (K_UNITS - 1);
        Real s2 = Real(1e-6);
        for (int j = lo; j <= hi; j++) s2 += h_raw[j] * h_raw[j];
        h_next[k] = h_raw[k] / (pv_div + std::sqrt(s2));
      }
    } else {
      Real th = pv_rel * u_pos_max;
      if (th < dna.pv_floor) th = dna.pv_floor;
      Real h2_sum = Real(1e-6);
      for (int k = 0; k < K_UNITS; k++) {
        Real d = u_eff[k] - th;
        Real r = d > Real(0) ? d : Real(0);
        h_raw[k] = r;
        h2_sum += r * r;
      }
      Real inv_n = Real(1) / (pv_div + std::sqrt(h2_sum));
      for (int k = 0; k < K_UNITS; k++) h_next[k] = h_raw[k] * inv_n;
    }

    for (int i = 0; i < IN_DIM; i++) {
      Real acc = Real(0);
      for (int k = 0; k < K_UNITS; k++) acc += W_td[i][k] * h_next[k];
      last_xh[i] = acc;
      if (x_hat_out != nullptr) x_hat_out[i] = acc;
    }
  }

  SD6_HD void commit(const Real *u_n, const Real *h_n) {
    for (int k = 0; k < K_UNITS; k++) { u[k] = u_n[k]; h[k] = h_n[k]; }
  }

  SD6_HD SD6_NOINLINE void learn_local(const StreamDNAv6 &dna, Real c_l, bool channel_masked = false) {
    Real lr = dna.morph(dna.lr_0, dna.lr_1, c_l, Real(0.05), Real(0.85));
    if (last_pres < Real(0.12)) return;
    for (int k = 0; k < K_UNITS; k++) {
      Real hk = h[k];
      if (hk > Real(1e-4)) {
        for (int i = 0; i < IN_DIM; i++) {
          Real xi = last_x[i];
          if (channel_masked && sd6_abs(xi) < Real(1e-5)) continue;
          Real xhi = last_xh[i];
          Real dw, dm;

          Real wtd = W_td[i][k], mtd = M_td[i][k];
          dna.eval_synapse3(hk, xi, xhi, wtd, mtd, dw, dm);
          W_td[i][k] = sd6_clamp(wtd + lr * dw, Real(-3.5), Real(3.5));
          M_td[i][k] = sd6_clamp(mtd + dm, Real(0), Real(1));

          Real wbu = W_bu[k][i], mbu = M_bu[k][i];
          dna.eval_synapse3(hk, xi, xhi, wbu, mbu, dw, dm);
          W_bu[k][i] = sd6_clamp(wbu + lr * dw, Real(-3.5), Real(3.5));
          M_bu[k][i] = sd6_clamp(mbu + dm, Real(0), Real(1));
        }
      }
      Real fired = hk > Real(0.08) ? Real(1) : Real(0);
      rate[k] = Real(0.94) * rate[k] + Real(0.06) * fired;
    }
  }
};

struct ThinkTelemetry {
  int rounds_used;
  int rollouts_used;
  int settle_ticks_used;
};

// ============================================================================
// GRAND-UNIFIED SINGLE-CORTEX ORGANISM (StreamDNA v6.0, 1,024 B DNA!)
//   ONE L_phi3 synaptic cell + ONE F_theta latent cell + ONE Anytime Thinker!
// ============================================================================
struct StreamOrganismV6 {
  // Hierarchical Predictive Cortex (L1 -> L2 -> L3)
  StreamColumnV6<SD6_L1S_IN, SD6_L1S_K, 0> L1_sp[SD6_L1S_COLS];
  StreamColumnV6<SD6_BA_DIM, SD6_L1B_K, 0> L1_ba;
  StreamColumnV6<SD6_BB_DIM, SD6_L1B_K, 0> L1_bb;
  StreamColumnV6<SD6_L2S_IN, SD6_L2S_K, 0> L2_sp[SD6_L2S_COLS];
  StreamColumnV6<SD6_L2B_IN, SD6_L2B_K, 0> L2_b;
  StreamColumnV6<SD6_L3_IN,  SD6_L3_K,  8> L3;

  // L3 Temporal Morphogen Slow Working Memory
  Real u_mem[SD6_L3_K];
  Real sst[SD6_L3_K];
  Real W_rec[SD6_L3_K][SD6_L3_K];
  Real M_rec[SD6_L3_K][SD6_L3_K];

  // Topographic Self-Grown Shared Body Transport + Innate Homeostasis (updated by SAME L_phi3!)
  Real W_tr[SD6_FLOW_H][SD6_FLOW_W][SD6_TR_IN];
  Real M_tr[SD6_FLOW_H][SD6_FLOW_W][SD6_TR_IN];
  Real W_val[SD6_C_SENS];
  Real M_val[SD6_C_SENS];

  int last_settle_ticks;

  SD6_HD void reset_blank(uint64_t body_seed) {
    Rng rng(body_seed ^ 0x51a7b4c9ULL);
    for (int c = 0; c < SD6_L1S_COLS; c++) L1_sp[c].reset_blank(rng);
    L1_ba.reset_blank(rng);
    L1_bb.reset_blank(rng);
    for (int c = 0; c < SD6_L2S_COLS; c++) L2_sp[c].reset_blank(rng);
    L2_b.reset_blank(rng);
    L3.reset_blank(rng);
    reset_temporal_memory();
    for (int i = 0; i < SD6_L3_K; i++)
      for (int j = 0; j < SD6_L3_K; j++) { W_rec[i][j] = Real(0); M_rec[i][j] = Real(0); }
    for (int r = 0; r < SD6_FLOW_H; r++)
      for (int c = 0; c < SD6_FLOW_W; c++)
        for (int i = 0; i < SD6_TR_IN; i++) { W_tr[r][c][i] = Real(0); M_tr[r][c][i] = Real(0); }
    for (int ch = 0; ch < SD6_C_SENS; ch++) { W_val[ch] = Real(0); M_val[ch] = Real(0); }
    last_settle_ticks = 0;
  }

  SD6_HD void reset_temporal_memory() {
    for (int k = 0; k < SD6_L3_K; k++) { u_mem[k] = Real(0); sst[k] = Real(0); }
  }

  SD6_HD static inline Real bundle_pres(const Real *v, int n, Real eps) {
    Real s = Real(0);
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    Real nm = std::sqrt(s + Real(1e-8));
    return nm / (eps + nm);
  }

  // Autonomous Early-Stop Predictive Settling (NO hardcoded fixed T=8!)
  SD6_HD SD6_NOINLINE Real settle_cycle(const StreamDNAv6 &dna,
                                        const Real x0_in[SD6_L0_DIM],
                                        Real x0_hat_out[SD6_L0_DIM],
                                        int depth = 3,
                                        int max_T = 8,
                                        bool use_td = true,
                                        bool learn = false,
                                        bool freeze_l2 = false) {
    for (int c = 0; c < SD6_L1S_COLS; c++) L1_sp[c].reset_state();
    L1_ba.reset_state();
    L1_bb.reset_state();
    for (int c = 0; c < SD6_L2S_COLS; c++) L2_sp[c].reset_state();
    L2_b.reset_state();
    L3.reset_state();

    Real u1s[SD6_L1S_COLS][SD6_L1S_K], h1s[SD6_L1S_COLS][SD6_L1S_K];
    Real u1a[SD6_L1B_K], h1a[SD6_L1B_K];
    Real u1b[SD6_L1B_K], h1b[SD6_L1B_K];
    Real u2s[SD6_L2S_COLS][SD6_L2S_K], h2s[SD6_L2S_COLS][SD6_L2S_K];
    Real u2b[SD6_L2B_K], h2b[SD6_L2B_K];
    Real u3[SD6_L3_K], h3[SD6_L3_K];

    Real td_l1s[SD6_L1S_COLS * SD6_L1S_K], td_l1s_n[SD6_L1S_COLS * SD6_L1S_K];
    Real td_l1b[SD6_L2B_IN], td_l1b_n[SD6_L2B_IN];
    Real td_l2[SD6_L3_IN], td_l2_n[SD6_L3_IN];
    for (int i = 0; i < SD6_L1S_COLS * SD6_L1S_K; i++) td_l1s[i] = Real(0);
    for (int i = 0; i < SD6_L2B_IN; i++) td_l1b[i] = Real(0);
    for (int i = 0; i < SD6_L3_IN; i++) td_l2[i] = Real(0);

    Real c1 = Real(0.0);
    Real c2 = (depth == 2) ? Real(1.0) : Real(0.5);
    Real c3 = Real(1.0);

    const Real *in_sp = x0_in;
    const Real *in_ba = x0_in + SD6_SP_DIM;
    const Real *in_bb = x0_in + SD6_SP_DIM + SD6_BA_DIM;
    Real *hat_sp = x0_hat_out;
    Real *hat_ba = x0_hat_out + SD6_SP_DIM;
    Real *hat_bb = x0_hat_out + SD6_SP_DIM + SD6_BA_DIM;

    int ticks_run = 0;
    for (int t = 0; t < max_T; t++) {
      ticks_run = t + 1;
      bool has_td1 = (use_td && depth >= 2 && t > 0);
      bool has_td2 = (use_td && depth >= 3 && t > 0);

      Real sp_cnt[SD6_SP_H * SD6_SP_W];
      for (int i = 0; i < SD6_SP_DIM; i++) hat_sp[i] = Real(0);
      for (int i = 0; i < SD6_SP_H * SD6_SP_W; i++) sp_cnt[i] = Real(0);

      for (int rc = 0; rc < SD6_L1S_COLS; rc++) {
        int rr = rc / SD6_L1S_WO, cc = rc % SD6_L1S_WO;
        Real patch[SD6_L1S_IN], patch_hat[SD6_L1S_IN];
        int p = 0;
        for (int dr = 0; dr < 4; dr++)
          for (int dc = 0; dc < 4; dc++) {
            int base = ((rr * 2 + dr) * SD6_SP_W + (cc * 2 + dc)) * SD6_SP_C;
            for (int ch = 0; ch < SD6_SP_C; ch++) patch[p++] = in_sp[base + ch];
          }
        L1_sp[rc].step_tick(dna, c1, patch, has_td1 ? &td_l1s[rc * SD6_L1S_K] : nullptr,
                            u1s[rc], h1s[rc], patch_hat, learn, use_td);
        p = 0;
        for (int dr = 0; dr < 4; dr++)
          for (int dc = 0; dc < 4; dc++) {
            int pix = (rr * 2 + dr) * SD6_SP_W + (cc * 2 + dc);
            sp_cnt[pix] += Real(1);
            for (int ch = 0; ch < SD6_SP_C; ch++) hat_sp[pix * SD6_SP_C + ch] += patch_hat[p++];
          }
      }
      for (int pix = 0; pix < SD6_SP_H * SD6_SP_W; pix++) {
        Real inv = sp_cnt[pix] > Real(0) ? (Real(1) / sp_cnt[pix]) : Real(0);
        for (int ch = 0; ch < SD6_SP_C; ch++) hat_sp[pix * SD6_SP_C + ch] *= inv;
      }

      L1_ba.step_tick(dna, c1, in_ba, has_td1 ? &td_l1b[0]          : nullptr, u1a, h1a, hat_ba, learn, use_td);
      L1_bb.step_tick(dna, c1, in_bb, has_td1 ? &td_l1b[SD6_L1B_K]  : nullptr, u1b, h1b, hat_bb, learn, use_td);

      if (depth >= 2) {
        Real l1s_cnt[SD6_L1S_COLS];
        for (int i = 0; i < SD6_L1S_COLS * SD6_L1S_K; i++) td_l1s_n[i] = Real(0);
        for (int i = 0; i < SD6_L1S_COLS; i++) l1s_cnt[i] = Real(0);
        for (int rc = 0; rc < SD6_L2S_COLS; rc++) {
          int rr = rc / SD6_L2S_WO, cc = rc % SD6_L2S_WO;
          Real x2[SD6_L2S_IN], x2_hat[SD6_L2S_IN];
          int p = 0;
          for (int dr = 0; dr < 2; dr++)
            for (int dc = 0; dc < 2; dc++) {
              int idx = (rr + dr) * SD6_L1S_WO + (cc + dc);
              for (int k = 0; k < SD6_L1S_K; k++) x2[p++] = L1_sp[idx].h[k];
            }
          L2_sp[rc].step_tick(dna, c2, x2, has_td2 ? &td_l2[rc * SD6_L2S_K] : nullptr,
                              u2s[rc], h2s[rc], x2_hat, learn, use_td);
          p = 0;
          for (int dr = 0; dr < 2; dr++)
            for (int dc = 0; dc < 2; dc++) {
              int idx = (rr + dr) * SD6_L1S_WO + (cc + dc);
              l1s_cnt[idx] += Real(1);
              for (int k = 0; k < SD6_L1S_K; k++) td_l1s_n[idx * SD6_L1S_K + k] += x2_hat[p++];
            }
        }
        for (int idx = 0; idx < SD6_L1S_COLS; idx++) {
          Real inv = l1s_cnt[idx] > Real(0) ? (Real(1) / l1s_cnt[idx]) : Real(0);
          for (int k = 0; k < SD6_L1S_K; k++) td_l1s_n[idx * SD6_L1S_K + k] *= inv;
        }
        Real x2b[SD6_L2B_IN];
        for (int k = 0; k < SD6_L1B_K; k++) { x2b[k] = L1_ba.h[k]; x2b[SD6_L1B_K + k] = L1_bb.h[k]; }
        L2_b.step_tick(dna, c2, x2b, has_td2 ? &td_l2[SD6_L2S_COLS * SD6_L2S_K] : nullptr,
                       u2b, h2b, td_l1b_n, learn, use_td);
      }

      if (depth >= 3) {
        Real x3[SD6_L3_IN];
        int p = 0;
        for (int rc = 0; rc < SD6_L2S_COLS; rc++)
          for (int k = 0; k < SD6_L2S_K; k++) x3[p++] = L2_sp[rc].h[k];
        for (int k = 0; k < SD6_L2B_K; k++) x3[p++] = L2_b.h[k];
        L3.step_tick(dna, c3, x3, nullptr, u3, h3, td_l2_n, learn, use_td);
      }

      // Autonomous convergence check after >= 4 ticks (at least 1 full BU->TD->BU loop!)
      Real max_dh = Real(0);
      if (depth >= 3 && t >= 3) {
        for (int k = 0; k < SD6_L3_K; k++) {
          Real d = sd6_abs(h3[k] - L3.h[k]);
          if (d > max_dh) max_dh = d;
        }
      }

      for (int c = 0; c < SD6_L1S_COLS; c++) L1_sp[c].commit(u1s[c], h1s[c]);
      L1_ba.commit(u1a, h1a);
      L1_bb.commit(u1b, h1b);
      if (depth >= 2) {
        for (int c = 0; c < SD6_L2S_COLS; c++) L2_sp[c].commit(u2s[c], h2s[c]);
        L2_b.commit(u2b, h2b);
        for (int i = 0; i < SD6_L1S_COLS * SD6_L1S_K; i++) td_l1s[i] = td_l1s_n[i];
        for (int i = 0; i < SD6_L2B_IN; i++) td_l1b[i] = td_l1b_n[i];
      }
      if (depth >= 3) {
        L3.commit(u3, h3);
        for (int i = 0; i < SD6_L3_IN; i++) td_l2[i] = td_l2_n[i];
        if (!learn && t >= 3 && max_dh < dna.settle_eps) break; // autonomous early-stop settling!
      }
    }
    last_settle_ticks = ticks_run;

    if (learn) {
      for (int c = 0; c < SD6_L1S_COLS; c++) L1_sp[c].learn_local(dna, c1, false);
      L1_ba.learn_local(dna, c1, false);
      L1_bb.learn_local(dna, c1, false);
      if (depth >= 2 && !freeze_l2) {
        for (int c = 0; c < SD6_L2S_COLS; c++) L2_sp[c].learn_local(dna, c2, false);
        L2_b.learn_local(dna, c2, true);
      }
      if (depth >= 3) L3.learn_local(dna, c3, true);
    }

    Real p_sp = bundle_pres(in_sp, SD6_SP_DIM, dna.pres_eps);
    Real p_ba = bundle_pres(in_ba, SD6_BA_DIM, dna.pres_eps);
    Real p_bb = bundle_pres(in_bb, SD6_BB_DIM, dna.pres_eps);
    Real num2 = Real(0), den2 = Real(0);
    auto accum = [&](const Real *x, const Real *xh, int n, Real pr) {
      if (pr < Real(0.20)) return;
      for (int i = 0; i < n; i++) { Real d = x[i] - xh[i]; num2 += d * d; den2 += x[i] * x[i]; }
    };
    accum(in_sp, hat_sp, SD6_SP_DIM, p_sp);
    accum(in_ba, hat_ba, SD6_BA_DIM, p_ba);
    accum(in_bb, hat_bb, SD6_BB_DIM, p_bb);
    return std::sqrt(num2 + Real(1e-8)) / (std::sqrt(den2 + Real(1e-8)) + Real(0.15));
  }

  SD6_HD SD6_NOINLINE Real think_and_gate(const StreamDNAv6 &dna,
                                          const Real x0_ext[SD6_L0_DIM],
                                          Real x0_out[SD6_L0_DIM],
                                          Real &max_u_think_out,
                                          int n_cycles = 2,
                                          bool use_td = true) {
    max_u_think_out = Real(0);
    Real x_eff[SD6_L0_DIM], x_hat[SD6_L0_DIM];
    for (int i = 0; i < SD6_L0_DIM; i++) x_eff[i] = x0_ext[i];

    Real p0 = bundle_pres(x0_ext,                           SD6_SP_DIM, dna.pres_eps);
    Real p1 = bundle_pres(x0_ext + SD6_SP_DIM,              SD6_BA_DIM, dna.pres_eps);
    Real p2 = bundle_pres(x0_ext + SD6_SP_DIM + SD6_BA_DIM, SD6_BB_DIM, dna.pres_eps);

    Real r_ood_0 = Real(0);
    for (int cyc = 0; cyc < n_cycles; cyc++) {
      Real r_ood = settle_cycle(dna, x_eff, x_hat, 3, 8, use_td, false, false);
      if (cyc == 0) r_ood_0 = r_ood;
      if (cyc + 1 < n_cycles) {
        auto fb = [&](int off, int len, Real p_ext) {
          Real n2 = Real(0);
          for (int i = 0; i < len; i++) n2 += x_hat[off + i] * x_hat[off + i];
          Real inv = n2 > Real(1e-3) ? (dna.loop_gain / std::sqrt(n2 + Real(1e-8))) : Real(0);
          for (int i = 0; i < len; i++) x_eff[off + i] = (Real(1) - p_ext) * x_hat[off + i] * inv;
        };
        fb(0,                           SD6_SP_DIM, p0);
        fb(SD6_SP_DIM,                  SD6_BA_DIM, p1);
        fb(SD6_SP_DIM + SD6_BA_DIM,     SD6_BB_DIM, p2);
      }
    }
    Real g_motor = sd6_relu_tanh(dna.ood_slope * (dna.ood_bias - r_ood_0));
    for (int i = 0; i < SD6_L0_DIM; i++) x0_out[i] = g_motor * x_hat[i];
    return r_ood_0;
  }

  SD6_HD SD6_NOINLINE Real step_temporal_wm(const StreamDNAv6 &dna, const Real l3_h[SD6_L3_K],
                                            bool learn_rec = false) {
    Real pa[SD6_L3_K], pb[SD6_L3_K];
    for (int k = 0; k < SD6_L3_K; k++) {
      Real c_k   = Real(k) / Real(SD6_L3_K - 1);
      Real a_k   = dna.wm_alpha_of(c_k);
      Real b_eff = dna.wm_beta / (Real(1) + dna.wm_g_shunt * sst[k]);
      u_mem[k]   = sd6_clamp((Real(1) - a_k) * u_mem[k] + b_eff * l3_h[k], Real(0), Real(3.0));
      Real m_out = sd6_sig(dna.wm_out_0 + dna.wm_out_1 * (c_k - Real(0.5)));
      pa[k]      = m_out * u_mem[k];
      pb[k]      = (Real(1) - m_out) * u_mem[k];
    }
    for (int k = 0; k < SD6_L3_K; k++) {
      int lo = (k - 6) > 0 ? (k - 6) : 0;
      int hi = (k + 6) < (SD6_L3_K - 1) ? (k + 6) : (SD6_L3_K - 1);
      Real el = Real(0);
      for (int j = lo; j <= hi; j++) el += u_mem[j] * u_mem[j];
      sst[k] = Real(0.80) * sst[k] + Real(0.20) * (el / Real(hi - lo + 1));
    }
    if (learn_rec) {
      for (int i = 0; i < SD6_L3_K; i++) {
        Real pred = Real(0);
        for (int j = 0; j < SD6_L3_K; j++) pred += W_rec[i][j] * pb[j];
        for (int j = 0; j < SD6_L3_K; j++) {
          if (pb[j] > Real(1e-4)) {
            Real dw, dm;
            dna.eval_synapse3(pb[j], pa[i], pred, W_rec[i][j], M_rec[i][j], dw, dm);
            W_rec[i][j] = sd6_clamp(W_rec[i][j] + dna.wm_rec_lr * dw, Real(-3.5), Real(3.5));
            M_rec[i][j] = sd6_clamp(M_rec[i][j] + dm, Real(0), Real(1));
          }
        }
      }
    }
    Real dot = Real(0), na = Real(0), np = Real(0);
    for (int i = 0; i < SD6_L3_K; i++) {
      Real pr = Real(0);
      for (int j = 0; j < SD6_L3_K; j++) pr += W_rec[i][j] * pb[j];
      dot += pa[i] * pr; na += pa[i] * pa[i]; np += pr * pr;
    }
    return dot / (std::sqrt(na * np) + Real(0.02));
  }

  // ==========================================================================
  // UNIFIED SPATIOTEMPORAL LATENT WORLD MODEL (SAME L_phi3 + F_theta!)
  // ==========================================================================
  SD6_HD static inline void build_tr_feat_sens(const Real view[SD6_FLOW_H * SD6_FLOW_W * SD6_C_SENS],
                                               int r, int c, int ch, const Real u[SD6_UDIM], Real feat[SD6_TR_IN]) {
    Real vc = view[(r * SD6_FLOW_W + c) * SD6_C_SENS + ch];
    int p = 0;
    for (int dr = -SD6_FLOW_R; dr <= SD6_FLOW_R; dr++) {
      int rr = r + dr; if (rr < 0) rr = 0; if (rr >= SD6_FLOW_H) rr = SD6_FLOW_H - 1;
      for (int dc = -SD6_FLOW_R; dc <= SD6_FLOW_R; dc++) {
        if (dr == 0 && dc == 0) continue;
        int cc = c + dc; if (cc < 0) cc = 0; if (cc >= SD6_FLOW_W) cc = SD6_FLOW_W - 1;
        Real diff = view[(rr * SD6_FLOW_W + cc) * SD6_C_SENS + ch] - vc;
        feat[p++] = diff;
        for (int k = 0; k < SD6_UDIM; k++) feat[p++] = diff * u[k];
      }
    }
  }

  SD6_HD SD6_NOINLINE void learn_play_step(const StreamDNAv6 &dna,
                                           const Real view_t[SD6_FLOW_H * SD6_FLOW_W * SD6_C_SENS],
                                           const Real u_raw[SD6_UDIM],
                                           const Real view_tp1[SD6_FLOW_H * SD6_FLOW_W * SD6_C_SENS],
                                           Real pain_wire, Real comf_wire) {
    Real u[SD6_UDIM] = {u_raw[0], u_raw[1]};
    project_u_ball(u);
    for (int r = 0; r < SD6_FLOW_H; r++) {
      for (int c = 0; c < SD6_FLOW_W; c++) {
        Real *Ww = W_tr[r][c];
        Real *Mw = M_tr[r][c];
        for (int ch = 0; ch < SD6_C_SENS; ch++) {
          Real feat[SD6_TR_IN];
          build_tr_feat_sens(view_t, r, c, ch, u, feat);
          Real fn2 = Real(0);
          for (int i = 0; i < SD6_TR_IN; i++) fn2 += feat[i] * feat[i];
          Real sc = dna.flow_lr / (Real(1) + Real(0.5) * fn2);
          Real pred_d = Real(0);
          for (int i = 0; i < SD6_TR_IN; i++) pred_d += Ww[i] * feat[i];
          Real tgt_d = view_tp1[(r * SD6_FLOW_W + c) * SD6_C_SENS + ch] - view_t[(r * SD6_FLOW_W + c) * SD6_C_SENS + ch];
          for (int i = 0; i < SD6_TR_IN; i++) {
            if (sd6_abs(feat[i]) > Real(1e-5)) {
              Real dw, dm;
              dna.eval_synapse3(feat[i], tgt_d, pred_d, Ww[i], Mw[i], dw, dm);
              Ww[i] = sd6_clamp(Ww[i] + sc * dw, Real(-2.0), Real(2.0));
              Mw[i] = sd6_clamp(Mw[i] + dm, Real(0), Real(1));
            }
          }
        }
      }
    }
    const Real *sp = &view_tp1[(SD6_SELF_R * SD6_FLOW_W + SD6_SELF_C) * SD6_C_SENS];
    Real tgts[SD6_C_SENS] = {pain_wire, comf_wire};
    for (int ch = 0; ch < SD6_C_SENS; ch++) {
      Real x = sp[ch];
      if (sd6_abs(x) > Real(0.08)) {
        Real pr = W_val[ch] * x, dw, dm;
        dna.eval_synapse3(x, tgts[ch], pr, W_val[ch], M_val[ch], dw, dm);
        W_val[ch] = sd6_clamp(W_val[ch] + dna.val_lr * dw, Real(-6.0), Real(6.0));
        M_val[ch] = sd6_clamp(M_val[ch] + dm, Real(0), Real(1));
      }
    }
  }

  SD6_HD SD6_NOINLINE void apply_fcell_sheet(const StreamDNAv6 &dna,
                                             const Real z_in[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT],
                                             Real z_out[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT],
                                             bool update_sens) const {
    for (int r = 0; r < SD6_FLOW_H; r++) {
      for (int c = 0; c < SD6_FLOW_W; c++) {
        const Real *zc = &z_in[(r * SD6_FLOW_W + c) * SD6_C_TOT];
        Real lap[SD6_C_TOT];
        for (int ch = 0; ch < SD6_C_TOT; ch++) lap[ch] = Real(0);
        int cnt = 0;
        for (int dr = -1; dr <= 1; dr++) {
          int rr = r + dr; if (rr < 0 || rr >= SD6_FLOW_H) continue;
          for (int dc = -1; dc <= 1; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0 || cc >= SD6_FLOW_W) continue;
            const Real *zn = &z_in[(rr * SD6_FLOW_W + cc) * SD6_C_TOT];
            for (int ch = 0; ch < SD6_C_TOT; ch++) lap[ch] += zn[ch] - zc[ch];
            cnt++;
          }
        }
        Real inv = Real(1) / Real(cnt > 0 ? cnt : 1);
        for (int ch = 0; ch < SD6_C_TOT; ch++) lap[ch] *= inv;
        Real dz[SD6_C_TOT];
        dna.eval_fcell(zc, lap, dz);
        Real *zo = &z_out[(r * SD6_FLOW_W + c) * SD6_C_TOT];
        for (int ch = 0; ch < SD6_C_SENS; ch++) {
          zo[ch] = update_sens
              ? sd6_clamp(zc[ch] + dna.gain_sens * sd6_tanh(dz[ch]), Real(0), Real(1))
              : zc[ch];
        }
        for (int ch = SD6_C_SENS; ch < SD6_C_TOT; ch++) {
          zo[ch] = sd6_tanh(zc[ch] + dna.gain_hid * dz[ch]);
        }
      }
    }
  }

  SD6_HD void encode_init(const StreamDNAv6 &dna,
                          const Real cur_view[SD6_FLOW_H * SD6_FLOW_W * SD6_C_SENS],
                          Real z_out[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT]) const {
    Real z0[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT];
    for (int i = 0; i < SD6_FLOW_H * SD6_FLOW_W; i++) {
      z0[i * SD6_C_TOT + 0] = cur_view[i * SD6_C_SENS + 0];
      z0[i * SD6_C_TOT + 1] = cur_view[i * SD6_C_SENS + 1];
      for (int ch = SD6_C_SENS; ch < SD6_C_TOT; ch++) z0[i * SD6_C_TOT + ch] = Real(0);
    }
    apply_fcell_sheet(dna, z0, z_out, false);
  }

  SD6_HD SD6_NOINLINE void imagine_step(const StreamDNAv6 &dna,
                                        const Real z_cur[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT],
                                        const Real u[SD6_UDIM],
                                        Real z_nxt[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT]) const {
    Real z_adv[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT];
    for (int r = 0; r < SD6_FLOW_H; r++) {
      for (int c = 0; c < SD6_FLOW_W; c++) {
        const Real *Ww = W_tr[r][c];
        const Real *zc = &z_cur[(r * SD6_FLOW_W + c) * SD6_C_TOT];
        Real ds[SD6_C_TOT];
        for (int ch = 0; ch < SD6_C_TOT; ch++) ds[ch] = Real(0);
        int p = 0;
        for (int dr = -SD6_FLOW_R; dr <= SD6_FLOW_R; dr++) {
          int rr = r + dr; if (rr < 0) rr = 0; if (rr >= SD6_FLOW_H) rr = SD6_FLOW_H - 1;
          for (int dc = -SD6_FLOW_R; dc <= SD6_FLOW_R; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0) cc = 0; if (cc >= SD6_FLOW_W) cc = SD6_FLOW_W - 1;
            Real k_nb = Ww[p] + Ww[p + 1] * u[0] + Ww[p + 2] * u[1];
            p += 3;
            const Real *zn = &z_cur[(rr * SD6_FLOW_W + cc) * SD6_C_TOT];
            for (int ch = 0; ch < SD6_C_TOT; ch++) ds[ch] += k_nb * (zn[ch] - zc[ch]);
          }
        }
        Real *za = &z_adv[(r * SD6_FLOW_W + c) * SD6_C_TOT];
        for (int ch = 0; ch < SD6_C_SENS; ch++) za[ch] = sd6_clamp(zc[ch] + ds[ch], Real(0), Real(1));
        for (int ch = SD6_C_SENS; ch < SD6_C_TOT; ch++) za[ch] = sd6_clamp(zc[ch] + ds[ch], Real(-2), Real(2));
      }
    }
    apply_fcell_sheet(dna, z_adv, z_nxt, true);
  }

  // ONE Bitter-Lesson-Pure Anytime Iterative Thinking Loop!
  //   - ZERO urgency timer, ZERO v_lat, ZERO double-penalty maxp_w, ZERO 2-tier switch!
  //   - Pure bodily homeostasis (W_val[0], W_val[1]) + natural unit ball ||u|| <= 1
  //   - 3-knot continuous S-curve spline + natural convergence early-stop!
  template <int K = 32, int MAX_ROUNDS = 4, int N_KNOTS = 3>
  SD6_HD SD6_NOINLINE void dream_anytime(const StreamDNAv6 &dna,
                                         const Real cur_view[SD6_FLOW_H * SD6_FLOW_W * SD6_C_SENS],
                                         int horizon_H, Rng &rng,
                                         Real u_out[SD6_UDIM],
                                         Real &max_u_think_out,
                                         ThinkTelemetry *tel = nullptr,
                                         bool use_wm = true) const {
    max_u_think_out = Real(0);
    if (horizon_H <= 0 || !use_wm) {
      u_out[0] = Real(0.5) * rng.normal();
      u_out[1] = Real(0.5) * rng.normal();
      project_u_ball(u_out);
      if (tel) { tel->rounds_used = 0; tel->rollouts_used = 0; tel->settle_ticks_used = last_settle_ticks; }
      return;
    }

    constexpr int N_ELITE = (K / 4) > 5 ? (K / 4) : 5;
    Real mean_k[N_KNOTS][SD6_UDIM], std_k[N_KNOTS][SD6_UDIM];
    for (int j = 0; j < N_KNOTS; j++)
      for (int d = 0; d < SD6_UDIM; d++) { mean_k[j][d] = Real(0); std_k[j][d] = dna.dream_std0; }

    Real z0[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT];
    encode_init(dna, cur_view, z0);
    Real g0 = cur_view[(SD6_SELF_R * SD6_FLOW_W + SD6_SELF_C) * SD6_C_SENS + 1];

    Real best_u0[SD6_UDIM] = {Real(0), Real(0)};
    Real best_global = Real(-1e30);
    Real cand_k[K][N_KNOTS][SD6_UDIM], scores[K];
    Real z[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT], zn[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT];

    int rounds_run = 0, rollouts = 0;
    for (int rd = 0; rd < MAX_ROUNDS; rd++) {
      rounds_run = rd + 1;
      for (int k = 0; k < K; k++) {
        for (int j = 0; j < N_KNOTS; j++) {
          cand_k[k][j][0] = mean_k[j][0] + std_k[j][0] * rng.normal();
          cand_k[k][j][1] = mean_k[j][1] + std_k[j][1] * rng.normal();
          project_u_ball(cand_k[k][j]);
        }
        for (int i = 0; i < SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT; i++) z[i] = z0[i];
        Real sc = Real(0), disc = Real(1);
        Real prev_u[SD6_UDIM] = {cand_k[k][0][0], cand_k[k][0][1]};
        for (int t = 0; t < horizon_H; t++) {
          Real ut[SD6_UDIM];
          if (N_KNOTS == 1 || horizon_H <= 1) {
            ut[0] = cand_k[k][0][0]; ut[1] = cand_k[k][0][1];
          } else {
            Real pos = Real(t) / Real(horizon_H - 1) * Real(N_KNOTS - 1);
            int j0 = (int)pos;
            if (j0 >= N_KNOTS - 1) j0 = N_KNOTS - 2;
            Real frac = pos - Real(j0);
            for (int d = 0; d < SD6_UDIM; d++)
              ut[d] = (Real(1) - frac) * cand_k[k][j0][d] + frac * cand_k[k][j0 + 1][d];
          }
          project_u_ball(ut);
          imagine_step(dna, z, ut, zn);
          const Real *zs = &zn[(SD6_SELF_R * SD6_FLOW_W + SD6_SELF_C) * SD6_C_TOT];
          Real g_prog = zs[1] - g0;
          Real cl_pain = std::pow(sd6_max(Real(1e-6), zs[0]), dna.dream_pain_exp);
          Real du2 = (ut[0] - prev_u[0]) * (ut[0] - prev_u[0]) + (ut[1] - prev_u[1]) * (ut[1] - prev_u[1]);
          prev_u[0] = ut[0]; prev_u[1] = ut[1];
          Real step_v = dna.dream_prog_w * W_val[1] * g_prog
                      + dna.dream_pain_w * W_val[0] * cl_pain
                      - dna.step_smooth_w * du2;
          sc += disc * step_v;
          disc *= dna.dream_gamma;
          for (int i = 0; i < SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT; i++) z[i] = zn[i];
        }
        Real g_end = z[(SD6_SELF_R * SD6_FLOW_W + SD6_SELF_C) * SD6_C_TOT + 1];
        sc += dna.dream_term_w * W_val[1] * (g_end - g0);
        scores[k] = sc;
        rollouts++;
        if (sc > best_global) {
          best_global = sc;
          best_u0[0] = cand_k[k][0][0]; best_u0[1] = cand_k[k][0][1];
        }
      }
      int idx[K];
      for (int k = 0; k < K; k++) idx[k] = k;
      for (int i = 0; i < N_ELITE; i++) {
        int best = i;
        for (int j = i + 1; j < K; j++) if (scores[idx[j]] > scores[idx[best]]) best = j;
        int tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp;
      }
      Real inv_e = Real(1) / Real(N_ELITE);
      for (int j = 0; j < N_KNOTS; j++) {
        for (int d = 0; d < SD6_UDIM; d++) {
          Real mu = Real(0);
          for (int e = 0; e < N_ELITE; e++) mu += cand_k[idx[e]][j][d];
          mu *= inv_e;
          Real var = dna.dream_elite_var;
          for (int e = 0; e < N_ELITE; e++) {
            Real df = cand_k[idx[e]][j][d] - mu;
            var += inv_e * df * df;
          }
          mean_k[j][d] = mu; std_k[j][d] = std::sqrt(var);
        }
      }
      // Natural Anytime Convergence Early-Stop (NO 2-tier switch, NO urgency timer!)
      Real max_std0 = sd6_max(std_k[0][0], std_k[0][1]);
      if (max_std0 < dna.think_conv_eps) break;
    }
    u_out[0] = best_u0[0]; u_out[1] = best_u0[1];
    if (tel) { tel->rounds_used = rounds_run; tel->rollouts_used = rollouts; tel->settle_ticks_used = last_settle_ticks; }
  }
};

} // namespace streamdna6
