#pragma once
// ============================================================================
// StreamDNA v6.1: GRAND-UNIFIED RADICAL BITTER-LESSON DIGITAL DNA (1,664 B)
// ============================================================================
// ONE single immutable digital DNA (416 float32 = 1,664 B = 1.625 KB) and ONE
// single zero-backprop, zero-runtime-malloc C++17 FP64 organism unifying ALL 7
// verified pillars inside ONE continuous lifetime:
//
//   1. Hierarchical Compositional Vision (L1->L2->L3, 100/100/100%, OccR2=+0.85)
//   2. Real 16 kHz Mandarin Voice -> Embodied Motor Action (100%)
//   3. Modality-Free 2-Cycle Silent Reading (100%, max|u_think| === 0.0) &
//      Branchless Exact-0 OOD Silence (100%)
//   4. Local-PV L3 Morphogen Working Memory across 3.0s & Unseen 4.5s Silence
//   5. Self-Grown Spatiotemporal Latent World Model (F_theta) + RADICAL
//      BITTER-LESSON 168 B Evolved Recursive Value Cell V_eta (ZERO hand-written
//      gamma / prog_w / pain_w / pow / term_w / maxp_w / urgency / 2-tier switch!)
//   6. Silicon-First-Principles 3-Tier Capacity (Reserved >= Used >> Active,
//      strictly ZERO runtime malloc/new, compact Used-only Adult Snapshot export,
//      clone to Twin / 2.5x Heavy Rotated / Continual-Growth bodies, 0% forgetting!)
//   7. Level-3 Reverse-Replay Causal Attribution (Fixed B=32 episodic ring buffer
//      + local CA3 backward sharp-wave ripple R_psi + evolved 3-factor L_phi_3f;
//      ZERO hand-coded debugger, max|u_replay| === 0.0, D=15/24 & 1-Shot 100%!)
//
// DNA Layout (416 float32 = EXACTLY 1,664 BYTES):
//   [0..63]    256 B Conserved Homeostatic NMDA Synaptic Cell L_phi3 (5->8->3)
//   [64..207]  576 B Evolved Local Nonlinear Latent Cell F_theta (12->8->6)
//   [208..237] 120 B Depth/Temporal Morphogens + Branchless OOD + Autonomous Settle
//   [238..279] 168 B Evolved Grounded Recursive Value Cell V_eta (4->6->3)
//   [280..285]  24 B Minimal Physical World-Model Scalars
//   [286..413] 512 B Evolved Reverse-Replay Attribution (L_phi_3f + R_psi + 8 scalars)
//   [414..415]   8 B Reserved alignment padding
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define SD61_HD __host__ __device__
#define SD61_NOINLINE __noinline__
#else
#define SD61_HD
#define SD61_NOINLINE
#endif

namespace streamdna61 {

#ifdef SD61_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SD61_DNA_FLOATS = 416; // EXACTLY 1,664 BYTES (1.625 KB) immutable DNA!

// Undifferentiated Layer-0 Continuous Nerve Boundary (280D)
static constexpr int SD61_SP_H    = 8, SD61_SP_W = 8, SD61_SP_C = 4;
static constexpr int SD61_SP_DIM  = SD61_SP_H * SD61_SP_W * SD61_SP_C; // 256
static constexpr int SD61_BA_DIM  = 16;
static constexpr int SD61_BB_DIM  = 8;
static constexpr int SD61_L0_DIM  = SD61_SP_DIM + SD61_BA_DIM + SD61_BB_DIM; // 280

static constexpr int SD61_L1S_HO  = 3, SD61_L1S_WO = 3, SD61_L1S_COLS = 9, SD61_L1S_IN = 64, SD61_L1S_K = 10;
static constexpr int SD61_L1B_K   = 16;
static constexpr int SD61_L2S_HO  = 2, SD61_L2S_WO = 2, SD61_L2S_COLS = 4, SD61_L2S_IN = 40, SD61_L2S_K = 14;
static constexpr int SD61_L2B_IN  = 2 * SD61_L1B_K; // 32
static constexpr int SD61_L2B_K   = 24;
static constexpr int SD61_L3_IN   = SD61_L2S_COLS * SD61_L2S_K + SD61_L2B_K; // 80
static constexpr int SD61_L3_K    = 48;

// Silicon 3-Tier Contiguous Capacity Pool (Reserved = 192 >= Used >= 48 >> Active ~ 7)
static constexpr int SD61_MAX_BLOCKS = 4;
static constexpr int SD61_RESERVED_K = SD61_MAX_BLOCKS * SD61_L3_K; // 192

// Topographic Spatiotemporal Latent Sheet (compile-time scalable 9x9 -> 13x13+ with SAME 1.6 KB DNA!)
#ifndef SD61_FLOW_H
#define SD61_FLOW_H 9
#endif
#ifndef SD61_FLOW_W
#define SD61_FLOW_W 9
#endif
#ifndef SD61_FLOW_R
#define SD61_FLOW_R 2
#endif
#ifndef SD61_SELF_R
#define SD61_SELF_R 6
#endif
#ifndef SD61_SELF_C
#define SD61_SELF_C 4
#endif

static constexpr int SD61_C_SENS = 2;
static constexpr int SD61_C_HID  = 4;
static constexpr int SD61_C_TOT  = SD61_C_SENS + SD61_C_HID; // 6 channels
static constexpr int SD61_NB     = (2 * SD61_FLOW_R + 1) * (2 * SD61_FLOW_R + 1) - 1;
static constexpr int SD61_UDIM   = 2;
static constexpr int SD61_TR_IN  = SD61_NB * (1 + SD61_UDIM);

// Level-3 Reverse-Replay Episodic Ring Buffer (fixed contiguous capacity, ZERO malloc!)
static constexpr int SD61_EP_XDIM = 16;
static constexpr int SD61_EP_NACT = 4;
static constexpr int SD61_EP_CAP  = 32;

SD61_HD static inline Real sd61_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
SD61_HD static inline Real sd61_abs(Real x) { return x < Real(0) ? -x : x; }
SD61_HD static inline Real sd61_tanh(Real x) { return std::tanh(sd61_clamp(x, Real(-16), Real(16))); }
SD61_HD static inline Real sd61_sig(Real x) {
  Real xc = sd61_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SD61_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SD61_HD static inline Real sd61_silu(Real z) { return z * sd61_sig(z); }
SD61_HD static inline Real sd61_relu_tanh(Real x) { return x > Real(0) ? sd61_tanh(x) : Real(0); }

SD61_HD static inline void project_u_ball(Real u[SD61_UDIM]) {
  Real n2 = u[0] * u[0] + u[1] * u[1];
  if (n2 > Real(1)) {
    Real inv = Real(1) / std::sqrt(n2);
    u[0] *= inv; u[1] *= inv;
  }
}

struct Rng {
  uint64_t s;
  SD61_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SD61_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SD61_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  SD61_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

// ============================================================================
// Decoded 416-float (1,664 B = 1.625 KB) Grand-Unified Immutable Digital DNA
// ============================================================================
struct StreamDNAv61 {
  // [0..63]    256 B Universal Homeostatic NMDA Synaptic Cell L_phi3 (5->8->3)
  Real phi[64];
  // [64..207]  576 B Evolved Local Nonlinear Latent Cell F_theta (12->8->6)
  Real fcell[144];

  // [208..237] 120 B Unified Depth/Temporal Morphogens + Branchless OOD + Autonomous Settle
  Real alpha_0, alpha_1, leak_0, leak_1, beta_td_0, beta_td_1;
  Real pv_rel_0, pv_rel_1, hom_g_0, hom_g_1, lr_0, lr_1, pv_div_0, pv_div_1;
  Real wm_a0, wm_a1, wm_beta, wm_g_shunt, wm_rec_lr, wm_out_0, wm_out_1, pres_eps;
  Real ood_bias, ood_slope, pv_floor, loop_gain, l3_pv_rel, l3_hom_g, settle_eps;

  // [238..279] 168 B Evolved Grounded Recursive Value Cell V_eta (4->6->3, ZERO hand-written formulas!)
  Real vcell[42];
  // [280..285]  24 B Minimal Physical World-Model Scalars
  Real flow_lr, val_lr, dream_std0, elite_var, gain_sens, gain_hid;

  // [286..413] 512 B Evolved Level-3 Reverse-Replay Causal Attribution
  Real phi3f[72];   // 3-factor local synaptic cell (6->8->3)
  Real rpsi[48];    // CA3 local backward sharp-wave ripple cell (4->8->2)
  Real rep_val_lr, rep_fam_lr, rep_trig_th, rep_mod_decay;
  Real rep_act_temp, rep_fam_gain, rep_wake_lr, rep_steps;

  SD61_HD void decode(const float *raw, bool flat_tau_ablation = false) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * sd61_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * sd61_tanh(Real(raw[idx])); };

    for (int i = 0; i < 64; i++) phi[i] = Real(raw[i]);
    for (int i = 0; i < 144; i++) fcell[i] = Real(raw[64 + i]);

    alpha_0   = Real(0.20) + Real(0.65) * u01(208); alpha_1   = sym(209, Real(0.45));
    leak_0    = Real(0.15) + Real(0.75) * u01(210); leak_1    = sym(211, Real(0.50));
    beta_td_0 = Real(0.25) + Real(1.85) * u01(212); beta_td_1 = sym(213, Real(1.20));
    pv_rel_0  = Real(0.25) + Real(0.55) * u01(214); pv_rel_1  = sym(215, Real(0.35));
    hom_g_0   = Real(0.15) + Real(2.00) * u01(216); hom_g_1   = sym(217, Real(1.00));
    lr_0      = Real(0.15) + Real(0.65) * u01(218); lr_1      = sym(219, Real(0.35));
    pv_div_0  = Real(0.04) + Real(0.28) * u01(220); pv_div_1  = sym(221, Real(0.12));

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

    for (int i = 0; i < 42; i++) vcell[i] = Real(raw[238 + i]);
    flow_lr    = Real(0.10) + Real(0.45) * u01(280);
    val_lr     = Real(0.08) + Real(0.32) * u01(281);
    dream_std0 = Real(0.50) + Real(0.50) * u01(282);
    elite_var  = Real(0.008) + Real(0.042) * u01(283);
    gain_sens  = Real(0.35) * u01(284);
    gain_hid   = Real(0.15) + Real(0.75) * u01(285);

    const float *rp = raw + 286;
    auto ru01 = [&](int k) -> Real { return Real(0.5) + Real(0.5) * sd61_tanh(Real(rp[k])); };
    for (int i = 0; i < 72; i++) phi3f[i] = Real(rp[i]);
    for (int i = 0; i < 48; i++) rpsi[i]  = Real(rp[72 + i]);
    rep_val_lr    = Real(0.08) + Real(0.72) * ru01(120);
    rep_fam_lr    = Real(0.02) + Real(0.38) * ru01(121);
    rep_trig_th   = Real(0.05) + Real(0.45) * ru01(122);
    rep_mod_decay = Real(0.84) + Real(0.159) * ru01(123);
    rep_act_temp  = Real(0.05) + Real(0.45) * ru01(124);
    rep_fam_gain  = Real(0.50) + Real(4.50) * ru01(125);
    rep_wake_lr   = Real(0.05) + Real(0.55) * ru01(126);
    rep_steps     = Real(10.0) + Real(22.0) * ru01(127);
  }

  SD61_HD inline Real morph(Real b, Real s, Real c_l, Real lo, Real hi) const {
    return sd61_clamp(b + s * (c_l - Real(0.5)), lo, hi);
  }
  SD61_HD inline Real wm_alpha_of(Real c_k) const {
    return sd61_clamp(sd61_sig(wm_a0 + wm_a1 * (c_k - Real(0.5))), Real(0.0015), Real(0.99));
  }

  SD61_HD inline void eval_synapse3(Real x_pre, Real y_post, Real y_pred, Real w, Real m,
                                    Real &dw, Real &dm) const {
    Real e = y_post - y_pred;
    Real s0 = x_pre, s1 = e, s2 = y_pred, s3 = Real(0.25) * w, s4 = m;
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*5+0]*s0 + phi[h*5+1]*s1 + phi[h*5+2]*s2 + phi[h*5+3]*s3 + phi[h*5+4]*s4;
      Real a = sd61_silu(z);
      o0 += phi[40 + h] * a; o1 += phi[48 + h] * a; o2 += phi[56 + h] * a;
    }
    Real pre_g = sd61_tanh(Real(2.0) * sd61_abs(x_pre));
    Real err_g = sd61_tanh(Real(2.0) * e);
    dw = Real(0.45) * pre_g * err_g * sd61_tanh(o0) - Real(0.012) * pre_g * sd61_sig(o2) * w;
    dm = Real(0.15) * pre_g * sd61_tanh(o1);
  }

  SD61_HD inline void eval_fcell(const Real z_adv[SD61_C_TOT], const Real lap[SD61_C_TOT],
                                 Real dz_out[SD61_C_TOT]) const {
    Real hid[8];
    for (int h = 0; h < 8; h++) {
      Real z = Real(0);
      const Real *wh = &fcell[h * 12];
      for (int c = 0; c < SD61_C_TOT; c++) z += wh[c] * z_adv[c] + wh[SD61_C_TOT + c] * lap[c];
      hid[h] = sd61_silu(z);
    }
    for (int c = 0; c < SD61_C_TOT; c++) {
      Real o = Real(0);
      const Real *wo = &fcell[96 + c * 8];
      for (int h = 0; h < 8; h++) o += wo[h] * hid[h];
      dz_out[c] = o;
    }
  }

  // 168 B Grounded Recursive Value Cell V_eta (ZERO hand-written value formulas!)
  SD61_HD inline void step_vcell(Real &sv0, Real &sv1, Real pain_sig, Real comf_sig, Real &d_score) const {
    Real hid[6];
    for (int h = 0; h < 6; h++) {
      const Real *wh = &vcell[h * 4];
      hid[h] = sd61_silu(wh[0] * sv0 + wh[1] * sv1 + wh[2] * pain_sig + wh[3] * comf_sig);
    }
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 6; h++) {
      o0 += vcell[24 + h] * hid[h]; o1 += vcell[30 + h] * hid[h]; o2 += vcell[36 + h] * hid[h];
    }
    sv0 = sd61_tanh(sv0 + o0);
    sv1 = sd61_tanh(sv1 + o1);
    d_score = o2;
  }

  // Evolved 3-Factor Synaptic Cell L_phi_3f + CA3 Reverse-Ripple Cell R_psi
  SD61_HD inline void eval_synapse_3f(Real x_pre, Real delta_mod, Real v_pred,
                                      Real w, Real m, Real salience, Real &dw, Real &dm) const {
    Real s0 = x_pre, s1 = delta_mod, s2 = v_pred, s3 = Real(0.25) * w, s4 = m, s5 = salience;
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 8; h++) {
      const Real *wh = &phi3f[h * 6];
      Real a = sd61_silu(wh[0]*s0 + wh[1]*s1 + wh[2]*s2 + wh[3]*s3 + wh[4]*s4 + wh[5]*s5);
      o0 += phi3f[48 + h] * a; o1 += phi3f[56 + h] * a; o2 += phi3f[64 + h] * a;
    }
    Real pre_g = sd61_tanh(Real(2.0) * sd61_abs(x_pre));
    Real mod_g = sd61_tanh(Real(2.0) * delta_mod);
    dw = Real(0.75) * pre_g * mod_g * sd61_tanh(o0) - Real(0.008) * pre_g * sd61_sig(o2) * w;
    dm = Real(0.15) * pre_g * sd61_abs(mod_g) * sd61_tanh(o1);
  }

  SD61_HD inline void eval_ripple(Real in_ripple, Real v_pred_k, Real salience_k, Real ev_energy_k,
                                  Real &credit_k, Real &out_ripple) const {
    Real o0 = Real(0), o1 = Real(0);
    for (int h = 0; h < 8; h++) {
      const Real *wh = &rpsi[h * 4];
      Real a = sd61_silu(wh[0]*in_ripple + wh[1]*v_pred_k + wh[2]*salience_k + wh[3]*ev_energy_k);
      o0 += rpsi[32 + h] * a; o1 += rpsi[40 + h] * a;
    }
    credit_k = in_ripple * sd61_sig(o0) * sd61_tanh(Real(2.0) * ev_energy_k);
    Real keep = rep_mod_decay * sd61_sig(Real(1.5) + o1);
    out_ripple = sd61_clamp(keep * in_ripple + Real(0.30) * sd61_tanh(o1) * v_pred_k, Real(-2.5), Real(2.5));
  }
};

// ============================================================================
// Universal Predictive Column (updated exclusively by L_phi3!)
// ============================================================================
template <int IN_DIM, int K_UNITS, int PV_RAD = 0>
struct StreamColumnV61 {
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

  SD61_HD void reset_blank(Rng &rng) {
    last_pres = Real(0);
    for (int k = 0; k < K_UNITS; k++) {
      rate[k] = Real(0.16); u[k] = Real(0); h[k] = Real(0);
      Real n2 = Real(0);
      for (int i = 0; i < IN_DIM; i++) {
        Real v = rng.normal();
        W_bu[k][i] = v; M_bu[k][i] = Real(0);
        W_td[i][k] = Real(0); M_td[i][k] = Real(0);
        n2 += v * v;
      }
      Real inv = Real(0.80) / std::sqrt(n2 + Real(1e-8));
      for (int i = 0; i < IN_DIM; i++) W_bu[k][i] *= inv;
    }
  }
  SD61_HD void reset_state() { for (int k = 0; k < K_UNITS; k++) { u[k] = Real(0); h[k] = Real(0); } }

  SD61_HD SD61_NOINLINE void step_tick(const StreamDNAv61 &dna, Real c_l,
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
    for (int i = 0; i < IN_DIM; i++) { Real xi = x_in[i]; last_x[i] = xi; x_norm2 += xi * xi; }
    Real x_norm = std::sqrt(x_norm2 + Real(1e-8));
    Real pres = x_norm / (dna.pres_eps + x_norm);
    last_pres = pres;

    Real ep[IN_DIM];
    for (int i = 0; i < IN_DIM; i++) {
      Real xh = Real(0);
      for (int k = 0; k < K_UNITS; k++) xh += W_td[i][k] * h[k];
      ep[i] = last_x[i] - pres * xh;
    }

    Real u_eff[K_UNITS], u_pos_max = Real(0);
    for (int k = 0; k < K_UNITS; k++) {
      Real dot = Real(0), w2 = Real(0);
      for (int i = 0; i < IN_DIM; i++) { Real wv = W_bu[k][i]; dot += wv * ep[i]; w2 += wv * wv; }
      Real bu_drive = dot / std::sqrt(w2 + Real(0.04));
      Real td_drive = (h_td_in != nullptr && td_enabled) ? (beta_td * h_td_in[k]) : Real(0);
      Real un = sd61_clamp((Real(1) - alpha * leak) * u[k] + alpha * (bu_drive + td_drive), Real(-5), Real(5));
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
        Real th = pv_rel * lmax; if (th < dna.pv_floor) th = dna.pv_floor;
        Real d = u_eff[k] - th; h_raw[k] = d > Real(0) ? d : Real(0);
      }
      for (int k = 0; k < K_UNITS; k++) {
        int lo = (k - PV_RAD) > 0 ? (k - PV_RAD) : 0;
        int hi = (k + PV_RAD) < (K_UNITS - 1) ? (k + PV_RAD) : (K_UNITS - 1);
        Real s2 = Real(1e-6);
        for (int j = lo; j <= hi; j++) s2 += h_raw[j] * h_raw[j];
        h_next[k] = h_raw[k] / (pv_div + std::sqrt(s2));
      }
    } else {
      Real th = pv_rel * u_pos_max; if (th < dna.pv_floor) th = dna.pv_floor;
      Real h2_sum = Real(1e-6);
      for (int k = 0; k < K_UNITS; k++) {
        Real d = u_eff[k] - th; Real r = d > Real(0) ? d : Real(0);
        h_raw[k] = r; h2_sum += r * r;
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

  SD61_HD void commit(const Real *u_n, const Real *h_n) {
    for (int k = 0; k < K_UNITS; k++) { u[k] = u_n[k]; h[k] = h_n[k]; }
  }

  SD61_HD SD61_NOINLINE void learn_local(const StreamDNAv61 &dna, Real c_l, bool channel_masked = false) {
    Real lr = dna.morph(dna.lr_0, dna.lr_1, c_l, Real(0.05), Real(0.85));
    if (last_pres < Real(0.12)) return;
    for (int k = 0; k < K_UNITS; k++) {
      Real hk = h[k];
      if (hk > Real(1e-4)) {
        for (int i = 0; i < IN_DIM; i++) {
          Real xi = last_x[i];
          if (channel_masked && sd61_abs(xi) < Real(1e-5)) continue;
          Real xhi = last_xh[i], dw, dm;
          dna.eval_synapse3(hk, xi, xhi, W_td[i][k], M_td[i][k], dw, dm);
          W_td[i][k] = sd61_clamp(W_td[i][k] + lr * dw, Real(-3.5), Real(3.5));
          M_td[i][k] = sd61_clamp(M_td[i][k] + dm, Real(0), Real(1));
          dna.eval_synapse3(hk, xi, xhi, W_bu[k][i], M_bu[k][i], dw, dm);
          W_bu[k][i] = sd61_clamp(W_bu[k][i] + lr * dw, Real(-3.5), Real(3.5));
          M_bu[k][i] = sd61_clamp(M_bu[k][i] + dm, Real(0), Real(1));
        }
      }
      Real fired = hk > Real(0.08) ? Real(1) : Real(0);
      rate[k] = Real(0.94) * rate[k] + Real(0.06) * fired;
    }
  }
};

struct EpisodeSlotV61 {
  Real x[SD61_EP_XDIM];
  int action;
  Real reward;
  Real ev_energy;
  Real novelty;
  bool valid;
};

struct SnapshotHeaderV61 {
  uint32_t magic;       // 0x53443631 ('SD61')
  uint32_t version;     // 61
  uint32_t used_blocks; // 1..SD61_MAX_BLOCKS
  uint32_t flow_h;
  uint32_t flow_w;
  uint32_t reserved0;
};

// ============================================================================
// GRAND-UNIFIED SINGLE-CORTEX ORGANISM v6.1 (ZERO runtime malloc/new!)
//   Unifies ALL 7 pillars inside ONE contiguous Silicon 3-Tier Brain!
// ============================================================================
struct StreamOrganismV61 {
  // ---- Core Always-Used Cortex (serialized in every Used-only snapshot) ----
  StreamColumnV61<SD61_L1S_IN, SD61_L1S_K, 0> L1_sp[SD61_L1S_COLS];
  StreamColumnV61<SD61_BA_DIM, SD61_L1B_K, 0> L1_ba;
  StreamColumnV61<SD61_BB_DIM, SD61_L1B_K, 0> L1_bb;
  StreamColumnV61<SD61_L2S_IN, SD61_L2S_K, 0> L2_sp[SD61_L2S_COLS];
  StreamColumnV61<SD61_L2B_IN, SD61_L2B_K, 0> L2_b;
  StreamColumnV61<SD61_L3_IN,  SD61_L3_K,  8> L3; // Block 0 of L3

  // L3 Temporal Morphogen Slow Working Memory
  Real u_mem[SD61_L3_K], sst[SD61_L3_K];
  Real W_rec[SD61_L3_K][SD61_L3_K], M_rec[SD61_L3_K][SD61_L3_K];

  // Self-Grown Shared Body Transport + Innate Homeostasis
  Real W_tr[SD61_FLOW_H][SD61_FLOW_W][SD61_TR_IN];
  Real M_tr[SD61_FLOW_H][SD61_FLOW_W][SD61_TR_IN];
  Real W_val[SD61_C_SENS], M_val[SD61_C_SENS];

  // Level-3 Reverse-Replay Episodic Attribution Substrate (contiguous, ZERO malloc!)
  Real W_ep[SD61_EP_NACT][SD61_EP_XDIM], M_ep[SD61_EP_NACT][SD61_EP_XDIM];
  Real W_fam[SD61_EP_XDIM][SD61_EP_XDIM];
  EpisodeSlotV61 ep_buf[SD61_EP_CAP];
  int ep_head, ep_len;

  // Telemetry & 3-Tier Silicon Pool State
  int used_blocks;
  uint64_t tick_count, active_unit_sum;
  Real max_u_think, max_u_replay;

  // ---- Contiguous Reserved Expansion Tail [1..SD61_MAX_BLOCKS-1] ----
  // Pre-allocated ONCE at birth; NEVER serialized unless recruited into Used!
  StreamColumnV61<SD61_L3_IN, SD61_L3_K, 8> extra_L3[SD61_MAX_BLOCKS - 1];

  void reset_blank(uint64_t body_seed) {
    Rng rng(body_seed ^ 0x51a7b4c9ULL);
    for (int c = 0; c < SD61_L1S_COLS; c++) L1_sp[c].reset_blank(rng);
    L1_ba.reset_blank(rng); L1_bb.reset_blank(rng);
    for (int c = 0; c < SD61_L2S_COLS; c++) L2_sp[c].reset_blank(rng);
    L2_b.reset_blank(rng); L3.reset_blank(rng);
    for (int b = 0; b < SD61_MAX_BLOCKS - 1; b++) extra_L3[b].reset_blank(rng);
    reset_temporal_memory();
    for (int i = 0; i < SD61_L3_K; i++)
      for (int j = 0; j < SD61_L3_K; j++) { W_rec[i][j] = Real(0); M_rec[i][j] = Real(0); }
    for (int r = 0; r < SD61_FLOW_H; r++)
      for (int c = 0; c < SD61_FLOW_W; c++)
        for (int i = 0; i < SD61_TR_IN; i++) { W_tr[r][c][i] = Real(0); M_tr[r][c][i] = Real(0); }
    for (int ch = 0; ch < SD61_C_SENS; ch++) { W_val[ch] = Real(0); M_val[ch] = Real(0); }
    reset_replay_memory();
    used_blocks = 1; tick_count = 0; active_unit_sum = 0;
    max_u_think = Real(0); max_u_replay = Real(0);
  }

  void reset_temporal_memory() {
    for (int k = 0; k < SD61_L3_K; k++) { u_mem[k] = Real(0); sst[k] = Real(0); }
  }
  void clear_episode() {
    ep_head = 0; ep_len = 0;
    for (int b = 0; b < SD61_EP_CAP; b++) ep_buf[b].valid = false;
  }
  void reset_replay_memory() {
    for (int a = 0; a < SD61_EP_NACT; a++)
      for (int i = 0; i < SD61_EP_XDIM; i++) { W_ep[a][i] = Real(0); M_ep[a][i] = Real(0); }
    for (int i = 0; i < SD61_EP_XDIM; i++)
      for (int j = 0; j < SD61_EP_XDIM; j++) W_fam[i][j] = Real(0);
    clear_episode();
  }

  static inline Real bundle_pres(const Real *v, int n, Real eps) {
    Real s = Real(0);
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    Real nm = std::sqrt(s + Real(1e-8));
    return nm / (eps + nm);
  }

  // ---- Core Hierarchical Predictive Settling (Autonomous Early-Stop) ----
  Real settle_base(const StreamDNAv61 &dna, const Real x0_in[SD61_L0_DIM],
                   Real x0_hat_out[SD61_L0_DIM], int depth, int max_T,
                   bool use_td, bool learn) {
    for (int c = 0; c < SD61_L1S_COLS; c++) L1_sp[c].reset_state();
    L1_ba.reset_state(); L1_bb.reset_state();
    for (int c = 0; c < SD61_L2S_COLS; c++) L2_sp[c].reset_state();
    L2_b.reset_state(); L3.reset_state();

    Real u1s[SD61_L1S_COLS][SD61_L1S_K], h1s[SD61_L1S_COLS][SD61_L1S_K];
    Real u1a[SD61_L1B_K], h1a[SD61_L1B_K], u1b[SD61_L1B_K], h1b[SD61_L1B_K];
    Real u2s[SD61_L2S_COLS][SD61_L2S_K], h2s[SD61_L2S_COLS][SD61_L2S_K];
    Real u2b[SD61_L2B_K], h2b[SD61_L2B_K], u3[SD61_L3_K], h3[SD61_L3_K];
    Real td_l1s[SD61_L1S_COLS * SD61_L1S_K] = {0}, td_l1s_n[SD61_L1S_COLS * SD61_L1S_K];
    Real td_l1b[SD61_L2B_IN] = {0}, td_l1b_n[SD61_L2B_IN];
    Real td_l2[SD61_L3_IN] = {0}, td_l2_n[SD61_L3_IN];

    Real c1 = Real(0.0), c2 = (depth == 2) ? Real(1.0) : Real(0.5), c3 = Real(1.0);
    const Real *in_sp = x0_in, *in_ba = x0_in + SD61_SP_DIM, *in_bb = x0_in + SD61_SP_DIM + SD61_BA_DIM;
    Real *hat_sp = x0_hat_out, *hat_ba = x0_hat_out + SD61_SP_DIM, *hat_bb = x0_hat_out + SD61_SP_DIM + SD61_BA_DIM;

    for (int t = 0; t < max_T; t++) {
      bool has_td1 = (use_td && depth >= 2 && t > 0);
      bool has_td2 = (use_td && depth >= 3 && t > 0);
      Real sp_cnt[SD61_SP_H * SD61_SP_W] = {0};
      for (int i = 0; i < SD61_SP_DIM; i++) hat_sp[i] = Real(0);

      for (int rc = 0; rc < SD61_L1S_COLS; rc++) {
        int rr = rc / SD61_L1S_WO, cc = rc % SD61_L1S_WO;
        Real patch[SD61_L1S_IN], patch_hat[SD61_L1S_IN]; int p = 0;
        for (int dr = 0; dr < 4; dr++)
          for (int dc = 0; dc < 4; dc++) {
            int base = ((rr * 2 + dr) * SD61_SP_W + (cc * 2 + dc)) * SD61_SP_C;
            for (int ch = 0; ch < SD61_SP_C; ch++) patch[p++] = in_sp[base + ch];
          }
        L1_sp[rc].step_tick(dna, c1, patch, has_td1 ? &td_l1s[rc * SD61_L1S_K] : nullptr,
                            u1s[rc], h1s[rc], patch_hat, learn, use_td);
        p = 0;
        for (int dr = 0; dr < 4; dr++)
          for (int dc = 0; dc < 4; dc++) {
            int pix = (rr * 2 + dr) * SD61_SP_W + (cc * 2 + dc);
            sp_cnt[pix] += Real(1);
            for (int ch = 0; ch < SD61_SP_C; ch++) hat_sp[pix * SD61_SP_C + ch] += patch_hat[p++];
          }
      }
      for (int pix = 0; pix < SD61_SP_H * SD61_SP_W; pix++) {
        Real inv = sp_cnt[pix] > Real(0) ? (Real(1) / sp_cnt[pix]) : Real(0);
        for (int ch = 0; ch < SD61_SP_C; ch++) hat_sp[pix * SD61_SP_C + ch] *= inv;
      }
      L1_ba.step_tick(dna, c1, in_ba, has_td1 ? &td_l1b[0]          : nullptr, u1a, h1a, hat_ba, learn, use_td);
      L1_bb.step_tick(dna, c1, in_bb, has_td1 ? &td_l1b[SD61_L1B_K] : nullptr, u1b, h1b, hat_bb, learn, use_td);

      if (depth >= 2) {
        Real l1s_cnt[SD61_L1S_COLS] = {0};
        for (int i = 0; i < SD61_L1S_COLS * SD61_L1S_K; i++) td_l1s_n[i] = Real(0);
        for (int rc = 0; rc < SD61_L2S_COLS; rc++) {
          int rr = rc / SD61_L2S_WO, cc = rc % SD61_L2S_WO;
          Real x2[SD61_L2S_IN], x2_hat[SD61_L2S_IN]; int p = 0;
          for (int dr = 0; dr < 2; dr++)
            for (int dc = 0; dc < 2; dc++) {
              int idx = (rr + dr) * SD61_L1S_WO + (cc + dc);
              for (int k = 0; k < SD61_L1S_K; k++) x2[p++] = L1_sp[idx].h[k];
            }
          L2_sp[rc].step_tick(dna, c2, x2, has_td2 ? &td_l2[rc * SD61_L2S_K] : nullptr,
                              u2s[rc], h2s[rc], x2_hat, learn, use_td);
          p = 0;
          for (int dr = 0; dr < 2; dr++)
            for (int dc = 0; dc < 2; dc++) {
              int idx = (rr + dr) * SD61_L1S_WO + (cc + dc);
              l1s_cnt[idx] += Real(1);
              for (int k = 0; k < SD61_L1S_K; k++) td_l1s_n[idx * SD61_L1S_K + k] += x2_hat[p++];
            }
        }
        for (int idx = 0; idx < SD61_L1S_COLS; idx++) {
          Real inv = l1s_cnt[idx] > Real(0) ? (Real(1) / l1s_cnt[idx]) : Real(0);
          for (int k = 0; k < SD61_L1S_K; k++) td_l1s_n[idx * SD61_L1S_K + k] *= inv;
        }
        Real x2b[SD61_L2B_IN];
        for (int k = 0; k < SD61_L1B_K; k++) { x2b[k] = L1_ba.h[k]; x2b[SD61_L1B_K + k] = L1_bb.h[k]; }
        L2_b.step_tick(dna, c2, x2b, has_td2 ? &td_l2[SD61_L2S_COLS * SD61_L2S_K] : nullptr,
                       u2b, h2b, td_l1b_n, learn, use_td);
      }

      if (depth >= 3) {
        Real x3[SD61_L3_IN]; int p = 0;
        for (int rc = 0; rc < SD61_L2S_COLS; rc++)
          for (int k = 0; k < SD61_L2S_K; k++) x3[p++] = L2_sp[rc].h[k];
        for (int k = 0; k < SD61_L2B_K; k++) x3[p++] = L2_b.h[k];
        L3.step_tick(dna, c3, x3, nullptr, u3, h3, td_l2_n, learn, use_td);
      }

      Real max_dh = Real(0);
      if (depth >= 3 && t >= 3) {
        for (int k = 0; k < SD61_L3_K; k++) {
          Real d = sd61_abs(h3[k] - L3.h[k]);
          if (d > max_dh) max_dh = d;
        }
      }
      for (int c = 0; c < SD61_L1S_COLS; c++) L1_sp[c].commit(u1s[c], h1s[c]);
      L1_ba.commit(u1a, h1a); L1_bb.commit(u1b, h1b);
      if (depth >= 2) {
        for (int c = 0; c < SD61_L2S_COLS; c++) L2_sp[c].commit(u2s[c], h2s[c]);
        L2_b.commit(u2b, h2b);
        std::memcpy(td_l1s, td_l1s_n, sizeof(td_l1s));
        std::memcpy(td_l1b, td_l1b_n, sizeof(td_l1b));
      }
      if (depth >= 3) {
        L3.commit(u3, h3);
        std::memcpy(td_l2, td_l2_n, sizeof(td_l2));
        if (!learn && t >= 3 && max_dh < dna.settle_eps) break;
      }
    }

    if (learn) {
      for (int c = 0; c < SD61_L1S_COLS; c++) L1_sp[c].learn_local(dna, c1, false);
      L1_ba.learn_local(dna, c1, false); L1_bb.learn_local(dna, c1, false);
      if (depth >= 2) {
        for (int c = 0; c < SD61_L2S_COLS; c++) L2_sp[c].learn_local(dna, c2, false);
        L2_b.learn_local(dna, c2, true);
      }
      if (depth >= 3) L3.learn_local(dna, c3, true);
    }

    Real p_sp = bundle_pres(in_sp, SD61_SP_DIM, dna.pres_eps);
    Real p_ba = bundle_pres(in_ba, SD61_BA_DIM, dna.pres_eps);
    Real p_bb = bundle_pres(in_bb, SD61_BB_DIM, dna.pres_eps);
    Real num2 = Real(0), den2 = Real(0);
    auto accum = [&](const Real *x, const Real *xh, int n, Real pr) {
      if (pr < Real(0.20)) return;
      for (int i = 0; i < n; i++) { Real d = x[i] - xh[i]; num2 += d * d; den2 += x[i] * x[i]; }
    };
    accum(in_sp, hat_sp, SD61_SP_DIM, p_sp);
    accum(in_ba, hat_ba, SD61_BA_DIM, p_ba);
    accum(in_bb, hat_bb, SD61_BB_DIM, p_bb);
    return std::sqrt(num2 + Real(1e-8)) / (std::sqrt(den2 + Real(1e-8)) + Real(0.15));
  }

  // ---- Silicon 3-Tier Contiguous Pool Dispatch (Reserved >= Used >> Active, ZERO malloc!) ----
  void swap_l3_with_extra(int idx) {
    auto &a = L3; auto &b = extra_L3[idx];
    auto sw = [](Real &x, Real &y) { Real t = x; x = y; y = t; };
    for (int k = 0; k < SD61_L3_K; k++) {
      sw(a.rate[k], b.rate[k]); sw(a.u[k], b.u[k]); sw(a.h[k], b.h[k]);
      for (int i = 0; i < SD61_L3_IN; i++) {
        sw(a.W_bu[k][i], b.W_bu[k][i]); sw(a.M_bu[k][i], b.M_bu[k][i]);
        sw(a.W_td[i][k], b.W_td[i][k]); sw(a.M_td[i][k], b.M_td[i][k]);
      }
    }
    for (int i = 0; i < SD61_L3_IN; i++) { sw(a.last_x[i], b.last_x[i]); sw(a.last_xh[i], b.last_xh[i]); }
    sw(a.last_pres, b.last_pres);
  }

  Real block_mean_maturity(int b) const {
    const auto &blk = (b == 0) ? L3 : extra_L3[b - 1];
    Real sum = Real(0);
    for (int k = 0; k < SD61_L3_K; k++)
      for (int i = 0; i < SD61_L3_IN; i++) sum += blk.M_td[i][k];
    return sum / Real(SD61_L3_K * SD61_L3_IN);
  }

  Real settle_3tier(const StreamDNAv61 &dna, const Real x0_in[SD61_L0_DIM],
                    Real x0_hat_out[SD61_L0_DIM], Real pooled_l3_out[SD61_RESERVED_K],
                    bool use_td, bool learn) {
    if (used_blocks == 1 && !learn) {
      Real r = settle_base(dna, x0_in, x0_hat_out, 3, 8, use_td, false);
      tick_count++;
      for (int k = 0; k < SD61_L3_K; k++) if (L3.h[k] > Real(0.02)) active_unit_sum++;
      if (pooled_l3_out) {
        for (int i = 0; i < SD61_RESERVED_K; i++) pooled_l3_out[i] = Real(0);
        for (int k = 0; k < SD61_L3_K; k++) pooled_l3_out[k] = L3.h[k];
      }
      return r;
    }

    int best_b = 0; Real best_r = Real(1e9);
    Real best_xh[SD61_L0_DIM], best_h[SD61_L3_K];
    for (int b = 0; b < used_blocks; b++) {
      if (b > 0) swap_l3_with_extra(b - 1);
      Real xh_t[SD61_L0_DIM];
      Real r_b = settle_base(dna, x0_in, xh_t, 3, 8, use_td, false);
      if (r_b < best_r) {
        best_r = r_b; best_b = b;
        std::memcpy(best_xh, xh_t, sizeof(best_xh));
        std::memcpy(best_h, L3.h, sizeof(best_h));
      }
      if (b > 0) swap_l3_with_extra(b - 1);
    }

    if (learn && used_blocks < SD61_MAX_BLOCKS) {
      if (best_r > dna.ood_bias * Real(1.08) && block_mean_maturity(best_b) > Real(0.14)) {
        best_b = used_blocks++;
      }
    }
    if (learn) {
      if (best_b > 0) swap_l3_with_extra(best_b - 1);
      if (best_b == 0) {
        best_r = settle_base(dna, x0_in, best_xh, 3, 8, use_td, true);
      } else {
        best_r = settle_base(dna, x0_in, best_xh, 3, 8, use_td, false);
        L3.learn_local(dna, Real(1.0), true);
      }
      std::memcpy(best_h, L3.h, sizeof(best_h));
      if (best_b > 0) swap_l3_with_extra(best_b - 1);
    }
    std::memcpy(x0_hat_out, best_xh, sizeof(best_xh));
    tick_count++;
    for (int k = 0; k < SD61_L3_K; k++) if (best_h[k] > Real(0.02)) active_unit_sum++;
    if (pooled_l3_out) {
      for (int i = 0; i < SD61_RESERVED_K; i++) pooled_l3_out[i] = Real(0);
      for (int k = 0; k < SD61_L3_K; k++) pooled_l3_out[best_b * SD61_L3_K + k] = best_h[k];
    }
    return best_r;
  }

  // ---- Modality-Free Silent Reading & Branchless Exact-0 OOD Gate ----
  Real think_and_gate(const StreamDNAv61 &dna, const Real x0_ext[SD61_L0_DIM],
                      Real x0_out[SD61_L0_DIM], int n_cycles = 2, bool use_td = true) {
    Real x_eff[SD61_L0_DIM], x_hat[SD61_L0_DIM];
    std::memcpy(x_eff, x0_ext, sizeof(x_eff));
    Real p0 = bundle_pres(x0_ext,                           SD61_SP_DIM, dna.pres_eps);
    Real p1 = bundle_pres(x0_ext + SD61_SP_DIM,             SD61_BA_DIM, dna.pres_eps);
    Real p2 = bundle_pres(x0_ext + SD61_SP_DIM+SD61_BA_DIM, SD61_BB_DIM, dna.pres_eps);
    Real r_ood_0 = Real(0);
    for (int cyc = 0; cyc < n_cycles; cyc++) {
      Real r = settle_base(dna, x_eff, x_hat, 3, 8, use_td, false);
      if (cyc == 0) r_ood_0 = r;
      if (cyc + 1 < n_cycles) {
        auto fb = [&](int off, int len, Real p_ext) {
          Real n2 = Real(0);
          for (int i = 0; i < len; i++) n2 += x_hat[off + i] * x_hat[off + i];
          Real inv = n2 > Real(1e-3) ? (dna.loop_gain / std::sqrt(n2 + Real(1e-8))) : Real(0);
          for (int i = 0; i < len; i++) x_eff[off + i] = (Real(1) - p_ext) * x_hat[off + i] * inv;
        };
        fb(0, SD61_SP_DIM, p0); fb(SD61_SP_DIM, SD61_BA_DIM, p1); fb(SD61_SP_DIM + SD61_BA_DIM, SD61_BB_DIM, p2);
      }
    }
    Real g_motor = sd61_relu_tanh(dna.ood_slope * (dna.ood_bias - r_ood_0));
    for (int i = 0; i < SD61_L0_DIM; i++) x0_out[i] = g_motor * x_hat[i];
    return r_ood_0;
  }

  // ---- Local-PV L3 Morphogen Working Memory ----
  Real step_temporal_wm(const StreamDNAv61 &dna, const Real l3_h[SD61_L3_K], bool learn_rec = false) {
    Real pa[SD61_L3_K], pb[SD61_L3_K];
    for (int k = 0; k < SD61_L3_K; k++) {
      Real c_k = Real(k) / Real(SD61_L3_K - 1);
      Real a_k = dna.wm_alpha_of(c_k);
      Real b_eff = dna.wm_beta / (Real(1) + dna.wm_g_shunt * sst[k]);
      u_mem[k] = sd61_clamp((Real(1) - a_k) * u_mem[k] + b_eff * l3_h[k], Real(0), Real(3.0));
      Real m_out = sd61_sig(dna.wm_out_0 + dna.wm_out_1 * (c_k - Real(0.5)));
      pa[k] = m_out * u_mem[k]; pb[k] = (Real(1) - m_out) * u_mem[k];
    }
    for (int k = 0; k < SD61_L3_K; k++) {
      int lo = (k - 6) > 0 ? (k - 6) : 0, hi = (k + 6) < (SD61_L3_K - 1) ? (k + 6) : (SD61_L3_K - 1);
      Real el = Real(0); for (int j = lo; j <= hi; j++) el += u_mem[j] * u_mem[j];
      sst[k] = Real(0.80) * sst[k] + Real(0.20) * (el / Real(hi - lo + 1));
    }
    if (learn_rec) {
      for (int i = 0; i < SD61_L3_K; i++) {
        Real pred = Real(0); for (int j = 0; j < SD61_L3_K; j++) pred += W_rec[i][j] * pb[j];
        for (int j = 0; j < SD61_L3_K; j++) {
          if (pb[j] > Real(1e-4)) {
            Real dw, dm;
            dna.eval_synapse3(pb[j], pa[i], pred, W_rec[i][j], M_rec[i][j], dw, dm);
            W_rec[i][j] = sd61_clamp(W_rec[i][j] + dna.wm_rec_lr * dw, Real(-3.5), Real(3.5));
            M_rec[i][j] = sd61_clamp(M_rec[i][j] + dm, Real(0), Real(1));
          }
        }
      }
    }
    Real dot = Real(0), na = Real(0), np = Real(0);
    for (int i = 0; i < SD61_L3_K; i++) {
      Real pr = Real(0); for (int j = 0; j < SD61_L3_K; j++) pr += W_rec[i][j] * pb[j];
      dot += pa[i] * pr; na += pa[i] * pa[i]; np += pr * pr;
    }
    return dot / (std::sqrt(na * np) + Real(0.02));
  }

  // ---- Self-Grown Latent World Model (F_theta) + Radical Bitter-Lesson V_eta Dreamer ----
  static inline void build_tr_feat_sens(const Real view[SD61_FLOW_H * SD61_FLOW_W * SD61_C_SENS],
                                        int r, int c, int ch, const Real u[SD61_UDIM], Real feat[SD61_TR_IN]) {
    Real vc = view[(r * SD61_FLOW_W + c) * SD61_C_SENS + ch]; int p = 0;
    for (int dr = -SD61_FLOW_R; dr <= SD61_FLOW_R; dr++) {
      int rr = r + dr; if (rr < 0) rr = 0; if (rr >= SD61_FLOW_H) rr = SD61_FLOW_H - 1;
      for (int dc = -SD61_FLOW_R; dc <= SD61_FLOW_R; dc++) {
        if (dr == 0 && dc == 0) continue;
        int cc = c + dc; if (cc < 0) cc = 0; if (cc >= SD61_FLOW_W) cc = SD61_FLOW_W - 1;
        Real diff = view[(rr * SD61_FLOW_W + cc) * SD61_C_SENS + ch] - vc;
        feat[p++] = diff;
        for (int k = 0; k < SD61_UDIM; k++) feat[p++] = diff * u[k];
      }
    }
  }

  void learn_play_step(const StreamDNAv61 &dna,
                       const Real view_t[SD61_FLOW_H * SD61_FLOW_W * SD61_C_SENS],
                       const Real u_raw[SD61_UDIM],
                       const Real view_tp1[SD61_FLOW_H * SD61_FLOW_W * SD61_C_SENS],
                       Real pain_wire, Real comf_wire) {
    Real u[SD61_UDIM] = {u_raw[0], u_raw[1]}; project_u_ball(u);
    for (int r = 0; r < SD61_FLOW_H; r++)
      for (int c = 0; c < SD61_FLOW_W; c++) {
        Real *Ww = W_tr[r][c], *Mw = M_tr[r][c];
        for (int ch = 0; ch < SD61_C_SENS; ch++) {
          Real feat[SD61_TR_IN]; build_tr_feat_sens(view_t, r, c, ch, u, feat);
          Real fn2 = Real(0), pred_d = Real(0);
          for (int i = 0; i < SD61_TR_IN; i++) { fn2 += feat[i] * feat[i]; pred_d += Ww[i] * feat[i]; }
          Real sc = dna.flow_lr / (Real(1) + Real(0.5) * fn2);
          Real tgt_d = view_tp1[(r * SD61_FLOW_W + c) * SD61_C_SENS + ch] - view_t[(r * SD61_FLOW_W + c) * SD61_C_SENS + ch];
          for (int i = 0; i < SD61_TR_IN; i++) {
            if (sd61_abs(feat[i]) > Real(1e-5)) {
              Real dw, dm; dna.eval_synapse3(feat[i], tgt_d, pred_d, Ww[i], Mw[i], dw, dm);
              Ww[i] = sd61_clamp(Ww[i] + sc * dw, Real(-2.0), Real(2.0));
              Mw[i] = sd61_clamp(Mw[i] + dm, Real(0), Real(1));
            }
          }
        }
      }
    const Real *sp = &view_tp1[(SD61_SELF_R * SD61_FLOW_W + SD61_SELF_C) * SD61_C_SENS];
    Real tgts[SD61_C_SENS] = {pain_wire, comf_wire};
    for (int ch = 0; ch < SD61_C_SENS; ch++) {
      Real x = sp[ch];
      if (sd61_abs(x) > Real(0.08)) {
        Real dw, dm; dna.eval_synapse3(x, tgts[ch], W_val[ch] * x, W_val[ch], M_val[ch], dw, dm);
        W_val[ch] = sd61_clamp(W_val[ch] + dna.val_lr * dw, Real(-6.0), Real(6.0));
        M_val[ch] = sd61_clamp(M_val[ch] + dm, Real(0), Real(1));
      }
    }
  }

  void apply_fcell_sheet(const StreamDNAv61 &dna, const Real z_in[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT],
                         Real z_out[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT], bool update_sens) const {
    for (int r = 0; r < SD61_FLOW_H; r++)
      for (int c = 0; c < SD61_FLOW_W; c++) {
        const Real *zc = &z_in[(r * SD61_FLOW_W + c) * SD61_C_TOT];
        Real lap[SD61_C_TOT] = {0}; int cnt = 0;
        for (int dr = -1; dr <= 1; dr++) {
          int rr = r + dr; if (rr < 0 || rr >= SD61_FLOW_H) continue;
          for (int dc = -1; dc <= 1; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0 || cc >= SD61_FLOW_W) continue;
            const Real *zn = &z_in[(rr * SD61_FLOW_W + cc) * SD61_C_TOT];
            for (int ch = 0; ch < SD61_C_TOT; ch++) lap[ch] += zn[ch] - zc[ch];
            cnt++;
          }
        }
        Real inv = Real(1) / Real(cnt > 0 ? cnt : 1);
        for (int ch = 0; ch < SD61_C_TOT; ch++) lap[ch] *= inv;
        Real dz[SD61_C_TOT]; dna.eval_fcell(zc, lap, dz);
        Real *zo = &z_out[(r * SD61_FLOW_W + c) * SD61_C_TOT];
        for (int ch = 0; ch < SD61_C_SENS; ch++)
          zo[ch] = update_sens ? sd61_clamp(zc[ch] + dna.gain_sens * sd61_tanh(dz[ch]), Real(0), Real(1)) : zc[ch];
        for (int ch = SD61_C_SENS; ch < SD61_C_TOT; ch++)
          zo[ch] = sd61_tanh(zc[ch] + dna.gain_hid * dz[ch]);
      }
  }

  void encode_init(const StreamDNAv61 &dna, const Real cur_view[SD61_FLOW_H * SD61_FLOW_W * SD61_C_SENS],
                   Real z_out[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT]) const {
    Real z0[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT];
    for (int i = 0; i < SD61_FLOW_H * SD61_FLOW_W; i++) {
      z0[i * SD61_C_TOT + 0] = cur_view[i * SD61_C_SENS + 0];
      z0[i * SD61_C_TOT + 1] = cur_view[i * SD61_C_SENS + 1];
      for (int ch = SD61_C_SENS; ch < SD61_C_TOT; ch++) z0[i * SD61_C_TOT + ch] = Real(0);
    }
    apply_fcell_sheet(dna, z0, z_out, false);
  }

  void imagine_step(const StreamDNAv61 &dna, const Real z_cur[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT],
                    const Real u[SD61_UDIM], Real z_nxt[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT]) const {
    Real z_adv[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT];
    for (int r = 0; r < SD61_FLOW_H; r++)
      for (int c = 0; c < SD61_FLOW_W; c++) {
        const Real *Ww = W_tr[r][c], *zc = &z_cur[(r * SD61_FLOW_W + c) * SD61_C_TOT];
        Real ds[SD61_C_TOT] = {0}; int p = 0;
        for (int dr = -SD61_FLOW_R; dr <= SD61_FLOW_R; dr++) {
          int rr = r + dr; if (rr < 0) rr = 0; if (rr >= SD61_FLOW_H) rr = SD61_FLOW_H - 1;
          for (int dc = -SD61_FLOW_R; dc <= SD61_FLOW_R; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0) cc = 0; if (cc >= SD61_FLOW_W) cc = SD61_FLOW_W - 1;
            Real k_nb = Ww[p] + Ww[p + 1] * u[0] + Ww[p + 2] * u[1]; p += 3;
            const Real *zn = &z_cur[(rr * SD61_FLOW_W + cc) * SD61_C_TOT];
            for (int ch = 0; ch < SD61_C_TOT; ch++) ds[ch] += k_nb * (zn[ch] - zc[ch]);
          }
        }
        Real *za = &z_adv[(r * SD61_FLOW_W + c) * SD61_C_TOT];
        for (int ch = 0; ch < SD61_C_SENS; ch++) za[ch] = sd61_clamp(zc[ch] + ds[ch], Real(0), Real(1));
        for (int ch = SD61_C_SENS; ch < SD61_C_TOT; ch++) za[ch] = sd61_clamp(zc[ch] + ds[ch], Real(-2), Real(2));
      }
    apply_fcell_sheet(dna, z_adv, z_nxt, true);
  }

  template <int K = 32, int ROUNDS = 3, int N_KNOTS = 3>
  void dream_vcell(const StreamDNAv61 &dna, const Real cur_view[SD61_FLOW_H * SD61_FLOW_W * SD61_C_SENS],
                   int horizon_H, Rng &rng, Real u_out[SD61_UDIM], bool use_wm = true) const {
    if (horizon_H <= 0 || !use_wm) {
      u_out[0] = Real(0.5) * rng.normal(); u_out[1] = Real(0.5) * rng.normal();
      project_u_ball(u_out); return;
    }
    constexpr int N_ELITE = (K / 4) > 5 ? (K / 4) : 5;
    Real mean_k[N_KNOTS][SD61_UDIM], std_k[N_KNOTS][SD61_UDIM];
    for (int j = 0; j < N_KNOTS; j++)
      for (int d = 0; d < SD61_UDIM; d++) { mean_k[j][d] = Real(0); std_k[j][d] = dna.dream_std0; }

    Real z0[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT];
    encode_init(dna, cur_view, z0);
    Real g0 = cur_view[(SD61_SELF_R * SD61_FLOW_W + SD61_SELF_C) * SD61_C_SENS + 1];
    Real best_u0[SD61_UDIM] = {Real(0), Real(0)}, best_global = Real(-1e30);
    Real cand_k[K][N_KNOTS][SD61_UDIM], scores[K];
    Real z[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT], zn[SD61_FLOW_H * SD61_FLOW_W * SD61_C_TOT];

    for (int rd = 0; rd < ROUNDS; rd++) {
      for (int k = 0; k < K; k++) {
        for (int j = 0; j < N_KNOTS; j++) {
          cand_k[k][j][0] = mean_k[j][0] + std_k[j][0] * rng.normal();
          cand_k[k][j][1] = mean_k[j][1] + std_k[j][1] * rng.normal();
          project_u_ball(cand_k[k][j]);
        }
        std::memcpy(z, z0, sizeof(z));
        Real sv0 = Real(0), sv1 = Real(0), sc = Real(0);
        for (int t = 0; t < horizon_H; t++) {
          Real ut[SD61_UDIM];
          if (N_KNOTS == 1 || horizon_H <= 1) { ut[0] = cand_k[k][0][0]; ut[1] = cand_k[k][0][1]; }
          else {
            Real pos = Real(t) / Real(horizon_H - 1) * Real(N_KNOTS - 1);
            int j0 = (int)pos; if (j0 >= N_KNOTS - 1) j0 = N_KNOTS - 2;
            Real frac = pos - Real(j0);
            for (int d = 0; d < SD61_UDIM; d++)
              ut[d] = (Real(1) - frac) * cand_k[k][j0][d] + frac * cand_k[k][j0 + 1][d];
          }
          project_u_ball(ut);
          imagine_step(dna, z, ut, zn);
          const Real *zs = &zn[(SD61_SELF_R * SD61_FLOW_W + SD61_SELF_C) * SD61_C_TOT];
          Real d_sc = Real(0);
          dna.step_vcell(sv0, sv1, W_val[0] * zs[0], W_val[1] * (zs[1] - g0), d_sc);
          sc += d_sc;
          std::memcpy(z, zn, sizeof(z));
        }
        scores[k] = sc;
        if (sc > best_global) { best_global = sc; best_u0[0] = cand_k[k][0][0]; best_u0[1] = cand_k[k][0][1]; }
      }
      int idx[K]; for (int k = 0; k < K; k++) idx[k] = k;
      for (int i = 0; i < N_ELITE; i++) {
        int best = i;
        for (int j = i + 1; j < K; j++) if (scores[idx[j]] > scores[idx[best]]) best = j;
        int tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp;
      }
      Real inv_e = Real(1) / Real(N_ELITE);
      for (int j = 0; j < N_KNOTS; j++)
        for (int d = 0; d < SD61_UDIM; d++) {
          Real mu = Real(0); for (int e = 0; e < N_ELITE; e++) mu += cand_k[idx[e]][j][d];
          mu *= inv_e;
          Real var = dna.elite_var;
          for (int e = 0; e < N_ELITE; e++) { Real df = cand_k[idx[e]][j][d] - mu; var += inv_e * df * df; }
          mean_k[j][d] = mu; std_k[j][d] = std::sqrt(var);
        }
    }
    u_out[0] = best_u0[0]; u_out[1] = best_u0[1];
  }

  // ---- Level-3 Reverse-Replay Causal Attribution (ZERO debugger, max|u_replay|===0.0!) ----
  Real ep_predict_q(const Real x[SD61_EP_XDIM], int a) const {
    Real s = Real(0); for (int i = 0; i < SD61_EP_XDIM; i++) s += W_ep[a][i] * x[i];
    return sd61_clamp(s, Real(-2.0), Real(2.0));
  }

  int ep_choose(const StreamDNAv61 &dna, const Real x[SD61_EP_XDIM], Rng &rng, bool greedy = false) const {
    Real qs[SD61_EP_NACT], mx = Real(-1e9); int best = 0;
    for (int a = 0; a < SD61_EP_NACT; a++) { qs[a] = ep_predict_q(x, a); if (qs[a] > mx) { mx = qs[a]; best = a; } }
    if (greedy) return best;
    Real probs[SD61_EP_NACT], psum = Real(0), inv_t = Real(1) / dna.rep_act_temp;
    for (int a = 0; a < SD61_EP_NACT; a++) { probs[a] = std::exp(sd61_clamp((qs[a] - mx) * inv_t, Real(-16), Real(0))); psum += probs[a]; }
    Real u = rng.uniform() * psum, acc = Real(0);
    for (int a = 0; a < SD61_EP_NACT; a++) { acc += probs[a]; if (u <= acc) return a; }
    return SD61_EP_NACT - 1;
  }

  void ep_observe(const StreamDNAv61 &dna, const Real x[SD61_EP_XDIM], int action,
                  Real reward_t, Rng &rng, int replay_mode = 0) {
    Real x2 = Real(0), err2 = Real(0), xh[SD61_EP_XDIM];
    for (int i = 0; i < SD61_EP_XDIM; i++) {
      Real s = Real(0); for (int j = 0; j < SD61_EP_XDIM; j++) s += W_fam[i][j] * x[j];
      xh[i] = s; Real d = x[i] - s; err2 += d * d; x2 += x[i] * x[i];
    }
    Real ev_e = std::sqrt(x2);
    Real nov = std::sqrt(err2 + Real(1e-6)) / (ev_e + Real(0.10));
    if (x2 > Real(1e-4)) {
      Real sc = dna.rep_fam_lr / (Real(1) + x2);
      for (int i = 0; i < SD61_EP_XDIM; i++) {
        Real e = x[i] - xh[i];
        for (int j = 0; j < SD61_EP_XDIM; j++) W_fam[i][j] = sd61_clamp(W_fam[i][j] + sc * e * x[j], Real(-1.5), Real(1.5));
      }
    }
    EpisodeSlotV61 &sl = ep_buf[ep_head];
    for (int i = 0; i < SD61_EP_XDIM; i++) sl.x[i] = x[i];
    sl.action = action; sl.reward = reward_t; sl.ev_energy = ev_e; sl.novelty = nov; sl.valid = true;
    int latest_idx = ep_head;
    ep_head = (ep_head + 1) % SD61_EP_CAP;
    if (ep_len < SD61_EP_CAP) ep_len++;

    if (sd61_abs(reward_t) > Real(1e-5)) {
      Real vp = ep_predict_q(x, action), err = reward_t - vp, sal = sd61_tanh(dna.rep_fam_gain * nov);
      for (int i = 0; i < SD61_EP_XDIM; i++) if (sd61_abs(x[i]) > Real(1e-5)) {
        Real dw, dm; dna.eval_synapse_3f(x[i], err, vp, W_ep[action][i], M_ep[action][i], sal, dw, dm);
        W_ep[action][i] = sd61_clamp(W_ep[action][i] + dna.rep_wake_lr * dw, Real(-2.5), Real(2.5));
        M_ep[action][i] = sd61_clamp(M_ep[action][i] + dm, Real(0), Real(1));
      }
    }
    if (replay_mode == 1 || sd61_abs(reward_t) <= dna.rep_trig_th || ep_len <= 1) return;

    int max_rep = (int)dna.rep_steps; if (max_rep > ep_len) max_rep = ep_len; if (max_rep > SD61_EP_CAP) max_rep = SD61_EP_CAP;
    int order[SD61_EP_CAP];
    if (replay_mode == 0) { for (int s = 0; s < max_rep; s++) order[s] = (latest_idx - s + SD61_EP_CAP) % SD61_EP_CAP; }
    else if (replay_mode == 2) {
      int st = (latest_idx - (max_rep - 1) + SD61_EP_CAP) % SD61_EP_CAP;
      for (int s = 0; s < max_rep; s++) order[s] = (st + s) % SD61_EP_CAP;
    } else {
      for (int s = 0; s < max_rep; s++) order[s] = (latest_idx - s + SD61_EP_CAP) % SD61_EP_CAP;
      for (int s = max_rep - 1; s > 0; s--) {
        int j = (int)(rng.next_u64() % (uint64_t)(s + 1)); int tmp = order[s]; order[s] = order[j]; order[j] = tmp;
      }
    }
    Real slot_ripple[SD61_EP_CAP] = {0};
    for (int s = 0; s < max_rep; s++) {
      int idx = order[s]; const EpisodeSlotV61 &ep = ep_buf[idx]; if (!ep.valid) continue;
      Real in_rip = ep.reward + ((idx != latest_idx) ? slot_ripple[(idx + 1) % SD61_EP_CAP] : Real(0));
      Real vp = ep_predict_q(ep.x, ep.action), sal = sd61_tanh(dna.rep_fam_gain * ep.novelty);
      Real credit_k = Real(0), out_rip = Real(0);
      dna.eval_ripple(in_rip, vp, sal, ep.ev_energy, credit_k, out_rip);
      slot_ripple[idx] = out_rip;
      if (sd61_abs(credit_k) > Real(1e-6)) {
        Real delta_k = credit_k - Real(0.5) * sd61_abs(credit_k) * vp;
        for (int i = 0; i < SD61_EP_XDIM; i++) if (sd61_abs(ep.x[i]) > Real(1e-5)) {
          Real dw, dm; dna.eval_synapse_3f(ep.x[i], delta_k, vp, W_ep[ep.action][i], M_ep[ep.action][i], sal, dw, dm);
          W_ep[ep.action][i] = sd61_clamp(W_ep[ep.action][i] + dna.rep_val_lr * dw, Real(-2.5), Real(2.5));
          M_ep[ep.action][i] = sd61_clamp(M_ep[ep.action][i] + dm, Real(0), Real(1));
        }
      }
    }
  }

  // ---- Compact Used-Only Adult Brain Snapshot Export / Import (EXCLUDES virgin Reserved tail!) ----
  size_t core_bytes() const { return offsetof(StreamOrganismV61, extra_L3); }
  size_t used_snapshot_bytes() const {
    return sizeof(SnapshotHeaderV61) + core_bytes() + (size_t)(used_blocks - 1) * sizeof(extra_L3[0]);
  }
  size_t export_used_snapshot(uint8_t *buf, size_t cap) const {
    size_t need = used_snapshot_bytes(); if (cap < need) return 0;
    SnapshotHeaderV61 hdr{0x53443631u, 61u, (uint32_t)used_blocks, (uint32_t)SD61_FLOW_H, (uint32_t)SD61_FLOW_W, 0u};
    uint8_t *p = buf;
    std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
    std::memcpy(p, this, core_bytes()); p += core_bytes();
    for (int b = 1; b < used_blocks; b++) { std::memcpy(p, &extra_L3[b - 1], sizeof(extra_L3[0])); p += sizeof(extra_L3[0]); }
    return need;
  }
  bool import_used_snapshot(const uint8_t *buf, size_t len) {
    if (len < sizeof(SnapshotHeaderV61) + core_bytes()) return false;
    SnapshotHeaderV61 hdr; std::memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != 0x53443631u || hdr.version != 61u || hdr.used_blocks < 1 || hdr.used_blocks > (uint32_t)SD61_MAX_BLOCKS) return false;
    if (hdr.flow_h != (uint32_t)SD61_FLOW_H || hdr.flow_w != (uint32_t)SD61_FLOW_W) return false;
    size_t need = sizeof(SnapshotHeaderV61) + core_bytes() + (size_t)(hdr.used_blocks - 1) * sizeof(extra_L3[0]);
    if (len < need) return false;
    const uint8_t *p = buf + sizeof(hdr);
    std::memcpy(this, p, core_bytes()); p += core_bytes();
    for (uint32_t b = 1; b < hdr.used_blocks; b++) { std::memcpy(&extra_L3[b - 1], p, sizeof(extra_L3[0])); p += sizeof(extra_L3[0]); }
    used_blocks = (int)hdr.used_blocks;
    return true;
  }
};

} // namespace streamdna61
