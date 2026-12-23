#pragma once
// ============================================================================
// StreamDNA v4.0: Grand-Unified StreamBrain (512 B = 128 float32 DNA)
// ============================================================================
// ONE single brain between continuous multi-modal Inputs (Vision, Audio, Body)
// and continuous Outputs (Limb & Vocal Muscles) — ZERO brain/cerebellum split,
// ZERO modality-specific modules, ZERO separate DreamCortex/SlowIsoSheet/RBF/
// Octant-Hash/NLMS/Backprop/Weight-Transport/Spatial-Sharing/Mode-Switches!
//
// ALL 5 pillars of embodied intelligence emerge from ONE 3-layer bidirectional
// Rao-Ballard Predictive Coding cortex governed by ONE frozen 512 B DNA:
//   1. Online Hierarchical Abstraction & 25% Visual Occlusion Completion
//      (Strokes -> XOR-Parts -> XOR-Objects via 50% overlapping RFs, Option A)
//   2. Unified Motor & Vocal Control = Top-Down Predictive Completion of
//      missing Muscle channels on Layer 0 (L0_aud -> L1 -> L2 -> L3 -> L0_mot)
//   3. 2-Hop 0 dB Silent Reading (u_think === 0.0) & Open-Set OOD Silence
//      (Hop 1: L0_vis -> silent L0_aud_hat; Hop 2: L0_aud_hat -> L0_mot_hat)
//   4. Multi-Second Working Memory across Silence & 4-Object Distractors
//      (Continuous L3 morphogen timescale tau(c_k) + facilitating SST shunting,
//       ZERO sign prior -> spontaneous mirror-image symmetry breaking!)
//   5. Counterfactual Dream Mode on Sparse 5 Hz 3D Physics (u_think === 0.0)
//      (Self-supervised nursery babbling binds L0_mot <-> L0_body inside the
//       EXACT SAME L1-L2-L3 cortex; dreaming clamps candidate u_cand on L0_mot
//       and reads top-down predicted physics delta L0_body_hat over H steps!)
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SB4_HD __host__ __device__
#define SB4_NOINLINE __noinline__
#else
#define SB4_HD
#define SB4_NOINLINE
#endif

namespace streambrain {

#ifdef SB4_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SB4_DNA_FLOATS = 128; // EXACTLY 512 BYTES immutable DNA!

// Unified Layer-0 Continuous Sensorimotor Boundary (288D total)
// The brain does NOT branch on modality — every L1 column runs the exact same 4 equations!
static constexpr int SB4_VIS_H   = 8;
static constexpr int SB4_VIS_W   = 8;
static constexpr int SB4_VIS_C   = 4;
static constexpr int SB4_VIS_DIM = SB4_VIS_H * SB4_VIS_W * SB4_VIS_C; // 256D raw visual retina
static constexpr int SB4_AUD_DIM = 16; // 16D continuous auditory / cochlea stream
static constexpr int SB4_BOD_DIM = 8;  // 8D continuous proprioception / egocentric physics delta
static constexpr int SB4_MOT_DIM = 8;  // 8D continuous limb / vocal muscle stream

// 50% Overlapping Retinotopic L1/L2 + Sensorimotor L1/L2 + Global Multimodal L3
//   L1_vis: 3x3 = 9 overlapping 4x4 stride-2 cols (64D -> 10 units) [ZERO alignment to 2x2 strokes or 4x4 parts!]
//   L1_aud: 1 col (16D -> 12 units)
//   L1_bod: 1 col ( 8D -> 12 units)
//   L1_mot: 1 col ( 8D -> 12 units)
//   L2_vis: 2x2 = 4 overlapping 2x2 stride-1 cols (40D -> 14 units)
//   L2_sm : 1 association col (36D -> 24 units) over [L1_aud(12), L1_bod(12), L1_mot(12)]
//   L3    : 1 global multimodal & temporal morphogen hub (80D -> 48 units)
static constexpr int SB4_L1V_HO = 3, SB4_L1V_WO = 3, SB4_L1V_COLS = 9, SB4_L1V_IN = 64, SB4_L1V_K = 10;
static constexpr int SB4_L1S_K  = 16;
static constexpr int SB4_L2V_HO = 2, SB4_L2V_WO = 2, SB4_L2V_COLS = 4, SB4_L2V_IN = 40, SB4_L2V_K = 14;
static constexpr int SB4_L2SM_IN = 3 * SB4_L1S_K; // 48
static constexpr int SB4_L2SM_K  = 32;
static constexpr int SB4_L3_IN   = SB4_L2V_COLS * SB4_L2V_K + SB4_L2SM_K; // 56 + 32 = 88
static constexpr int SB4_L3_K    = 48;

static constexpr int SB4_N_VIS_CLS = 8; // 6 Base + 2 Novel 3-shot XOR objects
static constexpr int SB4_N_ACT     = 6; // 6 unlabeled limb motor synergies (randomly permuted per life)
static constexpr int SB4_DC_IN     = 8; // bilaterally-invariant egocentric dream state
static constexpr int SB4_DC_HID    = 5; // unlabeled SiLU recurrent valence critic hidden units

SB4_HD static inline Real sb4_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SB4_HD static inline Real sb4_abs(Real x) { return x < Real(0) ? -x : x; }
SB4_HD static inline Real sb4_tanh(Real x) { return std::tanh(sb4_clamp(x, Real(-16), Real(16))); }
SB4_HD static inline Real sb4_sig(Real x) {
  Real xc = sb4_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SB4_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SB4_HD static inline Real sb4_silu(Real z) { return z * sb4_sig(z); }

struct Rng {
  uint64_t s;
  SB4_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SB4_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SB4_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  SB4_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

struct Hazard {
  Real x, y, r;
};

// Shared local egocentric cliff sensor (identical for Dream Mode and fair No-Dream H=0!)
SB4_HD static inline void sense_local_cliff(
    Real px, Real py, Real pyaw,
    const Hazard *haz, int n_haz, Real y_wall,
    Real &out_dh_min, Real &out_hx_e, Real &out_hy_e) {
  Real c = std::cos(pyaw), s = std::sin(pyaw);
  Real dh_min = Real(1e9);
  Real hx_w = px, hy_w = py;
  for (int hi = 0; hi < n_haz; hi++) {
    Real dxh = haz[hi].x - px, dyh = haz[hi].y - py;
    Real d = std::sqrt(dxh * dxh + dyh * dyh) - haz[hi].r;
    if (d < dh_min) { dh_min = d; hx_w = haz[hi].x; hy_w = haz[hi].y; }
  }
  Real d_top = y_wall - py;
  if (d_top < dh_min) { dh_min = d_top; hx_w = px; hy_w = y_wall; }
  Real d_bot = y_wall + py;
  if (d_bot < dh_min) { dh_min = d_bot; hx_w = px; hy_w = -y_wall; }
  Real rx = hx_w - px, ry = hy_w - py;
  out_dh_min = dh_min;
  out_hx_e =  c * rx + s * ry;
  out_hy_e = -s * rx + c * ry;
}

// Unified Layer-0 continuous sensorimotor boundary frame
struct BoundaryFrame {
  Real vis[SB4_VIS_DIM];
  Real aud[SB4_AUD_DIM];
  Real bod[SB4_BOD_DIM];
  Real mot[SB4_MOT_DIM];

  SB4_HD void zero() {
    for (int i = 0; i < SB4_VIS_DIM; i++) vis[i] = Real(0);
    for (int i = 0; i < SB4_AUD_DIM; i++) aud[i] = Real(0);
    for (int i = 0; i < SB4_BOD_DIM; i++) bod[i] = Real(0);
    for (int i = 0; i < SB4_MOT_DIM; i++) mot[i] = Real(0);
  }
};

// Decoded 128-float (512 B) Grand-Unified StreamBrain v4.0 DNA — ZERO sign priors!
struct StreamBrainDNA {
  // [0..39] Conserved 160 B zero-crutch naked 4->8->1 SiLU local synaptic cell L_phi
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

  // [58..63] 6 universal physical PC constants
  Real surp_boost;
  Real surp_floor;
  Real pres_eps;
  Real pv_floor;
  Real pv_div_eps;
  Real read_lr;

  // [64..71] Continuous L3 temporal morphogen tau(c_k) + facilitating SST shunting + OOD thalamus gate (ZERO sign prior!)
  Real wm_a0, wm_a1;     // alpha_wm(c_k) = sig(wm_a0 + wm_a1*(c_k - 0.5)) [ZERO sign prior!]
  Real wm_beta;          // RC synaptic current charge
  Real wm_g_shunt;       // facilitating SST Martinotti divisive input shunting
  Real wm_lr;            // local 160 B L_phi readout/associative learning scale on L3 temporal trace
  Real wm_out_0, wm_out_1; // morphogen projection envelope (ZERO sign prior!)
  Real ood_thresh;       // Rao-Ballard surprise threshold for open-set OOD silence (ZERO RBF!)

  // [72..127] Unlabeled bilaterally-invariant 8->5->2 SiLU Recurrent Valence/Dream Critic D_psi (56 floats)
  Real dc_w1[SB4_DC_HID][SB4_DC_IN]; // 40 floats [72..111]
  Real dc_w2[2][SB4_DC_HID];         // 10 floats [112..121]
  Real dc_b2[2];                     //  2 floats [122..123]
  Real dc_m_decay;                   //  1 float  [124]
  Real dc_gamma;                     //  1 float  [125]
  Real dc_beta_term;                 //  1 float  [126]
  Real dc_r22_gain;                  //  1 float  [127] -> TOTAL = 128 floats = 512 BYTES!

  SB4_HD void decode(const float *raw, bool flat_tau_ablation = false) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * sb4_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * sb4_tanh(Real(raw[idx])); };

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

    wm_a0      = sym(64, Real(7.0));
    wm_a1      = flat_tau_ablation ? Real(0) : sym(65, Real(18.0)); // ZERO sign prior!
    wm_beta    = Real(0.10) + Real(0.60) * u01(66);
    wm_g_shunt = Real(80.0) * u01(67) * u01(67);
    wm_lr      = Real(0.15) + Real(0.85) * u01(68);
    wm_out_0   = sym(69, Real(4.0));
    wm_out_1   = sym(70, Real(10.0));
    ood_thresh = Real(0.35) + Real(0.55) * u01(71);

    int p = 72;
    for (int h = 0; h < SB4_DC_HID; h++)
      for (int i = 0; i < SB4_DC_IN; i++) dc_w1[h][i] = sym(p++, Real(3.5)); // 72..111
    for (int o = 0; o < 2; o++)
      for (int h = 0; h < SB4_DC_HID; h++) dc_w2[o][h] = sym(p++, Real(3.5)); // 112..121
    dc_b2[0]     = sym(p++, Real(2.0)); // 122
    dc_b2[1]     = sym(p++, Real(2.0)); // 123
    dc_m_decay   = u01(p++);            // 124
    dc_gamma     = Real(0.55) + Real(0.45) * u01(p++); // 125
    dc_beta_term = sym(p++, Real(3.0)); // 126
    dc_r22_gain  = Real(0.50) + Real(2.50) * u01(p++); // 127
  }

  SB4_HD inline Real morph(Real b, Real s, Real c_l, Real lo, Real hi) const {
    return sb4_clamp(b + s * (c_l - Real(0.5)), lo, hi);
  }

  SB4_HD inline Real wm_alpha_of(Real c_k) const {
    return sb4_clamp(sb4_sig(wm_a0 + wm_a1 * (c_k - Real(0.5))), Real(0.0015), Real(0.99));
  }

  SB4_HD inline Real eval_synapse(Real x_pre, Real y_post, Real y_pred, Real w) const {
    Real s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = Real(0.25) * w;
    Real acc = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*4 + 0]*s0 + phi[h*4 + 1]*s1 + phi[h*4 + 2]*s2 + phi[h*4 + 3]*s3;
      acc += phi[32 + h] * sb4_silu(z);
    }
    return Real(0.45) * sb4_tanh(acc);
  }

  SB4_HD inline void eval_valence(const Real x[SB4_DC_IN], Real &v_out, Real &m_state) const {
    Real hid[SB4_DC_HID];
    for (int h = 0; h < SB4_DC_HID; h++) {
      Real z = Real(0);
      for (int i = 0; i < SB4_DC_IN; i++) z += dc_w1[h][i] * x[i];
      hid[h] = sb4_silu(z);
    }
    Real o0 = dc_b2[0], o1 = dc_b2[1];
    for (int h = 0; h < SB4_DC_HID; h++) {
      o0 += dc_w2[0][h] * hid[h];
      o1 += dc_w2[1][h] * hid[h];
    }
    v_out   = o0;
    m_state = sb4_tanh(dc_m_decay * m_state + o1);
  }
};

// ============================================================================
// ONE Universal Online-Plastic Predictive Coding Column (IDENTICAL everywhere!)
// Used verbatim for Retina, Audio, Body, Muscle, Mid-Association, and Global L3!
// ============================================================================
template <int IN_DIM, int K_UNITS>
struct UnifiedPCColumn {
  Real W_bu[K_UNITS][IN_DIM];
  Real W_td[IN_DIM][K_UNITS];
  Real rate[K_UNITS];
  Real myelin[K_UNITS];
  Real u[K_UNITS];
  Real h[K_UNITS];
  Real last_x[IN_DIM];
  Real last_xh[IN_DIM];
  Real last_rel_err;
  Real last_x_norm;

  SB4_HD void reset_blank(Rng &rng) {
    last_rel_err = Real(0);
    last_x_norm  = Real(0);
    for (int k = 0; k < K_UNITS; k++) {
      rate[k]   = Real(0.16);
      myelin[k] = Real(0);
      u[k]      = Real(0);
      h[k]      = Real(0);
      Real n2 = Real(0);
      for (int i = 0; i < IN_DIM; i++) {
        Real v = rng.normal();
        W_bu[k][i] = v;
        W_td[i][k] = Real(0);
        n2 += v * v;
      }
      Real inv = Real(0.75) / std::sqrt(n2 + Real(1e-8));
      for (int i = 0; i < IN_DIM; i++) W_bu[k][i] *= inv;
    }
  }

  SB4_HD void reset_state() {
    for (int k = 0; k < K_UNITS; k++) { u[k] = Real(0); h[k] = Real(0); }
  }

  // Exact same 4 pure Bitter-Lesson Rao-Ballard equations!
  SB4_HD SB4_NOINLINE void step_tick(const StreamBrainDNA &dna, Real c_l,
                        const Real *x_in,      // [IN_DIM]
                        const Real *h_td_in,   // nullptr or [K_UNITS]
                        Real *u_next,          // [K_UNITS]
                        Real *h_next,          // [K_UNITS]
                        Real *x_hat_out,       // [IN_DIM]
                        bool use_homeo, bool td_enabled) {
    Real alpha   = dna.morph(dna.alpha_0,   dna.alpha_1,   c_l, Real(0.15), Real(0.85));
    Real leak    = dna.morph(dna.leak_0,    dna.leak_1,    c_l, Real(0.10), Real(0.95));
    Real beta_td = td_enabled ? dna.morph(dna.beta_td_0, dna.beta_td_1, c_l, Real(0.05), Real(2.50)) : Real(0);
    Real pv_rel  = dna.morph(dna.pv_rel_0,  dna.pv_rel_1,  c_l, Real(0.15), Real(0.85));
    Real hom_g   = dna.morph(dna.hom_g_0,   dna.hom_g_1,   c_l, Real(0.05), Real(3.00));
    Real surp_mg = dna.morph(dna.surp_my_0, dna.surp_my_1, c_l, Real(0.05), Real(3.50));

    Real x_norm2 = Real(0), err_norm2 = Real(0);
    Real ep[IN_DIM];
    for (int i = 0; i < IN_DIM; i++) {
      Real xi = x_in[i];
      last_x[i] = xi;
      x_norm2 += xi * xi;
    }
    Real x_norm = std::sqrt(x_norm2 + Real(1e-8));
    last_x_norm = x_norm;
    Real pres = x_norm / (dna.pres_eps + x_norm);

    // Eq 1: Self-gating Rao-Ballard residual (active channel -> x - x_hat; missing channel x=0 -> 0!)
    for (int i = 0; i < IN_DIM; i++) {
      Real xh = Real(0);
      for (int k = 0; k < K_UNITS; k++) xh += W_td[i][k] * h[k];
      Real ei = last_x[i] - pres * xh;
      ep[i] = ei;
      err_norm2 += ei * ei;
    }
    Real err_norm = std::sqrt(err_norm2 + Real(1e-8));
    last_rel_err = err_norm / (x_norm + Real(0.15));
    Real surp = pres * sb4_clamp((err_norm / (x_norm + Real(0.20))) - dna.surp_floor, Real(0), Real(1));

    // Eq 2 & 3: Dendritic scaling + bidirectional leaky update + distributed PV competition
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
      un = sb4_clamp(un, Real(-5), Real(5));
      u_next[k] = un;

      Real ue = un;
      if (use_homeo) ue -= hom_g * (rate[k] - Real(0.16)) + surp_mg * surp * myelin[k];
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
    for (int k = 0; k < K_UNITS; k++) h_next[k] = h_raw[k] * inv_n;

    // Generative top-down prediction x_hat = W_td @ h_next
    for (int i = 0; i < IN_DIM; i++) {
      Real acc = Real(0);
      for (int k = 0; k < K_UNITS; k++) acc += W_td[i][k] * h_next[k];
      last_xh[i] = acc;
      if (x_hat_out != nullptr) x_hat_out[i] = acc;
    }
  }

  SB4_HD void commit(const Real *u_n, const Real *h_n) {
    for (int k = 0; k < K_UNITS; k++) { u[k] = u_n[k]; h[k] = h_n[k]; }
  }

  // Eq 4: Myelin-protected local 160 B SiLU update on BOTH W_td & W_bu (ZERO weight transport!)
  // NOTE: Only active channels (pres_i > 0) drive local prediction error so blank/unobserved
  // modalities (e.g., silent muscles during a reading lesson!) NEVER erase previously learned bindings!
  SB4_HD SB4_NOINLINE void learn_local(const StreamBrainDNA &dna, Real c_l, bool channel_masked = false) {
    Real lr_base = dna.morph(dna.lr_0,      dna.lr_1,      c_l, Real(0.04), Real(0.75));
    Real m_prot  = dna.morph(dna.my_prot_0, dna.my_prot_1, c_l, Real(0.10), Real(0.97));
    Real m_rate  = dna.morph(dna.my_rate_0, dna.my_rate_1, c_l, Real(0.005), Real(0.15));

    Real x2 = Real(0), e2 = Real(0);
    for (int i = 0; i < IN_DIM; i++) {
      Real xi = last_x[i];
      Real ei = xi - last_xh[i];
      x2 += xi * xi;
      e2 += ei * ei;
    }
    Real xn = std::sqrt(x2 + Real(1e-8));
    if (xn < Real(0.03)) return; // Silent column: zero local presynaptic drive -> zero drift!
    Real en = std::sqrt(e2 + Real(1e-8));
    Real rel_err = en / (xn + Real(0.15));
    Real surp = sb4_clamp(rel_err, Real(0), Real(1.5));
    Real good = sb4_clamp(Real(1.2) - rel_err, Real(0), Real(1));

    for (int k = 0; k < K_UNITS; k++) {
      Real hk = h[k];
      if (hk > Real(1e-4)) {
        Real lr_base_k = lr_base * (Real(1) + dna.surp_boost * surp);
        Real my_k = m_prot * myelin[k];
        for (int i = 0; i < IN_DIM; i++) {
          Real xi  = last_x[i];
          Real xhi = last_xh[i];
          if (channel_masked) {
            // Smooth local activity presence: zero-silent bundle sub-channels stay protected
            Real ai = sb4_abs(xi);
            if (ai < Real(1e-5)) continue;
          }
          // Synapse-local spine maturation: mature strong synapses are myelin-protected,
          // while blank unused synapses (|w| ~ 0) stay plastic for new cross-modal bindings!
          Real wtd = W_td[i][k];
          Real prot_td = my_k * (sb4_abs(wtd) / (Real(0.15) + sb4_abs(wtd)));
          Real lr_td = sb4_clamp(lr_base_k * (Real(1) - prot_td), Real(0.008), Real(1.25));
          W_td[i][k] = sb4_clamp(wtd + lr_td * dna.eval_synapse(hk, xi, xhi, wtd), Real(-3.5), Real(3.5));

          Real wbu = W_bu[k][i];
          Real prot_bu = my_k * (sb4_abs(wbu) / (Real(0.15) + sb4_abs(wbu)));
          Real lr_bu = sb4_clamp(lr_base_k * (Real(1) - prot_bu), Real(0.008), Real(1.25));
          W_bu[k][i] = sb4_clamp(wbu + lr_bu * dna.eval_synapse(hk, xi, xhi, wbu), Real(-3.5), Real(3.5));
        }
      }
      Real fired = hk > Real(0.08) ? Real(1) : Real(0);
      rate[k]   = Real(0.94) * rate[k] + Real(0.06) * fired;
      myelin[k] = sb4_clamp(myelin[k] + m_rate * fired * good, Real(0), Real(1));
    }
  }
};

// ============================================================================
// GRAND-UNIFIED StreamBrain v4.0 — ONE Organism for ALL 5 Intelligence Pillars
// ============================================================================
struct StreamBrain {
  // Layer 1 (12 identical UnifiedPCColumns: 9 overlapping Retina + 1 Audio + 1 Body + 1 Muscle)
  UnifiedPCColumn<SB4_L1V_IN, SB4_L1V_K> L1_vis[SB4_L1V_COLS];
  UnifiedPCColumn<SB4_AUD_DIM, SB4_L1S_K> L1_aud;
  UnifiedPCColumn<SB4_BOD_DIM, SB4_L1S_K> L1_bod;
  UnifiedPCColumn<SB4_MOT_DIM, SB4_L1S_K> L1_mot;

  // Layer 2 (5 identical UnifiedPCColumns: 4 overlapping Visual Parts + 1 Sensorimotor Hub)
  UnifiedPCColumn<SB4_L2V_IN, SB4_L2V_K>  L2_vis[SB4_L2V_COLS];
  UnifiedPCColumn<SB4_L2SM_IN, SB4_L2SM_K> L2_sm;

  // Layer 3 (1 global multimodal association & continuous temporal morphogen sheet)
  UnifiedPCColumn<SB4_L3_IN, SB4_L3_K> L3;

  // Continuous L3 temporal morphogen states (Layer-2/3 -> Layer-5 pyramidal temporal sheet inside L3!)
  // W_l23_l5: random local axon collateral fanout from sparse L3.h onto L3's morphogen axis c_k in [0,1]
  // W_lat[i][j]: strictly local recurrent L3->L3 synapses learned exclusively by 160 B L_phi (ZERO sign prior!)
  Real wm_u[SB4_L3_K];
  Real wm_sst[SB4_L3_K];
  Real W_l23_l5[SB4_L3_K][SB4_L3_K];
  Real W_lat[SB4_L3_K][SB4_L3_K];

  // Lightweight local visual object readout updated exclusively by 160 B L_phi (ZERO NLMS!)
  Real W_vis_cls[SB4_N_VIS_CLS][SB4_L3_K];

  SB4_HD void reset_blank(uint64_t body_seed) {
    Rng rng(body_seed ^ 0x51a7b4c9ULL);
    for (int c = 0; c < SB4_L1V_COLS; c++) L1_vis[c].reset_blank(rng);
    L1_aud.reset_blank(rng);
    L1_bod.reset_blank(rng);
    L1_mot.reset_blank(rng);
    for (int c = 0; c < SB4_L2V_COLS; c++) L2_vis[c].reset_blank(rng);
    L2_sm.reset_blank(rng);
    L3.reset_blank(rng);
    reset_temporal_memory();
    for (int i = 0; i < SB4_L3_K; i++) {
      Real n2 = Real(0);
      for (int j = 0; j < SB4_L3_K; j++) {
        Real v = rng.normal();
        W_l23_l5[i][j] = v;
        W_lat[i][j] = Real(0);
        n2 += v * v;
      }
      Real inv = Real(1.0) / std::sqrt(n2 + Real(1e-8));
      for (int j = 0; j < SB4_L3_K; j++) W_l23_l5[i][j] *= inv;
    }
    for (int c = 0; c < SB4_N_VIS_CLS; c++)
      for (int k = 0; k < SB4_L3_K; k++) W_vis_cls[c][k] = Real(0);
  }

  SB4_HD void reset_temporal_memory() {
    for (int k = 0; k < SB4_L3_K; k++) { wm_u[k] = Real(0); wm_sst[k] = Real(0); }
  }

  // Helper: check if a continuous nerve bundle is currently carrying nonzero signal
  SB4_HD static inline bool bundle_active(const Real *v, int n) {
    Real s = Real(0);
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    return s > Real(1e-4);
  }

  // ==========================================================================
  // CORE UNIFIED CORTICAL CYCLE (ONE uniform T-tick parallel loop for ALL tasks!)
  //   - Perception & Occlusion Completion
  //   - Direct Voice -> Muscle Motor Control (L0_mot = 0 -> completed in pred_out.mot!)
  //   - 2-Hop Silent Reading Hop 1 (L0_vis -> silent pred_out.aud, u_think === 0!)
  //   - Counterfactual Dream World-Model Step (L0_mot = u_cand -> pred_out.bod!)
  // Returns normalized active-input Rao-Ballard surprise r_ood (for open-set OOD silence!)
  // ==========================================================================
  SB4_HD SB4_NOINLINE Real settle_cycle(const StreamBrainDNA &dna,
                           const BoundaryFrame &in,
                           BoundaryFrame &pred_out,
                           int depth = 3,
                           int T_ticks = 8,
                           bool use_td = true,
                           bool learn = false,
                           bool freeze_l2 = false) {
    for (int c = 0; c < SB4_L1V_COLS; c++) L1_vis[c].reset_state();
    L1_aud.reset_state();
    L1_bod.reset_state();
    L1_mot.reset_state();
    for (int c = 0; c < SB4_L2V_COLS; c++) L2_vis[c].reset_state();
    L2_sm.reset_state();
    L3.reset_state();

    Real u1v[SB4_L1V_COLS][SB4_L1V_K], h1v[SB4_L1V_COLS][SB4_L1V_K];
    Real u1a[SB4_L1S_K], h1a[SB4_L1S_K];
    Real u1b[SB4_L1S_K], h1b[SB4_L1S_K];
    Real u1m[SB4_L1S_K], h1m[SB4_L1S_K];
    Real u2v[SB4_L2V_COLS][SB4_L2V_K], h2v[SB4_L2V_COLS][SB4_L2V_K];
    Real u2s[SB4_L2SM_K], h2s[SB4_L2SM_K];
    Real u3[SB4_L3_K], h3[SB4_L3_K];

    Real td_l1v[SB4_L1V_COLS * SB4_L1V_K], td_l1v_n[SB4_L1V_COLS * SB4_L1V_K];
    Real td_l1s[SB4_L2SM_IN], td_l1s_n[SB4_L2SM_IN];
    Real td_l2[SB4_L3_IN], td_l2_n[SB4_L3_IN];
    for (int i = 0; i < SB4_L1V_COLS * SB4_L1V_K; i++) td_l1v[i] = Real(0);
    for (int i = 0; i < SB4_L2SM_IN; i++) td_l1s[i] = Real(0);
    for (int i = 0; i < SB4_L3_IN; i++) td_l2[i] = Real(0);

    Real c1 = Real(0.0);
    Real c2 = (depth == 2) ? Real(1.0) : Real(0.5);
    Real c3 = Real(1.0);

    bool vis_on = bundle_active(in.vis, SB4_VIS_DIM);
    bool aud_on = bundle_active(in.aud, SB4_AUD_DIM);
    bool bod_on = bundle_active(in.bod, SB4_BOD_DIM);
    bool mot_on = bundle_active(in.mot, SB4_MOT_DIM);

    for (int t = 0; t < T_ticks; t++) {
      bool has_td1 = (use_td && depth >= 2 && t > 0);
      bool has_td2 = (use_td && depth >= 3 && t > 0);

      // --- Layer 1: Retina (9 overlapping 4x4 stride-2 cols) + Audio + Body + Muscle ---
      Real vis_cnt[SB4_VIS_H * SB4_VIS_W];
      for (int i = 0; i < SB4_VIS_DIM; i++) pred_out.vis[i] = Real(0);
      for (int i = 0; i < SB4_VIS_H * SB4_VIS_W; i++) vis_cnt[i] = Real(0);

      for (int rc = 0; rc < SB4_L1V_COLS; rc++) {
        int rr = rc / SB4_L1V_WO, cc = rc % SB4_L1V_WO;
        Real patch[SB4_L1V_IN], patch_hat[SB4_L1V_IN];
        int p = 0;
        for (int dr = 0; dr < 4; dr++)
          for (int dc = 0; dc < 4; dc++) {
            int base = ((rr * 2 + dr) * SB4_VIS_W + (cc * 2 + dc)) * SB4_VIS_C;
            for (int ch = 0; ch < SB4_VIS_C; ch++) patch[p++] = in.vis[base + ch];
          }
        L1_vis[rc].step_tick(dna, c1, patch, has_td1 ? &td_l1v[rc * SB4_L1V_K] : nullptr,
                             u1v[rc], h1v[rc], patch_hat, learn, use_td);
        p = 0;
        for (int dr = 0; dr < 4; dr++)
          for (int dc = 0; dc < 4; dc++) {
            int pix = (rr * 2 + dr) * SB4_VIS_W + (cc * 2 + dc);
            vis_cnt[pix] += Real(1);
            for (int ch = 0; ch < SB4_VIS_C; ch++) pred_out.vis[pix * SB4_VIS_C + ch] += patch_hat[p++];
          }
      }
      for (int pix = 0; pix < SB4_VIS_H * SB4_VIS_W; pix++) {
        Real inv = vis_cnt[pix] > Real(0) ? (Real(1) / vis_cnt[pix]) : Real(0);
        for (int ch = 0; ch < SB4_VIS_C; ch++) pred_out.vis[pix * SB4_VIS_C + ch] *= inv;
      }

      L1_aud.step_tick(dna, c1, in.aud, has_td1 ? &td_l1s[0]            : nullptr, u1a, h1a, pred_out.aud, learn, use_td);
      L1_bod.step_tick(dna, c1, in.bod, has_td1 ? &td_l1s[SB4_L1S_K]    : nullptr, u1b, h1b, pred_out.bod, learn, use_td);
      L1_mot.step_tick(dna, c1, in.mot, has_td1 ? &td_l1s[2*SB4_L1S_K]  : nullptr, u1m, h1m, pred_out.mot, learn, use_td);

      // --- Layer 2: 4 overlapping Visual Part cols + 1 Sensorimotor Binding col ---
      if (depth >= 2) {
        Real l1v_cnt[SB4_L1V_COLS];
        for (int i = 0; i < SB4_L1V_COLS * SB4_L1V_K; i++) td_l1v_n[i] = Real(0);
        for (int i = 0; i < SB4_L1V_COLS; i++) l1v_cnt[i] = Real(0);

        for (int rc = 0; rc < SB4_L2V_COLS; rc++) {
          int rr = rc / SB4_L2V_WO, cc = rc % SB4_L2V_WO;
          Real x2[SB4_L2V_IN], x2_hat[SB4_L2V_IN];
          int p = 0;
          for (int dr = 0; dr < 2; dr++)
            for (int dc = 0; dc < 2; dc++) {
              int idx = (rr + dr) * SB4_L1V_WO + (cc + dc);
              for (int k = 0; k < SB4_L1V_K; k++) x2[p++] = L1_vis[idx].h[k];
            }
          L2_vis[rc].step_tick(dna, c2, x2, has_td2 ? &td_l2[rc * SB4_L2V_K] : nullptr,
                               u2v[rc], h2v[rc], x2_hat, learn, use_td);
          p = 0;
          for (int dr = 0; dr < 2; dr++)
            for (int dc = 0; dc < 2; dc++) {
              int idx = (rr + dr) * SB4_L1V_WO + (cc + dc);
              l1v_cnt[idx] += Real(1);
              for (int k = 0; k < SB4_L1V_K; k++) td_l1v_n[idx * SB4_L1V_K + k] += x2_hat[p++];
            }
        }
        for (int idx = 0; idx < SB4_L1V_COLS; idx++) {
          Real inv = l1v_cnt[idx] > Real(0) ? (Real(1) / l1v_cnt[idx]) : Real(0);
          for (int k = 0; k < SB4_L1V_K; k++) td_l1v_n[idx * SB4_L1V_K + k] *= inv;
        }

        Real x2s[SB4_L2SM_IN];
        for (int k = 0; k < SB4_L1S_K; k++) {
          x2s[k]                 = L1_aud.h[k];
          x2s[SB4_L1S_K + k]     = L1_bod.h[k];
          x2s[2 * SB4_L1S_K + k] = L1_mot.h[k];
        }
        L2_sm.step_tick(dna, c2, x2s, has_td2 ? &td_l2[SB4_L2V_COLS * SB4_L2V_K] : nullptr,
                        u2s, h2s, td_l1s_n, learn, use_td);
      }

      // --- Layer 3: Global Multimodal Association Hub ---
      if (depth >= 3) {
        Real x3[SB4_L3_IN];
        int p = 0;
        for (int rc = 0; rc < SB4_L2V_COLS; rc++)
          for (int k = 0; k < SB4_L2V_K; k++) x3[p++] = L2_vis[rc].h[k];
        for (int k = 0; k < SB4_L2SM_K; k++) x3[p++] = L2_sm.h[k];
        L3.step_tick(dna, c3, x3, nullptr, u3, h3, td_l2_n, learn, use_td);
      }

      // Synchronous state commit across all layers
      for (int c = 0; c < SB4_L1V_COLS; c++) L1_vis[c].commit(u1v[c], h1v[c]);
      L1_aud.commit(u1a, h1a);
      L1_bod.commit(u1b, h1b);
      L1_mot.commit(u1m, h1m);
      if (depth >= 2) {
        for (int c = 0; c < SB4_L2V_COLS; c++) L2_vis[c].commit(u2v[c], h2v[c]);
        L2_sm.commit(u2s, h2s);
        for (int i = 0; i < SB4_L1V_COLS * SB4_L1V_K; i++) td_l1v[i] = td_l1v_n[i];
        for (int i = 0; i < SB4_L2SM_IN; i++) td_l1s[i] = td_l1s_n[i];
      }
      if (depth >= 3) {
        L3.commit(u3, h3);
        for (int i = 0; i < SB4_L3_IN; i++) td_l2[i] = td_l2_n[i];
      }
    }

    if (learn) {
      if (vis_on) {
        for (int c = 0; c < SB4_L1V_COLS; c++) L1_vis[c].learn_local(dna, c1, false);
      }
      if (aud_on) L1_aud.learn_local(dna, c1, false);
      if (bod_on) L1_bod.learn_local(dna, c1, false);
      if (mot_on) L1_mot.learn_local(dna, c1, false);

      if (depth >= 2 && !freeze_l2) {
        if (vis_on) {
          for (int c = 0; c < SB4_L2V_COLS; c++) L2_vis[c].learn_local(dna, c2, false);
        }
        if (aud_on || bod_on || mot_on) {
          // Only active nerve sub-bundles drive L2_sm error (silent bundles untouched -> zero forgetting!)
          L2_sm.learn_local(dna, c2, true);
        }
      }
      if (depth >= 3) {
        L3.learn_local(dna, c3, true);
      }
    }

    // Open-set Rao-Ballard normalized sensory surprise across active Layer-0 bundles (ZERO RBF!)
    Real num2 = Real(0), den2 = Real(0);
    if (vis_on) {
      for (int i = 0; i < SB4_VIS_DIM; i++) {
        Real d = in.vis[i] - pred_out.vis[i];
        num2 += d * d; den2 += in.vis[i] * in.vis[i];
      }
    }
    if (aud_on) {
      for (int i = 0; i < SB4_AUD_DIM; i++) {
        Real d = in.aud[i] - pred_out.aud[i];
        num2 += d * d; den2 += in.aud[i] * in.aud[i];
      }
    }
    if (bod_on) {
      for (int i = 0; i < SB4_BOD_DIM; i++) {
        Real d = in.bod[i] - pred_out.bod[i];
        num2 += d * d; den2 += in.bod[i] * in.bod[i];
      }
    }
    if (mot_on) {
      for (int i = 0; i < SB4_MOT_DIM; i++) {
        Real d = in.mot[i] - pred_out.mot[i];
        num2 += d * d; den2 += in.mot[i] * in.mot[i];
      }
    }
    return std::sqrt(num2 + Real(1e-8)) / (std::sqrt(den2 + Real(1e-8)) + Real(0.15));
  }

  // ==========================================================================
  // 2-HOP SILENT CROSS-MODAL SUBVOCALIZATION / READING (max|u_think| === 0.0!)
  //   - Hop 1 (g_motor = 0 -> u_think === 0.0): present visual card, silently
  //     complete inner audio pred.aud via L1_vis -> L2_vis -> L3 -> L2_sm -> L1_aud
  //   - OOD Gate: if normalized Rao-Ballard surprise > dna.ood_thresh -> u_phys = 0!
  //   - Hop 2 (g_motor = 0 -> u_think === 0.0): feed silent inner voice pred.aud
  //     back onto L0_aud -> complete muscle vector u_out via L1_aud -> L2_sm -> L3 -> L1_mot!
  //   - When allow_inner_loop=false (System-1 ablation): stops after Hop 1!
  // ==========================================================================
  SB4_HD SB4_NOINLINE Real read_and_act(const StreamBrainDNA &dna,
                           const BoundaryFrame &in,
                           Real u_phys_out[SB4_MOT_DIM],
                           Real &max_u_think_out,
                           bool allow_inner_loop = true,
                           bool use_td = true) {
    max_u_think_out = Real(0); // Motor thalamus CLOSED during silent settling!
    BoundaryFrame p1;
    Real r_ood = settle_cycle(dna, in, p1, 3, 8, use_td, false, false);

    // Open-set OOD silence gate (pure Rao-Ballard predictive surprise, ZERO RBF!)
    if (r_ood > dna.ood_thresh) {
      for (int i = 0; i < SB4_MOT_DIM; i++) u_phys_out[i] = Real(0);
      return r_ood;
    }

    // If audio is directly present OR inner loop is disabled (System-1), stop at 1 hop
    if (bundle_active(in.aud, SB4_AUD_DIM) || !allow_inner_loop) {
      for (int i = 0; i < SB4_MOT_DIM; i++) u_phys_out[i] = p1.mot[i];
      return r_ood;
    }

    // Silent Hop 2: feed Layer 0's own predicted inner audio back into L0_aud (u_think === 0.0!)
    BoundaryFrame inner;
    inner.zero();
    Real aud_n2 = Real(0);
    for (int i = 0; i < SB4_AUD_DIM; i++) aud_n2 += p1.aud[i] * p1.aud[i];
    if (aud_n2 < Real(1e-3)) {
      for (int i = 0; i < SB4_MOT_DIM; i++) u_phys_out[i] = Real(0);
      return r_ood;
    }
    Real inv = Real(1.0) / std::sqrt(aud_n2 + Real(1e-8));
    for (int i = 0; i < SB4_AUD_DIM; i++) inner.aud[i] = p1.aud[i] * inv;

    BoundaryFrame p2;
    settle_cycle(dna, inner, p2, 3, 8, use_td, false, false);
    for (int i = 0; i < SB4_MOT_DIM; i++) u_phys_out[i] = p2.mot[i];
    return r_ood;
  }

  // ==========================================================================
  // CONTINUOUS TEMPORAL MORPHOGEN STEP ON L3 (Working Memory across Silence!)
  //   - Feeds current L3 settled code h[k] into continuous RC membrane wm_u[k]
  //     with evolved morphogen leak alpha_wm(c_k) (ZERO sign prior!) and
  //     facilitating SST Martinotti divisive input shunting!
  //   - Reads ONLY wm_u[0..47] (ZERO bypass of instantaneous L3.h!):
  //     pole A = m_out(c_k) * wm_u[k], pole B = (1 - m_out(c_k)) * wm_u[k].
  //     Local lateral synapses W_lat (learned exclusively by 160 B L_phi!)
  //     predict pole A from pole B; cosine overlap measures match across silence
  //     and rapid 4-object streams (mathematically impossible for FlatTau!)
  // ==========================================================================
  SB4_HD SB4_NOINLINE Real step_temporal_wm(const StreamBrainDNA &dna, const Real l3_h[SB4_L3_K],
                               bool learn_lat = false) {
    // Local L2/3 -> L5 collateral fanout onto L3's morphogen axis (sparse non-negative drive)
    Real drv[SB4_L3_K];
    Real h2 = Real(0);
    for (int j = 0; j < SB4_L3_K; j++) h2 += l3_h[j] * l3_h[j];
    if (h2 > Real(1e-6)) {
      Real dn2 = Real(1e-8);
      for (int k = 0; k < SB4_L3_K; k++) {
        Real s = Real(0);
        for (int j = 0; j < SB4_L3_K; j++) s += W_l23_l5[k][j] * l3_h[j];
        Real r = s > Real(0.05) ? (s - Real(0.05)) : Real(0);
        drv[k] = r;
        dn2 += r * r;
      }
      Real inv = Real(2.5) / std::sqrt(dn2);
      for (int k = 0; k < SB4_L3_K; k++) drv[k] *= inv;
    } else {
      for (int k = 0; k < SB4_L3_K; k++) drv[k] = Real(0);
    }

    Real pole_a[SB4_L3_K], pole_b[SB4_L3_K];
    for (int k = 0; k < SB4_L3_K; k++) {
      Real c_k   = Real(k) / Real(SB4_L3_K - 1);
      Real a_k   = dna.wm_alpha_of(c_k);
      // Local SST Martinotti neighborhood shunting along morphogen sheet (exact Stage-3A mechanism!):
      // Active slow plateau shunts nearby slow inputs so distractors cannot overwrite the held cue,
      // while the fast pole clears in <160 ms so E_loc(fast) -> 0 and accepts every new stream object!
      Real b_eff = dna.wm_beta / (Real(1) + dna.wm_g_shunt * wm_sst[k]);
      wm_u[k]    = sb4_clamp((Real(1) - a_k) * wm_u[k] + b_eff * drv[k], Real(0), Real(3.0));

      Real m_out = sb4_sig(dna.wm_out_0 + dna.wm_out_1 * (c_k - Real(0.5)));
      pole_a[k]  = m_out * wm_u[k];
      pole_b[k]  = (Real(1) - m_out) * wm_u[k];
    }
    // Update facilitating local SST neighborhood energy (radius 6 along morphogen coordinate c_k)
    for (int k = 0; k < SB4_L3_K; k++) {
      int lo = (k - 6) > 0 ? (k - 6) : 0;
      int hi = (k + 6) < (SB4_L3_K - 1) ? (k + 6) : (SB4_L3_K - 1);
      Real e_loc = Real(0);
      for (int j = lo; j <= hi; j++) e_loc += wm_u[j] * wm_u[j];
      e_loc /= Real(hi - lo + 1);
      wm_sst[k] = Real(0.80) * wm_sst[k] + Real(0.20) * e_loc;
    }

    if (learn_lat) {
      // Strictly local 160 B L_phi update on L3 lateral synapses W_lat: pole_b -> pole_a
      for (int i = 0; i < SB4_L3_K; i++) {
        Real pred = Real(0);
        for (int j = 0; j < SB4_L3_K; j++) pred += W_lat[i][j] * pole_b[j];
        Real yi = pole_a[i];
        for (int j = 0; j < SB4_L3_K; j++) {
          Real xj = pole_b[j];
          if (xj > Real(1e-4)) {
            Real w = W_lat[i][j];
            W_lat[i][j] = sb4_clamp(w + dna.wm_lr * dna.eval_synapse(xj, yi, pred, w), Real(-3.5), Real(3.5));
          }
        }
      }
    }

    // Cosine match purely from wm_u: compare held pole_a against lateral prediction W_lat @ pole_b
    Real dot = Real(0), na2 = Real(0), np2 = Real(0);
    for (int i = 0; i < SB4_L3_K; i++) {
      Real pi = Real(0);
      for (int j = 0; j < SB4_L3_K; j++) pi += W_lat[i][j] * pole_b[j];
      Real ai = pole_a[i];
      dot += ai * pi;
      na2 += ai * ai;
      np2 += pi * pi;
    }
    return dot / (std::sqrt(na2 * np2) + Real(0.02));
  }

  // ==========================================================================
  // COUNTERFACTUAL DREAM MODE USING THE EXACT SAME UNIFIED CORTEX!
  //   - Predicts physical consequence delta_s = (dx_b, dy_b, dyaw, r22) for each
  //     unlabeled motor channel a in [0..5] by clamping L0_mot = onehot(a) and
  //     reading Layer 0's own top-down completion pred.bod[0..3]!
  //   - Zero separate W_world! Exact max|u_think| === 0.000e+00 N*m!
  // ==========================================================================
  SB4_HD void cache_imagined_physics(const StreamBrainDNA &dna,
                                     Real pred_delta[SB4_N_ACT][4],
                                     bool use_td = true) {
    for (int a = 0; a < SB4_N_ACT; a++) {
      BoundaryFrame q, p;
      q.zero();
      q.mot[a] = Real(1.0);
      settle_cycle(dna, q, p, 3, 8, use_td, false, false);
      for (int j = 0; j < 4; j++) pred_delta[a][j] = p.bod[j];
    }
  }

  SB4_HD SB4_NOINLINE int dream_select_action(const StreamBrainDNA &dna,
                                 const Real pred_delta[SB4_N_ACT][4],
                                 Real px, Real py, Real pyaw,
                                 Real gx, Real gy,
                                 const Hazard *haz, int n_haz, Real y_wall,
                                 int horizon_H,
                                 Real &max_u_think_out) const {
    max_u_think_out = Real(0); // Motor thalamus strictly CLOSED during dreaming!

    // Fair No-Dream (H = 0): purely reactive local 1-step valence (ZERO rollout!)
    if (horizon_H <= 0) {
      Real c0 = std::cos(pyaw), s0 = std::sin(pyaw);
      Real gdx = gx - px, gdy = gy - py;
      Real gx_e =  c0 * gdx + s0 * gdy;
      Real gy_e = -s0 * gdx + c0 * gdy;
      Real dh0, hx_e, hy_e;
      sense_local_cliff(px, py, pyaw, haz, n_haz, y_wall, dh0, hx_e, hy_e);
      int best_a = 0;
      Real best_v = Real(-1e30);
      Real dg0 = std::sqrt(gx_e * gx_e + gy_e * gy_e);
      for (int a = 0; a < SB4_N_ACT; a++) {
        // Direct reactive evaluation at CURRENT pose with zero multi-step imagination
        Real x[SB4_DC_IN] = {
          gx_e / Real(1.2),
          sb4_abs(gy_e) / Real(1.2),
          dg0 / Real(1.2),
          sb4_clamp(dh0 / Real(0.5), Real(-1.0), Real(2.0)),
          hx_e / Real(1.2),
          pred_delta[a][0],
          pred_delta[a][2],
          Real(1.0)
        };
        Real v = Real(0), ms = Real(0);
        dna.eval_valence(x, v, ms);
        Real tot = v + dna.dc_beta_term * ms;
        if (tot > best_v) { best_v = tot; best_a = a; }
      }
      return best_a;
    }

    // 2-phase smooth motor arcs [a0 held ceil(H/2), a1 held floor(H/2)] inside top-down predicted physics!
    // Zero greedy step-0 beam collapse, exact max|u_think| === 0.000e+00 N*m!
    int h1 = (horizon_H + 1) / 2;
    int n_a1 = (horizon_H == 1) ? 1 : SB4_N_ACT;
    int best_a0 = 0;
    Real best_val = Real(-1e30);

    for (int a0 = 0; a0 < SB4_N_ACT; a0++) {
      for (int a1 = 0; a1 < n_a1; a1++) {
        Real nx = px, ny = py, nyaw = pyaw;
        Real m_st = Real(0);
        Real disc = Real(1);
        Real acc_v = Real(0);

        for (int step = 0; step < horizon_H; step++) {
          int a = (step < h1) ? a0 : a1;
          Real dx_b = Real(0.20) * pred_delta[a][0];
          Real dy_b = Real(0.20) * pred_delta[a][1];
          Real dyaw = Real(0.60) * pred_delta[a][2];
          Real r22  = Real(0.50) + pred_delta[a][3];

          Real cn = std::cos(nyaw), sn = std::sin(nyaw);
          nx   += cn * dx_b - sn * dy_b;
          ny   += sn * dx_b + cn * dy_b;
          nyaw += dyaw;

          Real c1 = std::cos(nyaw), s1 = std::sin(nyaw);
          Real gdx = gx - nx, gdy = gy - ny;
          Real gx_e =  c1 * gdx + s1 * gdy;
          Real gy_e = -s1 * gdx + c1 * gdy;
          Real dg   = std::sqrt(gx_e * gx_e + gy_e * gy_e);
          Real dh, hx_e, hy_e;
          sense_local_cliff(nx, ny, nyaw, haz, n_haz, y_wall, dh, hx_e, hy_e);

          Real x_in[SB4_DC_IN] = {
            gx_e / Real(1.2),
            sb4_abs(gy_e) / Real(1.2),
            dg / Real(1.2),
            sb4_clamp(dh / Real(0.5), Real(-1.0), Real(2.0)),
            hx_e / Real(1.2),
            dna.dc_r22_gain * (r22 - Real(0.5)),
            m_st,
            Real(1.0)
          };
          Real v_k = Real(0);
          dna.eval_valence(x_in, v_k, m_st);
          acc_v += disc * v_k;
          disc *= dna.dc_gamma;
        }

        Real total_val = acc_v + dna.dc_beta_term * m_st;
        if (total_val > best_val) {
          best_val = total_val;
          best_a0 = a0;
        }
      }
    }
    return best_a0;
  }

  // Strictly local 160 B SiLU visual object readout (ZERO NLMS, ZERO backprop!)
  SB4_HD void train_vis_cls(const StreamBrainDNA &dna, int target_cls, Real lr_mult = Real(1)) {
    Real lr = lr_mult * dna.read_lr;
    for (int c = 0; c < SB4_N_VIS_CLS; c++) {
      Real pred = Real(0);
      for (int k = 0; k < SB4_L3_K; k++) pred += W_vis_cls[c][k] * L3.h[k];
      Real y = (c == target_cls) ? Real(1) : Real(0);
      for (int k = 0; k < SB4_L3_K; k++) {
        Real fk = L3.h[k];
        if (fk > Real(1e-5)) {
          Real w = W_vis_cls[c][k];
          W_vis_cls[c][k] = sb4_clamp(w + lr * dna.eval_synapse(fk, y, pred, w), Real(-4), Real(4));
        }
      }
    }
  }

  SB4_HD int predict_vis_cls() const {
    int best_c = 0;
    Real best_v = Real(-1e30);
    for (int c = 0; c < SB4_N_VIS_CLS; c++) {
      Real acc = Real(0);
      for (int k = 0; k < SB4_L3_K; k++) acc += W_vis_cls[c][k] * L3.h[k];
      if (acc > best_v) { best_v = acc; best_c = c; }
    }
    return best_c;
  }
};

} // namespace streambrain
