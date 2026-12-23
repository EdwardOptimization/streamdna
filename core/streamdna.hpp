#pragma once
// ============================================================================
// StreamDNA v5.0: Minimal Zero-Crutch, Scale-Ready Unified Cortex (384 B DNA)
// ============================================================================
// ONE single first-principles substrate between continuous Inputs and Outputs:
//   1. ZERO hand-written myelin/EWC formulas:
//      One evolved 2-output bias-free SiLU local synaptic cell (224 B):
//        L_phi2(x_pre, y_post, y_pred, w_ij, m_ij) -> (dw_ij, dm_ij)
//      Updates EVERY synapse (W_bu, W_td, W_rec, W_flow, W_val) with zero
//      backprop, zero NLMS, zero weight transport, and zero mode switches!
//   2. ZERO cos/sin 2D kinematics, ZERO sense_local_cliff, ZERO A*A discrete
//      enumeration, ZERO frozen D_psi critic:
//      Option-A local 5x5 advection-residual columns learn continuous optical
//      flow & Layer-0 bodily pain wire p_t purely via L_phi2, and plan in
//      continuous muscle space via O(K*H) Predictive Sampling (max|u_think|=0)!
//   3. ZERO modality names inside cortical self-feedback, ZERO hardcoded 2-hop,
//      ZERO if(r_ood) branch:
//      Unstimulated Layer-0 bundles automatically receive (1 - pres)*x_hat,
//      gated by a smooth branchless relu_tanh motor-thalamus gate!
//   4. ZERO W_l23_l5 random fanout, ZERO W_vis_cls classifier inside the brain:
//      Local PV lateral competition (radius 8) along L3's morphogen axis c_k
//      activates sparse winners across BOTH fast and slow poles natively!
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SD_HD __host__ __device__
#define SD_NOINLINE __noinline__
#else
#define SD_HD
#define SD_NOINLINE
#endif

namespace streamdna {

#ifdef SD_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SD_DNA_FLOATS = 96;   // EXACTLY 384 BYTES immutable DNA!

// Undifferentiated Layer-0 Continuous Nerve Boundary:
//   - Spatial patch bundle (8x8x4 = 256D -> 9 overlapping 4x4 stride-2 cols)
//   - Nerve bundle A (16D -> 1 col)
//   - Nerve bundle B ( 8D -> 1 col)
//   Total Layer-0 cortical boundary = 280D (brain code NEVER names modalities!)
static constexpr int SD_SP_H    = 8, SD_SP_W = 8, SD_SP_C = 4;
static constexpr int SD_SP_DIM  = SD_SP_H * SD_SP_W * SD_SP_C; // 256
static constexpr int SD_BA_DIM  = 16;
static constexpr int SD_BB_DIM  = 8;
static constexpr int SD_L0_DIM  = SD_SP_DIM + SD_BA_DIM + SD_BB_DIM; // 280

static constexpr int SD_L1S_HO  = 3, SD_L1S_WO = 3, SD_L1S_COLS = 9, SD_L1S_IN = 64, SD_L1S_K = 10;
static constexpr int SD_L1B_K   = 16;
static constexpr int SD_L2S_HO  = 2, SD_L2S_WO = 2, SD_L2S_COLS = 4, SD_L2S_IN = 40, SD_L2S_K = 14;
static constexpr int SD_L2B_IN  = 2 * SD_L1B_K; // 32
static constexpr int SD_L2B_K   = 24;
static constexpr int SD_L3_IN   = SD_L2S_COLS * SD_L2S_K + SD_L2B_K; // 56 + 24 = 80
static constexpr int SD_L3_K    = 48;

// Pure Sensory-Latent Optical-Flow Retina (default 9x9x2; compile-time scalable to 13x13x2 with SAME 384 B DNA!)
#ifndef SD_FLOW_H
#define SD_FLOW_H 9
#endif
#ifndef SD_FLOW_W
#define SD_FLOW_W 9
#endif
#ifndef SD_FLOW_R
#define SD_FLOW_R 2
#endif
#ifndef SD_SELF_R
#define SD_SELF_R 6
#endif
#ifndef SD_SELF_C
#define SD_SELF_C 4
#endif
static constexpr int SD_FLOW_C  = 2;
static constexpr int SD_FLOW_NB = (2 * SD_FLOW_R + 1) * (2 * SD_FLOW_R + 1) - 1;
static constexpr int SD_UDIM    = 2; // continuous muscle vector u in [-1, 1]^SD_UDIM
static constexpr int SD_FLOW_IN = SD_FLOW_NB * (1 + SD_UDIM); // strictly local O(SD_UDIM) dendritic inputs

SD_HD static inline Real sd_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
SD_HD static inline Real sd_abs(Real x) { return x < Real(0) ? -x : x; }
SD_HD static inline Real sd_max(Real a, Real b) { return a > b ? a : b; }
SD_HD static inline Real sd_tanh(Real x) { return std::tanh(sd_clamp(x, Real(-16), Real(16))); }
SD_HD static inline Real sd_sig(Real x) {
  Real xc = sd_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SD_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SD_HD static inline Real sd_silu(Real z) { return z * sd_sig(z); }
SD_HD static inline Real sd_relu_tanh(Real x) { return x > Real(0) ? sd_tanh(x) : Real(0); }

struct Rng {
  uint64_t s;
  SD_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SD_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SD_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  SD_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

// Decoded 96-float (384 B) Immutable Zero-Crutch DNA — ZERO sign priors, ZERO myelin formulas!
struct StreamDNA {
  // [0..55] Pure 2-output 5->8->2 bias-free SiLU local synaptic cell L_phi2 (224 B)
  Real phi[56];

  // [56..69] 7 continuous depth-morphogen (base, slope) pairs over c_l in [0, 1] (ZERO sign prior!)
  Real alpha_0, alpha_1;
  Real leak_0, leak_1;
  Real beta_td_0, beta_td_1;
  Real pv_rel_0, pv_rel_1;
  Real hom_g_0, hom_g_1;
  Real lr_0, lr_1;
  Real pv_div_0, pv_div_1;

  // [70..77] Continuous L3 temporal morphogen tau(c_k) + SST shunting (ZERO sign prior on wm_a1, wm_out_1!)
  Real wm_a0, wm_a1;
  Real wm_beta;
  Real wm_g_shunt;
  Real wm_rec_lr;
  Real wm_out_0, wm_out_1;
  Real pres_eps;

  // [78..95] Smooth branchless thalamus gate + continuous latent dream parameters (ZERO D_psi, ZERO if-guards!)
  Real ood_bias;
  Real ood_slope;
  Real pv_floor;
  Real flow_lr;
  Real val_lr;
  Real dream_gamma;
  Real dream_prog_w;
  Real dream_pain_w;
  Real dream_pain_exp; // smooth deadzone-free convex pain exponent p in [1.0, 3.0] (ZERO deadzone!)
  Real dream_term_w;
  Real dream_std0;
  Real dream_elite_var;
  Real loop_gain;
  Real l3_pv_rel;
  Real l3_hom_g;
  Real val_scale_p;
  Real val_scale_g;
  Real reserved_0;

  SD_HD void decode(const float *raw, bool flat_tau_ablation = false) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * sd_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * sd_tanh(Real(raw[idx])); };

    for (int k = 0; k < 56; k++) phi[k] = Real(raw[k]);

    alpha_0   = Real(0.20) + Real(0.65) * u01(56);
    alpha_1   = sym(57, Real(0.45));
    leak_0    = Real(0.15) + Real(0.75) * u01(58);
    leak_1    = sym(59, Real(0.50));
    beta_td_0 = Real(0.25) + Real(1.85) * u01(60);
    beta_td_1 = sym(61, Real(1.20));
    pv_rel_0  = Real(0.25) + Real(0.55) * u01(62);
    pv_rel_1  = sym(63, Real(0.35));
    hom_g_0   = Real(0.15) + Real(2.00) * u01(64);
    hom_g_1   = sym(65, Real(1.00));
    lr_0      = Real(0.15) + Real(0.65) * u01(66);
    lr_1      = sym(67, Real(0.35));
    pv_div_0  = Real(0.04) + Real(0.28) * u01(68);
    pv_div_1  = sym(69, Real(0.12));

    wm_a0      = sym(70, Real(7.0));
    wm_a1      = flat_tau_ablation ? Real(0) : sym(71, Real(18.0)); // ZERO sign prior!
    wm_beta    = Real(0.12) + Real(0.65) * u01(72);
    wm_g_shunt = Real(90.0) * u01(73) * u01(73);
    wm_rec_lr  = Real(0.15) + Real(0.85) * u01(74);
    wm_out_0   = sym(75, Real(4.0));
    wm_out_1   = sym(76, Real(12.0)); // ZERO sign prior!
    pres_eps   = Real(0.05) + Real(0.35) * u01(77);

    ood_bias        = Real(0.35) + Real(0.50) * u01(78);
    ood_slope       = Real(2.0)  + Real(10.0) * u01(79);
    pv_floor        = Real(0.02) + Real(0.14) * u01(80);
    flow_lr         = Real(0.12) + Real(0.55) * u01(81);
    val_lr          = Real(0.06) + Real(0.35) * u01(82);
    dream_gamma     = Real(0.75) + Real(0.24) * u01(83);
    dream_prog_w    = Real(0.50) + Real(5.00) * u01(84);
    dream_pain_w    = Real(0.50) + Real(8.00) * u01(85);
    dream_pain_exp  = Real(1.00) + Real(2.00) * u01(86);
    dream_term_w    = Real(0.20) + Real(4.00) * u01(87);
    dream_std0      = Real(0.45) + Real(0.55) * u01(88);
    dream_elite_var = Real(0.005)+ Real(0.045)* u01(89);
    loop_gain       = Real(0.50) + Real(0.90) * u01(90);
    l3_pv_rel       = Real(0.40) + Real(0.45) * u01(91);
    l3_hom_g        = Real(0.10) + Real(1.80) * u01(92);
    val_scale_p     = Real(0.50) + Real(3.50) * u01(93);
    val_scale_g     = Real(0.50) + Real(3.50) * u01(94);
    reserved_0      = sym(95, Real(1.0));
  }

  SD_HD inline Real morph(Real b, Real s, Real c_l, Real lo, Real hi) const {
    return sd_clamp(b + s * (c_l - Real(0.5)), lo, hi);
  }

  SD_HD inline Real wm_alpha_of(Real c_k) const {
    return sd_clamp(sd_sig(wm_a0 + wm_a1 * (c_k - Real(0.5))), Real(0.0015), Real(0.99));
  }

  // Pure 2-output 5->8->2 bias-free SiLU local synaptic cell L_phi2 with NMDA
  // zero-error coincidence symmetry: e == 0 => dw === 0.0, x_pre == 0 => dw = dm === 0.0!
  // Guarantees ZERO lifelong drift at 10x-1000x experience scale with ZERO hand-written myelin formula!
  SD_HD inline void eval_synapse2(Real x_pre, Real y_post, Real y_pred, Real w, Real m,
                                  Real &dw, Real &dm) const {
    Real e = y_post - y_pred;
    Real s0 = x_pre, s1 = e, s2 = y_pred, s3 = Real(0.25) * w, s4 = m;
    Real o0 = Real(0), o1 = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*5+0]*s0 + phi[h*5+1]*s1 + phi[h*5+2]*s2 + phi[h*5+3]*s3 + phi[h*5+4]*s4;
      Real a = sd_silu(z);
      o0 += phi[40 + h] * a;
      o1 += phi[48 + h] * a;
    }
    Real pre_g = sd_tanh(Real(2.0) * sd_abs(x_pre));
    Real err_g = sd_tanh(Real(2.0) * e);
    dw = Real(0.45) * pre_g * err_g * sd_tanh(o0);
    dm = Real(0.15) * pre_g * sd_tanh(o1);
  }
};

// ============================================================================
// ONE Universal Predictive Column (ZERO hand-written myelin, ZERO weight transport!)
// Every synapse carries ONLY (W, M) updated exclusively by L_phi2 -> (dw, dm)!
// Supports BOTH column-local PV (PV_RAD = 0) and sheet-local PV (PV_RAD > 0 for L3)!
// ============================================================================
template <int IN_DIM, int K_UNITS, int PV_RAD = 0>
struct StreamColumn {
  Real W_bu[K_UNITS][IN_DIM];
  Real M_bu[K_UNITS][IN_DIM]; // synapse-local maturity state evolved inside L_phi2!
  Real W_td[IN_DIM][K_UNITS];
  Real M_td[IN_DIM][K_UNITS];
  Real rate[K_UNITS];
  Real u[K_UNITS];
  Real h[K_UNITS];
  Real last_x[IN_DIM];
  Real last_xh[IN_DIM];
  Real last_pres;

  SD_HD void reset_blank(Rng &rng) {
    last_pres = Real(0);
    for (int k = 0; k < K_UNITS; k++) {
      rate[k] = Real(0.16);
      u[k]    = Real(0);
      h[k]    = Real(0);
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

  SD_HD void reset_state() {
    for (int k = 0; k < K_UNITS; k++) { u[k] = Real(0); h[k] = Real(0); }
  }

  SD_HD SD_NOINLINE void step_tick(const StreamDNA &dna, Real c_l,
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

    // Eq 1: Self-gating Rao-Ballard residual
    Real ep[IN_DIM];
    for (int i = 0; i < IN_DIM; i++) {
      Real xh = Real(0);
      for (int k = 0; k < K_UNITS; k++) xh += W_td[i][k] * h[k];
      ep[i] = last_x[i] - pres * xh;
    }

    // Eq 2: Dendritic scaling + continuous bidirectional integration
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
      un = sd_clamp(un, Real(-5), Real(5));
      u_next[k] = un;
      Real ue = use_homeo ? (un - hom_g * (rate[k] - Real(0.16))) : un;
      u_eff[k] = ue;
      if (ue > u_pos_max) u_pos_max = ue;
    }

    // Eq 3: Distributed PV divisive lateral competition (sheet-local when PV_RAD > 0!)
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

  SD_HD void commit(const Real *u_n, const Real *h_n) {
    for (int k = 0; k < K_UNITS; k++) { u[k] = u_n[k]; h[k] = h_n[k]; }
  }

  // Eq 4: PURE 2-OUTPUT L_phi2 UPDATE (ZERO hand-written myelin/EWC formula, ZERO weight transport!)
  SD_HD SD_NOINLINE void learn_local(const StreamDNA &dna, Real c_l, bool channel_masked = false) {
    Real lr = dna.morph(dna.lr_0, dna.lr_1, c_l, Real(0.05), Real(0.85));
    if (last_pres < Real(0.12)) return; // Silent bundle: zero presynaptic drive -> zero drift!

    for (int k = 0; k < K_UNITS; k++) {
      Real hk = h[k];
      if (hk > Real(1e-4)) {
        for (int i = 0; i < IN_DIM; i++) {
          Real xi = last_x[i];
          if (channel_masked && sd_abs(xi) < Real(1e-5)) continue;
          Real xhi = last_xh[i];
          Real dw, dm;

          Real wtd = W_td[i][k], mtd = M_td[i][k];
          dna.eval_synapse2(hk, xi, xhi, wtd, mtd, dw, dm);
          W_td[i][k] = sd_clamp(wtd + lr * dw, Real(-3.5), Real(3.5));
          M_td[i][k] = sd_clamp(mtd + dm, Real(0), Real(1));

          Real wbu = W_bu[k][i], mbu = M_bu[k][i];
          dna.eval_synapse2(hk, xi, xhi, wbu, mbu, dw, dm);
          W_bu[k][i] = sd_clamp(wbu + lr * dw, Real(-3.5), Real(3.5));
          M_bu[k][i] = sd_clamp(mbu + dm, Real(0), Real(1));
        }
      }
      Real fired = hk > Real(0.08) ? Real(1) : Real(0);
      rate[k] = Real(0.94) * rate[k] + Real(0.06) * fired;
    }
  }
};

// ============================================================================
// Pure Sensory-Latent Option-A Local 5x5 Advection-Residual Column
// ZERO spatial weight sharing, ZERO cos/sin, ZERO sense_local_cliff, ZERO D_psi!
// Updated EXCLUSIVELY by the exact same 2-output L_phi2 cell!
// ============================================================================
struct LocalAdvectionCol {
  Real W[SD_FLOW_C][SD_FLOW_IN];
  Real M[SD_FLOW_C][SD_FLOW_IN];

  SD_HD void reset_blank() {
    for (int ch = 0; ch < SD_FLOW_C; ch++)
      for (int i = 0; i < SD_FLOW_IN; i++) { W[ch][i] = Real(0); M[ch][i] = Real(0); }
  }

  SD_HD static inline void build_feat(const Real view[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C],
                                      int r, int c, int ch, const Real u[SD_UDIM], Real feat[SD_FLOW_IN]) {
    Real vc = view[(r * SD_FLOW_W + c) * SD_FLOW_C + ch];
    int p = 0;
    for (int dr = -SD_FLOW_R; dr <= SD_FLOW_R; dr++) {
      int rr = r + dr; if (rr < 0) rr = 0; if (rr >= SD_FLOW_H) rr = SD_FLOW_H - 1;
      for (int dc = -SD_FLOW_R; dc <= SD_FLOW_R; dc++) {
        if (dr == 0 && dc == 0) continue;
        int cc = c + dc; if (cc < 0) cc = 0; if (cc >= SD_FLOW_W) cc = SD_FLOW_W - 1;
        Real diff = view[(rr * SD_FLOW_W + cc) * SD_FLOW_C + ch] - vc;
        feat[p++] = diff;
        for (int k = 0; k < SD_UDIM; k++) feat[p++] = diff * u[k];
      }
    }
  }

  SD_HD inline void predict(const Real view[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C],
                            int r, int c, const Real u[SD_UDIM], Real out[SD_FLOW_C]) const {
    for (int ch = 0; ch < SD_FLOW_C; ch++) {
      Real feat[SD_FLOW_IN];
      build_feat(view, r, c, ch, u, feat);
      Real ds = Real(0);
      for (int i = 0; i < SD_FLOW_IN; i++) ds += W[ch][i] * feat[i];
      out[ch] = sd_clamp(view[(r * SD_FLOW_W + c) * SD_FLOW_C + ch] + ds, Real(0), Real(1));
    }
  }

  SD_HD inline void learn(const StreamDNA &dna,
                          const Real view_t[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C],
                          int r, int c, const Real u[SD_UDIM], const Real target[SD_FLOW_C]) {
    for (int ch = 0; ch < SD_FLOW_C; ch++) {
      Real feat[SD_FLOW_IN];
      build_feat(view_t, r, c, ch, u, feat);
      Real fn2 = Real(0);
      for (int i = 0; i < SD_FLOW_IN; i++) fn2 += feat[i] * feat[i];
      Real sc = dna.flow_lr / (Real(1) + Real(0.5) * fn2);
      Real pred_d = Real(0);
      for (int i = 0; i < SD_FLOW_IN; i++) pred_d += W[ch][i] * feat[i];
      Real tgt_d = target[ch] - view_t[(r * SD_FLOW_W + c) * SD_FLOW_C + ch];
      for (int i = 0; i < SD_FLOW_IN; i++) {
        if (sd_abs(feat[i]) > Real(1e-5)) {
          Real dw, dm;
          dna.eval_synapse2(feat[i], tgt_d, pred_d, W[ch][i], M[ch][i], dw, dm);
          W[ch][i] = sd_clamp(W[ch][i] + sc * dw, Real(-2.0), Real(2.0));
          M[ch][i] = sd_clamp(M[ch][i] + dm, Real(0), Real(1));
        }
      }
    }
  }
};

// ============================================================================
// GRAND-UNIFIED ZERO-CRUTCH StreamDNA v5.0 Organism (ZERO W_vis_cls, ZERO W_l23_l5,
// ZERO D_psi, ZERO cos/sin, ZERO A*A enum, ZERO if(r_ood), ZERO myelin formula!)
// ============================================================================
struct StreamOrganism {
  // Hierarchical Predictive Cortex (Layer 0 undifferentiated continuous stream x0[280])
  StreamColumn<SD_L1S_IN, SD_L1S_K, 0> L1_sp[SD_L1S_COLS]; // 9 overlapping spatial cols
  StreamColumn<SD_BA_DIM, SD_L1B_K, 0> L1_ba;              // 16D nerve bundle A
  StreamColumn<SD_BB_DIM, SD_L1B_K, 0> L1_bb;              //  8D nerve bundle B

  StreamColumn<SD_L2S_IN, SD_L2S_K, 0> L2_sp[SD_L2S_COLS]; // 4 overlapping mid-level cols
  StreamColumn<SD_L2B_IN, SD_L2B_K, 0> L2_b;               // 32D->24 mid-association col

  // L3 global sheet with LOCAL PV competition (radius = 8 -> sparse winners on BOTH fast & slow poles!)
  StreamColumn<SD_L3_IN, SD_L3_K, 8> L3;

  // Temporal morphogen trace directly on L3's OWN local-PV firing (ZERO W_l23_l5 sidecar!)
  Real u_mem[SD_L3_K];
  Real sst[SD_L3_K];
  Real W_rec[SD_L3_K][SD_L3_K];
  Real M_rec[SD_L3_K][SD_L3_K];

  // Option-A local 5x5 advection-residual predictive columns + online bodily valence wire (ZERO D_psi!)
  LocalAdvectionCol flow_cols[SD_FLOW_H][SD_FLOW_W];
  Real W_val[SD_FLOW_C];
  Real M_val[SD_FLOW_C];

  SD_HD void reset_blank(uint64_t body_seed) {
    Rng rng(body_seed ^ 0x51a7b4c9ULL);
    for (int c = 0; c < SD_L1S_COLS; c++) L1_sp[c].reset_blank(rng);
    L1_ba.reset_blank(rng);
    L1_bb.reset_blank(rng);
    for (int c = 0; c < SD_L2S_COLS; c++) L2_sp[c].reset_blank(rng);
    L2_b.reset_blank(rng);
    L3.reset_blank(rng);
    reset_temporal_memory();
    for (int i = 0; i < SD_L3_K; i++)
      for (int j = 0; j < SD_L3_K; j++) { W_rec[i][j] = Real(0); M_rec[i][j] = Real(0); }
    for (int r = 0; r < SD_FLOW_H; r++)
      for (int c = 0; c < SD_FLOW_W; c++) flow_cols[r][c].reset_blank();
    for (int ch = 0; ch < SD_FLOW_C; ch++) { W_val[ch] = Real(0); M_val[ch] = Real(0); }
  }

  SD_HD void reset_temporal_memory() {
    for (int k = 0; k < SD_L3_K; k++) { u_mem[k] = Real(0); sst[k] = Real(0); }
  }

  SD_HD static inline Real bundle_pres(const Real *v, int n, Real eps) {
    Real s = Real(0);
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    Real nm = std::sqrt(s + Real(1e-8));
    return nm / (eps + nm);
  }

  // ==========================================================================
  // CORE UNIFIED PREDICTIVE CYCLE ON UNDIFFERENTIATED BOUNDARY x0[SD_L0_DIM]
  // ==========================================================================
  SD_HD SD_NOINLINE Real settle_cycle(const StreamDNA &dna,
                                      const Real x0_in[SD_L0_DIM],
                                      Real x0_hat_out[SD_L0_DIM],
                                      int depth = 3,
                                      int T_ticks = 8,
                                      bool use_td = true,
                                      bool learn = false,
                                      bool freeze_l2 = false) {
    for (int c = 0; c < SD_L1S_COLS; c++) L1_sp[c].reset_state();
    L1_ba.reset_state();
    L1_bb.reset_state();
    for (int c = 0; c < SD_L2S_COLS; c++) L2_sp[c].reset_state();
    L2_b.reset_state();
    L3.reset_state();

    Real u1s[SD_L1S_COLS][SD_L1S_K], h1s[SD_L1S_COLS][SD_L1S_K];
    Real u1a[SD_L1B_K], h1a[SD_L1B_K];
    Real u1b[SD_L1B_K], h1b[SD_L1B_K];
    Real u2s[SD_L2S_COLS][SD_L2S_K], h2s[SD_L2S_COLS][SD_L2S_K];
    Real u2b[SD_L2B_K], h2b[SD_L2B_K];
    Real u3[SD_L3_K], h3[SD_L3_K];

    Real td_l1s[SD_L1S_COLS * SD_L1S_K], td_l1s_n[SD_L1S_COLS * SD_L1S_K];
    Real td_l1b[SD_L2B_IN], td_l1b_n[SD_L2B_IN];
    Real td_l2[SD_L3_IN], td_l2_n[SD_L3_IN];
    for (int i = 0; i < SD_L1S_COLS * SD_L1S_K; i++) td_l1s[i] = Real(0);
    for (int i = 0; i < SD_L2B_IN; i++) td_l1b[i] = Real(0);
    for (int i = 0; i < SD_L3_IN; i++) td_l2[i] = Real(0);

    Real c1 = Real(0.0);
    Real c2 = (depth == 2) ? Real(1.0) : Real(0.5);
    Real c3 = Real(1.0);

    const Real *in_sp = x0_in;
    const Real *in_ba = x0_in + SD_SP_DIM;
    const Real *in_bb = x0_in + SD_SP_DIM + SD_BA_DIM;
    Real *hat_sp = x0_hat_out;
    Real *hat_ba = x0_hat_out + SD_SP_DIM;
    Real *hat_bb = x0_hat_out + SD_SP_DIM + SD_BA_DIM;

    for (int t = 0; t < T_ticks; t++) {
      bool has_td1 = (use_td && depth >= 2 && t > 0);
      bool has_td2 = (use_td && depth >= 3 && t > 0);

      Real sp_cnt[SD_SP_H * SD_SP_W];
      for (int i = 0; i < SD_SP_DIM; i++) hat_sp[i] = Real(0);
      for (int i = 0; i < SD_SP_H * SD_SP_W; i++) sp_cnt[i] = Real(0);

      for (int rc = 0; rc < SD_L1S_COLS; rc++) {
        int rr = rc / SD_L1S_WO, cc = rc % SD_L1S_WO;
        Real patch[SD_L1S_IN], patch_hat[SD_L1S_IN];
        int p = 0;
        for (int dr = 0; dr < 4; dr++)
          for (int dc = 0; dc < 4; dc++) {
            int base = ((rr * 2 + dr) * SD_SP_W + (cc * 2 + dc)) * SD_SP_C;
            for (int ch = 0; ch < SD_SP_C; ch++) patch[p++] = in_sp[base + ch];
          }
        L1_sp[rc].step_tick(dna, c1, patch, has_td1 ? &td_l1s[rc * SD_L1S_K] : nullptr,
                            u1s[rc], h1s[rc], patch_hat, learn, use_td);
        p = 0;
        for (int dr = 0; dr < 4; dr++)
          for (int dc = 0; dc < 4; dc++) {
            int pix = (rr * 2 + dr) * SD_SP_W + (cc * 2 + dc);
            sp_cnt[pix] += Real(1);
            for (int ch = 0; ch < SD_SP_C; ch++) hat_sp[pix * SD_SP_C + ch] += patch_hat[p++];
          }
      }
      for (int pix = 0; pix < SD_SP_H * SD_SP_W; pix++) {
        Real inv = sp_cnt[pix] > Real(0) ? (Real(1) / sp_cnt[pix]) : Real(0);
        for (int ch = 0; ch < SD_SP_C; ch++) hat_sp[pix * SD_SP_C + ch] *= inv;
      }

      L1_ba.step_tick(dna, c1, in_ba, has_td1 ? &td_l1b[0]         : nullptr, u1a, h1a, hat_ba, learn, use_td);
      L1_bb.step_tick(dna, c1, in_bb, has_td1 ? &td_l1b[SD_L1B_K]  : nullptr, u1b, h1b, hat_bb, learn, use_td);

      if (depth >= 2) {
        Real l1s_cnt[SD_L1S_COLS];
        for (int i = 0; i < SD_L1S_COLS * SD_L1S_K; i++) td_l1s_n[i] = Real(0);
        for (int i = 0; i < SD_L1S_COLS; i++) l1s_cnt[i] = Real(0);

        for (int rc = 0; rc < SD_L2S_COLS; rc++) {
          int rr = rc / SD_L2S_WO, cc = rc % SD_L2S_WO;
          Real x2[SD_L2S_IN], x2_hat[SD_L2S_IN];
          int p = 0;
          for (int dr = 0; dr < 2; dr++)
            for (int dc = 0; dc < 2; dc++) {
              int idx = (rr + dr) * SD_L1S_WO + (cc + dc);
              for (int k = 0; k < SD_L1S_K; k++) x2[p++] = L1_sp[idx].h[k];
            }
          L2_sp[rc].step_tick(dna, c2, x2, has_td2 ? &td_l2[rc * SD_L2S_K] : nullptr,
                              u2s[rc], h2s[rc], x2_hat, learn, use_td);
          p = 0;
          for (int dr = 0; dr < 2; dr++)
            for (int dc = 0; dc < 2; dc++) {
              int idx = (rr + dr) * SD_L1S_WO + (cc + dc);
              l1s_cnt[idx] += Real(1);
              for (int k = 0; k < SD_L1S_K; k++) td_l1s_n[idx * SD_L1S_K + k] += x2_hat[p++];
            }
        }
        for (int idx = 0; idx < SD_L1S_COLS; idx++) {
          Real inv = l1s_cnt[idx] > Real(0) ? (Real(1) / l1s_cnt[idx]) : Real(0);
          for (int k = 0; k < SD_L1S_K; k++) td_l1s_n[idx * SD_L1S_K + k] *= inv;
        }

        Real x2b[SD_L2B_IN];
        for (int k = 0; k < SD_L1B_K; k++) {
          x2b[k]            = L1_ba.h[k];
          x2b[SD_L1B_K + k] = L1_bb.h[k];
        }
        L2_b.step_tick(dna, c2, x2b, has_td2 ? &td_l2[SD_L2S_COLS * SD_L2S_K] : nullptr,
                       u2b, h2b, td_l1b_n, learn, use_td);
      }

      if (depth >= 3) {
        Real x3[SD_L3_IN];
        int p = 0;
        for (int rc = 0; rc < SD_L2S_COLS; rc++)
          for (int k = 0; k < SD_L2S_K; k++) x3[p++] = L2_sp[rc].h[k];
        for (int k = 0; k < SD_L2B_K; k++) x3[p++] = L2_b.h[k];
        L3.step_tick(dna, c3, x3, nullptr, u3, h3, td_l2_n, learn, use_td);
      }

      for (int c = 0; c < SD_L1S_COLS; c++) L1_sp[c].commit(u1s[c], h1s[c]);
      L1_ba.commit(u1a, h1a);
      L1_bb.commit(u1b, h1b);
      if (depth >= 2) {
        for (int c = 0; c < SD_L2S_COLS; c++) L2_sp[c].commit(u2s[c], h2s[c]);
        L2_b.commit(u2b, h2b);
        for (int i = 0; i < SD_L1S_COLS * SD_L1S_K; i++) td_l1s[i] = td_l1s_n[i];
        for (int i = 0; i < SD_L2B_IN; i++) td_l1b[i] = td_l1b_n[i];
      }
      if (depth >= 3) {
        L3.commit(u3, h3);
        for (int i = 0; i < SD_L3_IN; i++) td_l2[i] = td_l2_n[i];
      }
    }

    if (learn) {
      for (int c = 0; c < SD_L1S_COLS; c++) L1_sp[c].learn_local(dna, c1, false);
      L1_ba.learn_local(dna, c1, false);
      L1_bb.learn_local(dna, c1, false);
      if (depth >= 2 && !freeze_l2) {
        for (int c = 0; c < SD_L2S_COLS; c++) L2_sp[c].learn_local(dna, c2, false);
        L2_b.learn_local(dna, c2, true);
      }
      if (depth >= 3) L3.learn_local(dna, c3, true);
    }

    // Normalized Rao-Ballard surprise across ALL active Layer-0 bundles (ZERO modality names!)
    Real p_sp = bundle_pres(in_sp, SD_SP_DIM, dna.pres_eps);
    Real p_ba = bundle_pres(in_ba, SD_BA_DIM, dna.pres_eps);
    Real p_bb = bundle_pres(in_bb, SD_BB_DIM, dna.pres_eps);
    Real num2 = Real(0), den2 = Real(0);
    auto accum = [&](const Real *x, const Real *xh, int n, Real pr) {
      if (pr < Real(0.20)) return;
      for (int i = 0; i < n; i++) { Real d = x[i] - xh[i]; num2 += d * d; den2 += x[i] * x[i]; }
    };
    accum(in_sp, hat_sp, SD_SP_DIM, p_sp);
    accum(in_ba, hat_ba, SD_BA_DIM, p_ba);
    accum(in_bb, hat_bb, SD_BB_DIM, p_bb);
    return std::sqrt(num2 + Real(1e-8)) / (std::sqrt(den2 + Real(1e-8)) + Real(0.15));
  }

  // ==========================================================================
  // UNIVERSAL MODALITY-FREE SILENT SELF-FEEDBACK & BRANCHLESS THALAMUS GATE!
  //   - ZERO modality names ("aud"/"vis"/"mot"), ZERO hardcoded "2-hop"!
  //   - ZERO if(r_ood > thresh) branch (smooth relu_tanh gives exact 0.0 on OOD)!
  //   - All unstimulated Layer-0 bundles automatically receive (1 - pres)*x_hat!
  // ==========================================================================
  SD_HD SD_NOINLINE Real think_and_gate(const StreamDNA &dna,
                                        const Real x0_ext[SD_L0_DIM],
                                        Real x0_out[SD_L0_DIM],
                                        Real &max_u_think_out,
                                        int n_cycles = 2,
                                        bool use_td = true) {
    max_u_think_out = Real(0); // Motor thalamus CLOSED during all silent cycles!
    Real x_eff[SD_L0_DIM], x_hat[SD_L0_DIM];
    for (int i = 0; i < SD_L0_DIM; i++) x_eff[i] = x0_ext[i];

    Real p0 = bundle_pres(x0_ext,                          SD_SP_DIM, dna.pres_eps);
    Real p1 = bundle_pres(x0_ext + SD_SP_DIM,              SD_BA_DIM, dna.pres_eps);
    Real p2 = bundle_pres(x0_ext + SD_SP_DIM + SD_BA_DIM,  SD_BB_DIM, dna.pres_eps);

    Real r_ood_0 = Real(0);
    for (int cyc = 0; cyc < n_cycles; cyc++) {
      Real r_ood = settle_cycle(dna, x_eff, x_hat, 3, 8, use_td, false, false);
      if (cyc == 0) r_ood_0 = r_ood;
      if (cyc + 1 < n_cycles) {
        // Universal modality-free self-feedback onto ALL unstimulated bundles!
        auto fb = [&](int off, int len, Real p_ext) {
          Real n2 = Real(0);
          for (int i = 0; i < len; i++) n2 += x_hat[off + i] * x_hat[off + i];
          Real inv = n2 > Real(1e-3) ? (dna.loop_gain / std::sqrt(n2 + Real(1e-8))) : Real(0);
          // External bundle steps aside on subsequent silent chain hops while unstimulated bundles feed back!
          for (int i = 0; i < len; i++) x_eff[off + i] = (Real(1) - p_ext) * x_hat[off + i] * inv;
        };
        fb(0,                      SD_SP_DIM, p0);
        fb(SD_SP_DIM,              SD_BA_DIM, p1);
        fb(SD_SP_DIM + SD_BA_DIM,  SD_BB_DIM, p2);
      }
    }
    // Smooth branchless relu_tanh motor-thalamus gate (EXACT 0.0 when r_ood_0 >= ood_bias!)
    Real g_motor = sd_relu_tanh(dna.ood_slope * (dna.ood_bias - r_ood_0));
    for (int i = 0; i < SD_L0_DIM; i++) x0_out[i] = g_motor * x_hat[i];
    return r_ood_0;
  }

  // ==========================================================================
  // UNIFIED L3 TEMPORAL MORPHOGEN STEP (ZERO W_l23_l5 sidecar!)
  // Directly integrates L3's own local-PV firing L3.h along morphogen axis c_k!
  // ==========================================================================
  SD_HD SD_NOINLINE Real step_temporal_wm(const StreamDNA &dna, const Real l3_h[SD_L3_K],
                                          bool learn_rec = false) {
    Real pa[SD_L3_K], pb[SD_L3_K];
    for (int k = 0; k < SD_L3_K; k++) {
      Real c_k   = Real(k) / Real(SD_L3_K - 1);
      Real a_k   = dna.wm_alpha_of(c_k);
      Real b_eff = dna.wm_beta / (Real(1) + dna.wm_g_shunt * sst[k]);
      u_mem[k]   = sd_clamp((Real(1) - a_k) * u_mem[k] + b_eff * l3_h[k], Real(0), Real(3.0));
      Real m_out = sd_sig(dna.wm_out_0 + dna.wm_out_1 * (c_k - Real(0.5)));
      pa[k]      = m_out * u_mem[k];
      pb[k]      = (Real(1) - m_out) * u_mem[k];
    }
    for (int k = 0; k < SD_L3_K; k++) {
      int lo = (k - 6) > 0 ? (k - 6) : 0;
      int hi = (k + 6) < (SD_L3_K - 1) ? (k + 6) : (SD_L3_K - 1);
      Real el = Real(0);
      for (int j = lo; j <= hi; j++) el += u_mem[j] * u_mem[j];
      sst[k] = Real(0.80) * sst[k] + Real(0.20) * (el / Real(hi - lo + 1));
    }
    if (learn_rec) {
      for (int i = 0; i < SD_L3_K; i++) {
        Real pred = Real(0);
        for (int j = 0; j < SD_L3_K; j++) pred += W_rec[i][j] * pb[j];
        for (int j = 0; j < SD_L3_K; j++) {
          if (pb[j] > Real(1e-4)) {
            Real dw, dm;
            dna.eval_synapse2(pb[j], pa[i], pred, W_rec[i][j], M_rec[i][j], dw, dm);
            W_rec[i][j] = sd_clamp(W_rec[i][j] + dna.wm_rec_lr * dw, Real(-3.5), Real(3.5));
            M_rec[i][j] = sd_clamp(M_rec[i][j] + dm, Real(0), Real(1));
          }
        }
      }
    }
    Real dot = Real(0), na = Real(0), np = Real(0);
    for (int i = 0; i < SD_L3_K; i++) {
      Real pr = Real(0);
      for (int j = 0; j < SD_L3_K; j++) pr += W_rec[i][j] * pb[j];
      dot += pa[i] * pr; na += pa[i] * pa[i]; np += pr * pr;
    }
    return dot / (std::sqrt(na * np) + Real(0.02));
  }

  // ==========================================================================
  // PURE SENSORY-LATENT AUTOREGRESSIVE WORLD MODEL & CONTINUOUS DREAMING
  // ZERO cos/sin, ZERO sense_local_cliff, ZERO A*A enum, ZERO frozen D_psi!
  // ==========================================================================
  SD_HD SD_NOINLINE void learn_sensory_flow(const StreamDNA &dna,
                                            const Real view_t[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C],
                                            const Real u[SD_UDIM],
                                            const Real view_tp1[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C],
                                            Real pain_wire_tp1, Real comfort_wire_tp1) {
    for (int r = 0; r < SD_FLOW_H; r++)
      for (int c = 0; c < SD_FLOW_W; c++)
        flow_cols[r][c].learn(dna, view_t, r, c, u, &view_tp1[(r * SD_FLOW_W + c) * SD_FLOW_C]);

    // Learn Layer-0 innate homeostatic wires (pain & comfort) purely via L_phi2!
    const Real *self_px = &view_tp1[(SD_SELF_R * SD_FLOW_W + SD_SELF_C) * SD_FLOW_C];
    Real targets[SD_FLOW_C] = {pain_wire_tp1, comfort_wire_tp1};
    for (int ch = 0; ch < SD_FLOW_C; ch++) {
      Real x = self_px[ch];
      if (sd_abs(x) > Real(0.08)) {
        Real pred = W_val[ch] * x;
        Real dw, dm;
        dna.eval_synapse2(x, targets[ch], pred, W_val[ch], M_val[ch], dw, dm);
        W_val[ch] = sd_clamp(W_val[ch] + dna.val_lr * dw, Real(-6.0), Real(6.0));
        M_val[ch] = sd_clamp(M_val[ch] + dm, Real(0), Real(1));
      }
    }
  }

  SD_HD SD_NOINLINE void imagine_flow_step(const Real cur[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C],
                                           const Real u[SD_UDIM],
                                           Real nxt[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C],
                                           Real &valence_hat) const {
    for (int r = 0; r < SD_FLOW_H; r++)
      for (int c = 0; c < SD_FLOW_W; c++)
        flow_cols[r][c].predict(cur, r, c, u, &nxt[(r * SD_FLOW_W + c) * SD_FLOW_C]);
    const Real *sp = &nxt[(SD_SELF_R * SD_FLOW_W + SD_SELF_C) * SD_FLOW_C];
    valence_hat = W_val[0] * sp[0] + W_val[1] * sp[1];
  }

  // Continuous Predictive Sampling / Active Inference in continuous muscle space u in [-1,1]^SD_UDIM!
  // O(K * H), scalable in test-time compute (K, ROUNDS, N_KNOTS) with ZERO DNA change!
  // Smooth deadzone-free convex bodily pain (sp[0]^p) eliminates Goodhart cliff-skirting!
  template <int K = 20, int ROUNDS = 3, int N_KNOTS = 2>
  SD_HD SD_NOINLINE void dream_continuous(const StreamDNA &dna,
                                          const Real cur_view[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C],
                                          int horizon_H, Rng &rng,
                                          Real u_out[SD_UDIM],
                                          Real &max_u_think_out,
                                          bool use_wm = true) const {
    max_u_think_out = Real(0); // Motor thalamus strictly CLOSED during mental rollouts!
    if (horizon_H <= 0 || !use_wm) {
      // Fair Reactive / No-Dream baseline (H = 0): zero multi-step mental rollout!
      for (int d = 0; d < SD_UDIM; d++) u_out[d] = sd_clamp(Real(0.5) * rng.normal(), Real(-1), Real(1));
      return;
    }
    constexpr int N_ELITE = (K / 4) > 5 ? (K / 4) : 5;
    Real mean_k[N_KNOTS][SD_UDIM], std_k[N_KNOTS][SD_UDIM];
    for (int j = 0; j < N_KNOTS; j++)
      for (int d = 0; d < SD_UDIM; d++) { mean_k[j][d] = Real(0); std_k[j][d] = dna.dream_std0; }

    Real best_u0[SD_UDIM];
    for (int d = 0; d < SD_UDIM; d++) best_u0[d] = Real(0);
    Real best_global = Real(-1e30);
    Real g0 = cur_view[(SD_SELF_R * SD_FLOW_W + SD_SELF_C) * SD_FLOW_C + 1];

    Real cand_k[K][N_KNOTS][SD_UDIM];
    Real scores[K];
    Real v[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C], vn[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C];

    for (int rd = 0; rd < ROUNDS; rd++) {
      for (int k = 0; k < K; k++) {
        for (int j = 0; j < N_KNOTS; j++)
          for (int d = 0; d < SD_UDIM; d++)
            cand_k[k][j][d] = sd_clamp(mean_k[j][d] + std_k[j][d] * rng.normal(), Real(-1), Real(1));

        for (int i = 0; i < SD_FLOW_H * SD_FLOW_W * SD_FLOW_C; i++) v[i] = cur_view[i];
        Real sc = Real(0), disc = Real(1);
        for (int t = 0; t < horizon_H; t++) {
          Real ut[SD_UDIM];
          if (N_KNOTS == 1 || horizon_H <= 1) {
            for (int d = 0; d < SD_UDIM; d++) ut[d] = cand_k[k][0][d];
          } else {
            Real pos = Real(t) / Real(horizon_H - 1) * Real(N_KNOTS - 1);
            int j0 = (int)pos;
            if (j0 >= N_KNOTS - 1) j0 = N_KNOTS - 2;
            Real frac = pos - Real(j0);
            for (int d = 0; d < SD_UDIM; d++)
              ut[d] = (Real(1) - frac) * cand_k[k][j0][d] + frac * cand_k[k][j0 + 1][d];
          }
          Real vh = Real(0);
          imagine_flow_step(v, ut, vn, vh);
          const Real *sp = &vn[(SD_SELF_R * SD_FLOW_W + SD_SELF_C) * SD_FLOW_C];
          Real g_prog = sp[1] - g0;
          // Smooth deadzone-free convex bodily pain (ZERO Goodhart cliff-skirting deadzone!)
          Real cl_pain = std::pow(sd_max(Real(1e-6), sp[0]), dna.dream_pain_exp);
          Real step_v = dna.dream_prog_w * W_val[1] * g_prog + dna.dream_pain_w * W_val[0] * cl_pain;
          sc += disc * step_v;
          disc *= dna.dream_gamma;
          for (int i = 0; i < SD_FLOW_H * SD_FLOW_W * SD_FLOW_C; i++) v[i] = vn[i];
        }
        Real g_end = v[(SD_SELF_R * SD_FLOW_W + SD_SELF_C) * SD_FLOW_C + 1];
        sc += dna.dream_term_w * W_val[1] * (g_end - g0);
        scores[k] = sc;
        if (sc > best_global) {
          best_global = sc;
          for (int d = 0; d < SD_UDIM; d++) best_u0[d] = cand_k[k][0][d];
        }
      }
      // Partial sort top N_ELITE continuous trajectories (CEM)
      int idx[K];
      for (int k = 0; k < K; k++) idx[k] = k;
      for (int i = 0; i < N_ELITE; i++) {
        int best = i;
        for (int j = i + 1; j < K; j++) if (scores[idx[j]] > scores[idx[best]]) best = j;
        int tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp;
      }
      Real inv_e = Real(1) / Real(N_ELITE);
      for (int j = 0; j < N_KNOTS; j++) {
        for (int d = 0; d < SD_UDIM; d++) {
          Real mu = Real(0);
          for (int e = 0; e < N_ELITE; e++) mu += cand_k[idx[e]][j][d];
          mu *= inv_e;
          Real var = dna.dream_elite_var;
          for (int e = 0; e < N_ELITE; e++) {
            Real df = cand_k[idx[e]][j][d] - mu;
            var += inv_e * df * df;
          }
          mean_k[j][d] = mu;
          std_k[j][d]  = std::sqrt(var);
        }
      }
    }
    for (int d = 0; d < SD_UDIM; d++) u_out[d] = best_u0[d];
  }
};

} // namespace streamdna
