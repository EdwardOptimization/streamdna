#pragma once
// ============================================================================
// #4 Autonomous Deep Thinking & Long-Horizon Latent Sheet (896 B = 224 float32)
//   - ZERO built-in urgency / impatience / episode timer!
//   - ZERO ungrounded v_lat hallucination shortcut!
//   - Unit-ball continuous motor consistency (||u|| <= 1) eliminates corner
//     Goodharting under high test-time compute (K = 16 -> 64 -> 128)!
//   - Conserved 256 B Homeostatic NMDA L_phi3 + Evolved 576 B F_theta (12->8->6)
//   - Autonomous Adaptive Thinking Depth (System-1 Fast Exit vs System-2 Deep):
//       * Clear straightaway -> 1 fast round (H_fast=4, 2 knots) exits early!
//       * Cognitive impasse (cliff/trap ahead) -> expands to H_deep=10 with
//         3-knot S-curve continuous planning (turn-out -> pass-gap -> turn-back)
//         and full compute budget (K, ROUNDS)!
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define D4_HD __host__ __device__
#define D4_NOINLINE __noinline__
#else
#define D4_HD
#define D4_NOINLINE
#endif

namespace deep4 {

#ifdef D4_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

#ifndef D4_H
#define D4_H 9
#endif
#ifndef D4_W
#define D4_W 9
#endif
#ifndef D4_R
#define D4_R 2
#endif
#ifndef D4_SELF_R
#define D4_SELF_R 6
#endif
#ifndef D4_SELF_C
#define D4_SELF_C 4
#endif

static constexpr int D4_C_SENS = 2;
static constexpr int D4_C_HID  = 4;
static constexpr int D4_C_TOT  = D4_C_SENS + D4_C_HID; // 6 channels (2 sensory + 4 hidden)
static constexpr int D4_NB     = (2 * D4_R + 1) * (2 * D4_R + 1) - 1;
static constexpr int D4_UDIM   = 2;
static constexpr int D4_TR_IN  = D4_NB * (1 + D4_UDIM); // 72 (9x9) or 144 (13x13)

static constexpr int D4_DNA_FLOATS = 224; // 896 B immutable DNA

D4_HD static inline Real d4_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
D4_HD static inline Real d4_abs(Real x) { return x < Real(0) ? -x : x; }
D4_HD static inline Real d4_max(Real a, Real b) { return a > b ? a : b; }
D4_HD static inline Real d4_tanh(Real x) { return std::tanh(d4_clamp(x, Real(-16), Real(16))); }
D4_HD static inline Real d4_sig(Real x) {
  Real xc = d4_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(D4_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
D4_HD static inline Real d4_silu(Real z) { return z * d4_sig(z); }

// Natural muscle unit-ball projection (eliminates |u|=1.41 square-corner OOD extrapolation!)
D4_HD static inline void project_u_ball(Real u[D4_UDIM]) {
  Real n2 = u[0] * u[0] + u[1] * u[1];
  if (n2 > Real(1)) {
    Real inv = Real(1) / std::sqrt(n2);
    u[0] *= inv;
    u[1] *= inv;
  }
}

struct Rng {
  uint64_t s;
  D4_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  D4_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  D4_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  D4_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

struct DeepDNA {
  Real phi[64];     // [0..63]   256 B Conserved Homeostatic NMDA L_phi3 (5->8->3)
  Real fcell[144];  // [64..207] 576 B Evolved Local Nonlinear Latent Cell F_theta (12->8->6)
  Real flow_lr;
  Real val_lr;
  Real dream_gamma;
  Real dream_prog_w;
  Real dream_pain_w;
  Real dream_pain_exp;
  Real dream_term_w;
  Real dream_std0;
  Real dream_elite_var;
  Real dream_maxp_w;   // [217] worst-step trajectory safety weight (prevents cliff-cutting in long H!)
  Real think_prog_th;  // [218] autonomous early-exit min fast progress (NO timer!)
  Real think_pain_th;  // [219] autonomous early-exit max fast pain (NO timer!)
  Real gain_sens;      // [220] sensory reaction-diffusion gain
  Real gain_hid;       // [221] hidden latent channel update gain
  Real step_smooth_w;  // [222] smooth motor-jerk regularization
  Real reserved;       // [223]

  D4_HD void decode(const float *raw) {
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * d4_tanh(Real(raw[idx])); };
    for (int i = 0; i < 64; i++) phi[i] = Real(raw[i]);
    for (int i = 0; i < 144; i++) fcell[i] = Real(raw[64 + i]);

    flow_lr         = Real(0.10) + Real(0.45) * u01(208);
    val_lr          = Real(0.08) + Real(0.32) * u01(209);
    dream_gamma     = Real(0.86) + Real(0.135) * u01(210); // high gamma for genuine long-horizon lookahead!
    dream_prog_w    = Real(0.40) + Real(4.60) * u01(211);
    dream_pain_w    = Real(0.50) + Real(8.50) * u01(212);
    dream_pain_exp  = Real(1.00) + Real(2.00) * u01(213);
    dream_term_w    = Real(0.80) + Real(8.20) * u01(214);  // strong terminal comfort valuation!
    dream_std0      = Real(0.50) + Real(0.50) * u01(215);
    dream_elite_var = Real(0.01) + Real(0.05) * u01(216);
    dream_maxp_w    = Real(0.50) + Real(11.50) * u01(217);
    think_prog_th   = Real(0.04) + Real(0.20) * u01(218);
    think_pain_th   = Real(0.02) + Real(0.28) * u01(219);
    gain_sens       = Real(0.35) * u01(220);
    gain_hid        = Real(0.15) + Real(0.75) * u01(221);
    step_smooth_w   = Real(0.25) * u01(222);
    reserved        = d4_tanh(Real(raw[223]));
  }

  // Conserved 3-output Homeostatic NMDA synaptic cell L_phi3 (1500+ step drift-free!)
  D4_HD inline void eval_synapse3(Real x_pre, Real y_post, Real y_pred, Real w, Real m,
                                  Real &dw, Real &dm) const {
    Real e = y_post - y_pred;
    Real s0 = x_pre, s1 = e, s2 = y_pred, s3 = Real(0.25) * w, s4 = m;
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*5+0]*s0 + phi[h*5+1]*s1 + phi[h*5+2]*s2 + phi[h*5+3]*s3 + phi[h*5+4]*s4;
      Real a = d4_silu(z);
      o0 += phi[40 + h] * a;
      o1 += phi[48 + h] * a;
      o2 += phi[56 + h] * a;
    }
    Real pre_g = d4_tanh(Real(2.0) * d4_abs(x_pre));
    Real err_g = d4_tanh(Real(2.0) * e);
    Real dw_err = Real(0.45) * pre_g * err_g * d4_tanh(o0);
    Real dw_hom = Real(-0.012) * pre_g * d4_sig(o2) * w;
    dw = dw_err + dw_hom;
    dm = Real(0.15) * pre_g * d4_tanh(o1);
  }

  D4_HD inline void eval_fcell(const Real z_adv[D4_C_TOT], const Real lap[D4_C_TOT],
                               Real dz_out[D4_C_TOT]) const {
    Real hid[8];
    for (int h = 0; h < 8; h++) {
      Real z = Real(0);
      const Real *wh = &fcell[h * 12];
      for (int c = 0; c < D4_C_TOT; c++) z += wh[c] * z_adv[c] + wh[D4_C_TOT + c] * lap[c];
      hid[h] = d4_silu(z);
    }
    for (int c = 0; c < D4_C_TOT; c++) {
      Real o = Real(0);
      const Real *wo = &fcell[96 + c * 8];
      for (int h = 0; h < 8; h++) o += wo[h] * hid[h];
      dz_out[c] = o;
    }
  }
};

struct ThinkStats {
  int engaged_deep;  // 0 = Fast System-1 early exit, 1 = Deep System-2 engaged
  int rollouts_used; // total mental trajectories evaluated this tick
  int horizon_used;  // actual horizon rolled out (H_fast or H_deep)
};

struct DeepSheetOrg {
  Real W_tr[D4_H][D4_W][D4_TR_IN];
  Real M_tr[D4_H][D4_W][D4_TR_IN];
  Real W_val[D4_C_SENS];
  Real M_val[D4_C_SENS];

  D4_HD void reset_blank() {
    for (int r = 0; r < D4_H; r++)
      for (int c = 0; c < D4_W; c++)
        for (int i = 0; i < D4_TR_IN; i++) { W_tr[r][c][i] = Real(0); M_tr[r][c][i] = Real(0); }
    for (int ch = 0; ch < D4_C_SENS; ch++) { W_val[ch] = Real(0); M_val[ch] = Real(0); }
  }

  D4_HD static inline void build_tr_feat_sens(const Real view[D4_H * D4_W * D4_C_SENS],
                                              int r, int c, int ch, const Real u[D4_UDIM], Real feat[D4_TR_IN]) {
    Real vc = view[(r * D4_W + c) * D4_C_SENS + ch];
    int p = 0;
    for (int dr = -D4_R; dr <= D4_R; dr++) {
      int rr = r + dr; if (rr < 0) rr = 0; if (rr >= D4_H) rr = D4_H - 1;
      for (int dc = -D4_R; dc <= D4_R; dc++) {
        if (dr == 0 && dc == 0) continue;
        int cc = c + dc; if (cc < 0) cc = 0; if (cc >= D4_W) cc = D4_W - 1;
        Real diff = view[(rr * D4_W + cc) * D4_C_SENS + ch] - vc;
        feat[p++] = diff;
        for (int k = 0; k < D4_UDIM; k++) feat[p++] = diff * u[k];
      }
    }
  }

  D4_HD D4_NOINLINE void learn_play_step(const DeepDNA &dna,
                                         const Real view_t[D4_H * D4_W * D4_C_SENS],
                                         const Real u_raw[D4_UDIM],
                                         const Real view_tp1[D4_H * D4_W * D4_C_SENS],
                                         Real pain_wire, Real comf_wire) {
    Real u[D4_UDIM] = {u_raw[0], u_raw[1]};
    project_u_ball(u);
    for (int r = 0; r < D4_H; r++) {
      for (int c = 0; c < D4_W; c++) {
        Real *Ww = W_tr[r][c];
        Real *Mw = M_tr[r][c];
        for (int ch = 0; ch < D4_C_SENS; ch++) {
          Real feat[D4_TR_IN];
          build_tr_feat_sens(view_t, r, c, ch, u, feat);
          Real fn2 = Real(0);
          for (int i = 0; i < D4_TR_IN; i++) fn2 += feat[i] * feat[i];
          Real sc = dna.flow_lr / (Real(1) + Real(0.5) * fn2);
          Real pred_d = Real(0);
          for (int i = 0; i < D4_TR_IN; i++) pred_d += Ww[i] * feat[i];
          Real tgt_d = view_tp1[(r * D4_W + c) * D4_C_SENS + ch] - view_t[(r * D4_W + c) * D4_C_SENS + ch];
          for (int i = 0; i < D4_TR_IN; i++) {
            if (d4_abs(feat[i]) > Real(1e-5)) {
              Real dw, dm;
              dna.eval_synapse3(feat[i], tgt_d, pred_d, Ww[i], Mw[i], dw, dm);
              Ww[i] = d4_clamp(Ww[i] + sc * dw, Real(-2.0), Real(2.0));
              Mw[i] = d4_clamp(Mw[i] + dm, Real(0), Real(1));
            }
          }
        }
      }
    }
    const Real *sp = &view_tp1[(D4_SELF_R * D4_W + D4_SELF_C) * D4_C_SENS];
    Real tgts[D4_C_SENS] = {pain_wire, comf_wire};
    for (int ch = 0; ch < D4_C_SENS; ch++) {
      Real x = sp[ch];
      if (d4_abs(x) > Real(0.08)) {
        Real pr = W_val[ch] * x, dw, dm;
        dna.eval_synapse3(x, tgts[ch], pr, W_val[ch], M_val[ch], dw, dm);
        W_val[ch] = d4_clamp(W_val[ch] + dna.val_lr * dw, Real(-6.0), Real(6.0));
        M_val[ch] = d4_clamp(M_val[ch] + dm, Real(0), Real(1));
      }
    }
  }

  D4_HD D4_NOINLINE void apply_fcell_sheet(const DeepDNA &dna,
                                           const Real z_in[D4_H * D4_W * D4_C_TOT],
                                           Real z_out[D4_H * D4_W * D4_C_TOT],
                                           bool update_sens) const {
    for (int r = 0; r < D4_H; r++) {
      for (int c = 0; c < D4_W; c++) {
        const Real *zc = &z_in[(r * D4_W + c) * D4_C_TOT];
        Real lap[D4_C_TOT];
        for (int ch = 0; ch < D4_C_TOT; ch++) lap[ch] = Real(0);
        int cnt = 0;
        for (int dr = -1; dr <= 1; dr++) {
          int rr = r + dr; if (rr < 0 || rr >= D4_H) continue;
          for (int dc = -1; dc <= 1; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0 || cc >= D4_W) continue;
            const Real *zn = &z_in[(rr * D4_W + cc) * D4_C_TOT];
            for (int ch = 0; ch < D4_C_TOT; ch++) lap[ch] += zn[ch] - zc[ch];
            cnt++;
          }
        }
        Real inv = Real(1) / Real(cnt > 0 ? cnt : 1);
        for (int ch = 0; ch < D4_C_TOT; ch++) lap[ch] *= inv;

        Real dz[D4_C_TOT];
        dna.eval_fcell(zc, lap, dz);
        Real *zo = &z_out[(r * D4_W + c) * D4_C_TOT];
        for (int ch = 0; ch < D4_C_SENS; ch++) {
          zo[ch] = update_sens
              ? d4_clamp(zc[ch] + dna.gain_sens * d4_tanh(dz[ch]), Real(0), Real(1))
              : zc[ch];
        }
        for (int ch = D4_C_SENS; ch < D4_C_TOT; ch++) {
          zo[ch] = d4_tanh(zc[ch] + dna.gain_hid * dz[ch]);
        }
      }
    }
  }

  D4_HD void encode_init(const DeepDNA &dna,
                         const Real cur_view[D4_H * D4_W * D4_C_SENS],
                         Real z_out[D4_H * D4_W * D4_C_TOT]) const {
    Real z0[D4_H * D4_W * D4_C_TOT];
    for (int i = 0; i < D4_H * D4_W; i++) {
      z0[i * D4_C_TOT + 0] = cur_view[i * D4_C_SENS + 0];
      z0[i * D4_C_TOT + 1] = cur_view[i * D4_C_SENS + 1];
      for (int ch = D4_C_SENS; ch < D4_C_TOT; ch++) z0[i * D4_C_TOT + ch] = Real(0);
    }
    apply_fcell_sheet(dna, z0, z_out, false);
  }

  D4_HD D4_NOINLINE void imagine_step(const DeepDNA &dna,
                                      const Real z_cur[D4_H * D4_W * D4_C_TOT],
                                      const Real u[D4_UDIM],
                                      Real z_nxt[D4_H * D4_W * D4_C_TOT]) const {
    Real z_adv[D4_H * D4_W * D4_C_TOT];
    for (int r = 0; r < D4_H; r++) {
      for (int c = 0; c < D4_W; c++) {
        const Real *Ww = W_tr[r][c];
        const Real *zc = &z_cur[(r * D4_W + c) * D4_C_TOT];
        Real ds[D4_C_TOT];
        for (int ch = 0; ch < D4_C_TOT; ch++) ds[ch] = Real(0);
        int p = 0;
        for (int dr = -D4_R; dr <= D4_R; dr++) {
          int rr = r + dr; if (rr < 0) rr = 0; if (rr >= D4_H) rr = D4_H - 1;
          for (int dc = -D4_R; dc <= D4_R; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0) cc = 0; if (cc >= D4_W) cc = D4_W - 1;
            Real k_nb = Ww[p] + Ww[p + 1] * u[0] + Ww[p + 2] * u[1];
            p += 3;
            const Real *zn = &z_cur[(rr * D4_W + cc) * D4_C_TOT];
            for (int ch = 0; ch < D4_C_TOT; ch++) ds[ch] += k_nb * (zn[ch] - zc[ch]);
          }
        }
        Real *za = &z_adv[(r * D4_W + c) * D4_C_TOT];
        for (int ch = 0; ch < D4_C_SENS; ch++) za[ch] = d4_clamp(zc[ch] + ds[ch], Real(0), Real(1));
        for (int ch = D4_C_SENS; ch < D4_C_TOT; ch++) za[ch] = d4_clamp(zc[ch] + ds[ch], Real(-2), Real(2));
      }
    }
    apply_fcell_sheet(dna, z_adv, z_nxt, true);
  }

  // Evaluate ONE continuous trajectory spline (2 or 3 knots) over H steps!
  // Value comes 100% from self-learned bodily homeostasis (W_val[0], W_val[1]) - ZERO v_lat shortcut!
  template <int N_KNOTS>
  D4_HD inline Real score_trajectory(const DeepDNA &dna,
                                     const Real z0[D4_H * D4_W * D4_C_TOT],
                                     Real g0,
                                     const Real knots[N_KNOTS][D4_UDIM],
                                     int H,
                                     Real &out_prog, Real &out_maxp) const {
    Real z[D4_H * D4_W * D4_C_TOT], zn[D4_H * D4_W * D4_C_TOT];
    for (int i = 0; i < D4_H * D4_W * D4_C_TOT; i++) z[i] = z0[i];

    Real sc = Real(0), disc = Real(1), max_p = Real(0);
    Real prev_u[D4_UDIM] = {knots[0][0], knots[0][1]};
    for (int t = 0; t < H; t++) {
      Real ut[D4_UDIM];
      if (N_KNOTS == 1 || H <= 1) {
        ut[0] = knots[0][0]; ut[1] = knots[0][1];
      } else {
        Real pos = Real(t) / Real(H - 1) * Real(N_KNOTS - 1);
        int j0 = (int)pos;
        if (j0 >= N_KNOTS - 1) j0 = N_KNOTS - 2;
        Real frac = pos - Real(j0);
        for (int d = 0; d < D4_UDIM; d++)
          ut[d] = (Real(1) - frac) * knots[j0][d] + frac * knots[j0 + 1][d];
      }
      project_u_ball(ut);
      imagine_step(dna, z, ut, zn);
      const Real *zs = &zn[(D4_SELF_R * D4_W + D4_SELF_C) * D4_C_TOT];
      Real g_prog = zs[1] - g0;
      Real p_t = d4_max(Real(1e-6), zs[0]);
      if (p_t > max_p) max_p = p_t;
      Real cl_pain = std::pow(p_t, dna.dream_pain_exp);
      Real du2 = (ut[0] - prev_u[0]) * (ut[0] - prev_u[0]) + (ut[1] - prev_u[1]) * (ut[1] - prev_u[1]);
      prev_u[0] = ut[0]; prev_u[1] = ut[1];

      Real step_v = dna.dream_prog_w * W_val[1] * g_prog
                  + dna.dream_pain_w * W_val[0] * cl_pain
                  - dna.step_smooth_w * du2;
      sc += disc * step_v;
      disc *= dna.dream_gamma;
      for (int i = 0; i < D4_H * D4_W * D4_C_TOT; i++) z[i] = zn[i];
    }
    Real g_end = z[(D4_SELF_R * D4_W + D4_SELF_C) * D4_C_TOT + 1];
    out_prog = g_end - g0;
    out_maxp = max_p;
    sc += dna.dream_term_w * W_val[1] * out_prog
        + dna.dream_maxp_w * W_val[0] * std::pow(d4_max(Real(1e-6), max_p), dna.dream_pain_exp);
    return sc;
  }

  // Autonomous Adaptive Thinking (ZERO urgency timer, ZERO fixed T!):
  //   Phase 1 (Fast System-1): H_fast = min(4, H_deep), 2 knots, 1 fast pass.
  //     If clear high-progress safe path exists (prog > think_prog_th && maxp < think_pain_th)
  //     -> EARLY EXIT immediately!
  //   Phase 2 (Deep System-2 on Cognitive Impasse):
  //     Expands to H_deep (e.g. 10 steps) with 3-knot S-curve continuous spline & full (K, ROUNDS)!
  template <int K = 32, int ROUNDS = 3>
  D4_HD D4_NOINLINE void dream_adaptive(const DeepDNA &dna,
                                        const Real cur_view[D4_H * D4_W * D4_C_SENS],
                                        int H_deep, Rng &rng,
                                        Real u_out[D4_UDIM],
                                        ThinkStats *stats = nullptr,
                                        bool use_wm = true,
                                        bool force_deep = false) const {
    if (H_deep <= 0 || !use_wm) {
      u_out[0] = Real(0.5) * rng.normal();
      u_out[1] = Real(0.5) * rng.normal();
      project_u_ball(u_out);
      if (stats) { stats->engaged_deep = 0; stats->rollouts_used = 0; stats->horizon_used = 0; }
      return;
    }

    Real z0[D4_H * D4_W * D4_C_TOT];
    encode_init(dna, cur_view, z0);
    Real g0 = cur_view[(D4_SELF_R * D4_W + D4_SELF_C) * D4_C_SENS + 1];

    // ---- Phase 1: Fast System-1 Intuitive Check (1 round, H_fast <= 4, 2 knots) ----
    int H_fast = H_deep < 4 ? H_deep : 4;
    constexpr int K_FAST = K < 16 ? K : 16;
    Real best_fast_sc = Real(-1e30), best_fast_prog = Real(-1), best_fast_maxp = Real(1);
    Real best_fast_u0[D4_UDIM] = {Real(0), Real(0)};
    int rollouts = 0;

    if (!force_deep) {
      for (int k = 0; k < K_FAST; k++) {
        Real kn[2][D4_UDIM];
        for (int j = 0; j < 2; j++) {
          kn[j][0] = dna.dream_std0 * rng.normal();
          kn[j][1] = dna.dream_std0 * rng.normal();
          project_u_ball(kn[j]);
        }
        Real prg = Real(0), mxp = Real(0);
        Real sc = score_trajectory<2>(dna, z0, g0, kn, H_fast, prg, mxp);
        rollouts++;
        if (sc > best_fast_sc) {
          best_fast_sc = sc; best_fast_prog = prg; best_fast_maxp = mxp;
          best_fast_u0[0] = kn[0][0]; best_fast_u0[1] = kn[0][1];
        }
      }
      // Autonomous early exit when fast check already sees a clear, safe, high-progress path!
      if (H_deep <= 4 || (best_fast_prog > dna.think_prog_th && best_fast_maxp < dna.think_pain_th)) {
        u_out[0] = best_fast_u0[0]; u_out[1] = best_fast_u0[1];
        if (stats) { stats->engaged_deep = 0; stats->rollouts_used = rollouts; stats->horizon_used = H_fast; }
        return;
      }
    }

    // ---- Phase 2: Cognitive Impasse -> Deep System-2 Long-Horizon 3-Knot S-Curve Planning ----
    constexpr int N_KNOTS = 3;
    constexpr int N_ELITE = (K / 4) > 5 ? (K / 4) : 5;
    Real mean_k[N_KNOTS][D4_UDIM], std_k[N_KNOTS][D4_UDIM];
    for (int j = 0; j < N_KNOTS; j++)
      for (int d = 0; d < D4_UDIM; d++) { mean_k[j][d] = Real(0); std_k[j][d] = dna.dream_std0; }

    Real best_u0[D4_UDIM] = {best_fast_u0[0], best_fast_u0[1]};
    Real best_global = Real(-1e30);
    Real cand_k[K][N_KNOTS][D4_UDIM], scores[K];

    for (int rd = 0; rd < ROUNDS; rd++) {
      for (int k = 0; k < K; k++) {
        for (int j = 0; j < N_KNOTS; j++) {
          cand_k[k][j][0] = mean_k[j][0] + std_k[j][0] * rng.normal();
          cand_k[k][j][1] = mean_k[j][1] + std_k[j][1] * rng.normal();
          project_u_ball(cand_k[k][j]);
        }
        Real prg = Real(0), mxp = Real(0);
        Real sc = score_trajectory<N_KNOTS>(dna, z0, g0, cand_k[k], H_deep, prg, mxp);
        rollouts++;
        scores[k] = sc;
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
        for (int d = 0; d < D4_UDIM; d++) {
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
    }
    u_out[0] = best_u0[0]; u_out[1] = best_u0[1];
    if (stats) { stats->engaged_deep = 1; stats->rollouts_used = rollouts; stats->horizon_used = H_deep; }
  }
};

} // namespace deep4
