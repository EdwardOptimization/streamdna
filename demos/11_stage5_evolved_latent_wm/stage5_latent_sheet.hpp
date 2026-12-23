#pragma once
// ============================================================================
// Stage-5 Bitter-Lesson Core: Self-Grown Local Spatiotemporal Latent Sheet
//   1. Single-Life Self-Grown Body Transport W_tr[r,c] (initialized to 0.0 at
//      birth, learned online purely via evolved 256 B Homeostatic NMDA L_phi3!)
//      -> Transports ALL C=6 latent channels at O(1) extra parameters!
//   2. Evolved Local Nonlinear Latent Cell F_theta (12 -> 8 -> 6 bias-free SiLU,
//      evolved from mu = 0.0 on RTX 5090; ZERO hand-coded ISTA/sharpening/D_psi!)
//      -> Operates on (z_adv, laplacian_3x3(z_adv)) across sensory + 4 free
//      hidden latent channels, naturally scaling to ANY sheet size (9x9, 13x13..),
//      experience length (288 -> 1500+), think compute K, and horizon H!
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define S5_HD __host__ __device__
#define S5_NOINLINE __noinline__
#else
#define S5_HD
#define S5_NOINLINE
#endif

namespace stage5 {

#ifdef S5_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

#ifndef S5_H
#define S5_H 9
#endif
#ifndef S5_W
#define S5_W 9
#endif
#ifndef S5_R
#define S5_R 2
#endif
#ifndef S5_SELF_R
#define S5_SELF_R 6
#endif
#ifndef S5_SELF_C
#define S5_SELF_C 4
#endif

static constexpr int S5_C_SENS = 2;
static constexpr int S5_C_HID  = 4;
static constexpr int S5_C_TOT  = S5_C_SENS + S5_C_HID; // 6 channels (2 sensory + 4 free hidden latent)
static constexpr int S5_NB     = (2 * S5_R + 1) * (2 * S5_R + 1) - 1;
static constexpr int S5_UDIM   = 2;
static constexpr int S5_TR_IN  = S5_NB * (1 + S5_UDIM); // 72 (9x9 r=2) or 144 (13x13 r=3)

// Total DNA = 64 (L_phi3) + 144 (F_theta: 12->8->6) + 16 (scalars) = 224 float32 = 896 B!
static constexpr int S5_DNA_FLOATS = 224;

S5_HD static inline Real s5_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
S5_HD static inline Real s5_abs(Real x) { return x < Real(0) ? -x : x; }
S5_HD static inline Real s5_max(Real a, Real b) { return a > b ? a : b; }
S5_HD static inline Real s5_tanh(Real x) { return std::tanh(s5_clamp(x, Real(-16), Real(16))); }
S5_HD static inline Real s5_sig(Real x) {
  Real xc = s5_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(S5_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
S5_HD static inline Real s5_silu(Real z) { return z * s5_sig(z); }

struct Rng {
  uint64_t s;
  S5_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  S5_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  S5_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  S5_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

struct Stage5DNA {
  Real phi[64];     // [0..63]   256 B Homeostatic NMDA synaptic cell L_phi3 (5->8->3)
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
  Real v_lat[S5_C_HID]; // [217..220] evolved value readout from the 4 free hidden latent channels!
  Real gain_sens;       // [221] evolved reaction-diffusion sensory sharpening gain
  Real gain_hid;        // [222] evolved hidden latent update gain
  Real reserved;

  S5_HD void decode(const float *raw) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * s5_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * s5_tanh(Real(raw[idx])); };
    for (int i = 0; i < 64; i++) phi[i] = Real(raw[i]);
    for (int i = 0; i < 144; i++) fcell[i] = Real(raw[64 + i]);

    flow_lr         = Real(0.10) + Real(0.45) * u01(208);
    val_lr          = Real(0.08) + Real(0.32) * u01(209);
    dream_gamma     = Real(0.78) + Real(0.21) * u01(210);
    dream_prog_w    = Real(0.50) + Real(5.00) * u01(211);
    dream_pain_w    = Real(0.50) + Real(9.50) * u01(212);
    dream_pain_exp  = Real(1.00) + Real(2.00) * u01(213);
    dream_term_w    = Real(0.20) + Real(4.00) * u01(214);
    dream_std0      = Real(0.45) + Real(0.55) * u01(215);
    dream_elite_var = Real(0.005) + Real(0.045) * u01(216);
    for (int k = 0; k < S5_C_HID; k++) v_lat[k] = sym(217 + k, Real(2.5));
    gain_sens       = Real(0.35) * u01(221);
    gain_hid        = Real(0.15) + Real(0.75) * u01(222);
    reserved        = sym(223, Real(1.0));
  }

  // Evolved 3-output Homeostatic NMDA synaptic cell L_phi3 (1500-step stable!)
  S5_HD inline void eval_synapse3(Real x_pre, Real y_post, Real y_pred, Real w, Real m,
                                  Real &dw, Real &dm) const {
    Real e = y_post - y_pred;
    Real s0 = x_pre, s1 = e, s2 = y_pred, s3 = Real(0.25) * w, s4 = m;
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*5+0]*s0 + phi[h*5+1]*s1 + phi[h*5+2]*s2 + phi[h*5+3]*s3 + phi[h*5+4]*s4;
      Real a = s5_silu(z);
      o0 += phi[40 + h] * a;
      o1 += phi[48 + h] * a;
      o2 += phi[56 + h] * a;
    }
    Real pre_g = s5_tanh(Real(2.0) * s5_abs(x_pre));
    Real err_g = s5_tanh(Real(2.0) * e);
    Real dw_err = Real(0.45) * pre_g * err_g * s5_tanh(o0);
    Real dw_hom = Real(-0.012) * pre_g * s5_sig(o2) * w;
    dw = dw_err + dw_hom;
    dm = Real(0.15) * pre_g * s5_tanh(o1);
  }

  // Evolved local nonlinear latent cell F_theta: (z_adv[6], lap_3x3[6]) -> dz[6]
  S5_HD inline void eval_fcell(const Real z_adv[S5_C_TOT], const Real lap[S5_C_TOT],
                               Real dz_out[S5_C_TOT]) const {
    Real hid[8];
    for (int h = 0; h < 8; h++) {
      Real z = Real(0);
      const Real *wh = &fcell[h * 12];
      for (int c = 0; c < S5_C_TOT; c++) z += wh[c] * z_adv[c] + wh[S5_C_TOT + c] * lap[c];
      hid[h] = s5_silu(z);
    }
    for (int c = 0; c < S5_C_TOT; c++) {
      Real o = Real(0);
      const Real *wo = &fcell[96 + c * 8];
      for (int h = 0; h < 8; h++) o += wo[h] * hid[h];
      dz_out[c] = o;
    }
  }
};

struct Stage5SheetOrg {
  // Single-life self-grown physical transport kernel per topographic column (SHARED across all C=6 channels!)
  Real W_tr[S5_H][S5_W][S5_TR_IN];
  Real M_tr[S5_H][S5_W][S5_TR_IN];
  // 2-wire innate bodily homeostasis (pain & comfort)
  Real W_val[S5_C_SENS];
  Real M_val[S5_C_SENS];

  S5_HD void reset_blank() {
    for (int r = 0; r < S5_H; r++)
      for (int c = 0; c < S5_W; c++)
        for (int i = 0; i < S5_TR_IN; i++) { W_tr[r][c][i] = Real(0); M_tr[r][c][i] = Real(0); }
    for (int ch = 0; ch < S5_C_SENS; ch++) { W_val[ch] = Real(0); M_val[ch] = Real(0); }
  }

  S5_HD static inline void build_tr_feat_sens(const Real view[S5_H * S5_W * S5_C_SENS],
                                              int r, int c, int ch, const Real u[S5_UDIM], Real feat[S5_TR_IN]) {
    Real vc = view[(r * S5_W + c) * S5_C_SENS + ch];
    int p = 0;
    for (int dr = -S5_R; dr <= S5_R; dr++) {
      int rr = r + dr; if (rr < 0) rr = 0; if (rr >= S5_H) rr = S5_H - 1;
      for (int dc = -S5_R; dc <= S5_R; dc++) {
        if (dr == 0 && dc == 0) continue;
        int cc = c + dc; if (cc < 0) cc = 0; if (cc >= S5_W) cc = S5_W - 1;
        Real diff = view[(rr * S5_W + cc) * S5_C_SENS + ch] - vc;
        feat[p++] = diff;
        for (int k = 0; k < S5_UDIM; k++) feat[p++] = diff * u[k];
      }
    }
  }

  // Online self-supervised childhood play: learn shared body transport W_tr[r,c] + W_val via L_phi3!
  S5_HD S5_NOINLINE void learn_play_step(const Stage5DNA &dna,
                                         const Real view_t[S5_H * S5_W * S5_C_SENS],
                                         const Real u[S5_UDIM],
                                         const Real view_tp1[S5_H * S5_W * S5_C_SENS],
                                         Real pain_wire, Real comf_wire) {
    for (int r = 0; r < S5_H; r++) {
      for (int c = 0; c < S5_W; c++) {
        Real *Ww = W_tr[r][c];
        Real *Mw = M_tr[r][c];
        // Both observed sensory channels teach the EXACT SAME shared physical transport kernel W_tr[r,c] (2x data!)
        for (int ch = 0; ch < S5_C_SENS; ch++) {
          Real feat[S5_TR_IN];
          build_tr_feat_sens(view_t, r, c, ch, u, feat);
          Real fn2 = Real(0);
          for (int i = 0; i < S5_TR_IN; i++) fn2 += feat[i] * feat[i];
          Real sc = dna.flow_lr / (Real(1) + Real(0.5) * fn2);
          Real pred_d = Real(0);
          for (int i = 0; i < S5_TR_IN; i++) pred_d += Ww[i] * feat[i];
          Real tgt_d = view_tp1[(r * S5_W + c) * S5_C_SENS + ch] - view_t[(r * S5_W + c) * S5_C_SENS + ch];
          for (int i = 0; i < S5_TR_IN; i++) {
            if (s5_abs(feat[i]) > Real(1e-5)) {
              Real dw, dm;
              dna.eval_synapse3(feat[i], tgt_d, pred_d, Ww[i], Mw[i], dw, dm);
              Ww[i] = s5_clamp(Ww[i] + sc * dw, Real(-2.0), Real(2.0));
              Mw[i] = s5_clamp(Mw[i] + dm, Real(0), Real(1));
            }
          }
        }
      }
    }
    // 2-wire Layer-0 bodily homeostasis via L_phi3!
    const Real *sp = &view_tp1[(S5_SELF_R * S5_W + S5_SELF_C) * S5_C_SENS];
    Real tgts[S5_C_SENS] = {pain_wire, comf_wire};
    for (int ch = 0; ch < S5_C_SENS; ch++) {
      Real x = sp[ch];
      if (s5_abs(x) > Real(0.08)) {
        Real pr = W_val[ch] * x, dw, dm;
        dna.eval_synapse3(x, tgts[ch], pr, W_val[ch], M_val[ch], dw, dm);
        W_val[ch] = s5_clamp(W_val[ch] + dna.val_lr * dw, Real(-6.0), Real(6.0));
        M_val[ch] = s5_clamp(M_val[ch] + dm, Real(0), Real(1));
      }
    }
  }

  // Apply evolved local cell F_theta across the topographic sheet (Reaction-Diffusion + Hidden Latent Update)
  S5_HD S5_NOINLINE void apply_fcell_sheet(const Stage5DNA &dna,
                                           const Real z_in[S5_H * S5_W * S5_C_TOT],
                                           Real z_out[S5_H * S5_W * S5_C_TOT],
                                           bool update_sens) const {
    for (int r = 0; r < S5_H; r++) {
      for (int c = 0; c < S5_W; c++) {
        const Real *zc = &z_in[(r * S5_W + c) * S5_C_TOT];
        Real lap[S5_C_TOT];
        for (int ch = 0; ch < S5_C_TOT; ch++) lap[ch] = Real(0);
        int cnt = 0;
        for (int dr = -1; dr <= 1; dr++) {
          int rr = r + dr; if (rr < 0 || rr >= S5_H) continue;
          for (int dc = -1; dc <= 1; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0 || cc >= S5_W) continue;
            const Real *zn = &z_in[(rr * S5_W + cc) * S5_C_TOT];
            for (int ch = 0; ch < S5_C_TOT; ch++) lap[ch] += zn[ch] - zc[ch];
            cnt++;
          }
        }
        Real inv = Real(1) / Real(cnt > 0 ? cnt : 1);
        for (int ch = 0; ch < S5_C_TOT; ch++) lap[ch] *= inv;

        Real dz[S5_C_TOT];
        dna.eval_fcell(zc, lap, dz);
        Real *zo = &z_out[(r * S5_W + c) * S5_C_TOT];
        for (int ch = 0; ch < S5_C_SENS; ch++) {
          zo[ch] = update_sens
              ? s5_clamp(zc[ch] + dna.gain_sens * s5_tanh(dz[ch]), Real(0), Real(1))
              : zc[ch];
        }
        for (int ch = S5_C_SENS; ch < S5_C_TOT; ch++) {
          zo[ch] = s5_tanh(zc[ch] + dna.gain_hid * dz[ch]);
        }
      }
    }
  }

  // Initialize latent sheet from current sensory observation (1 local F_theta pass extracts hidden latent context!)
  S5_HD void encode_init(const Stage5DNA &dna,
                         const Real cur_view[S5_H * S5_W * S5_C_SENS],
                         Real z_out[S5_H * S5_W * S5_C_TOT]) const {
    Real z0[S5_H * S5_W * S5_C_TOT];
    for (int i = 0; i < S5_H * S5_W; i++) {
      z0[i * S5_C_TOT + 0] = cur_view[i * S5_C_SENS + 0];
      z0[i * S5_C_TOT + 1] = cur_view[i * S5_C_SENS + 1];
      for (int ch = S5_C_SENS; ch < S5_C_TOT; ch++) z0[i * S5_C_TOT + ch] = Real(0);
    }
    apply_fcell_sheet(dna, z0, z_out, false); // keep sensory exact, initialize hidden channels 2..5!
  }

  // ONE imagined latent step: self-grown shared transport W_tr(u) across ALL 6 channels + evolved F_theta!
  S5_HD S5_NOINLINE void imagine_step(const Stage5DNA &dna,
                                      const Real z_cur[S5_H * S5_W * S5_C_TOT],
                                      const Real u[S5_UDIM],
                                      Real z_nxt[S5_H * S5_W * S5_C_TOT]) const {
    Real z_adv[S5_H * S5_W * S5_C_TOT];
    for (int r = 0; r < S5_H; r++) {
      for (int c = 0; c < S5_W; c++) {
        const Real *Ww = W_tr[r][c];
        const Real *zc = &z_cur[(r * S5_W + c) * S5_C_TOT];
        Real ds[S5_C_TOT];
        for (int ch = 0; ch < S5_C_TOT; ch++) ds[ch] = Real(0);
        int p = 0;
        for (int dr = -S5_R; dr <= S5_R; dr++) {
          int rr = r + dr; if (rr < 0) rr = 0; if (rr >= S5_H) rr = S5_H - 1;
          for (int dc = -S5_R; dc <= S5_R; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0) cc = 0; if (cc >= S5_W) cc = S5_W - 1;
            // Compute scalar local transport weight k_nb(u) ONCE per neighbor, reuse for ALL C=6 channels!
            Real k_nb = Ww[p] + Ww[p + 1] * u[0] + Ww[p + 2] * u[1];
            p += 3;
            const Real *zn = &z_cur[(rr * S5_W + cc) * S5_C_TOT];
            for (int ch = 0; ch < S5_C_TOT; ch++) ds[ch] += k_nb * (zn[ch] - zc[ch]);
          }
        }
        Real *za = &z_adv[(r * S5_W + c) * S5_C_TOT];
        for (int ch = 0; ch < S5_C_SENS; ch++) za[ch] = s5_clamp(zc[ch] + ds[ch], Real(0), Real(1));
        for (int ch = S5_C_SENS; ch < S5_C_TOT; ch++) za[ch] = s5_clamp(zc[ch] + ds[ch], Real(-2), Real(2));
      }
    }
    apply_fcell_sheet(dna, z_adv, z_nxt, true);
  }

  template <int K = 20, int ROUNDS = 3>
  S5_HD S5_NOINLINE void dream_continuous(const Stage5DNA &dna,
                                          const Real cur_view[S5_H * S5_W * S5_C_SENS],
                                          int horizon_H, Rng &rng,
                                          Real u_out[S5_UDIM],
                                          bool use_wm = true) const {
    if (horizon_H <= 0 || !use_wm) {
      for (int d = 0; d < S5_UDIM; d++) u_out[d] = s5_clamp(Real(0.5) * rng.normal(), Real(-1), Real(1));
      return;
    }
    constexpr int N_ELITE = (K / 4) > 5 ? (K / 4) : 5;
    Real mean_k[2][S5_UDIM], std_k[2][S5_UDIM];
    for (int j = 0; j < 2; j++)
      for (int d = 0; d < S5_UDIM; d++) { mean_k[j][d] = Real(0); std_k[j][d] = dna.dream_std0; }

    Real z0[S5_H * S5_W * S5_C_TOT];
    encode_init(dna, cur_view, z0);
    Real g0 = cur_view[(S5_SELF_R * S5_W + S5_SELF_C) * S5_C_SENS + 1];
    Real val_scale = s5_abs(W_val[0]) + s5_abs(W_val[1]);

    Real best_u0[S5_UDIM] = {Real(0), Real(0)};
    Real best_global = Real(-1e30);
    Real cand_k[K][2][S5_UDIM], scores[K];
    Real z[S5_H * S5_W * S5_C_TOT], zn[S5_H * S5_W * S5_C_TOT];

    for (int rd = 0; rd < ROUNDS; rd++) {
      for (int k = 0; k < K; k++) {
        for (int j = 0; j < 2; j++)
          for (int d = 0; d < S5_UDIM; d++)
            cand_k[k][j][d] = s5_clamp(mean_k[j][d] + std_k[j][d] * rng.normal(), Real(-1), Real(1));

        for (int i = 0; i < S5_H * S5_W * S5_C_TOT; i++) z[i] = z0[i];
        Real sc = Real(0), disc = Real(1);
        for (int t = 0; t < horizon_H; t++) {
          Real s = (horizon_H <= 1) ? Real(0) : (Real(t) / Real(horizon_H - 1));
          Real ut[S5_UDIM];
          for (int d = 0; d < S5_UDIM; d++) ut[d] = (Real(1) - s) * cand_k[k][0][d] + s * cand_k[k][1][d];
          imagine_step(dna, z, ut, zn);
          const Real *zs = &zn[(S5_SELF_R * S5_W + S5_SELF_C) * S5_C_TOT];
          Real g_prog = zs[1] - g0;
          Real cl_pain = std::pow(s5_max(Real(1e-6), zs[0]), dna.dream_pain_exp);
          Real lat_v = Real(0);
          for (int h = 0; h < S5_C_HID; h++) lat_v += dna.v_lat[h] * zs[S5_C_SENS + h];
          Real step_v = dna.dream_prog_w * W_val[1] * g_prog
                      + dna.dream_pain_w * W_val[0] * cl_pain
                      + val_scale * lat_v;
          sc += disc * step_v;
          disc *= dna.dream_gamma;
          for (int i = 0; i < S5_H * S5_W * S5_C_TOT; i++) z[i] = zn[i];
        }
        Real g_end = z[(S5_SELF_R * S5_W + S5_SELF_C) * S5_C_TOT + 1];
        sc += dna.dream_term_w * W_val[1] * (g_end - g0);
        scores[k] = sc;
        if (sc > best_global) {
          best_global = sc;
          for (int d = 0; d < S5_UDIM; d++) best_u0[d] = cand_k[k][0][d];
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
      for (int j = 0; j < 2; j++) {
        for (int d = 0; d < S5_UDIM; d++) {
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
    for (int d = 0; d < S5_UDIM; d++) u_out[d] = best_u0[d];
  }
};

} // namespace stage5
