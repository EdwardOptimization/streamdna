#pragma once
// ============================================================================
// StreamDNA v6.1 — RADICAL BITTER-LESSON EDITION (EXACTLY 1,024 B = 1.0 KB)
// ============================================================================
// ZERO hand-written value-aggregation formulas!
//   DELETED: dream_gamma, dream_prog_w, dream_pain_w, dream_pain_exp,
//            dream_term_w, dream_maxp_w, v_lat, urgency timer, 2-tier switch!
//
// Replaced ENTIRELY by ONE tiny grounded evolved recursive value cell:
//   V_eta (4 -> 6 -> 3 bias-free SiLU, 42 floats = 168 B, evolved from mu=0!):
//     inputs: (sv0, sv1, W_val[0] * zs[0], W_val[1] * (zs[1] - g0))
//     update: sv0 = tanh(sv0 + o0); sv1 = tanh(sv1 + o1); score += o2;
//   -> Reads ONLY strictly grounded Layer-0 bodily homeostasis (NEVER hidden
//      channels z[2..5], so high-K Goodharting is structurally impossible!).
//   -> Must discover absorbing-cliff truncation, nonlinear risk aversion, and
//      long-horizon detour valuation purely through outer physical evolution!
//
// DNA Layout (256 float32 = EXACTLY 1,024 B = 1.0 KB):
//   [0..63]   256 B Conserved Stage-1 Homeostatic NMDA L_phi3 (strictly frozen)
//   [64..207] 576 B Route-B 10-step sharpened Local Latent Cell F_theta (12->8->6)
//   [208..249] 168 B Evolved Recursive Value Cell V_eta (4->6->3, from mu=0!)
//   [250..255]  24 B Minimal physical scalars (flow_lr, val_lr, std0, elite_var,
//                     gain_sens, gain_hid)
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define V61_HD __host__ __device__
#define V61_NOINLINE __noinline__
#else
#define V61_HD
#define V61_NOINLINE
#endif

namespace vcell61 {

#ifdef V61_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

#ifndef V61_H
#define V61_H 9
#endif
#ifndef V61_W
#define V61_W 9
#endif
#ifndef V61_R
#define V61_R 2
#endif
#ifndef V61_SELF_R
#define V61_SELF_R 6
#endif
#ifndef V61_SELF_C
#define V61_SELF_C 4
#endif

static constexpr int V61_C_SENS    = 2;
static constexpr int V61_C_HID     = 4;
static constexpr int V61_C_TOT     = V61_C_SENS + V61_C_HID; // 6 channels
static constexpr int V61_NB        = (2 * V61_R + 1) * (2 * V61_R + 1) - 1;
static constexpr int V61_UDIM      = 2;
static constexpr int V61_TR_IN     = V61_NB * (1 + V61_UDIM);
static constexpr int V61_DNA_FLOATS = 256; // EXACTLY 1,024 BYTES (1.0 KB)!

V61_HD static inline Real v61_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
V61_HD static inline Real v61_abs(Real x) { return x < Real(0) ? -x : x; }
V61_HD static inline Real v61_tanh(Real x) { return std::tanh(v61_clamp(x, Real(-16), Real(16))); }
V61_HD static inline Real v61_sig(Real x) {
  Real xc = v61_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(V61_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
V61_HD static inline Real v61_silu(Real z) { return z * v61_sig(z); }

V61_HD static inline void project_u_ball(Real u[V61_UDIM]) {
  Real n2 = u[0] * u[0] + u[1] * u[1];
  if (n2 > Real(1)) {
    Real inv = Real(1) / std::sqrt(n2);
    u[0] *= inv;
    u[1] *= inv;
  }
}

struct Rng {
  uint64_t s;
  V61_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  V61_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  V61_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  V61_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

struct VCellDNA {
  Real phi[64];    // [0..63]    256 B Conserved L_phi3
  Real fcell[144]; // [64..207]  576 B Evolved F_theta (12->8->6)
  Real vcell[42];  // [208..249] 168 B Evolved Recursive Value Cell V_eta (4->6->3, ZERO hand-written formula!)
  Real flow_lr;    // [250]
  Real val_lr;     // [251]
  Real dream_std0; // [252]
  Real elite_var;  // [253]
  Real gain_sens;  // [254]
  Real gain_hid;   // [255]

  V61_HD void decode(const float *raw) {
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * v61_tanh(Real(raw[idx])); };
    for (int i = 0; i < 64; i++) phi[i] = Real(raw[i]);
    for (int i = 0; i < 144; i++) fcell[i] = Real(raw[64 + i]);
    for (int i = 0; i < 42; i++) vcell[i] = Real(raw[208 + i]);

    flow_lr    = Real(0.10) + Real(0.45) * u01(250);
    val_lr     = Real(0.08) + Real(0.32) * u01(251);
    dream_std0 = Real(0.50) + Real(0.50) * u01(252);
    elite_var  = Real(0.008) + Real(0.042) * u01(253);
    gain_sens  = Real(0.35) * u01(254);
    gain_hid   = Real(0.15) + Real(0.75) * u01(255);
  }

  V61_HD inline void eval_synapse3(Real x_pre, Real y_post, Real y_pred, Real w, Real m,
                                   Real &dw, Real &dm) const {
    Real e = y_post - y_pred;
    Real s0 = x_pre, s1 = e, s2 = y_pred, s3 = Real(0.25) * w, s4 = m;
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*5+0]*s0 + phi[h*5+1]*s1 + phi[h*5+2]*s2 + phi[h*5+3]*s3 + phi[h*5+4]*s4;
      Real a = v61_silu(z);
      o0 += phi[40 + h] * a;
      o1 += phi[48 + h] * a;
      o2 += phi[56 + h] * a;
    }
    Real pre_g = v61_tanh(Real(2.0) * v61_abs(x_pre));
    Real err_g = v61_tanh(Real(2.0) * e);
    dw = Real(0.45) * pre_g * err_g * v61_tanh(o0) - Real(0.012) * pre_g * v61_sig(o2) * w;
    dm = Real(0.15) * pre_g * v61_tanh(o1);
  }

  V61_HD inline void eval_fcell(const Real z_adv[V61_C_TOT], const Real lap[V61_C_TOT],
                                Real dz_out[V61_C_TOT]) const {
    Real hid[8];
    for (int h = 0; h < 8; h++) {
      Real z = Real(0);
      const Real *wh = &fcell[h * 12];
      for (int c = 0; c < V61_C_TOT; c++) z += wh[c] * z_adv[c] + wh[V61_C_TOT + c] * lap[c];
      hid[h] = v61_silu(z);
    }
    for (int c = 0; c < V61_C_TOT; c++) {
      Real o = Real(0);
      const Real *wo = &fcell[96 + c * 8];
      for (int h = 0; h < 8; h++) o += wo[h] * hid[h];
      dz_out[c] = o;
    }
  }

  // Evolved Grounded Recursive Value Cell V_eta (4 -> 6 -> 3 bias-free SiLU):
  // ZERO gamma, ZERO pow(p,exp), ZERO prog_w/pain_w/term_w/maxp_w!
  // Reads ONLY strictly grounded bodily homeostasis (pain_sig, comf_sig) + own recursive state (sv0, sv1)!
  V61_HD inline void step_vcell(Real &sv0, Real &sv1, Real pain_sig, Real comf_sig, Real &d_score) const {
    Real hid[6];
    for (int h = 0; h < 6; h++) {
      const Real *wh = &vcell[h * 4];
      Real z = wh[0] * sv0 + wh[1] * sv1 + wh[2] * pain_sig + wh[3] * comf_sig;
      hid[h] = v61_silu(z);
    }
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 6; h++) {
      o0 += vcell[24 + h] * hid[h];
      o1 += vcell[30 + h] * hid[h];
      o2 += vcell[36 + h] * hid[h];
    }
    sv0 = v61_tanh(sv0 + o0);
    sv1 = v61_tanh(sv1 + o1);
    d_score = o2;
  }
};

struct VCellSheetOrg {
  Real W_tr[V61_H][V61_W][V61_TR_IN];
  Real M_tr[V61_H][V61_W][V61_TR_IN];
  Real W_val[V61_C_SENS];
  Real M_val[V61_C_SENS];

  V61_HD void reset_blank() {
    for (int r = 0; r < V61_H; r++)
      for (int c = 0; c < V61_W; c++)
        for (int i = 0; i < V61_TR_IN; i++) { W_tr[r][c][i] = Real(0); M_tr[r][c][i] = Real(0); }
    for (int ch = 0; ch < V61_C_SENS; ch++) { W_val[ch] = Real(0); M_val[ch] = Real(0); }
  }

  V61_HD static inline void build_tr_feat_sens(const Real view[V61_H * V61_W * V61_C_SENS],
                                               int r, int c, int ch, const Real u[V61_UDIM], Real feat[V61_TR_IN]) {
    Real vc = view[(r * V61_W + c) * V61_C_SENS + ch];
    int p = 0;
    for (int dr = -V61_R; dr <= V61_R; dr++) {
      int rr = r + dr; if (rr < 0) rr = 0; if (rr >= V61_H) rr = V61_H - 1;
      for (int dc = -V61_R; dc <= V61_R; dc++) {
        if (dr == 0 && dc == 0) continue;
        int cc = c + dc; if (cc < 0) cc = 0; if (cc >= V61_W) cc = V61_W - 1;
        Real diff = view[(rr * V61_W + cc) * V61_C_SENS + ch] - vc;
        feat[p++] = diff;
        for (int k = 0; k < V61_UDIM; k++) feat[p++] = diff * u[k];
      }
    }
  }

  V61_HD V61_NOINLINE void learn_play_step(const VCellDNA &dna,
                                           const Real view_t[V61_H * V61_W * V61_C_SENS],
                                           const Real u_raw[V61_UDIM],
                                           const Real view_tp1[V61_H * V61_W * V61_C_SENS],
                                           Real pain_wire, Real comf_wire) {
    Real u[V61_UDIM] = {u_raw[0], u_raw[1]};
    project_u_ball(u);
    for (int r = 0; r < V61_H; r++) {
      for (int c = 0; c < V61_W; c++) {
        Real *Ww = W_tr[r][c];
        Real *Mw = M_tr[r][c];
        for (int ch = 0; ch < V61_C_SENS; ch++) {
          Real feat[V61_TR_IN];
          build_tr_feat_sens(view_t, r, c, ch, u, feat);
          Real fn2 = Real(0);
          for (int i = 0; i < V61_TR_IN; i++) fn2 += feat[i] * feat[i];
          Real sc = dna.flow_lr / (Real(1) + Real(0.5) * fn2);
          Real pred_d = Real(0);
          for (int i = 0; i < V61_TR_IN; i++) pred_d += Ww[i] * feat[i];
          Real tgt_d = view_tp1[(r * V61_W + c) * V61_C_SENS + ch] - view_t[(r * V61_W + c) * V61_C_SENS + ch];
          for (int i = 0; i < V61_TR_IN; i++) {
            if (v61_abs(feat[i]) > Real(1e-5)) {
              Real dw, dm;
              dna.eval_synapse3(feat[i], tgt_d, pred_d, Ww[i], Mw[i], dw, dm);
              Ww[i] = v61_clamp(Ww[i] + sc * dw, Real(-2.0), Real(2.0));
              Mw[i] = v61_clamp(Mw[i] + dm, Real(0), Real(1));
            }
          }
        }
      }
    }
    const Real *sp = &view_tp1[(V61_SELF_R * V61_W + V61_SELF_C) * V61_C_SENS];
    Real tgts[V61_C_SENS] = {pain_wire, comf_wire};
    for (int ch = 0; ch < V61_C_SENS; ch++) {
      Real x = sp[ch];
      if (v61_abs(x) > Real(0.08)) {
        Real pr = W_val[ch] * x, dw, dm;
        dna.eval_synapse3(x, tgts[ch], pr, W_val[ch], M_val[ch], dw, dm);
        W_val[ch] = v61_clamp(W_val[ch] + dna.val_lr * dw, Real(-6.0), Real(6.0));
        M_val[ch] = v61_clamp(M_val[ch] + dm, Real(0), Real(1));
      }
    }
  }

  V61_HD V61_NOINLINE void apply_fcell_sheet(const VCellDNA &dna,
                                             const Real z_in[V61_H * V61_W * V61_C_TOT],
                                             Real z_out[V61_H * V61_W * V61_C_TOT],
                                             bool update_sens) const {
    for (int r = 0; r < V61_H; r++) {
      for (int c = 0; c < V61_W; c++) {
        const Real *zc = &z_in[(r * V61_W + c) * V61_C_TOT];
        Real lap[V61_C_TOT];
        for (int ch = 0; ch < V61_C_TOT; ch++) lap[ch] = Real(0);
        int cnt = 0;
        for (int dr = -1; dr <= 1; dr++) {
          int rr = r + dr; if (rr < 0 || rr >= V61_H) continue;
          for (int dc = -1; dc <= 1; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0 || cc >= V61_W) continue;
            const Real *zn = &z_in[(rr * V61_W + cc) * V61_C_TOT];
            for (int ch = 0; ch < V61_C_TOT; ch++) lap[ch] += zn[ch] - zc[ch];
            cnt++;
          }
        }
        Real inv = Real(1) / Real(cnt > 0 ? cnt : 1);
        for (int ch = 0; ch < V61_C_TOT; ch++) lap[ch] *= inv;
        Real dz[V61_C_TOT];
        dna.eval_fcell(zc, lap, dz);
        Real *zo = &z_out[(r * V61_W + c) * V61_C_TOT];
        for (int ch = 0; ch < V61_C_SENS; ch++)
          zo[ch] = update_sens ? v61_clamp(zc[ch] + dna.gain_sens * v61_tanh(dz[ch]), Real(0), Real(1)) : zc[ch];
        for (int ch = V61_C_SENS; ch < V61_C_TOT; ch++)
          zo[ch] = v61_tanh(zc[ch] + dna.gain_hid * dz[ch]);
      }
    }
  }

  V61_HD void encode_init(const VCellDNA &dna,
                          const Real cur_view[V61_H * V61_W * V61_C_SENS],
                          Real z_out[V61_H * V61_W * V61_C_TOT]) const {
    Real z0[V61_H * V61_W * V61_C_TOT];
    for (int i = 0; i < V61_H * V61_W; i++) {
      z0[i * V61_C_TOT + 0] = cur_view[i * V61_C_SENS + 0];
      z0[i * V61_C_TOT + 1] = cur_view[i * V61_C_SENS + 1];
      for (int ch = V61_C_SENS; ch < V61_C_TOT; ch++) z0[i * V61_C_TOT + ch] = Real(0);
    }
    apply_fcell_sheet(dna, z0, z_out, false);
  }

  V61_HD V61_NOINLINE void imagine_step(const VCellDNA &dna,
                                        const Real z_cur[V61_H * V61_W * V61_C_TOT],
                                        const Real u[V61_UDIM],
                                        Real z_nxt[V61_H * V61_W * V61_C_TOT]) const {
    Real z_adv[V61_H * V61_W * V61_C_TOT];
    for (int r = 0; r < V61_H; r++) {
      for (int c = 0; c < V61_W; c++) {
        const Real *Ww = W_tr[r][c];
        const Real *zc = &z_cur[(r * V61_W + c) * V61_C_TOT];
        Real ds[V61_C_TOT];
        for (int ch = 0; ch < V61_C_TOT; ch++) ds[ch] = Real(0);
        int p = 0;
        for (int dr = -V61_R; dr <= V61_R; dr++) {
          int rr = r + dr; if (rr < 0) rr = 0; if (rr >= V61_H) rr = V61_H - 1;
          for (int dc = -V61_R; dc <= V61_R; dc++) {
            if (dr == 0 && dc == 0) continue;
            int cc = c + dc; if (cc < 0) cc = 0; if (cc >= V61_W) cc = V61_W - 1;
            Real k_nb = Ww[p] + Ww[p + 1] * u[0] + Ww[p + 2] * u[1];
            p += 3;
            const Real *zn = &z_cur[(rr * V61_W + cc) * V61_C_TOT];
            for (int ch = 0; ch < V61_C_TOT; ch++) ds[ch] += k_nb * (zn[ch] - zc[ch]);
          }
        }
        Real *za = &z_adv[(r * V61_W + c) * V61_C_TOT];
        for (int ch = 0; ch < V61_C_SENS; ch++) za[ch] = v61_clamp(zc[ch] + ds[ch], Real(0), Real(1));
        for (int ch = V61_C_SENS; ch < V61_C_TOT; ch++) za[ch] = v61_clamp(zc[ch] + ds[ch], Real(-2), Real(2));
      }
    }
    apply_fcell_sheet(dna, z_adv, z_nxt, true);
  }

  // RADICAL BITTER-LESSON DREAMER:
  //   ZERO hand-written value formula! Every imagined step feeds ONLY grounded bodily
  //   homeostasis (W_val[0] * zs[0], W_val[1] * (zs[1] - g0)) into the 168 B evolved
  //   recursive cell V_eta!
  template <int K = 32, int ROUNDS = 3, int N_KNOTS = 3>
  V61_HD V61_NOINLINE void dream_vcell(const VCellDNA &dna,
                                       const Real cur_view[V61_H * V61_W * V61_C_SENS],
                                       int horizon_H, Rng &rng,
                                       Real u_out[V61_UDIM],
                                       bool use_wm = true) const {
    if (horizon_H <= 0 || !use_wm) {
      u_out[0] = Real(0.5) * rng.normal();
      u_out[1] = Real(0.5) * rng.normal();
      project_u_ball(u_out);
      return;
    }

    constexpr int N_ELITE = (K / 4) > 5 ? (K / 4) : 5;
    Real mean_k[N_KNOTS][V61_UDIM], std_k[N_KNOTS][V61_UDIM];
    for (int j = 0; j < N_KNOTS; j++)
      for (int d = 0; d < V61_UDIM; d++) { mean_k[j][d] = Real(0); std_k[j][d] = dna.dream_std0; }

    Real z0[V61_H * V61_W * V61_C_TOT];
    encode_init(dna, cur_view, z0);
    Real g0 = cur_view[(V61_SELF_R * V61_W + V61_SELF_C) * V61_C_SENS + 1];

    Real best_u0[V61_UDIM] = {Real(0), Real(0)};
    Real best_global = Real(-1e30);
    Real cand_k[K][N_KNOTS][V61_UDIM], scores[K];
    Real z[V61_H * V61_W * V61_C_TOT], zn[V61_H * V61_W * V61_C_TOT];

    for (int rd = 0; rd < ROUNDS; rd++) {
      for (int k = 0; k < K; k++) {
        for (int j = 0; j < N_KNOTS; j++) {
          cand_k[k][j][0] = mean_k[j][0] + std_k[j][0] * rng.normal();
          cand_k[k][j][1] = mean_k[j][1] + std_k[j][1] * rng.normal();
          project_u_ball(cand_k[k][j]);
        }
        for (int i = 0; i < V61_H * V61_W * V61_C_TOT; i++) z[i] = z0[i];

        Real sv0 = Real(0), sv1 = Real(0), sc = Real(0);
        for (int t = 0; t < horizon_H; t++) {
          Real ut[V61_UDIM];
          if (N_KNOTS == 1 || horizon_H <= 1) {
            ut[0] = cand_k[k][0][0]; ut[1] = cand_k[k][0][1];
          } else {
            Real pos = Real(t) / Real(horizon_H - 1) * Real(N_KNOTS - 1);
            int j0 = (int)pos;
            if (j0 >= N_KNOTS - 1) j0 = N_KNOTS - 2;
            Real frac = pos - Real(j0);
            for (int d = 0; d < V61_UDIM; d++)
              ut[d] = (Real(1) - frac) * cand_k[k][j0][d] + frac * cand_k[k][j0 + 1][d];
          }
          project_u_ball(ut);
          imagine_step(dna, z, ut, zn);
          const Real *zs = &zn[(V61_SELF_R * V61_W + V61_SELF_C) * V61_C_TOT];
          Real pain_sig = W_val[0] * zs[0];
          Real comf_sig = W_val[1] * (zs[1] - g0);
          Real d_sc = Real(0);
          dna.step_vcell(sv0, sv1, pain_sig, comf_sig, d_sc);
          sc += d_sc;
          for (int i = 0; i < V61_H * V61_W * V61_C_TOT; i++) z[i] = zn[i];
        }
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
        for (int d = 0; d < V61_UDIM; d++) {
          Real mu = Real(0);
          for (int e = 0; e < N_ELITE; e++) mu += cand_k[idx[e]][j][d];
          mu *= inv_e;
          Real var = dna.elite_var;
          for (int e = 0; e < N_ELITE; e++) {
            Real df = cand_k[idx[e]][j][d] - mu;
            var += inv_e * df * df;
          }
          mean_k[j][d] = mu; std_k[j][d] = std::sqrt(var);
        }
      }
    }
    u_out[0] = best_u0[0]; u_out[1] = best_u0[1];
  }
};

} // namespace vcell61
