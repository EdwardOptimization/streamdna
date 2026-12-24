// ============================================================================
// StreamDNA v7.1 Gate-2 BLOCK-COOPERATIVE CUDA Evolution (2,560 B FROZEN DNA!)
// Autonomous Counterfactual Dreaming & Embodied Continuous Physics on the
// EXACT SAME core/streamdna_v7.hpp (ZERO CEM, ZERO argmax, ZERO W_tr, ZERO V_eta!).
// 1 CUDA block (192 threads) = 1 living embodied brain in 2D continuous canyon.
// ============================================================================
#include "../../core/streamdna_v7.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace streamdna7;

static constexpr int G2_GRID  = 9;
static constexpr int G2_SR    = 6;
static constexpr int G2_SC    = 4;
static constexpr int G2_DVIEW = G2_GRID * G2_GRID * 2; // 162
static constexpr int G2_D0    = G2_DVIEW + 2;          // 164
static constexpr int G2_HID   = 256;
static constexpr int G2_BLK   = 16;
static constexpr int G2_L     = 2;
static constexpr int MAX_D    = 256;
static constexpr int MAX_NB   = 16;
static constexpr int STRIDE_W = 172032; // >= 4*(164*256) + 2*256 = 168,448

struct EnvHaz { float x, y, r; };

struct SharedBrainG2 {
  StreamDNAv7 dna;
  int n_layers, blk_size;
  int dims[G2_L], n_blocks[G2_L];
  Real u[G2_L][MAX_D];
  Real h[G2_L][MAX_D];
  Real h_prev[G2_L][MAX_D];
  Real u_next[G2_L][MAX_D];
  Real rel_th[G2_L][MAX_D];
  Real flr_th[G2_L][MAX_D];
  Real leak[G2_L][MAX_D];
  Real rate[G2_L][MAX_D];
  Real x_hat[G2_L][MAX_D];
  Real x_pred[G2_L][MAX_D];
  Real err_pred[G2_L][MAX_D];
  Real bu[G2_L][MAX_D];
  Real td[G2_L][MAX_D];
  Real layer_res[G2_L];
  uint8_t act[G2_L][MAX_NB];
  uint8_t act_prev[G2_L][MAX_NB];
  uint8_t used[G2_L][MAX_NB];
  Real g_motor, v_hat, v_hat_prev, last_r0;
  uint32_t act_blk_sum, tot_blk_sum;

  Real x0[G2_D0], m0[G2_D0], xout[G2_D0], view[G2_DVIEW], v0_buf[G2_DVIEW];
  Real red0[MAX_D], red1[MAX_D];
  uint64_t rng_s[MAX_D];
  // Compact transient backup for clean multi-trajectory mental lookahead
  Real su[G2_L - 1][G2_HID], sh[G2_L - 1][G2_HID], shp[G2_L - 1][G2_HID], srate[G2_L - 1][G2_HID];
  uint8_t sact[G2_L - 1][MAX_NB], sactp[G2_L - 1][MAX_NB];
  Real sg_m, sv_h, sv_hp, sl_r0;
  Real u_cand[2], u_final[2], best_go;
};

__device__ static inline float rng_u(uint64_t &s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return float((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
}
__device__ static inline float rng_n(uint64_t &s) {
  float u1 = rng_u(s), u2 = rng_u(s);
  if (u1 < 1e-6f) u1 = 1e-6f;
  return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
__device__ static inline void project_u2(Real u[2]) {
  float n = sqrtf(u[0] * u[0] + u[1] * u[1]);
  if (n > 1.0f) { u[0] /= n; u[1] /= n; }
}

struct WPtrsG2 {
  Real *W_bu[G2_L - 1], *M_bu[G2_L - 1], *W_td[G2_L - 1], *M_td[G2_L - 1], *W_val, *M_val;
};

__device__ static void init_brain_g2(SharedBrainG2 &S, WPtrsG2 &W, Real *w_base, uint64_t seed) {
  int tx = threadIdx.x;
  if (tx == 0) {
    S.n_layers = G2_L; S.blk_size = G2_BLK;
    S.dims[0] = G2_D0;
    for (int l = 1; l < G2_L; l++) S.dims[l] = G2_HID;
    for (int l = 0; l < G2_L; l++) S.n_blocks[l] = (S.dims[l] + G2_BLK - 1) / G2_BLK;
    S.g_motor = 0; S.v_hat = 0; S.v_hat_prev = 0; S.last_r0 = 1;
    S.act_blk_sum = 0; S.tot_blk_sum = 0;
  }
  __syncthreads();

  Real *p = w_base;
  for (int l = 0; l + 1 < G2_L; l++) {
    int n = S.dims[l + 1] * S.dims[l];
    W.W_bu[l] = p; p += n; W.M_bu[l] = p; p += n;
    W.W_td[l] = p; p += n; W.M_td[l] = p; p += n;
  }
  W.W_val = p; p += S.dims[G2_L - 1];
  W.M_val = p; p += S.dims[G2_L - 1];

  for (int l = 0; l < G2_L; l++) {
    if (tx < S.dims[l]) {
      S.u[l][tx] = 0; S.h[l][tx] = 0; S.h_prev[l][tx] = 0; S.rate[l][tx] = 0;
      S.x_hat[l][tx] = 0; S.x_pred[l][tx] = 0; S.err_pred[l][tx] = 0;
    }
    if (tx < S.n_blocks[l]) { S.act[l][tx] = 0; S.act_prev[l][tx] = 0; S.used[l][tx] = 0; }
    if (tx == 0) S.layer_res[l] = 0;
  }
  uint64_t rloc = (seed ^ 0x72b3c5d7ULL) + 0x9e3779b97f4a7c15ULL * (uint64_t)(tx + 1);
  for (int l = 0; l + 1 < G2_L; l++) {
    int D_lo = S.dims[l], D_hi = S.dims[l + 1];
    if (tx < D_hi) {
      Real *wb = W.W_bu[l] + tx * D_lo, *mb = W.M_bu[l] + tx * D_lo;
      Real *wt = W.W_td[l] + tx * D_lo, *mt = W.M_td[l] + tx * D_lo;
      float n2 = 0.0f;
      for (int i = 0; i < D_lo; i++) {
        float v = rng_n(rloc);
        wb[i] = v; n2 += v * v;
        mb[i] = 0; wt[i] = 0; mt[i] = 0;
      }
      float inv = 1.0f / sqrtf(n2 + 1e-8f);
      for (int i = 0; i < D_lo; i++) wb[i] *= inv;
    }
  }
  if (tx < S.dims[G2_L - 1]) { W.W_val[tx] = 0; W.M_val[tx] = 0; }
  S.rng_s[tx] = seed ^ (0x517cc1b727220a95ULL * (uint64_t)(tx + 1));
  __syncthreads();
}

__device__ static void project_td_g2(SharedBrainG2 &S, const WPtrsG2 &W, bool use_prev, bool to_pred) {
  int tx = threadIdx.x;
  for (int l = 0; l + 1 < G2_L; l++) {
    int D_lo = S.dims[l], D_hi = S.dims[l + 1], NB_hi = S.n_blocks[l + 1];
    if (tx < D_lo) {
      float acc = 0.0f;
      const Real *hs = use_prev ? S.h_prev[l + 1] : S.h[l + 1];
      const uint8_t *ac = use_prev ? S.act_prev[l + 1] : S.act[l + 1];
      for (int b = 0; b < NB_hi; b++) {
        if (!ac[b]) continue;
        int k0 = b * G2_BLK, k1 = (k0 + G2_BLK < D_hi) ? (k0 + G2_BLK) : D_hi;
        for (int k = k0; k < k1; k++) {
          float hk = hs[k];
          if (hk > 0.0f) acc += hk * W.W_td[l][k * D_lo + tx];
        }
      }
      if (to_pred) S.x_pred[l][tx] = acc;
      else         S.x_hat[l][tx]  = acc;
    }
  }
  if (tx < S.dims[G2_L - 1]) {
    if (to_pred) S.x_pred[G2_L - 1][tx] = 0;
    else         S.x_hat[G2_L - 1][tx]  = 0;
  }
  __syncthreads();
}

__device__ static void compute_res_g2(SharedBrainG2 &S) {
  int tx = threadIdx.x;
  for (int l = 0; l + 1 < G2_L; l++) {
    int D_lo = S.dims[l];
    float d2 = 0.0f, s2 = 0.0f;
    if (tx < D_lo) {
      float m_i = (l == 0) ? S.m0[tx] : 1.0f;
      float src = (l == 0) ? S.x0[tx] : S.h[l][tx];
      float di = m_i * (src - S.x_pred[l][tx]);
      S.err_pred[l][tx] = di;
      d2 = di * di;
      s2 = m_i * src * src;
    }
    S.red0[tx] = d2; S.red1[tx] = s2;
    __syncthreads();
    if (tx == 0) {
      float sn = 0.0f, sd = 0.0f;
      for (int i = 0; i < D_lo; i++) { sn += S.red0[i]; sd += S.red1[i]; }
      S.layer_res[l] = sqrtf(sn + 1e-8f) / (sqrtf(sd + 1e-8f) + 0.15f);
    }
    __syncthreads();
  }
  if (tx == 0) S.layer_res[G2_L - 1] = S.layer_res[G2_L - 2];
  __syncthreads();
}

// 100% Bit-Exact Match to core/streamdna_v7.hpp (including valence -> L_phi & W_val!)
__device__ static void step_stream_g2(SharedBrainG2 &S, WPtrsG2 &W, float valence, bool learn) {
  int tx = threadIdx.x;
  for (int l = 1; l < G2_L; l++) {
    if (tx < S.dims[l]) S.h_prev[l][tx] = S.h[l][tx];
    if (tx < S.n_blocks[l]) S.act_prev[l][tx] = S.act[l][tx];
  }
  if (tx < G2_D0) S.bu[0][tx] = S.m0[tx] * S.x0[tx];
  if (tx == 0) S.v_hat_prev = S.v_hat;
  __syncthreads();

  project_td_g2(S, W, true, true);
  compute_res_g2(S);
  if (tx == 0) S.last_r0 = S.layer_res[0];
  __syncthreads();

  float free_factor = 1.0f - S.g_motor;
  float td2_loc = 0.0f, tn2_loc = 0.0f;
  for (int l = 1; l < G2_L; l++) {
    int D_lo = S.dims[l - 1], D = S.dims[l], NB = S.n_blocks[l];
    const Real *src_lo = (l == 1) ? S.bu[0] : S.h[l - 1];
    float c_depth = (G2_L > 2) ? (float(l - 1) / float(G2_L - 2)) : 0.5f;
    float raw_bu = 0.0f;
    if (tx < D) {
      int b = tx / G2_BLK;
      if (!learn && !S.used[l][b]) {
        S.bu[l][tx] = 0.0f;
      } else {
        const Real *wk = W.W_bu[l - 1] + tx * D_lo;
        for (int i = 0; i < D_lo; i++) raw_bu += wk[i] * src_lo[i];
        S.bu[l][tx] = raw_bu;
      }
    }
    S.red1[tx] = (tx < D) ? (raw_bu * raw_bu) : 0.0f;
    __syncthreads();
    float bu_n2 = 0.0f;
    for (int k = 0; k < D; k++) bu_n2 += S.red1[k];
    float inv_bu_rms = 1.0f / sqrtf(bu_n2 / float(D) + 1e-4f);

    if (tx < D) {
      int b = tx / G2_BLK;
      if (!learn && !S.used[l][b]) {
        S.u_next[l][tx] = S.u[l][tx];
        S.rel_th[l][tx] = 0; S.flr_th[l][tx] = 0; S.leak[l][tx] = 0;
      } else {
        float buk = raw_bu * inv_bu_rms;
        S.bu[l][tx] = buk;
        float tdk = (l + 1 < G2_L) ? S.x_pred[l][tx] : 0.0f;
        float c_time = float(tx) / float(D - 1);
        Real lk, drv, rth, fth, namp;
        S.dna.eval_neuron(S.u[l][tx], buk, tdk, S.rate[l][tx],
                          S.v_hat_prev, c_depth, c_time, lk, drv, rth, fth, namp);
        float eps = (free_factor > 1e-4f) ? (free_factor * namp * rng_n(S.rng_s[tx])) : 0.0f;
        float un = sd7_clamp((1.0f - lk) * S.u[l][tx] + drv + eps, -5.0f, 5.0f);
        S.u_next[l][tx] = un;
        S.rel_th[l][tx] = rth; S.flr_th[l][tx] = fth; S.leak[l][tx] = lk;
      }
    }
    __syncthreads();

    if (tx < NB) {
      int b = tx, k0 = b * G2_BLK, k1 = (k0 + G2_BLK < D) ? (k0 + G2_BLK) : D;
      if (!learn && !S.used[l][b]) {
        S.red0[b] = 0.0f;
      } else {
        float pn2 = 0.0f;
        for (int j = k0; j < k1; j++) { float un = S.u_next[l][j]; if (un > 0.0f) pn2 += un * un; }
        S.red0[b] = sqrtf(pn2 / float(k1 - k0));
      }
    }
    __syncthreads();

    if (tx < D) {
      int b = tx / G2_BLK, k0 = b * G2_BLK, k1 = (k0 + G2_BLK < D) ? (k0 + G2_BLK) : D;
      if (!learn && !S.used[l][b]) {
        S.h[l][tx] = 0.0f; S.td[l][tx] = 0.0f;
      } else {
        float s_max = 0.0f;
        for (int j = 0; j < NB; j++) if (S.red0[j] > s_max) s_max = S.red0[j];
        float rth_s = 0.0f, fth_s = 0.0f;
        for (int j = k0; j < k1; j++) { rth_s += S.rel_th[l][j]; fth_s += S.flr_th[l][j]; }
        float inv_c = 1.0f / float(k1 - k0);
        float g_b   = S.red0[b] - (rth_s * inv_c * s_max + fth_s * inv_c);
        float un    = S.u_next[l][tx];
        S.td[l][tx] = (g_b > 0.0f && un > 0.0f) ? (g_b * un) : 0.0f;
      }
    }
    __syncthreads();

    if (tx < D) {
      int b = tx / G2_BLK, k0 = b * G2_BLK, k1 = (k0 + G2_BLK < D) ? (k0 + G2_BLK) : D;
      if (!learn && !S.used[l][b]) {
        if (tx == k0) S.act[l][b] = 0;
      } else {
        float bh2 = 0.0f;
        for (int j = k0; j < k1; j++) bh2 += S.td[l][j] * S.td[l][j];
        float inv_n = (bh2 > 0.0f) ? (1.0f / (0.25f + sqrtf(bh2 + 1e-8f))) : 0.0f;
        float hn = S.td[l][tx] * inv_n;
        if (l == G2_L - 1) {
          float dh = hn - S.h[l][tx];
          td2_loc = dh * dh; tn2_loc = hn * hn;
        }
        S.u[l][tx] = S.u_next[l][tx];
        S.h[l][tx] = hn;
        float ra = 0.10f * S.leak[l][tx];
        S.rate[l][tx] = (1.0f - ra) * S.rate[l][tx] + ra * hn;
        if (tx == k0) S.act[l][b] = (bh2 > 0.0f) ? 1 : 0;
      }
    }
    __syncthreads();
    if (tx == 0) {
      for (int b = 0; b < NB; b++) { if (S.act[l][b]) S.act_blk_sum++; S.tot_blk_sum++; }
    }
  }

  project_td_g2(S, W, false, false);
  compute_res_g2(S);
  if (tx == 0) {
    S.last_r0 = S.layer_res[0];
    float vh = 0.0f; int top = G2_L - 1;
    for (int k = 0; k < S.dims[top]; k++) if (S.h[top][k] > 0.0f) vh += W.W_val[k] * S.h[top][k];
    S.v_hat = sd7_clamp(vh, -4.0f, 4.0f);
  }
  __syncthreads();

  if (learn) {
    for (int l = 0; l + 1 < G2_L; l++) {
      int D_lo = S.dims[l], D_hi = S.dims[l + 1];
      float rl = S.layer_res[l];
      float hpk_v = (tx < D_hi && S.act_prev[l + 1][tx / G2_BLK]) ? S.h_prev[l + 1][tx] : 0.0f;
      float hk_v  = (tx < D_hi && S.act[l + 1][tx / G2_BLK])      ? S.h[l + 1][tx]      : 0.0f;
      S.red0[tx] = hpk_v * hpk_v;
      S.red1[tx] = hk_v * hk_v;
      __syncthreads();
      float hp_n2 = 0.0f, h_n2 = 0.0f, ep_n2 = 0.0f;
      for (int k = 0; k < D_hi; k++) { hp_n2 += S.red0[k]; h_n2 += S.red1[k]; }
      for (int i = 0; i < D_lo; i++) ep_n2 += S.err_pred[l][i] * S.err_pred[l][i];
      float td_step = 0.50f / (1.0f + hp_n2);
      float bu_step = 0.50f / (1.0f + h_n2);
      float inv_ep  = 1.0f / sqrtf(ep_n2 + 1e-2f);

      if (tx < D_hi) {
        int b = tx / G2_BLK;
        if (S.act_prev[l + 1][b]) {
          S.used[l + 1][b] = 1;
          float hpk = S.h_prev[l + 1][tx];
          if (hpk > 0.0f) {
            Real *wt = W.W_td[l] + tx * D_lo, *mt = W.M_td[l] + tx * D_lo;
            for (int i = 0; i < D_lo; i++) {
              Real dw, dm;
              S.dna.eval_synapse(hpk, S.err_pred[l][i], S.x_pred[l][i], wt[i], mt[i], rl, valence, dw, dm);
              wt[i] = sd7_clamp(wt[i] + td_step * dw, -3.5f, 3.5f);
              mt[i] = sd7_clamp(mt[i] + 0.15f * dm, 0.0f, 0.96f);
            }
          }
        }
        if (S.act[l + 1][b]) {
          S.used[l + 1][b] = 1;
          float hk = S.h[l + 1][tx];
          if (hk > 0.0f) {
            Real *wb = W.W_bu[l] + tx * D_lo, *mb = W.M_bu[l] + tx * D_lo;
            for (int i = 0; i < D_lo; i++) {
              Real dw, dm;
              S.dna.eval_synapse(hk, S.err_pred[l][i] * inv_ep, S.x_pred[l][i] * inv_ep, wb[i], mb[i], rl, valence, dw, dm);
              wb[i] = sd7_clamp(wb[i] + bu_step * dw, -3.5f, 3.5f);
              mb[i] = sd7_clamp(mb[i] + 0.15f * dm, 0.0f, 0.96f);
            }
          }
        }
      }
      __syncthreads();
    }

    // Grounded valence predictor update via THE EXACT SAME L_phi!
    int top = G2_L - 1, D_top = S.dims[top];
    float hpk_t = (tx < D_top && S.act_prev[top][tx / G2_BLK]) ? S.h_prev[top][tx] : 0.0f;
    S.red0[tx] = hpk_t * hpk_t;
    __syncthreads();
    float hp_top_n2 = 0.0f;
    for (int k = 0; k < D_top; k++) hp_top_n2 += S.red0[k];
    float v_step = 0.50f / (1.0f + hp_top_n2);
    float v_err  = valence - S.v_hat_prev;
    if (tx < D_top && S.act_prev[top][tx / G2_BLK] && hpk_t > 0.0f) {
      Real dw, dm;
      S.dna.eval_synapse(hpk_t, v_err, S.v_hat_prev, W.W_val[tx], W.M_val[tx], S.layer_res[top], valence, dw, dm);
      W.W_val[tx] = sd7_clamp(W.W_val[tx] + v_step * dw, -4.0f, 4.0f);
      W.M_val[tx] = sd7_clamp(W.M_val[tx] + 0.15f * dm, 0.0f, 0.96f);
    }
    __syncthreads();
  }

  S.red0[tx] = td2_loc; S.red1[tx] = tn2_loc;
  __syncthreads();
  if (tx == 0) {
    float td2 = 0.0f, tn2 = 0.0f, x0h2 = 0.0f;
    int D_top = S.dims[G2_L - 1];
    for (int k = 0; k < D_top; k++) { td2 += S.red0[k]; tn2 += S.red1[k]; }
    for (int i = 0; i < G2_D0; i++) x0h2 += S.x_hat[0][i] * S.x_hat[0][i];
    float x0h_rms   = sqrtf(x0h2 / float(G2_D0) + 1e-8f);
    float top_rms   = sqrtf(tn2 / float(D_top) + 1e-8f);
    float top_rdelt = sqrtf(td2 / (tn2 + 1e-6f));
    S.g_motor = S.dna.eval_gate(S.last_r0, x0h_rms, top_rms, top_rdelt, S.v_hat);
  }
  __syncthreads();
  if (tx < G2_D0) S.xout[tx] = S.g_motor * S.x_hat[0][tx];
  __syncthreads();
}

__device__ static void render_ego_coop(
    float px, float py, float pyaw, float gx, float gy,
    const EnvHaz *haz, int n_haz, float y_wall, Real *view) {
  int tx = threadIdx.x;
  if (tx < G2_GRID * G2_GRID) {
    int r = tx / G2_GRID, col = tx % G2_GRID;
    float c = cosf(pyaw), s = sinf(pyaw);
    float fwd = float(G2_SR - r) * 0.20f;
    float lat = float(G2_SC - col) * 0.20f;
    float wx = px + c * fwd - s * lat;
    float wy = py + s * fwd + c * lat;
    float dh = fminf(y_wall - wy, y_wall + wy);
    for (int hi = 0; hi < n_haz; hi++) {
      float d = hypotf(wx - haz[hi].x, wy - haz[hi].y) - haz[hi].r;
      if (d < dh) dh = d;
    }
    int idx = tx * 2;
    view[idx + 0] = __frcp_rn(1.0f + __expf(sd7_clamp(10.0f * dh, -16.0f, 16.0f)));
    float dg = hypotf(wx - gx, wy - gy);
    view[idx + 1] = sd7_clamp(1.0f - dg / 2.6f, 0.0f, 1.0f);
  }
  __syncthreads();
}

__global__ void eval_v7_gate2_coop_kernel(
    const float *d_pop, Real *d_weights, float *d_fit, float *d_met,
    int N_POP, int N_WORLDS, uint64_t gen_seed) {
  int bid = blockIdx.x, tx = threadIdx.x;
  int total = N_POP * N_WORLDS;
  if (bid >= total) return;
  int gi = bid / N_WORLDS, wi = bid % N_WORLDS;

  __shared__ SharedBrainG2 S;
  if (tx == 0) S.dna.decode(d_pop + gi * SD7_DNA_FLOATS);
  __syncthreads();

  WPtrsG2 W;
  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  init_brain_g2(S, W, d_weights + (size_t)bid * STRIDE_W, wseed);

  const float u_scale = 0.25f * sqrtf(float(G2_DVIEW));
  const float inv_u   = 1.0f / u_scale;

  // Shared deterministic world RNG (identical across all threads in block for env physics!)
  uint64_t erng = wseed ^ 0x41c64e6dULL;
  float ang    = 6.2831853f * rng_u(erng);
  float cq     = cosf(ang), sq = sinf(ang);
  float sc_spd = 0.78f + 0.38f * rng_u(erng);
  float asym_L = 0.85f + 0.30f * rng_u(erng);
  float asym_R = 0.75f + 0.35f * rng_u(erng);

  auto u_to_phys = [&](const Real u_in[2], float &vfwd, float &vyaw) {
    float un2 = u_in[0] * u_in[0] + u_in[1] * u_in[1];
    if (un2 < 1e-6f) { vfwd = 0.0f; vyaw = 0.0f; return; } // Dead brain (u=0) stays still — ZERO free progress!
    Real u[2] = {u_in[0], u_in[1]};
    project_u2(u);
    float m0 = cq * u[0] - sq * u[1];
    float m1 = sq * u[0] + cq * u[1];
    vfwd = 0.145f * sc_spd * (0.55f + 0.45f * m0);
    vyaw = 0.34f * (m1 >= 0.0f ? asym_L * m1 : asym_R * m1);
  };

  // ================= PHASE 1: Self-Supervised Childhood Play (ZERO canyon seen!) =================
  int n_play_eps = ((wi & 1) == 0) ? 24 : 40;
  for (int ep = 0; ep < n_play_eps; ep++) {
    EnvHaz nhaz[2] = {
      {0.4f + 1.0f * rng_u(erng), -0.5f + 1.0f * rng_u(erng), 0.22f},
      {0.4f + 1.0f * rng_u(erng), -0.5f + 1.0f * rng_u(erng), 0.22f},
    };
    float gx = 1.6f, gy = -0.4f + 0.8f * rng_u(erng);
    float px = 0.0f, py = -0.3f + 0.6f * rng_u(erng), pyaw = 0.7f * rng_n(erng);
    Real u_cur[2] = {0.0f, 0.0f};
    render_ego_coop(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, S.view);
    float prev_comf = S.view[(G2_SR * G2_GRID + G2_SC) * 2 + 1];

    for (int st = 0; st < 16; st++) {
      // Smooth correlated babbling arcs (natural motor exploration!)
      u_cur[0] = 0.65f * u_cur[0] + 0.65f * rng_n(erng);
      u_cur[1] = 0.65f * u_cur[1] + 0.65f * rng_n(erng);
      project_u2(u_cur);

      // Present [v_t, u_t] with time-aligned bodily valence val(v_t) so W_td & W_val align on h_{t-1} -> (v_t, val_t)!
      if (tx < G2_DVIEW) { S.x0[tx] = S.view[tx]; S.m0[tx] = 1.0f; }
      if (tx == 0) {
        S.x0[G2_DVIEW + 0] = u_scale * u_cur[0]; S.m0[G2_DVIEW + 0] = 1.0f;
        S.x0[G2_DVIEW + 1] = u_scale * u_cur[1]; S.m0[G2_DVIEW + 1] = 1.0f;
      }
      __syncthreads();
      float pain = S.view[(G2_SR * G2_GRID + G2_SC) * 2 + 0];
      float comf = S.view[(G2_SR * G2_GRID + G2_SC) * 2 + 1];
      float val  = -2.5f * pain + 2.0f * comf + 2.5f * (comf - prev_comf);
      prev_comf  = comf;
      step_stream_g2(S, W, val, true);

      float vf, vw; u_to_phys(u_cur, vf, vw);
      px += cosf(pyaw) * vf + 0.015f * rng_n(erng);
      py += sinf(pyaw) * vf + 0.015f * rng_n(erng);
      pyaw += vw + 0.030f * rng_n(erng);
      render_ego_coop(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, S.view);
    }
  }

  // Helper lambdas to snapshot & restore transient hidden state cleanly (0 weight mutation!)
  auto save_hid = [&]() {
    if (tx < G2_HID) {
      for (int li = 0; li < G2_L - 1; li++) {
        S.su[li][tx] = S.u[li + 1][tx]; S.sh[li][tx] = S.h[li + 1][tx];
        S.shp[li][tx] = S.h_prev[li + 1][tx]; S.srate[li][tx] = S.rate[li + 1][tx];
      }
    }
    if (tx < S.n_blocks[1]) {
      for (int li = 0; li < G2_L - 1; li++) { S.sact[li][tx] = S.act[li + 1][tx]; S.sactp[li][tx] = S.act_prev[li + 1][tx]; }
    }
    if (tx == 0) { S.sg_m = S.g_motor; S.sv_h = S.v_hat; S.sv_hp = S.v_hat_prev; S.sl_r0 = S.last_r0; }
    __syncthreads();
  };
  auto restore_hid = [&]() {
    if (tx < G2_HID) {
      for (int li = 0; li < G2_L - 1; li++) {
        S.u[li + 1][tx] = S.su[li][tx]; S.h[li + 1][tx] = S.sh[li][tx];
        S.h_prev[li + 1][tx] = S.shp[li][tx]; S.rate[li + 1][tx] = S.srate[li][tx];
      }
    }
    if (tx < S.n_blocks[1]) {
      for (int li = 0; li < G2_L - 1; li++) { S.act[li + 1][tx] = S.sact[li][tx]; S.act_prev[li + 1][tx] = S.sactp[li][tx]; }
    }
    if (tx == 0) { S.g_motor = S.sg_m; S.v_hat = S.sv_h; S.v_hat_prev = S.sv_hp; S.last_r0 = S.sl_r0; }
    __syncthreads();
  };

  // ================= EVAL 1: Centered Action-Contrastive World-Model & Valence Fidelity =================
  // Evaluates OPPOSITE actions (+u vs -u) from the SAME canyon pose & SAME saved hidden state so static copying
  // (v_hat=const, x_hat=v_0) scores 0.00! Uses dedicated S.v0_buf (never overwritten by step_stream!).
  float r2_4s = 0.0f, val_r2 = 0.0f;
  {
    save_hid();
    EnvHaz thaz[2] = {{0.72f, -0.02f, 0.25f}, {0.96f, 0.42f, 0.28f}};
    float s4r = 0.0f, s4t = 1e-6f;
    float vg_arr[16], vp_arr[16];
    float dv_g[2], dv_p[2];
    int nv = 0;
    for (int pair = 0; pair < 2; pair++) {
      float px0 = 0.35f + 0.25f * rng_u(erng), py0 = -0.35f + 0.70f * rng_u(erng), yaw0 = 0.35f * rng_n(erng);
      Real u_base[2] = {0.85f * rng_n(erng), 0.85f * rng_n(erng)};
      project_u2(u_base);
      float c_vg[2] = {0.0f, 0.0f}, c_vp[2] = {0.0f, 0.0f};
      for (int sgn = 0; sgn < 2; sgn++) {
        restore_hid();
        Real ut[2] = {(sgn == 0) ? u_base[0] : -u_base[0], (sgn == 0) ? u_base[1] : -u_base[1]};
        float px = px0, py = py0, pyaw = yaw0;
        render_ego_coop(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, S.view);
        float prev_c = S.view[(G2_SR * G2_GRID + G2_SC) * 2 + 1];
        if (tx < G2_DVIEW) S.v0_buf[tx] = S.view[tx];
        __syncthreads();
        for (int h = 0; h < 4; h++) {
          if (tx < G2_DVIEW) {
            S.x0[tx] = (h == 0) ? S.view[tx] : sd7_clamp(S.x_hat[0][tx], 0.0f, 1.0f);
            S.m0[tx] = 1.0f;
          }
          if (tx == 0) {
            S.x0[G2_DVIEW + 0] = u_scale * ut[0]; S.m0[G2_DVIEW + 0] = 1.0f;
            S.x0[G2_DVIEW + 1] = u_scale * ut[1]; S.m0[G2_DVIEW + 1] = 1.0f;
          }
          __syncthreads();
          step_stream_g2(S, W, 0.0f, false);
          float vf, vw; u_to_phys(ut, vf, vw);
          px += cosf(pyaw) * vf; py += sinf(pyaw) * vf; pyaw += vw;
          render_ego_coop(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, S.view);
          if (tx == 0) {
            float pain = S.view[(G2_SR * G2_GRID + G2_SC) * 2 + 0];
            float comf = S.view[(G2_SR * G2_GRID + G2_SC) * 2 + 1];
            float val_gt = -2.5f * pain + 2.0f * comf + 2.5f * (comf - prev_c);
            prev_c = comf;
            vg_arr[nv] = val_gt; vp_arr[nv] = S.v_hat; nv++;
            c_vg[sgn] += val_gt; c_vp[sgn] += S.v_hat;
            if (h == 3) {
              for (int i = 0; i < G2_DVIEW; i++) {
                float pr = sd7_clamp(S.x_hat[0][i], 0.0f, 1.0f);
                float d_err = S.view[i] - pr;
                float d_mot = S.view[i] - S.v0_buf[i]; // true motion change (static copy -> R2 = 0.0!)
                s4r += d_err * d_err; s4t += d_mot * d_mot;
              }
            }
          }
          __syncthreads();
        }
      }
      if (tx == 0) { dv_g[pair] = c_vg[0] - c_vg[1]; dv_p[pair] = c_vp[0] - c_vp[1]; }
    }
    if (tx == 0) {
      float vm = 0.0f; for (int i = 0; i < nv; i++) vm += vg_arr[i];
      vm /= float(nv > 0 ? nv : 1);
      float vr = 0.0f, vt_c = 1e-4f;
      for (int i = 0; i < nv; i++) {
        float e = vg_arr[i] - vp_arr[i];
        float c = vg_arr[i] - vm;
        vr += e * e; vt_c += c * c;
      }
      // Action-contrastive dv_r2 (+u vs -u difference fidelity) combined with centered val_r2!
      float d_err2 = 0.0f, d_tot2 = 1e-4f;
      for (int p = 0; p < 2; p++) {
        float de = dv_g[p] - dv_p[p];
        d_err2 += de * de; d_tot2 += dv_g[p] * dv_g[p];
      }
      r2_4s  = sd7_clamp(1.0f - s4r / (s4t + 1e-4f), -0.5f, 1.0f);
      val_r2 = 0.5f * sd7_clamp(1.0f - vr / vt_c, -0.5f, 1.0f)
             + 0.5f * sd7_clamp(1.0f - d_err2 / d_tot2, -0.5f, 1.0f);
    }
    restore_hid();
    __syncthreads();
  }

  // ================= PHASE 2: Unseen Canyon Survival (ZERO CEM, ZERO argmax!) =================
  // Eval 2 episodes: ep=0 (H=4, K=8 fast budget), ep=1 (H=6, K=20 deeper dreaming budget)
  float pass_lo = 0.0f, pass_hi = 0.0f, prog_all = 0.0f, clf_rate = 0.0f, to_rate = 0.0f;
  for (int ep = 0; ep < 2; ep++) {
    int H_dream  = (ep == 0) ? 4 : 6;
    int K_cycles = (ep == 0) ? 8 : 20;
    float side = (((wi + ep) & 1) == 0) ? 1.0f : -1.0f;
    EnvHaz chaz[2] = {{0.72f, -0.02f * side, 0.25f}, {0.96f, 0.42f * side, 0.28f}};
    float px = 0.0f, py = 0.0f, pyaw = 0.06f * rng_n(erng);
    float min_d = 1.65f;
    bool ok = false, clf = false;

    for (int st = 0; st < 34; st++) {
      render_ego_coop(px, py, pyaw, 1.65f, 0.0f, chaz, 2, 0.66f, S.view);

      // Save transient hidden state so every mental simulation starts cleanly from real state v_t!
      save_hid();
      if (tx == 0) { S.u_final[0] = 0.0f; S.u_final[1] = 0.0f; S.best_go = -1e9f; }
      __syncthreads();

      for (int cy = 0; cy < K_cycles; cy++) {
        restore_hid();
        if (tx == 0) {
          S.u_cand[0] = 0.85f * rng_n(S.rng_s[0]);
          S.u_cand[1] = 0.85f * rng_n(S.rng_s[0]);
          project_u2(S.u_cand);
        }
        __syncthreads();

        // Autoregressive mental imagination (`H_dream` ticks):
        // G_omega (`g_motor == 0`) vetoes danger; brain's own grounded `g_motor * v_hat` scores safe trajectories!
        float go_sum = 0.0f;
        bool ok_tr = true;
        for (int t = 0; t < H_dream; t++) {
          if (tx < G2_DVIEW) {
            S.x0[tx] = (t == 0) ? S.view[tx] : sd7_clamp(S.x_hat[0][tx], 0.0f, 1.0f);
            S.m0[tx] = 1.0f;
          }
          if (tx == 0) {
            S.x0[G2_DVIEW + 0] = u_scale * S.u_cand[0]; S.m0[G2_DVIEW + 0] = 1.0f;
            S.x0[G2_DVIEW + 1] = u_scale * S.u_cand[1]; S.m0[G2_DVIEW + 1] = 1.0f;
          }
          __syncthreads();
          step_stream_g2(S, W, 0.0f, false);
          if (S.g_motor <= 0.0f) { ok_tr = false; break; }
          go_sum += S.g_motor * S.v_hat;
        }
        if (tx == 0 && ok_tr && go_sum > S.best_go) {
          S.best_go = go_sum;
          S.u_final[0] = S.u_cand[0];
          S.u_final[1] = S.u_cand[1];
        }
        __syncthreads();
      }
      restore_hid();
      // Commit chosen waking perception+action continuously into waking cortical state (learn=false)
      if (tx < G2_DVIEW) { S.x0[tx] = S.view[tx]; S.m0[tx] = 1.0f; }
      if (tx == 0) {
        S.x0[G2_DVIEW + 0] = u_scale * S.u_final[0]; S.m0[G2_DVIEW + 0] = 1.0f;
        S.x0[G2_DVIEW + 1] = u_scale * S.u_final[1]; S.m0[G2_DVIEW + 1] = 1.0f;
      }
      __syncthreads();
      step_stream_g2(S, W, 0.0f, false);

      float vf, vw; u_to_phys(S.u_final, vf, vw);
      px += cosf(pyaw) * vf + 0.020f * rng_n(erng);
      py += sinf(pyaw) * vf + 0.020f * rng_n(erng);
      pyaw += vw + 0.040f * rng_n(erng);

      float dh = fminf(0.66f - py, 0.66f + py);
      for (int j = 0; j < 2; j++) dh = fminf(dh, hypotf(px - chaz[j].x, py - chaz[j].y) - chaz[j].r);
      if (dh < 0.0f) { clf = true; break; }
      float d = hypotf(1.65f - px, -py);
      if (d < min_d) min_d = d;
      if (d < 0.28f) { ok = true; break; }
    }
    if (ok) { if (ep == 0) pass_lo = 1.0f; else pass_hi = 1.0f; }
    else if (clf) clf_rate += 0.5f;
    else to_rate += 0.5f;
    prog_all += 0.5f * sd7_clamp((1.65f - min_d) / 1.65f, 0.0f, 1.0f);
  }

  if (tx == 0) {
    float act_frac = S.tot_blk_sum > 0 ? float(S.act_blk_sum) / float(S.tot_blk_sum) : 0.0f;
    // Pure external physical survival outcomes + external sensory/bodily prediction + starvation penalty!
    float fit = 1.5f * r2_4s
              + 2.5f * val_r2
              + 4.5f * pass_lo
              + 7.5f * pass_hi
              + 3.5f * prog_all
              - 0.8f * clf_rate
              - 1.5f * to_rate
              - 0.05f * act_frac;
    d_fit[bid] = fit;
    float *m = d_met + (size_t)bid * 6;
    m[0] = pass_lo; m[1] = pass_hi; m[2] = prog_all;
    m[3] = val_r2;  m[4] = r2_4s;   m[5] = act_frac;
  }
}

extern "C" {
static float *g_dp = nullptr, *g_df = nullptr, *g_dm = nullptr;
static Real *g_dw = nullptr;
static int g_cap = 0;

void v7_gate2_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
                       int n_pop, int n_worlds, uint64_t gen_seed) {
  int total = n_pop * n_worlds;
  if (total > g_cap) {
    if (g_dp) cudaFree(g_dp);
    if (g_dw) cudaFree(g_dw);
    if (g_df) cudaFree(g_df);
    if (g_dm) cudaFree(g_dm);
    cudaMalloc(&g_dp, (size_t)n_pop * SD7_DNA_FLOATS * sizeof(float));
    cudaMalloc(&g_dw, (size_t)total * STRIDE_W * sizeof(Real));
    cudaMalloc(&g_df, (size_t)total * sizeof(float));
    cudaMalloc(&g_dm, (size_t)total * 6 * sizeof(float));
    g_cap = total;
  }
  cudaMemcpy(g_dp, h_pop, (size_t)n_pop * SD7_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  eval_v7_gate2_coop_kernel<<<total, MAX_D>>>(g_dp, g_dw, g_df, g_dm, n_pop, n_worlds, gen_seed);
  cudaError_t cerr = cudaDeviceSynchronize();
  if (cerr != cudaSuccess) {
    printf("[CUDA FATAL] %s\n", cudaGetErrorString(cerr));
    std::abort();
  }
  cudaMemcpy(h_fit, g_df, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_dm, (size_t)total * 6 * sizeof(float), cudaMemcpyDeviceToHost);
}
}
