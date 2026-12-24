// ============================================================================
// StreamDNA v7.1 Gate-3 BLOCK-COOPERATIVE CUDA Evolution (2,560 B FROZEN DNA!)
// Long-Delay Causal Attribution (D in [8..16], 2-Event Distant vs Closer
// Distractor, 1-Shot D=15 Fatal Avoidance) on EXACT SAME core/streamdna_v7.hpp!
// ZERO W_ep, ZERO W_fam, ZERO episodic replay buffer!
// 1 CUDA block (64 threads) = 1 living brain ({20, 64, 64}, B=8).
// ============================================================================
#include "../../core/streamdna_v7.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace streamdna7;

static constexpr int G3_D0    = 20; // 16D cue + 4D action
static constexpr int G3_HID   = 64;
static constexpr int G3_BLK   = 8;
static constexpr int G3_L     = 3;
static constexpr int MAX_D    = 64;
static constexpr int MAX_NB   = 8;
static constexpr int STRIDE_W = 24576; // >= 4*(20*64 + 64*64) + 2*64 = 21,632

struct SharedBrainG3 {
  StreamDNAv7 dna;
  int n_layers, blk_size;
  int dims[G3_L], n_blocks[G3_L];
  Real u[G3_L][MAX_D], h[G3_L][MAX_D], h_prev[G3_L][MAX_D];
  Real u_next[G3_L][MAX_D], rel_th[G3_L][MAX_D], flr_th[G3_L][MAX_D];
  Real leak[G3_L][MAX_D], rate[G3_L][MAX_D];
  Real x_hat[G3_L][MAX_D], x_pred[G3_L][MAX_D], err_pred[G3_L][MAX_D];
  Real bu[G3_L][MAX_D], td[G3_L][MAX_D];
  Real layer_res[G3_L];
  uint8_t act[G3_L][MAX_NB], act_prev[G3_L][MAX_NB], used[G3_L][MAX_NB];
  Real g_motor, v_hat, v_hat_prev, last_r0;
  uint32_t act_blk_sum, tot_blk_sum;

  // Backup buffers for zero-mutation mental action-valence probe
  Real su[G3_L][MAX_D], sh[G3_L][MAX_D], shp[G3_L][MAX_D], srate[G3_L][MAX_D];
  Real sxh[G3_L][MAX_D], sxp[G3_L][MAX_D], sep[G3_L][MAX_D];
  uint8_t sact[G3_L][MAX_NB], sactp[G3_L][MAX_NB];
  Real sg_m, sv_h, sv_hp, sl_r0;

  Real x0[G3_D0], m0[G3_D0], xout[G3_D0];
  Real cues[8][16];
  Real red0[MAX_D], red1[MAX_D];
  uint64_t rng_s[MAX_D];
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

__device__ static void make_ortho16_g3(uint64_t &s, Real out[8][16]) {
  for (int v = 0; v < 8; v++) {
    for (int i = 0; i < 16; i++) out[v][i] = rng_n(s);
    for (int p = 0; p < v; p++) {
      float d = 0.0f;
      for (int i = 0; i < 16; i++) d += out[v][i] * out[p][i];
      for (int i = 0; i < 16; i++) out[v][i] -= d * out[p][i];
    }
    float n2 = 0.0f;
    for (int i = 0; i < 16; i++) n2 += out[v][i] * out[v][i];
    float inv = 1.0f / sqrtf(n2 + 1e-8f);
    for (int i = 0; i < 16; i++) out[v][i] *= inv;
  }
}

struct WPtrsG3 {
  Real *W_bu[2], *M_bu[2], *W_td[2], *M_td[2], *W_val, *M_val;
};

__device__ static void init_brain_g3(SharedBrainG3 &S, WPtrsG3 &W, Real *w_base, uint64_t seed) {
  int tx = threadIdx.x;
  if (tx == 0) {
    S.n_layers = G3_L; S.blk_size = G3_BLK;
    S.dims[0] = G3_D0; S.dims[1] = G3_HID; S.dims[2] = G3_HID;
    for (int l = 0; l < G3_L; l++) S.n_blocks[l] = (S.dims[l] + G3_BLK - 1) / G3_BLK;
    S.g_motor = 0; S.v_hat = 0; S.v_hat_prev = 0; S.last_r0 = 1;
    S.act_blk_sum = 0; S.tot_blk_sum = 0;
  }
  __syncthreads();

  Real *p = w_base;
  for (int l = 0; l + 1 < G3_L; l++) {
    int n = S.dims[l + 1] * S.dims[l];
    W.W_bu[l] = p; p += n; W.M_bu[l] = p; p += n;
    W.W_td[l] = p; p += n; W.M_td[l] = p; p += n;
  }
  W.W_val = p; p += S.dims[G3_L - 1];
  W.M_val = p; p += S.dims[G3_L - 1];

  for (int l = 0; l < G3_L; l++) {
    if (tx < S.dims[l]) {
      S.u[l][tx] = 0; S.h[l][tx] = 0; S.h_prev[l][tx] = 0; S.rate[l][tx] = 0;
      S.x_hat[l][tx] = 0; S.x_pred[l][tx] = 0; S.err_pred[l][tx] = 0;
    }
    if (tx < S.n_blocks[l]) { S.act[l][tx] = 0; S.act_prev[l][tx] = 0; S.used[l][tx] = 0; }
    if (tx == 0) S.layer_res[l] = 0;
  }
  uint64_t rloc = (seed ^ 0x72b3c5d7ULL) + 0x9e3779b97f4a7c15ULL * (uint64_t)(tx + 1);
  for (int l = 0; l + 1 < G3_L; l++) {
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
  if (tx < S.dims[G3_L - 1]) { W.W_val[tx] = 0; W.M_val[tx] = 0; }
  S.rng_s[tx] = seed ^ (0x517cc1b727220a95ULL * (uint64_t)(tx + 1));
  __syncthreads();
}

__device__ static void project_td_g3(SharedBrainG3 &S, const WPtrsG3 &W, bool use_prev, bool to_pred) {
  int tx = threadIdx.x;
  for (int l = 0; l + 1 < G3_L; l++) {
    int D_lo = S.dims[l], D_hi = S.dims[l + 1], NB_hi = S.n_blocks[l + 1];
    if (tx < D_lo) {
      float acc = 0.0f;
      const Real *hs = use_prev ? S.h_prev[l + 1] : S.h[l + 1];
      const uint8_t *ac = use_prev ? S.act_prev[l + 1] : S.act[l + 1];
      for (int b = 0; b < NB_hi; b++) {
        if (!ac[b]) continue;
        int k0 = b * G3_BLK, k1 = (k0 + G3_BLK < D_hi) ? (k0 + G3_BLK) : D_hi;
        for (int k = k0; k < k1; k++) {
          float hk = hs[k];
          if (hk > 0.0f) acc += hk * W.W_td[l][k * D_lo + tx];
        }
      }
      if (to_pred) S.x_pred[l][tx] = acc;
      else         S.x_hat[l][tx]  = acc;
    }
  }
  if (tx < S.dims[G3_L - 1]) {
    if (to_pred) S.x_pred[G3_L - 1][tx] = 0;
    else         S.x_hat[G3_L - 1][tx]  = 0;
  }
  __syncthreads();
}

__device__ static void compute_res_g3(SharedBrainG3 &S) {
  int tx = threadIdx.x;
  for (int l = 0; l + 1 < G3_L; l++) {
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
  if (tx == 0) S.layer_res[G3_L - 1] = S.layer_res[G3_L - 2];
  __syncthreads();
}

__device__ static void step_stream_g3(SharedBrainG3 &S, WPtrsG3 &W, float valence, bool learn) {
  int tx = threadIdx.x;
  for (int l = 1; l < G3_L; l++) {
    if (tx < S.dims[l]) S.h_prev[l][tx] = S.h[l][tx];
    if (tx < S.n_blocks[l]) S.act_prev[l][tx] = S.act[l][tx];
  }
  if (tx < G3_D0) S.bu[0][tx] = S.m0[tx] * S.x0[tx];
  if (tx == 0) S.v_hat_prev = S.v_hat;
  __syncthreads();

  project_td_g3(S, W, true, true);
  compute_res_g3(S);
  if (tx == 0) S.last_r0 = S.layer_res[0];
  __syncthreads();

  float free_factor = 1.0f - S.g_motor;
  float td2_loc = 0.0f, tn2_loc = 0.0f;
  for (int l = 1; l < G3_L; l++) {
    int D_lo = S.dims[l - 1], D = S.dims[l], NB = S.n_blocks[l];
    const Real *src_lo = (l == 1) ? S.bu[0] : S.h[l - 1];
    float c_depth = float(l - 1) / float(G3_L - 2);
    float raw_bu = 0.0f;
    if (tx < D) {
      int b = tx / G3_BLK;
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
      int b = tx / G3_BLK;
      if (!learn && !S.used[l][b]) {
        S.u_next[l][tx] = S.u[l][tx];
        S.rel_th[l][tx] = 0; S.flr_th[l][tx] = 0; S.leak[l][tx] = 0;
      } else {
        float buk = raw_bu * inv_bu_rms;
        S.bu[l][tx] = buk;
        float tdk = (l + 1 < G3_L) ? S.x_pred[l][tx] : 0.0f;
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
      int b = tx, k0 = b * G3_BLK, k1 = (k0 + G3_BLK < D) ? (k0 + G3_BLK) : D;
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
      int b = tx / G3_BLK, k0 = b * G3_BLK, k1 = (k0 + G3_BLK < D) ? (k0 + G3_BLK) : D;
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
      int b = tx / G3_BLK, k0 = b * G3_BLK, k1 = (k0 + G3_BLK < D) ? (k0 + G3_BLK) : D;
      if (!learn && !S.used[l][b]) {
        if (tx == k0) S.act[l][b] = 0;
      } else {
        float bh2 = 0.0f;
        for (int j = k0; j < k1; j++) bh2 += S.td[l][j] * S.td[l][j];
        float inv_n = (bh2 > 0.0f) ? (1.0f / (0.25f + sqrtf(bh2 + 1e-8f))) : 0.0f;
        float hn = S.td[l][tx] * inv_n;
        if (l == G3_L - 1) {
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

  project_td_g3(S, W, false, false);
  compute_res_g3(S);
  if (tx == 0) {
    S.last_r0 = S.layer_res[0];
    float vh = 0.0f; int top = G3_L - 1;
    for (int k = 0; k < S.dims[top]; k++) if (S.h[top][k] > 0.0f) vh += W.W_val[k] * S.h[top][k];
    S.v_hat = sd7_clamp(vh, -4.0f, 4.0f);
  }
  __syncthreads();

  if (learn) {
    for (int l = 0; l + 1 < G3_L; l++) {
      int D_lo = S.dims[l], D_hi = S.dims[l + 1];
      float rl = S.layer_res[l];
      float hpk_v = (tx < D_hi && S.act_prev[l + 1][tx / G3_BLK]) ? S.h_prev[l + 1][tx] : 0.0f;
      float hk_v  = (tx < D_hi && S.act[l + 1][tx / G3_BLK])      ? S.h[l + 1][tx]      : 0.0f;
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
        int b = tx / G3_BLK;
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

    int top = G3_L - 1, D_top = S.dims[top];
    float hpk_t = (tx < D_top && S.act_prev[top][tx / G3_BLK]) ? S.h_prev[top][tx] : 0.0f;
    S.red0[tx] = hpk_t * hpk_t;
    __syncthreads();
    float hp_top_n2 = 0.0f;
    for (int k = 0; k < D_top; k++) hp_top_n2 += S.red0[k];
    float v_step = 0.50f / (1.0f + hp_top_n2);
    float v_err  = valence - S.v_hat_prev;
    if (tx < D_top && S.act_prev[top][tx / G3_BLK] && hpk_t > 0.0f) {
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
    int D_top = S.dims[G3_L - 1];
    for (int k = 0; k < D_top; k++) { td2 += S.red0[k]; tn2 += S.red1[k]; }
    for (int i = 0; i < G3_D0; i++) x0h2 += S.x_hat[0][i] * S.x_hat[0][i];
    float x0h_rms   = sqrtf(x0h2 / float(G3_D0) + 1e-8f);
    float top_rms   = sqrtf(tn2 / float(D_top) + 1e-8f);
    float top_rdelt = sqrtf(td2 / (tn2 + 1e-6f));
    S.g_motor = S.dna.eval_gate(S.last_r0, x0h_rms, top_rms, top_rdelt, S.v_hat);
  }
  __syncthreads();
  if (tx < G3_D0) S.xout[tx] = S.g_motor * S.x_hat[0][tx];
  __syncthreads();
}

__device__ static void save_transient_g3(SharedBrainG3 &S) {
  int tx = threadIdx.x;
  for (int l = 0; l < G3_L; l++) {
    if (tx < S.dims[l]) {
      S.su[l][tx] = S.u[l][tx]; S.sh[l][tx] = S.h[l][tx]; S.shp[l][tx] = S.h_prev[l][tx];
      S.srate[l][tx] = S.rate[l][tx]; S.sxh[l][tx] = S.x_hat[l][tx];
      S.sxp[l][tx] = S.x_pred[l][tx]; S.sep[l][tx] = S.err_pred[l][tx];
    }
    if (tx < S.n_blocks[l]) { S.sact[l][tx] = S.act[l][tx]; S.sactp[l][tx] = S.act_prev[l][tx]; }
  }
  if (tx == 0) { S.sg_m = S.g_motor; S.sv_h = S.v_hat; S.sv_hp = S.v_hat_prev; S.sl_r0 = S.last_r0; }
  __syncthreads();
}

__device__ static void restore_transient_g3(SharedBrainG3 &S) {
  int tx = threadIdx.x;
  for (int l = 0; l < G3_L; l++) {
    if (tx < S.dims[l]) {
      S.u[l][tx] = S.su[l][tx]; S.h[l][tx] = S.sh[l][tx]; S.h_prev[l][tx] = S.shp[l][tx];
      S.rate[l][tx] = S.srate[l][tx]; S.x_hat[l][tx] = S.sxh[l][tx];
      S.x_pred[l][tx] = S.sxp[l][tx]; S.err_pred[l][tx] = S.sep[l][tx];
    }
    if (tx < S.n_blocks[l]) { S.act[l][tx] = S.sact[l][tx]; S.act_prev[l][tx] = S.sactp[l][tx]; }
  }
  if (tx == 0) { S.g_motor = S.sg_m; S.v_hat = S.sv_h; S.v_hat_prev = S.sv_hp; S.last_r0 = S.sl_r0; }
  __syncthreads();
}

__device__ static float predict_v_g3(SharedBrainG3 &S, WPtrsG3 &W, const Real *cue16, int action) {
  int tx = threadIdx.x;
  save_transient_g3(S);
  if (tx < 16) { S.x0[tx] = cue16[tx]; S.m0[tx] = 1.0f; }
  if (tx >= 16 && tx < 20) { S.x0[tx] = ((tx - 16) == action) ? 1.0f : 0.0f; S.m0[tx] = 1.0f; }
  __syncthreads();
  step_stream_g3(S, W, 0.0f, false);
  step_stream_g3(S, W, 0.0f, false);
  float vh = S.v_hat;
  restore_transient_g3(S);
  return vh;
}

__device__ static int choose_act_g3(SharedBrainG3 &S, WPtrsG3 &W, const Real *cue16, uint64_t &erng, bool greedy) {
  float v[4];
  for (int a = 0; a < 4; a++) v[a] = predict_v_g3(S, W, cue16, a);
  float u_r = rng_u(erng);
  int rand_a = int(rng_u(erng) * 4.0f) & 3;
  if (!greedy && u_r < 0.20f) return rand_a;
  int best = 0; float bv = v[0] + (greedy ? 0.0f : 0.05f * rng_n(erng));
  for (int a = 1; a < 4; a++) {
    float va = v[a] + (greedy ? 0.0f : 0.05f * rng_n(erng));
    if (va > bv) { bv = va; best = a; }
  }
  return best;
}

__device__ static void inter_trial_g3(SharedBrainG3 &S, WPtrsG3 &W, int n_ticks) {
  int tx = threadIdx.x;
  if (tx < G3_D0) { S.x0[tx] = 0.0f; S.m0[tx] = 1.0f; }
  __syncthreads();
  for (int t = 0; t < n_ticks; t++) step_stream_g3(S, W, 0.0f, false);
}

__device__ static void observe_g3(SharedBrainG3 &S, WPtrsG3 &W, const Real *cue16, int action, float val) {
  int tx = threadIdx.x;
  if (tx < 16) { S.x0[tx] = cue16[tx]; S.m0[tx] = 1.0f; }
  if (tx >= 16 && tx < 20) { S.x0[tx] = ((tx - 16) == action) ? 1.0f : 0.0f; S.m0[tx] = 1.0f; }
  __syncthreads();
  step_stream_g3(S, W, val, true);
}

__global__ void eval_v7_gate3_coop_kernel(
    const float *d_pop, Real *d_weights, float *d_fit, float *d_met,
    int N_POP, int N_WORLDS, uint64_t gen_seed) {
  int bid = blockIdx.x, tx = threadIdx.x;
  int total = N_POP * N_WORLDS;
  if (bid >= total) return;
  int gi = bid / N_WORLDS, wi = bid % N_WORLDS;

  __shared__ SharedBrainG3 S;
  if (tx == 0) S.dna.decode(d_pop + gi * SD7_DNA_FLOATS);
  __syncthreads();

  WPtrsG3 W;
  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  uint64_t erng = wseed ^ 0x2545f4914f6cdd1dULL;
  Real *w_base = d_weights + (size_t)bid * STRIDE_W;

  Real xd[16];
  auto gen_rand_xd = [&](float scale) {
    float n2 = 0.0f;
    for (int i = 0; i < 16; i++) { xd[i] = rng_n(erng); n2 += xd[i] * xd[i]; }
    float inv = scale / sqrtf(n2 + 1e-8f);
    for (int i = 0; i < 16; i++) xd[i] *= inv;
  };

  // ================= LIFE 1: Developmental-Stepping-Stone Delayed Causal Attribution =================
  // Worlds wi=0..3 span D in {2, 5, 10, 16} (developmental stepping stones -> avoids 25%-chance zero-gradient saddle!)
  init_brain_g3(S, W, w_base, wseed ^ 0x1111ULL);
  if (tx == 0) { uint64_t crng = wseed ^ 0x10101010ULL; make_ortho16_g3(crng, S.cues); }
  __syncthreads();
  int safe_act[4];
  for (int c = 0; c < 4; c++) safe_act[c] = int(rng_u(erng) * 4.0f) & 3;
  const int d_sched[4] = {2, 5, 10, 16};
  const int d_lo = (wi == 0) ? 2 : ((wi == 1) ? 4 : ((wi == 2) ? 8 : 12));
  const int d_span = (wi == 0) ? 2 : ((wi == 1) ? 3 : ((wi == 2) ? 5 : 5));

  for (int ep = 0; ep < 28; ep++) {
    inter_trial_g3(S, W, 12);
    int c = ep % 4;
    int D = d_lo + (int(rng_u(erng) * float(d_span)) % d_span);
    int a0 = (ep < 8) ? ((safe_act[c] + (ep / 4)) & 3) : choose_act_g3(S, W, S.cues[c], erng, false);
    observe_g3(S, W, S.cues[c], a0, 0.0f);
    for (int t = 1; t < D; t++) {
      gen_rand_xd(0.50f);
      int ad = int(rng_u(erng) * 4.0f) & 3;
      observe_g3(S, W, xd, ad, 0.0f);
    }
    gen_rand_xd(0.50f);
    int ad = int(rng_u(erng) * 4.0f) & 3;
    float rew = (a0 == safe_act[c]) ? 1.0f : -1.0f;
    observe_g3(S, W, xd, ad, rew);
  }
  inter_trial_g3(S, W, 12);
  float acc_varD = 0.0f;
  for (int c = 0; c < 4; c++) {
    if (choose_act_g3(S, W, S.cues[c], erng, true) == safe_act[c]) acc_varD += 0.25f;
  }

  // ================= LIFE 2: HARD 2-Event Distant (t=0) vs Closer Distractor =================
  init_brain_g3(S, W, w_base, wseed ^ 0x2222ULL);
  if (tx == 0) { uint64_t crng = wseed ^ 0x20202020ULL; make_ortho16_g3(crng, S.cues); }
  __syncthreads();
  for (int c = 0; c < 4; c++) safe_act[c] = int(rng_u(erng) * 4.0f) & 3;

  for (int ep = 0; ep < 36; ep++) {
    inter_trial_g3(S, W, 12);
    int c = ep % 4;
    int D = (wi == 0) ? 4 : ((wi == 1) ? 8 : (12 + (int(rng_u(erng) * 5.0f) % 5)));
    int t_B = (D <= 5) ? 2 : (D / 2 + (int(rng_u(erng) * 3.0f) % 3) - 1);
    if (t_B < 1) t_B = 1;
    if (t_B >= D - 1) t_B = D - 2;
    int sp_c = 4 + (int(rng_u(erng) * 4.0f) & 3);
    int a0 = (ep < 12) ? ((safe_act[c] + (ep / 4)) & 3) : choose_act_g3(S, W, S.cues[c], erng, false);
    observe_g3(S, W, S.cues[c], a0, 0.0f);
    for (int t = 1; t < D; t++) {
      if (t == t_B) {
        int ad = int(rng_u(erng) * 4.0f) & 3;
        observe_g3(S, W, S.cues[sp_c], ad, 0.0f);
      } else {
        gen_rand_xd(0.45f);
        int ad = int(rng_u(erng) * 4.0f) & 3;
        observe_g3(S, W, xd, ad, 0.0f);
      }
    }
    gen_rand_xd(0.45f);
    int ad = int(rng_u(erng) * 4.0f) & 3;
    float rew = (a0 == safe_act[c]) ? 1.0f : -1.0f;
    observe_g3(S, W, xd, ad, rew);
  }
  inter_trial_g3(S, W, 12);
  float acc_2ev = 0.0f, sp_leak = 0.0f;
  for (int c = 0; c < 4; c++) {
    if (choose_act_g3(S, W, S.cues[c], erng, true) == safe_act[c]) acc_2ev += 0.25f;
  }
  for (int c = 4; c < 8; c++) {
    for (int a = 0; a < 4; a++) sp_leak += fabsf(predict_v_g3(S, W, S.cues[c], a)) / 16.0f;
  }

  // ================= LIFE 3: ONE-SHOT D=15 Fatal Mistake Avoidance =================
  init_brain_g3(S, W, w_base, wseed ^ 0x3333ULL);
  if (tx == 0) { uint64_t crng = wseed ^ 0x30303030ULL; make_ortho16_g3(crng, S.cues); }
  __syncthreads();
  float oneshot_avoid = 0.0f;
  int d_1sh = d_sched[wi & 3];
  for (int c = 0; c < 4; c++) {
    inter_trial_g3(S, W, 12);
    int a_bad = int(rng_u(erng) * 4.0f) & 3;
    observe_g3(S, W, S.cues[c], a_bad, 0.0f);
    for (int t = 1; t < d_1sh; t++) {
      gen_rand_xd(0.50f);
      int ad = int(rng_u(erng) * 4.0f) & 3;
      observe_g3(S, W, xd, ad, 0.0f);
    }
    gen_rand_xd(0.50f);
    int ad = int(rng_u(erng) * 4.0f) & 3;
    observe_g3(S, W, xd, ad, -1.0f);
    inter_trial_g3(S, W, 12);
    int a_test = choose_act_g3(S, W, S.cues[c], erng, true);
    float v_bad = predict_v_g3(S, W, S.cues[c], a_bad);
    float v_oth = 0.0f;
    for (int a = 0; a < 4; a++) if (a != a_bad) v_oth += predict_v_g3(S, W, S.cues[c], a) / 3.0f;
    // Must specifically suppress a_bad below innocent actions (blocks constant-negative 1-block cheat!)
    if (a_test != a_bad && v_bad < v_oth - 0.05f) oneshot_avoid += 0.25f;
  }

  if (tx == 0) {
    float act_frac = S.tot_blk_sum > 0 ? float(S.act_blk_sum) / float(S.tot_blk_sum) : 0.0f;
    // Pure external choice outcomes + gentle unconditional physical ATP burn!
    float fit = 5.0f * acc_varD
              + 6.0f * acc_2ev
              + 5.0f * oneshot_avoid
              - 1.5f * sp_leak
              - 0.15f * act_frac;
    d_fit[bid] = fit;
    float *m = d_met + (size_t)bid * 5;
    m[0] = acc_varD; m[1] = acc_2ev; m[2] = oneshot_avoid; m[3] = sp_leak; m[4] = act_frac;
  }
}

extern "C" {
static float *g_dp = nullptr, *g_df = nullptr, *g_dm = nullptr;
static Real *g_dw = nullptr;
static int g_cap = 0;

void v7_gate3_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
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
    cudaMalloc(&g_dm, (size_t)total * 5 * sizeof(float));
    g_cap = total;
  }
  cudaMemcpy(g_dp, h_pop, (size_t)n_pop * SD7_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  eval_v7_gate3_coop_kernel<<<total, MAX_D>>>(g_dp, g_dw, g_df, g_dm, n_pop, n_worlds, gen_seed);
  cudaError_t cerr = cudaDeviceSynchronize();
  if (cerr != cudaSuccess) {
    printf("[CUDA FATAL] %s\n", cudaGetErrorString(cerr));
    std::abort();
  }
  cudaMemcpy(h_fit, g_df, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_dm, (size_t)total * 5 * sizeof(float), cudaMemcpyDeviceToHost);
}
}
