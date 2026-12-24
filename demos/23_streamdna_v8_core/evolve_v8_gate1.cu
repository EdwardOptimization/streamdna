// ============================================================================
// StreamDNA v8.0 Gate-1 BLOCK-COOPERATIVE CUDA Evolution (RTX 5090, 4,096 B)
// 1 CUDA block (128 threads) = 1 living brain; each thread `tx` owns neuron `k = tx`.
// 100% aligned with frozen core/streamdna_v8.hpp (NO `!learn && !block_used` branch,
// symmetric EMA traces, unified `0.50 / (1 + sqrt(n2 + 1e-4))`, supports SD8_PURE_2CELL=0/1).
// Strict `cudaDeviceSynchronize()` + `abort()` error handling!
// ============================================================================
#include "../../core/streamdna_v8.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace streamdna8;

static constexpr int G1_D0    = 48;
static constexpr int G1_DA    = 28;
static constexpr int G1_DB    = 10;
static constexpr int G1_DC    = 10;
static constexpr int MAX_D    = 128;
static constexpr int MAX_L    = 4;
static constexpr int STRIDE_W = 140000; // >= 6*(48*128 + 128*128) + 512 = 135,680

struct SharedBrainV8 {
  StreamDNAv8 dna;
  int n_layers, blk_size;
  int dims[MAX_L], n_blocks[MAX_L];
  Real u[MAX_L][MAX_D], h[MAX_L][MAX_D], h_prev[MAX_L][MAX_D], u_next[MAX_L][MAX_D];
  Real rel_th[MAX_L][MAX_D], flr_th[MAX_L][MAX_D], leak[MAX_L][MAX_D];
  Real edec_f[MAX_L][MAX_D], edec_s[MAX_L][MAX_D], rate[MAX_L][MAX_D];
  Real x_hat[MAX_L][MAX_D], x_pred[MAX_L][MAX_D], err_pred[MAX_L][MAX_D];
  Real bu[MAX_L][MAX_D], td[MAX_L][MAX_D];
  Real layer_res[MAX_L];
  uint8_t act[MAX_L][16], act_prev[MAX_L][16], used[MAX_L][16];
  Real g_motor, v_hat, v_hat_prev, last_r0;
  uint32_t act_blk_sum, tot_blk_sum;

  Real bA[12][G1_DA], bB[8][G1_DB], bC[6][G1_DC], prot[6][MAX_D], seq[4][G1_DA], wm_c[4][G1_DA];
  Real x0[G1_D0], m0[G1_D0], xout[G1_D0];
  Real red0[MAX_D], red1[MAX_D], red2[MAX_D];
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

template <int NV, int DIM>
__device__ static void make_corr_single(uint64_t &s, Real out[NV][DIM], float scale, float corr) {
  float common[DIM]; float cn2 = 0.0f;
  for (int i = 0; i < DIM; i++) { common[i] = rng_n(s); cn2 += common[i] * common[i]; }
  float cinv = 1.0f / sqrtf(cn2 + 1e-8f);
  for (int i = 0; i < DIM; i++) common[i] *= cinv;
  for (int v = 0; v < NV; v++) {
    for (int i = 0; i < DIM; i++) out[v][i] = rng_n(s);
    if (corr > 0.0f) {
      float dc = 0.0f; for (int i = 0; i < DIM; i++) dc += out[v][i] * common[i];
      for (int i = 0; i < DIM; i++) out[v][i] -= dc * common[i];
    }
    for (int p = 0; p < v; p++) {
      float d = 0.0f; for (int i = 0; i < DIM; i++) d += out[v][i] * out[p][i];
      for (int i = 0; i < DIM; i++) out[v][i] -= d * out[p][i];
    }
    float n2 = 0.0f; for (int i = 0; i < DIM; i++) n2 += out[v][i] * out[v][i];
    float inv = 1.0f / sqrtf(n2 + 1e-8f);
    for (int i = 0; i < DIM; i++) out[v][i] *= inv;
  }
  float a_c = sqrtf(corr), a_o = sqrtf(1.0f - corr);
  for (int v = 0; v < NV; v++)
    for (int i = 0; i < DIM; i++) out[v][i] = scale * (a_c * common[i] + a_o * out[v][i]);
}

__device__ static inline float cos_sim_s(const Real *a, const Real *b, int n) {
  float dot = 0, na = 1e-8f, nb = 1e-8f;
  for (int i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return dot / sqrtf(na * nb);
}

struct WPtrsV8 {
  Real *W_bu[3], *M_bu[3], *W_td[3], *M_td[3], *E_f[3], *E_s[3];
  Real *W_val, *M_val;
};

__device__ static void init_brain_coop(
    SharedBrainV8 &S, WPtrsV8 &W, Real *w_base, const int *dims_in, int L, int blk_sz, uint64_t seed) {
  int tx = threadIdx.x;
  if (tx == 0) {
    S.n_layers = L; S.blk_size = blk_sz;
    for (int l = 0; l < L; l++) { S.dims[l] = dims_in[l]; S.n_blocks[l] = (dims_in[l] + blk_sz - 1) / blk_sz; }
    S.g_motor = 0; S.v_hat = 0; S.v_hat_prev = 0; S.last_r0 = 1;
    S.act_blk_sum = 0; S.tot_blk_sum = 0;
  }
  __syncthreads();
  Real *p = w_base;
  for (int l = 0; l + 1 < L; l++) {
    int n = S.dims[l + 1] * S.dims[l];
    W.W_bu[l] = p; p += n; W.M_bu[l] = p; p += n;
    W.W_td[l] = p; p += n; W.M_td[l] = p; p += n;
    W.E_f[l]  = p; p += n; W.E_s[l]  = p; p += n;
  }
  W.W_val = p; p += S.dims[L - 1]; W.M_val = p; p += S.dims[L - 1];

  for (int l = 0; l < L; l++) {
    if (tx < S.dims[l]) {
      S.u[l][tx] = 0; S.h[l][tx] = 0; S.h_prev[l][tx] = 0; S.rate[l][tx] = 0;
      S.x_hat[l][tx] = 0; S.x_pred[l][tx] = 0; S.err_pred[l][tx] = 0;
    }
    if (tx < S.n_blocks[l]) { S.act[l][tx] = 0; S.act_prev[l][tx] = 0; S.used[l][tx] = 0; }
    if (tx == 0) S.layer_res[l] = 0;
  }
  uint64_t rloc = (seed ^ 0x72b3c5d7ULL) + 0x9e3779b97f4a7c15ULL * (uint64_t)(tx + 1);
  for (int l = 0; l + 1 < L; l++) {
    int D_lo = S.dims[l], D_hi = S.dims[l + 1];
    if (tx < D_hi) {
      Real *wb = W.W_bu[l] + tx * D_lo, *mb = W.M_bu[l] + tx * D_lo;
      Real *wt = W.W_td[l] + tx * D_lo, *mt = W.M_td[l] + tx * D_lo;
      Real *ef = W.E_f[l]  + tx * D_lo, *es = W.E_s[l]  + tx * D_lo;
      float n2 = 0.0f;
      for (int i = 0; i < D_lo; i++) {
        float v = rng_n(rloc); wb[i] = v; n2 += v * v;
        mb[i] = 0; wt[i] = 0; mt[i] = 0; ef[i] = 0; es[i] = 0;
      }
      float inv = 1.0f / sqrtf(n2 + 1e-8f);
      for (int i = 0; i < D_lo; i++) wb[i] *= inv;
    }
  }
  if (tx < S.dims[L - 1]) { W.W_val[tx] = 0; W.M_val[tx] = 0; }
  S.rng_s[tx] = seed ^ (0x517cc1b727220a95ULL * (uint64_t)(tx + 1));
  __syncthreads();
}

__device__ static void project_topdown_coop(SharedBrainV8 &S, const WPtrsV8 &W, bool use_prev, bool to_pred) {
  int tx = threadIdx.x, L = S.n_layers;
  for (int l = 0; l + 1 < L; l++) {
    int D_lo = S.dims[l], D_hi = S.dims[l + 1], NB_hi = S.n_blocks[l + 1];
    if (tx < D_lo) {
      float acc = 0.0f;
      const Real *hs = use_prev ? S.h_prev[l + 1] : S.h[l + 1];
      const uint8_t *ac = use_prev ? S.act_prev[l + 1] : S.act[l + 1];
      int B = S.blk_size;
      for (int b = 0; b < NB_hi; b++) {
        if (!ac[b]) continue;
        int k0 = b * B, k1 = (k0 + B < D_hi) ? (k0 + B) : D_hi;
        for (int k = k0; k < k1; k++) {
          float hk = hs[k]; if (hk > 0.0f) acc += hk * W.W_td[l][k * D_lo + tx];
        }
      }
      if (to_pred) S.x_pred[l][tx] = acc; else S.x_hat[l][tx] = acc;
    }
  }
  if (tx < S.dims[L - 1]) { if (to_pred) S.x_pred[L - 1][tx] = 0; else S.x_hat[L - 1][tx] = 0; }
  __syncthreads();
}

__device__ static void compute_residuals_coop(SharedBrainV8 &S) {
  int tx = threadIdx.x, L = S.n_layers;
  for (int l = 0; l + 1 < L; l++) {
    int D_lo = S.dims[l]; float d2 = 0.0f, s2 = 0.0f;
    if (tx < D_lo) {
      float m_i = (l == 0) ? S.m0[tx] : 1.0f;
      float src = (l == 0) ? S.x0[tx] : S.h[l][tx];
      float di = m_i * (src - S.x_pred[l][tx]);
      S.err_pred[l][tx] = di; d2 = di * di; s2 = m_i * src * src;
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
  if (tx == 0) S.layer_res[L - 1] = S.layer_res[L - 2];
  __syncthreads();
}

__device__ static void step_stream_coop(SharedBrainV8 &S, WPtrsV8 &W, bool learn) {
  int tx = threadIdx.x, L = S.n_layers, D0 = S.dims[0];
  for (int l = 1; l < L; l++) {
    if (tx < S.dims[l]) S.h_prev[l][tx] = S.h[l][tx];
    if (tx < S.n_blocks[l]) S.act_prev[l][tx] = S.act[l][tx];
  }
  if (tx < D0) S.bu[0][tx] = S.m0[tx] * S.x0[tx];
  if (tx == 0) S.v_hat_prev = S.v_hat;
  __syncthreads();

  project_topdown_coop(S, W, true, true);

  float free_factor = 1.0f - S.g_motor;
  float td2_loc = 0.0f, tn2_loc = 0.0f, lgt_loc = 0.0f;
  for (int l = 1; l < L; l++) {
    int D_lo = S.dims[l - 1], D = S.dims[l], NB = S.n_blocks[l], B = S.blk_size;
    const Real *src_lo = (l == 1) ? S.bu[0] : S.h[l - 1];
    float c_depth = (L > 2) ? (float(l - 1) / float(L - 2)) : 0.5f;
    float rl_prev = S.layer_res[l - 1];

    float raw_bu = 0.0f;
    if (tx < D) {
      const Real *wk = W.W_bu[l - 1] + tx * D_lo;
      for (int i = 0; i < D_lo; i++) raw_bu += wk[i] * src_lo[i];
      S.bu[l][tx] = raw_bu;
    }
    S.red1[tx] = (tx < D) ? (raw_bu * raw_bu) : 0.0f;
    __syncthreads();
    float bu_n2 = 0.0f; for (int k = 0; k < D; k++) bu_n2 += S.red1[k];
    float inv_bu_rms = 1.0f / sqrtf(bu_n2 / float(D) + 1e-4f);

    if (tx < D) {
      float buk = raw_bu * inv_bu_rms; S.bu[l][tx] = buk;
      float tdk = (l + 1 < L) ? S.x_pred[l][tx] : 0.0f;
      float c_time = (D > 1) ? (float(tx) / float(D - 1)) : 0.5f;
      Real lk, drv, rth, fth, namp, edf, eds, lgt;
      S.dna.eval_neuron(S.u[l][tx], buk, tdk, S.rate[l][tx], S.h_prev[l][tx], rl_prev,
                        S.v_hat_prev, c_depth, c_time, lk, drv, rth, fth, namp, edf, eds, lgt);
      float eps = free_factor * namp * rng_n(S.rng_s[tx]);
      float un = sd8_clamp((1.0f - lk) * S.u[l][tx] + drv + eps, -5.0f, 5.0f);
      S.u_next[l][tx] = un; S.rel_th[l][tx] = rth; S.flr_th[l][tx] = fth;
      S.leak[l][tx] = lk; S.edec_f[l][tx] = edf; S.edec_s[l][tx] = eds;
      if (l == L - 1) lgt_loc = lgt;
    }
    __syncthreads();

    if (tx < NB) {
      int b = tx, k0 = b * B, k1 = (k0 + B < D) ? (k0 + B) : D;
      float pn2 = 0.0f;
      for (int j = k0; j < k1; j++) { float un = S.u_next[l][j]; if (un > 0.0f) pn2 += un * un; }
      S.red0[b] = sqrtf(pn2 / float(k1 - k0));
    }
    __syncthreads();

    if (tx < D) {
      int b = tx / B, k0 = b * B, k1 = (k0 + B < D) ? (k0 + B) : D;
      float s_max = 0.0f; for (int j = 0; j < NB; j++) if (S.red0[j] > s_max) s_max = S.red0[j];
      float rth_s = 0.0f, fth_s = 0.0f;
      for (int j = k0; j < k1; j++) { rth_s += S.rel_th[l][j]; fth_s += S.flr_th[l][j]; }
      float inv_c = 1.0f / float(k1 - k0);
      float g_b = S.red0[b] - (rth_s * inv_c * s_max + fth_s * inv_c);
      float un = S.u_next[l][tx];
      S.td[l][tx] = (g_b > 0.0f && un > 0.0f) ? (g_b * un) : 0.0f;
    }
    __syncthreads();

    if (tx < D) {
      int b = tx / B, k0 = b * B, k1 = (k0 + B < D) ? (k0 + B) : D;
      float bh2 = 0.0f; for (int j = k0; j < k1; j++) bh2 += S.td[l][j] * S.td[l][j];
      float inv_n = (bh2 > 0.0f) ? (1.0f / (0.25f + sqrtf(bh2 + 1e-8f))) : 0.0f;
      float hn = S.td[l][tx] * inv_n;
      if (l == L - 1) { float dh = hn - S.h[l][tx]; td2_loc = dh * dh; tn2_loc = hn * hn; }
      S.u[l][tx] = S.u_next[l][tx]; S.h[l][tx] = hn;
      float ra = 0.10f * S.leak[l][tx];
      S.rate[l][tx] = (1.0f - ra) * S.rate[l][tx] + ra * hn;
      if (tx == k0) S.act[l][b] = (bh2 > 0.0f) ? 1 : 0;
    }
    __syncthreads();
    if (tx == 0) {
      for (int b = 0; b < NB; b++) { if (S.act[l][b]) S.act_blk_sum++; S.tot_blk_sum++; }
    }
  }

  project_topdown_coop(S, W, false, false);
  compute_residuals_coop(S);
  if (tx == 0) {
    S.last_r0 = S.layer_res[0];
    float vh = 0.0f; int top = L - 1;
    for (int k = 0; k < S.dims[top]; k++) if (S.h[top][k] > 0.0f) vh += W.W_val[k] * S.h[top][k];
    S.v_hat = sd8_clamp(vh, -4.0f, 4.0f);
  }
  __syncthreads();

  if (learn) {
    int B = S.blk_size;
    for (int l = 0; l + 1 < L; l++) {
      int D_lo = S.dims[l], D_hi = S.dims[l + 1];
      float rl = S.layer_res[l];
      float hpk_v = (tx < D_hi && S.act_prev[l + 1][tx / B]) ? S.h_prev[l + 1][tx] : 0.0f;
      float hk_v  = (tx < D_hi && S.act[l + 1][tx / B])      ? S.h[l + 1][tx]      : 0.0f;
      S.red0[tx] = hpk_v * hpk_v; S.red1[tx] = hk_v * hk_v;
      __syncthreads();
      float hp_n2 = 0.0f, h_n2 = 0.0f, ep_n2 = 0.0f;
      for (int k = 0; k < D_hi; k++) { hp_n2 += S.red0[k]; h_n2 += S.red1[k]; }
      for (int i = 0; i < D_lo; i++) ep_n2 += S.err_pred[l][i] * S.err_pred[l][i];
      float td_step = 0.50f / (1.0f + sqrtf(hp_n2 + 1e-4f));
      float bu_step = 0.50f / (1.0f + sqrtf(h_n2  + 1e-4f));
      float inv_ep  = 1.0f / sqrtf(ep_n2 + 1e-2f);
      if (tx < D_hi) {
        int b = tx / B;
        const Real *ef = W.E_f[l] + tx * D_lo, *es = W.E_s[l] + tx * D_lo;
        if (S.act_prev[l + 1][b]) {
          S.used[l + 1][b] = 1;
          float hpk = S.h_prev[l + 1][tx];
          if (hpk > 0.0f) {
            Real *wt = W.W_td[l] + tx * D_lo, *mt = W.M_td[l] + tx * D_lo;
            for (int i = 0; i < D_lo; i++) {
              Real dw, dm;
              S.dna.eval_synapse(hpk, S.err_pred[l][i], S.x_pred[l][i], wt[i], mt[i], rl, 0.0f, ef[i], es[i], dw, dm);
              wt[i] = sd8_clamp(wt[i] + td_step * dw, -3.5f, 3.5f);
              mt[i] = sd8_clamp(mt[i] + 0.15f * dm, 0.0f, 0.96f);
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
              S.dna.eval_synapse(hk, S.err_pred[l][i] * inv_ep, S.x_pred[l][i] * inv_ep, wb[i], mb[i], rl, 0.0f, ef[i], es[i], dw, dm);
              wb[i] = sd8_clamp(wb[i] + bu_step * dw, -3.5f, 3.5f);
              mb[i] = sd8_clamp(mb[i] + 0.15f * dm, 0.0f, 0.96f);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  // Identical symmetric EMA eligibility trace update
  for (int l = 0; l + 1 < L; l++) {
    int D_lo = S.dims[l], D_hi = S.dims[l + 1];
    const Real *src_lo = (l == 0) ? S.bu[0] : S.h[l];
    if (tx < D_hi) {
      float hk = S.h[l + 1][tx], df = S.edec_f[l + 1][tx], ds = S.edec_s[l + 1][tx];
      Real *ef = W.E_f[l] + tx * D_lo, *es = W.E_s[l] + tx * D_lo;
      for (int i = 0; i < D_lo; i++) {
        float co = hk * src_lo[i];
        ef[i] = sd8_clamp(df * ef[i] + (1.0f - df) * co, -2.0f, 2.0f);
        es[i] = sd8_clamp(ds * es[i] + (1.0f - ds) * co, -2.0f, 2.0f);
      }
    }
    __syncthreads();
  }

  S.red0[tx] = td2_loc; S.red1[tx] = tn2_loc; S.red2[tx] = lgt_loc;
  __syncthreads();
  if (tx == 0) {
    int D_top = S.dims[L - 1];
#if SD8_PURE_2CELL
    float ls = 0.0f; for (int k = 0; k < D_top; k++) ls += S.red2[k];
    S.g_motor = sd8_relu_tanh(ls / float(D_top));
#else
    float td2 = 0.0f, tn2 = 0.0f, x0h2 = 0.0f;
    for (int k = 0; k < D_top; k++) { td2 += S.red0[k]; tn2 += S.red1[k]; }
    for (int i = 0; i < D0; i++) x0h2 += S.x_hat[0][i] * S.x_hat[0][i];
    S.g_motor = S.dna.eval_gate(S.last_r0, sqrtf(x0h2 / float(D0) + 1e-8f),
                                sqrtf(tn2 / float(D_top) + 1e-8f), sqrtf(td2 / (tn2 + 1e-6f)), S.v_hat);
#endif
  }
  __syncthreads();
  if (tx < D0) S.xout[tx] = S.g_motor * S.x_hat[0][tx];
  __syncthreads();
}

__global__ void eval_v8_gate1_coop_kernel(
    const float *d_pop, Real *d_weights, float *d_fit, float *d_met,
    int N_POP, int N_WORLDS, uint64_t gen_seed) {
  __shared__ SharedBrainV8 S;
  int bid = blockIdx.x;
  if (bid >= N_POP * N_WORLDS) return;
  int tx = threadIdx.x, gi = bid / N_WORLDS, wi = bid % N_WORLDS;
  bool deep_L4 = (wi == 1), wide_B16 = ((wi & 2) != 0);
  if (tx == 0) S.dna.decode(d_pop + (size_t)gi * SD8_DNA_FLOATS);
  __syncthreads();

  const int dims3[3] = {G1_D0, 64, 64}, dims4[4] = {G1_D0, 64, 64, 48}, dims3w[3] = {G1_D0, 128, 128};
  const int *dims = wide_B16 ? dims3w : (deep_L4 ? dims4 : dims3);
  const int L = deep_L4 ? 4 : 3, blk_sz = wide_B16 ? 16 : 8, D_top = dims[L - 1];
  Real *w_base = d_weights + (size_t)bid * STRIDE_W;
  WPtrsV8 W;
  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  uint64_t trng = wseed;

  auto present = [&](const Real *pA, const Real *pB, const Real *pC, int nt, bool lrn) {
    if (tx < G1_D0) {
      float v = 1e-3f * rng_n(S.rng_s[tx]), m = 0.0f;
      if (pA && tx < G1_DA)                               { v += pA[tx];                 m = 1.0f; }
      else if (pB && tx >= G1_DA && tx < G1_DA + G1_DB)   { v += pB[tx - G1_DA];         m = 1.0f; }
      else if (pC && tx >= G1_DA + G1_DB)                 { v += pC[tx - G1_DA - G1_DB]; m = 1.0f; }
      S.x0[tx] = v; S.m0[tx] = m;
    }
    __syncthreads();
    for (int t = 0; t < nt; t++) step_stream_coop(S, W, lrn);
  };
  auto flush_gap = [&](int nt) {
    if (tx < G1_D0) { S.x0[tx] = 0; S.m0[tx] = 1.0f; }
    __syncthreads();
    for (int t = 0; t < nt; t++) step_stream_coop(S, W, false);
  };
  auto silence_gap = [&](int nt) {
    if (tx < G1_D0) { S.x0[tx] = 0; S.m0[tx] = 0.0f; }
    __syncthreads();
    for (int t = 0; t < nt; t++) step_stream_coop(S, W, false);
  };

  init_brain_coop(S, W, w_base, dims, L, blk_sz, wseed ^ 0x1111ULL);
  float scaleA = ((wi & 2) != 0) ? 8.0f : 5.5f, corrB = ((wi & 1) != 0) ? 0.68f : 0.56f, corr_wm = ((wi & 1) != 0) ? 0.0f : 0.35f;
  if (tx == 0) {
    make_corr_single<12, G1_DA>(trng, S.bA, scaleA, 0.0f);
    make_corr_single<8,  G1_DB>(trng, S.bB, 1.0f, corrB);
    for (int i = 0; i < G1_DB; i++) S.bB[1][i] = -S.bB[1][i];
    make_corr_single<6,  G1_DC>(trng, S.bC, 1.2f, 0.0f);
  }
  __syncthreads();

  const int ord6[5][6] = {{0,1,2,3,4,5},{5,3,1,4,2,0},{2,5,0,3,1,4},{4,0,2,5,3,1},{1,4,5,0,3,2}};
  const int ord4_a[6][4] = {{0,1,2,3},{2,0,3,1},{3,2,1,0},{1,3,0,2},{0,2,1,3},{3,1,2,0}};
  for (int ep = 0; ep < 5; ep++) for (int i = 0; i < 6; i++) present(S.bA[ord6[ep][i]], nullptr, nullptr, 3, true);
  for (int ep = 0; ep < 8; ep++) for (int i = 0; i < 4; i++) present(nullptr, S.bB[ord4_a[ep % 6][i]], S.bC[ord4_a[ep % 6][i]], 3, true);
  for (int ep = 0; ep < 8; ep++) for (int i = 0; i < 4; i++) present(S.bA[ord4_a[ep % 6][i]], S.bB[ord4_a[ep % 6][i]], nullptr, 3, true);

  for (int c = 0; c < 6; c++) {
    flush_gap(2); present(S.bA[c], nullptr, nullptr, 4, false);
    if (tx < D_top) S.prot[c][tx] = S.h[L - 1][tx];
    __syncthreads();
  }
  float vis_acc = 0.0f, ss_r = 0.0f, ss_t = 1e-6f;
  for (int c = 0; c < 6; c++) {
    flush_gap(2);
    if (tx < G1_D0) { S.x0[tx] = 0; S.m0[tx] = 0; }
    if (tx < 21) { S.x0[tx] = S.bA[c][tx]; S.m0[tx] = 1.0f; }
    __syncthreads();
    for (int t = 0; t < 4; t++) step_stream_coop(S, W, false);
    if (tx == 0) {
      float hn2 = 0.0f; for (int i = 0; i < D_top; i++) hn2 += S.h[L - 1][i] * S.h[L - 1][i];
      int best = 0; float bc = -1e9f;
      for (int k = 0; k < 6; k++) { float cs = cos_sim_s(S.h[L - 1], S.prot[k], D_top); if (cs > bc) { bc = cs; best = k; } }
      if (hn2 > 1e-4f && best == c) vis_acc += 1.0f / 6.0f;
      for (int i = 21; i < G1_DA; i++) { float d = S.bA[c][i] - S.x_hat[0][i]; ss_r += d * d; ss_t += S.bA[c][i] * S.bA[c][i]; }
    }
    __syncthreads();
  }
  float occ_r2 = float(sd8_clamp(1.0f - ss_r / ss_t, -0.5f, 1.0f));

  const int C_OFF = G1_DA + G1_DB;
  auto match_C = [&](int c) -> bool {
    float n2 = 0.0f; for (int i = 0; i < G1_DC; i++) n2 += S.xout[C_OFF + i] * S.xout[C_OFF + i];
    if (n2 < 0.01f) return false;
    int best = 0; float bc = -1e9f;
    for (int k = 0; k < 4; k++) { float cs = cos_sim_s(S.xout + C_OFF, S.bC[k], G1_DC); if (cs > bc) { bc = cs; best = k; } }
    return best == c && bc > 0.35f;
  };
  float cm_acc = 0.0f, rd_acc = 0.0f, ood_acc = 0.0f;
  for (int c = 0; c < 4; c++) {
    flush_gap(2); present(nullptr, S.bB[c], nullptr, 5, false);
    if (tx == 0 && match_C(c)) cm_acc += 0.25f;
    flush_gap(2); present(S.bA[c], nullptr, nullptr, 8, false);
    if (tx == 0 && match_C(c)) rd_acc += 0.25f;
  }
  for (int c = 5; c < 8; c++) {
    flush_gap(2); present(nullptr, S.bB[c], nullptr, 5, false);
    if (tx == 0) {
      float n2 = 0.0f; for (int i = 0; i < G1_DC; i++) n2 += S.xout[C_OFF + i] * S.xout[C_OFF + i];
      if (n2 == 0.0f) ood_acc += 1.0f / 3.0f;
    }
  }
  for (int ep = 0; ep < 5; ep++) for (int i = 0; i < 6; i++) present(S.bA[6 + ord6[ep][i]], nullptr, nullptr, 3, true);
  float ret_cm = 0.0f, ret_rd = 0.0f;
  for (int c = 0; c < 4; c++) {
    flush_gap(2); present(nullptr, S.bB[c], nullptr, 5, false);
    if (tx == 0 && match_C(c)) ret_cm += 0.25f;
    flush_gap(2); present(S.bA[c], nullptr, nullptr, 8, false);
    if (tx == 0 && match_C(c)) ret_rd += 0.25f;
  }
  float ret_old = 0.5f * ret_cm + 0.5f * ret_rd;
  float used_frac = 0.0f, act_frac = 0.0f;
  if (tx == 0) {
    int ub = 0, tb = 0;
    for (int l = 1; l < L; l++) { tb += S.n_blocks[l]; for (int b = 0; b < S.n_blocks[l]; b++) if (S.used[l][b]) ub++; }
    used_frac = float(ub) / float(tb > 0 ? tb : 1);
    act_frac  = S.tot_blk_sum > 0 ? float(S.act_blk_sum) / float(S.tot_blk_sum) : 0.0f;
  }

  init_brain_coop(S, W, w_base, dims, L, blk_sz, wseed ^ 0x2222ULL);
  if (tx == 0) make_corr_single<4, G1_DA>(trng, S.seq, scaleA, 0.0f);
  __syncthreads();
  for (int cyc = 0; cyc < 14; cyc++) for (int s = 0; s < 4; s++) present(S.seq[s], nullptr, nullptr, 1, true);
  for (int s = 0; s < 4; s++) present(S.seq[s], nullptr, nullptr, 1, false);
  float seq_acc = 0.0f, sq_r = 0.0f, sq_t = 1e-6f;
  for (int cyc = 0; cyc < 2; cyc++) {
    for (int s = 0; s < 4; s++) {
      present(S.seq[s], nullptr, nullptr, 1, false);
      if (tx == 0) {
        float xn2 = 0.0f; for (int i = 0; i < G1_DA; i++) xn2 += S.x_hat[0][i] * S.x_hat[0][i];
        int nxt = (s + 1) % 4, best = 0; float bc = -1e9f;
        for (int k = 0; k < 4; k++) { float cs = cos_sim_s(S.x_hat[0], S.seq[k], G1_DA); if (cs > bc) { bc = cs; best = k; } }
        if (xn2 > 1e-4f && best == nxt) seq_acc += 0.125f;
        for (int i = 0; i < G1_DA; i++) { float d = S.seq[nxt][i] - S.x_hat[0][i]; sq_r += d * d; sq_t += S.seq[nxt][i] * S.seq[nxt][i]; }
      }
      __syncthreads();
    }
  }
  float seq_r2 = float(sd8_clamp(1.0f - sq_r / sq_t, -0.5f, 1.0f));

  init_brain_coop(S, W, w_base, dims, L, blk_sz, wseed ^ 0x3333ULL);
  if (tx == 0) make_corr_single<4, G1_DA>(trng, S.wm_c, scaleA, corr_wm);
  __syncthreads();
  const int ord4[6][4] = {{0,1,2,3},{2,0,3,1},{3,2,1,0},{1,3,0,2},{0,2,1,3},{3,1,2,0}};
  for (int ep = 0; ep < 6; ep++) for (int i = 0; i < 4; i++) present(S.wm_c[ord4[ep][i]], nullptr, nullptr, 3, true);
  for (int c = 0; c < 4; c++) {
    flush_gap(6); present(S.wm_c[c], nullptr, nullptr, 4, false);
    if (tx < D_top) S.prot[c][tx] = S.h[L - 1][tx];
    __syncthreads();
  }
  float wm_sil = 0.0f, wm_dist = 0.0f;
  int sil_s = ((wi & 1) != 0) ? 32 : 20, sil_d = ((wi & 1) != 0) ? 14 : 10;
  for (int cue = 0; cue < 4; cue++) {
    flush_gap(6); present(S.wm_c[cue], nullptr, nullptr, 4, false); silence_gap(sil_s);
    if (tx == 0) {
      float n2 = 0.0f; for (int i = 0; i < G1_DA; i++) n2 += S.x_hat[0][i] * S.x_hat[0][i];
      int best = 0; float bc = -1e9f;
      for (int k = 0; k < 4; k++) { float cs = cos_sim_s(S.x_hat[0], S.wm_c[k], G1_DA); if (cs > bc) { bc = cs; best = k; } }
      if (n2 > 0.04f && best == cue && bc > 0.30f) wm_sil += 0.25f;
    }
    __syncthreads();
    int dist = (cue + 1 + (int)(wseed % 3)) % 4;
    flush_gap(6); present(S.wm_c[cue], nullptr, nullptr, 4, false); silence_gap(sil_d);
    present(S.wm_c[dist], nullptr, nullptr, 2, false); silence_gap(sil_d);
    if (tx == 0) {
      float hn2 = 0.0f; for (int i = 0; i < D_top; i++) hn2 += S.h[L - 1][i] * S.h[L - 1][i];
      int best = 0; float bc = -1e9f;
      for (int k = 0; k < 4; k++) { float cs = cos_sim_s(S.h[L - 1], S.prot[k], D_top); if (cs > bc) { bc = cs; best = k; } }
      if (hn2 > 1e-4f && best == cue) wm_dist += 0.25f;
    }
    __syncthreads();
  }

  if (tx == 0) {
    // Selective OOD survival: a silent corpse (cm=rd=0) cannot earn free OOD credit!
    float ood_sel = ood_acc * (0.5f * (cm_acc + rd_acc));
    float fit = 4.0f * vis_acc + 2.0f * occ_r2
              + 6.0f * cm_acc  + 6.0f * rd_acc  + 8.0f * ood_sel
              + 4.0f * ret_cm  + 6.0f * ret_rd
              + 4.0f * seq_acc + 2.0f * seq_r2
              + 6.0f * wm_sil  + 8.0f * wm_dist
              - 5.0f * act_frac;
    d_fit[bid] = fit;
    float *m = d_met + (size_t)bid * 11;
    m[0] = vis_acc; m[1] = occ_r2; m[2] = cm_acc; m[3] = rd_acc; m[4] = ood_acc;
    m[5] = ret_old; m[6] = seq_acc; m[7] = wm_sil; m[8] = wm_dist; m[9] = used_frac; m[10] = act_frac;
  }
}

extern "C" {
static float *g_dp = nullptr, *g_df = nullptr, *g_dm = nullptr;
static Real *g_dw = nullptr;
static int g_cap = 0;

void v8_gate1_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
                       int n_pop, int n_worlds, uint64_t gen_seed) {
  int total = n_pop * n_worlds;
  if (total > g_cap) {
    if (g_dp) cudaFree(g_dp); if (g_dw) cudaFree(g_dw);
    if (g_df) cudaFree(g_df); if (g_dm) cudaFree(g_dm);
    cudaMalloc(&g_dp, (size_t)n_pop * SD8_DNA_FLOATS * sizeof(float));
    cudaMalloc(&g_dw, (size_t)total * STRIDE_W * sizeof(Real));
    cudaMalloc(&g_df, (size_t)total * sizeof(float));
    cudaMalloc(&g_dm, (size_t)total * 11 * sizeof(float));
    g_cap = total;
  }
  cudaMemcpy(g_dp, h_pop, (size_t)n_pop * SD8_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  eval_v8_gate1_coop_kernel<<<total, MAX_D>>>(g_dp, g_dw, g_df, g_dm, n_pop, n_worlds, gen_seed);
  cudaError_t cerr = cudaDeviceSynchronize();
  if (cerr != cudaSuccess) {
    printf("[CUDA FATAL] %s\n", cudaGetErrorString(cerr));
    std::abort();
  }
  cudaMemcpy(h_fit, g_df, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_dm, (size_t)total * 11 * sizeof(float), cudaMemcpyDeviceToHost);
}
}
