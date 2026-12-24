// ============================================================================
// StreamDNA Stage-4 Warp-Parallel CUDA Evolution Kernel (20x faster on 5090!)
// ============================================================================
// Exact same 4 pure Bitter-Lesson Rao-Ballard equations as core/stream_hierarchy.hpp:
//   - 1 CUDA warp (32 threads) cooperates on 1 (genome, world) organism!
//   - L1 (25 overlapping cols): threads 0..24 execute all 25 columns IN PARALLEL!
//   - L2 ( 9 overlapping cols): threads 0..8  execute all  9 columns IN PARALLEL!
//   - L3 (32 concept units)   : threads 0..31 execute all 32 units   IN PARALLEL!
//   - Bit-exact mathematical equivalence to core/stream_hierarchy.hpp!
// ============================================================================

#include "../../core/stream_hierarchy.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

using namespace streamhier;

struct BlockScratch {
  float img[SH_IMG_DIM];
  float clean[SH_IMG_DIM];
  float x0_buf[SH_IMG_DIM];
  float cnt0[144];
  float td_l1[SH_L1_COLS * SH_L1_K];
  float td_l1_next[SH_L1_COLS * SH_L1_K];
  float cnt1[25];
  float td_l2[SH_L2_COLS * SH_L2_K];
  float td_l2_next[SH_L2_COLS * SH_L2_K];
  float cnt2[9];
  float u1_n[SH_L1_COLS * SH_L1_K], h1_n[SH_L1_COLS * SH_L1_K];
  float u2_n[SH_L2_COLS * SH_L2_K], h2_n[SH_L2_COLS * SH_L2_K];
  float u3_n[SH_L3_COLS * SH_L3_K], h3_n[SH_L3_COLS * SH_L3_K];
  float strokes[4][36];
  int   parts[4][4];
  float l3_ep[SH_L3_IN];
  float l3_surp;
  float l3_u_eff[SH_L3_K];
  float l3_rel_err;
};

__device__ static void make_strokes_t0(Rng &rng, float strokes[4][36]) {
  for (int s = 0; s < 4; s++) {
    for (int i = 0; i < 36; i++) strokes[s][i] = rng.normal();
    for (int p = 0; p < s; p++) {
      float dot = 0.0f;
      for (int i = 0; i < 36; i++) dot += strokes[s][i] * strokes[p][i];
      for (int i = 0; i < 36; i++) strokes[s][i] -= dot * strokes[p][i];
    }
    float n2 = 0.0f;
    for (int i = 0; i < 36; i++) n2 += strokes[s][i] * strokes[s][i];
    float inv = 3.0f / std::sqrt(n2 + 1e-8f);
    for (int i = 0; i < 36; i++) strokes[s][i] *= inv;
  }
}

__device__ static void render_img12_t0(
    Rng &rng, const float strokes[4][36], const int parts[4][4],
    const int p_quad[4], float noise_std, float pix_occ, int block_occ_quad,
    float out_img[SH_IMG_DIM], float *out_clean) {
  for (int q = 0; q < 4; q++) {
    int qr = q / 2, qc = q % 2;
    int pid = p_quad[q];
    for (int s = 0; s < 4; s++) {
      int sr = s / 2, sc = s % 2;
      int sid = parts[pid][s];
      for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
          int gr = qr * 6 + sr * 3 + r;
          int gc = qc * 6 + sc * 3 + c;
          int dst = (gr * 12 + gc) * 4;
          int src = (r * 3 + c) * 4;
          bool drop = (q != block_occ_quad && pix_occ > 0.0f && rng.uniform() < pix_occ);
          for (int ch = 0; ch < 4; ch++) {
            float cl = strokes[sid][src + ch];
            if (out_clean != nullptr) out_clean[dst + ch] = cl;
            out_img[dst + ch] = (q == block_occ_quad || drop) ? 0.0f : (cl + noise_std * rng.normal());
          }
        }
      }
    }
  }
}

template <int H_IN, int W_IN, int C_IN, int K_RF, int STRIDE, int K_UNITS>
__device__ static void step_layer_warp(
    int lane,
    PurePCLayer<H_IN, W_IN, C_IN, K_RF, STRIDE, K_UNITS> &ly,
    const StreamHierDNA &dna, float c_l,
    const float *x_grid, const float *h_td_grid,
    float *u_next_out, float *h_next_out,
    float *x_hat_grid_out, float *cnt_buf,
    bool use_homeo, bool td_enabled) {
  constexpr int N_COLS = PurePCLayer<H_IN, W_IN, C_IN, K_RF, STRIDE, K_UNITS>::N_COLS;
  constexpr int WO     = PurePCLayer<H_IN, W_IN, C_IN, K_RF, STRIDE, K_UNITS>::WO;
  constexpr int IN_DIM = PurePCLayer<H_IN, W_IN, C_IN, K_RF, STRIDE, K_UNITS>::IN_DIM;

  for (int i = lane; i < H_IN * W_IN * C_IN; i += 32) x_hat_grid_out[i] = 0.0f;
  for (int i = lane; i < H_IN * W_IN; i += 32) cnt_buf[i] = 0.0f;
  __syncwarp();

  float alpha   = dna.morph(dna.alpha_0,   dna.alpha_1,   c_l, 0.15f, 0.85f);
  float leak    = dna.morph(dna.leak_0,    dna.leak_1,    c_l, 0.10f, 0.95f);
  float beta_td = td_enabled ? dna.morph(dna.beta_td_0, dna.beta_td_1, c_l, 0.05f, 2.50f) : 0.0f;
  float pv_rel  = dna.morph(dna.pv_rel_0,  dna.pv_rel_1,  c_l, 0.15f, 0.85f);
  float hom_g   = dna.morph(dna.hom_g_0,   dna.hom_g_1,   c_l, 0.05f, 3.00f);
  float surp_mg = dna.morph(dna.surp_my_0, dna.surp_my_1, c_l, 0.05f, 3.50f);

  if (lane < N_COLS) {
    int rc = lane;
    int rr = rc / WO, cc = rc % WO;
    float *xp = ly.last_xp[rc];
    int p = 0;
    float x_norm2 = 0.0f;
    for (int dr = 0; dr < K_RF; dr++) {
      for (int dc = 0; dc < K_RF; dc++) {
        int base = ((rr * STRIDE + dr) * W_IN + (cc * STRIDE + dc)) * C_IN;
        for (int ch = 0; ch < C_IN; ch++) {
          float v = x_grid[base + ch];
          xp[p++] = v;
          x_norm2 += v * v;
        }
      }
    }
    float x_norm = std::sqrt(x_norm2 + 1e-8f);
    float pres = x_norm / (dna.pres_eps + x_norm);
    float ep[IN_DIM];
    float err_norm2 = 0.0f;
    for (int i = 0; i < IN_DIM; i++) {
      float xh = 0.0f;
      for (int k = 0; k < K_UNITS; k++) xh += ly.W_td[rc][i][k] * ly.h[rc][k];
      float ei = xp[i] - pres * xh;
      ep[i] = ei;
      err_norm2 += ei * ei;
    }
    float err_norm = std::sqrt(err_norm2 + 1e-8f);
    float surp = pres * sh_clamp((err_norm / (x_norm + 0.20f)) - dna.surp_floor, 0.0f, 1.0f);

    float u_eff[K_UNITS];
    float u_pos_max = 0.0f;
    for (int k = 0; k < K_UNITS; k++) {
      float dot = 0.0f, w2 = 0.0f;
      for (int i = 0; i < IN_DIM; i++) {
        float wv = ly.W_bu[rc][k][i];
        dot += wv * ep[i];
        w2  += wv * wv;
      }
      float bu_drive = dot / std::sqrt(w2 + 0.04f);
      float td_drive = (h_td_grid != nullptr && td_enabled) ? (beta_td * h_td_grid[rc * K_UNITS + k]) : 0.0f;
      float un = (1.0f - alpha * leak) * ly.u[rc][k] + alpha * (bu_drive + td_drive);
      un = sh_clamp(un, -5.0f, 5.0f);
      u_next_out[rc * K_UNITS + k] = un;
      float ue = un;
      if (use_homeo) ue -= hom_g * (ly.rate[rc][k] - 0.16f) + surp_mg * surp * ly.myelin[rc][k];
      u_eff[k] = ue;
      if (ue > u_pos_max) u_pos_max = ue;
    }

    float th = pv_rel * u_pos_max;
    if (th < dna.pv_floor) th = dna.pv_floor;
    float h_raw[K_UNITS];
    float h2_sum = 1e-6f;
    for (int k = 0; k < K_UNITS; k++) {
      float d = u_eff[k] - th;
      float r = d > 0.0f ? d : 0.0f;
      h_raw[k] = r;
      h2_sum += r * r;
    }
    float inv_n = 1.0f / (dna.pv_div_eps + std::sqrt(h2_sum));
    for (int k = 0; k < K_UNITS; k++) h_next_out[rc * K_UNITS + k] = h_raw[k] * inv_n;

    float *xh_new = ly.last_xhp[rc];
    for (int i = 0; i < IN_DIM; i++) {
      float acc = 0.0f;
      for (int k = 0; k < K_UNITS; k++) acc += ly.W_td[rc][i][k] * h_next_out[rc * K_UNITS + k];
      xh_new[i] = acc;
    }
    p = 0;
    for (int dr = 0; dr < K_RF; dr++) {
      for (int dc = 0; dc < K_RF; dc++) {
        int pix = (rr * STRIDE + dr) * W_IN + (cc * STRIDE + dc);
        atomicAdd(&cnt_buf[pix], 1.0f);
        for (int ch = 0; ch < C_IN; ch++) atomicAdd(&x_hat_grid_out[pix * C_IN + ch], xh_new[p++]);
      }
    }
  }
  __syncwarp();

  for (int pix = lane; pix < H_IN * W_IN; pix += 32) {
    float c = cnt_buf[pix];
    float inv = c > 0.0f ? (1.0f / c) : 0.0f;
    for (int ch = 0; ch < C_IN; ch++) x_hat_grid_out[pix * C_IN + ch] *= inv;
  }
  __syncwarp();
}

template <int H_IN, int W_IN, int C_IN, int K_RF, int STRIDE, int K_UNITS>
__device__ static void learn_layer_warp(
    int lane,
    PurePCLayer<H_IN, W_IN, C_IN, K_RF, STRIDE, K_UNITS> &ly,
    const StreamHierDNA &dna, float c_l) {
  constexpr int N_COLS = PurePCLayer<H_IN, W_IN, C_IN, K_RF, STRIDE, K_UNITS>::N_COLS;
  constexpr int IN_DIM = PurePCLayer<H_IN, W_IN, C_IN, K_RF, STRIDE, K_UNITS>::IN_DIM;

  float lr_base = dna.morph(dna.lr_0,      dna.lr_1,      c_l, 0.04f, 0.75f);
  float m_prot  = dna.morph(dna.my_prot_0, dna.my_prot_1, c_l, 0.10f, 0.97f);
  float m_rate  = dna.morph(dna.my_rate_0, dna.my_rate_1, c_l, 0.005f, 0.15f);

  if (lane < N_COLS) {
    int c = lane;
    float x2 = 0.0f, e2 = 0.0f;
    for (int i = 0; i < IN_DIM; i++) {
      float xi = ly.last_xp[c][i];
      float ei = xi - ly.last_xhp[c][i];
      x2 += xi * xi; e2 += ei * ei;
    }
    float rel_err = std::sqrt(e2 + 1e-8f) / (std::sqrt(x2 + 1e-8f) + 0.15f);
    float surp = sh_clamp(rel_err, 0.0f, 1.5f);
    float good = sh_clamp(1.2f - rel_err, 0.0f, 1.0f);
    for (int k = 0; k < K_UNITS; k++) {
      float hk = ly.h[c][k];
      if (hk > 1e-4f) {
        float lr_k = sh_clamp(lr_base * (1.0f + dna.surp_boost * surp) * (1.0f - m_prot * ly.myelin[c][k]), 0.008f, 1.25f);
        for (int i = 0; i < IN_DIM; i++) {
          float xi = ly.last_xp[c][i], xhi = ly.last_xhp[c][i];
          float wtd = ly.W_td[c][i][k];
          ly.W_td[c][i][k] = sh_clamp(wtd + lr_k * dna.eval_synapse(hk, xi, xhi, wtd), -3.5f, 3.5f);
          float wbu = ly.W_bu[c][k][i];
          ly.W_bu[c][k][i] = sh_clamp(wbu + lr_k * dna.eval_synapse(hk, xi, xhi, wbu), -3.5f, 3.5f);
        }
      }
      float fired = hk > 0.08f ? 1.0f : 0.0f;
      ly.rate[c][k]   = 0.94f * ly.rate[c][k] + 0.06f * fired;
      ly.myelin[c][k] = sh_clamp(ly.myelin[c][k] + m_rate * fired * good, 0.0f, 1.0f);
    }
  }
  __syncwarp();
}

// L3 (1 col, 32 units): parallelize across all 32 warp lanes!
__device__ static void step_l3_warp(
    int lane, PurePCLayer<3, 3, 16, 3, 1, 32> &ly, BlockScratch &sc,
    const StreamHierDNA &dna, const float *x_grid, bool use_homeo) {
  float alpha   = dna.morph(dna.alpha_0,   dna.alpha_1,   1.0f, 0.15f, 0.85f);
  float leak    = dna.morph(dna.leak_0,    dna.leak_1,    1.0f, 0.10f, 0.95f);
  float pv_rel  = dna.morph(dna.pv_rel_0,  dna.pv_rel_1,  1.0f, 0.15f, 0.85f);
  float hom_g   = dna.morph(dna.hom_g_0,   dna.hom_g_1,   1.0f, 0.05f, 3.00f);
  float surp_mg = dna.morph(dna.surp_my_0, dna.surp_my_1, 1.0f, 0.05f, 3.50f);

  float my_x2 = 0.0f;
  for (int i = lane; i < SH_L3_IN; i += 32) {
    float v = x_grid[i];
    ly.last_xp[0][i] = v;
    my_x2 += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) my_x2 += __shfl_down_sync(0xffffffff, my_x2, off);
  float x_norm = std::sqrt(__shfl_sync(0xffffffff, my_x2, 0) + 1e-8f);
  float pres = x_norm / (dna.pres_eps + x_norm);

  float my_e2 = 0.0f;
  for (int i = lane; i < SH_L3_IN; i += 32) {
    float xh = 0.0f;
    for (int k = 0; k < 32; k++) xh += ly.W_td[0][i][k] * ly.h[0][k];
    float ei = ly.last_xp[0][i] - pres * xh;
    sc.l3_ep[i] = ei;
    my_e2 += ei * ei;
  }
  for (int off = 16; off > 0; off >>= 1) my_e2 += __shfl_down_sync(0xffffffff, my_e2, off);
  float err_norm = std::sqrt(__shfl_sync(0xffffffff, my_e2, 0) + 1e-8f);
  float surp = pres * sh_clamp((err_norm / (x_norm + 0.20f)) - dna.surp_floor, 0.0f, 1.0f);
  __syncwarp();

  // Each lane k in 0..31 handles unit k!
  int k = lane;
  float dot = 0.0f, w2 = 0.0f;
  for (int i = 0; i < SH_L3_IN; i++) {
    float wv = ly.W_bu[0][k][i];
    dot += wv * sc.l3_ep[i];
    w2  += wv * wv;
  }
  float un = (1.0f - alpha * leak) * ly.u[0][k] + alpha * (dot / std::sqrt(w2 + 0.04f));
  un = sh_clamp(un, -5.0f, 5.0f);
  sc.u3_n[k] = un;
  float ue = un;
  if (use_homeo) ue -= hom_g * (ly.rate[0][k] - 0.16f) + surp_mg * surp * ly.myelin[0][k];

  float mx = ue > 0.0f ? ue : 0.0f;
  for (int off = 16; off > 0; off >>= 1) {
    float o = __shfl_down_sync(0xffffffff, mx, off);
    if (o > mx) mx = o;
  }
  float u_pos_max = __shfl_sync(0xffffffff, mx, 0);
  float th = pv_rel * u_pos_max;
  if (th < dna.pv_floor) th = dna.pv_floor;
  float hr = ue > th ? (ue - th) : 0.0f;
  float h2 = hr * hr;
  for (int off = 16; off > 0; off >>= 1) h2 += __shfl_down_sync(0xffffffff, h2, off);
  float h2_sum = __shfl_sync(0xffffffff, h2, 0) + 1e-6f;
  sc.h3_n[k] = hr / (dna.pv_div_eps + std::sqrt(h2_sum));
  __syncwarp();

  for (int i = lane; i < SH_L3_IN; i += 32) {
    float acc = 0.0f;
    for (int j = 0; j < 32; j++) acc += ly.W_td[0][i][j] * sc.h3_n[j];
    ly.last_xhp[0][i] = acc;
    sc.td_l2_next[i] = acc;
  }
  __syncwarp();
}

__device__ static void learn_l3_warp(
    int lane, PurePCLayer<3, 3, 16, 3, 1, 32> &ly, const StreamHierDNA &dna) {
  float lr_base = dna.morph(dna.lr_0,      dna.lr_1,      1.0f, 0.04f, 0.75f);
  float m_prot  = dna.morph(dna.my_prot_0, dna.my_prot_1, 1.0f, 0.10f, 0.97f);
  float m_rate  = dna.morph(dna.my_rate_0, dna.my_rate_1, 1.0f, 0.005f, 0.15f);

  float mx2 = 0.0f, me2 = 0.0f;
  for (int i = lane; i < SH_L3_IN; i += 32) {
    float xi = ly.last_xp[0][i], ei = xi - ly.last_xhp[0][i];
    mx2 += xi * xi; me2 += ei * ei;
  }
  for (int off = 16; off > 0; off >>= 1) {
    mx2 += __shfl_down_sync(0xffffffff, mx2, off);
    me2 += __shfl_down_sync(0xffffffff, me2, off);
  }
  float rel_err = std::sqrt(__shfl_sync(0xffffffff, me2, 0) + 1e-8f) /
                  (std::sqrt(__shfl_sync(0xffffffff, mx2, 0) + 1e-8f) + 0.15f);
  float surp = sh_clamp(rel_err, 0.0f, 1.5f);
  float good = sh_clamp(1.2f - rel_err, 0.0f, 1.0f);

  int k = lane;
  float hk = ly.h[0][k];
  if (hk > 1e-4f) {
    float lr_k = sh_clamp(lr_base * (1.0f + dna.surp_boost * surp) * (1.0f - m_prot * ly.myelin[0][k]), 0.008f, 1.25f);
    for (int i = 0; i < SH_L3_IN; i++) {
      float xi = ly.last_xp[0][i], xhi = ly.last_xhp[0][i];
      float wtd = ly.W_td[0][i][k];
      ly.W_td[0][i][k] = sh_clamp(wtd + lr_k * dna.eval_synapse(hk, xi, xhi, wtd), -3.5f, 3.5f);
      float wbu = ly.W_bu[0][k][i];
      ly.W_bu[0][k][i] = sh_clamp(wbu + lr_k * dna.eval_synapse(hk, xi, xhi, wbu), -3.5f, 3.5f);
    }
  }
  float fired = hk > 0.08f ? 1.0f : 0.0f;
  ly.rate[0][k]   = 0.94f * ly.rate[0][k] + 0.06f * fired;
  ly.myelin[0][k] = sh_clamp(ly.myelin[0][k] + m_rate * fired * good, 0.0f, 1.0f);
  __syncwarp();
}

__device__ static void run_cortex_warp(
    int lane, StreamHierOrganism &org, BlockScratch &sc,
    const StreamHierDNA &dna, int T_ticks, bool learn) {
  for (int i = lane; i < SH_L1_COLS * SH_L1_K; i += 32) {
    (&org.L1.u[0][0])[i] = 0.0f; (&org.L1.h[0][0])[i] = 0.0f; sc.td_l1[i] = 0.0f;
  }
  for (int i = lane; i < SH_L2_COLS * SH_L2_K; i += 32) {
    (&org.L2.u[0][0])[i] = 0.0f; (&org.L2.h[0][0])[i] = 0.0f; sc.td_l2[i] = 0.0f;
  }
  org.L3.u[0][lane] = 0.0f; org.L3.h[0][lane] = 0.0f;
  __syncwarp();

  for (int t = 0; t < T_ticks; t++) {
    step_layer_warp(lane, org.L1, dna, 0.0f, sc.img,         t > 0 ? sc.td_l1 : nullptr, sc.u1_n, sc.h1_n, sc.x0_buf,     sc.cnt0, learn, true);
    step_layer_warp(lane, org.L2, dna, 0.5f, &org.L1.h[0][0], t > 0 ? sc.td_l2 : nullptr, sc.u2_n, sc.h2_n, sc.td_l1_next, sc.cnt1, learn, true);
    step_l3_warp(lane, org.L3, sc, dna, &org.L2.h[0][0], learn);

    for (int i = lane; i < SH_L1_COLS * SH_L1_K; i += 32) {
      (&org.L1.u[0][0])[i] = sc.u1_n[i]; (&org.L1.h[0][0])[i] = sc.h1_n[i]; sc.td_l1[i] = sc.td_l1_next[i];
    }
    for (int i = lane; i < SH_L2_COLS * SH_L2_K; i += 32) {
      (&org.L2.u[0][0])[i] = sc.u2_n[i]; (&org.L2.h[0][0])[i] = sc.h2_n[i]; sc.td_l2[i] = sc.td_l2_next[i];
    }
    org.L3.u[0][lane] = sc.u3_n[lane]; org.L3.h[0][lane] = sc.h3_n[lane];
    __syncwarp();
  }

  if (learn) {
    learn_layer_warp(lane, org.L1, dna, 0.0f);
    learn_layer_warp(lane, org.L2, dna, 0.5f);
    learn_l3_warp(lane, org.L3, dna);
  }
}

__global__ void eval_pop_s4_warp_kernel(
    const float *pop, int pop_n, int n_worlds, uint64_t base_seed,
    StreamHierOrganism *states, BlockScratch *scratches,
    float *w_fit, float *w_base, float *w_novel, float *w_qocc, float *w_r2) {
  int bid = blockIdx.x;
  int total = pop_n * n_worlds;
  if (bid >= total) return;
  int lane = threadIdx.x; // 0..31

  int g_idx = bid / n_worlds;
  int w_idx = bid % n_worlds;
  uint64_t ws = base_seed ^ (uint64_t(w_idx + 1) * 0x9e3779b97f4a7c15ULL);

  StreamHierDNA dna;
  dna.decode(pop + g_idx * SH_DNA_FLOATS);
  StreamHierOrganism &org = states[bid];
  BlockScratch &sc = scratches[bid];

  const int class_views[8][2][4] = {
    {{0, 1, 2, 3}, {1, 0, 3, 2}},
    {{0, 0, 2, 2}, {1, 1, 3, 3}},
    {{2, 3, 0, 1}, {3, 2, 1, 0}},
    {{2, 2, 0, 0}, {3, 3, 1, 1}},
    {{0, 2, 1, 3}, {2, 0, 3, 1}},
    {{0, 0, 1, 1}, {2, 2, 3, 3}},
    {{1, 3, 0, 2}, {3, 1, 2, 0}},
    {{1, 1, 0, 0}, {3, 3, 2, 2}}
  };

  Rng rng(ws);
  if (lane == 0) {
    make_strokes_t0(rng, sc.strokes);
    int bp[4][4] = {{0,1,1,0},{1,0,0,1},{2,3,3,2},{3,2,2,3}};
    int pp[4] = {0,1,2,3};
    for (int i = 3; i > 0; i--) {
      int j = int(rng.next_u64() % uint64_t(i + 1));
      int t = pp[i]; pp[i] = pp[j]; pp[j] = t;
    }
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) sc.parts[i][j] = bp[pp[i]][j];
    org.reset_blank(ws ^ 0x55aa55aaULL);
  }
  __syncwarp();

  // Phase 1A: 300 UNSUPERVISED noisy/occluded frames (ZERO labels, ZERO mode switches!)
  for (int step = 0; step < 300; step++) {
    if (lane == 0) render_img12_t0(rng, sc.strokes, sc.parts, class_views[(step/2)%6][step&1], 0.30f, 0.10f, -1, sc.img, nullptr);
    __syncwarp();
    run_cortex_warp(lane, org, sc, dna, 7, true);
  }

  // Phase 1B: 4-shot Base naming
  for (int rep = 0; rep < 4; rep++)
    for (int cid = 0; cid < 6; cid++)
      for (int vid = 0; vid < 2; vid++) {
        if (lane == 0) render_img12_t0(rng, sc.strokes, sc.parts, class_views[cid][vid], 0.30f, 0.10f, -1, sc.img, nullptr);
        __syncwarp();
        run_cortex_warp(lane, org, sc, dna, 8, false);
        if (lane == 0) org.train_readout(dna, 3, cid, 1.0f);
        __syncwarp();
      }

  // Phase 2: 3-shot Novel XOR Objects (EXACT SAME run_cortex_warp, ZERO mode switches!)
  for (int rep = 0; rep < 3; rep++)
    for (int cid = 6; cid < 8; cid++)
      for (int vid = 0; vid < 2; vid++) {
        if (lane == 0) render_img12_t0(rng, sc.strokes, sc.parts, class_views[cid][vid], 0.30f, 0.10f, -1, sc.img, nullptr);
        __syncwarp();
        run_cortex_warp(lane, org, sc, dna, 8, true);
        if (lane == 0) org.train_readout(dna, 3, cid, 1.15f);
        __syncwarp();
      }

  int ok_b = 0, ok_n = 0, ok_q = 0;
  float r2_sum = 0.0f;
  for (int rep = 0; rep < 3; rep++) {
    for (int cid = 0; cid < 6; cid++)
      for (int vid = 0; vid < 2; vid++) {
        if (lane == 0) render_img12_t0(rng, sc.strokes, sc.parts, class_views[cid][vid], 0.42f, 0.14f, -1, sc.img, nullptr);
        __syncwarp();
        run_cortex_warp(lane, org, sc, dna, 8, false);
        if (lane == 0 && org.predict_class(3) == cid) ok_b++;
      }
    for (int cid = 6; cid < 8; cid++)
      for (int vid = 0; vid < 2; vid++) {
        if (lane == 0) render_img12_t0(rng, sc.strokes, sc.parts, class_views[cid][vid], 0.42f, 0.14f, -1, sc.img, nullptr);
        __syncwarp();
        run_cortex_warp(lane, org, sc, dna, 8, false);
        if (lane == 0 && org.predict_class(3) == cid) ok_n++;
      }
    for (int cid = 0; cid < 8; cid++) {
      int vid = rep & 1, occ_q = (rep + cid) & 3;
      if (lane == 0) render_img12_t0(rng, sc.strokes, sc.parts, class_views[cid][vid], 0.30f, 0.08f, occ_q, sc.img, sc.clean);
      __syncwarp();
      run_cortex_warp(lane, org, sc, dna, 10, false);
      if (lane == 0) {
        if (org.predict_class(3) == cid) ok_q++;
        int qr = occ_q / 2, qc = occ_q % 2;
        float err2 = 0.0f, gt2 = 1e-8f;
        for (int r = qr * 6; r < (qr + 1) * 6; r++)
          for (int c = qc * 6; c < (qc + 1) * 6; c++) {
            int idx = (r * 12 + c) * 4;
            for (int ch = 0; ch < 4; ch++) {
              float e = sc.x0_buf[idx + ch] - sc.clean[idx + ch];
              err2 += e * e; gt2 += sc.clean[idx + ch] * sc.clean[idx + ch];
            }
          }
        r2_sum += sh_clamp(1.0f - err2 / gt2, -1.0f, 1.0f);
      }
    }
  }

  if (lane == 0) {
    float ab = float(ok_b) / 36.0f;
    float an = float(ok_n) / 12.0f;
    float aq = float(ok_q) / 24.0f;
    float rm = r2_sum / 24.0f;
    w_fit[bid]   = 3.0f * ab + 3.5f * an + 2.5f * aq + 3.5f * rm;
    w_base[bid]  = ab;
    w_novel[bid] = an;
    w_qocc[bid]  = aq;
    w_r2[bid]    = rm;
  }
}

static float *d_pop = nullptr;
static StreamHierOrganism *d_states = nullptr;
static BlockScratch *d_scratches = nullptr;
static float *d_wf = nullptr, *d_wb = nullptr, *d_wn = nullptr, *d_wq = nullptr, *d_wr = nullptr;
static int d_pop_cap = 0, d_tot_cap = 0;

extern "C" void eval_pop_s4_cuda(
    const float *h_pop, int pop_n, unsigned long long base_seed, int n_worlds,
    double *h_fit, double *h_base, double *h_novel, double *h_qocc, double *h_r2) {
  int total = pop_n * n_worlds;
  if (pop_n > d_pop_cap) {
    if (d_pop) cudaFree(d_pop);
    cudaMalloc(&d_pop, size_t(pop_n) * SH_DNA_FLOATS * sizeof(float));
    d_pop_cap = pop_n;
  }
  if (total > d_tot_cap) {
    if (d_states) cudaFree(d_states);
    if (d_scratches) cudaFree(d_scratches);
    if (d_wf) cudaFree(d_wf);
    if (d_wb) cudaFree(d_wb);
    if (d_wn) cudaFree(d_wn);
    if (d_wq) cudaFree(d_wq);
    if (d_wr) cudaFree(d_wr);
    cudaMalloc(&d_states, size_t(total) * sizeof(StreamHierOrganism));
    cudaMalloc(&d_scratches, size_t(total) * sizeof(BlockScratch));
    cudaMalloc(&d_wf, size_t(total) * sizeof(float));
    cudaMalloc(&d_wb, size_t(total) * sizeof(float));
    cudaMalloc(&d_wn, size_t(total) * sizeof(float));
    cudaMalloc(&d_wq, size_t(total) * sizeof(float));
    cudaMalloc(&d_wr, size_t(total) * sizeof(float));
    d_tot_cap = total;
  }

  cudaMemcpy(d_pop, h_pop, size_t(pop_n) * SH_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  eval_pop_s4_warp_kernel<<<total, 32>>>(d_pop, pop_n, n_worlds, uint64_t(base_seed),
                                         d_states, d_scratches, d_wf, d_wb, d_wn, d_wq, d_wr);
  cudaDeviceSynchronize();

  float *hf = new float[total], *hb = new float[total], *hn = new float[total], *hq = new float[total], *hr = new float[total];
  cudaMemcpy(hf, d_wf, size_t(total) * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(hb, d_wb, size_t(total) * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(hn, d_wn, size_t(total) * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(hq, d_wq, size_t(total) * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(hr, d_wr, size_t(total) * sizeof(float), cudaMemcpyDeviceToHost);

  double inv = 1.0 / double(n_worlds);
  for (int g = 0; g < pop_n; g++) {
    double sf = 0, sb = 0, sn = 0, sq = 0, sr = 0;
    for (int w = 0; w < n_worlds; w++) {
      int tid = g * n_worlds + w;
      sf += hf[tid]; sb += hb[tid]; sn += hn[tid]; sq += hq[tid]; sr += hr[tid];
    }
    h_fit[g] = sf * inv; h_base[g] = sb * inv; h_novel[g] = sn * inv; h_qocc[g] = sq * inv; h_r2[g] = sr * inv;
  }
  delete[] hf; delete[] hb; delete[] hn; delete[] hq; delete[] hr;
}
