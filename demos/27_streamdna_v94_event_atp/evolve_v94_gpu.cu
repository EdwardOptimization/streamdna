// ============================================================================
// StreamDNA v9.4 — 100% GPU-Resident CUDA Engine (World2DV94 + 16-D Causal Stream)
//
// Strict Bitter-Lesson & Exact Parity Contract:
//   * Single source of truth with core/streamdna_v94.hpp & core/world2d_v94.hpp
//   * Exact IEEE-754 FP32 (NO --use_fast_math) matching CPU FP64 bridge
//   * Supports -DSD94_NO_DENDRITE for exact 1,120 B parameter-matched ablation
//   * Supports variable DNA widths H_c, H_l up to 96 in __shared__ SRAM
//   * World kernel: calls s_world.finalize_horizon_stomach() before physical fitness
//   * Stream kernel: strictly causal pre-observation 16-D continuous prediction
//     (blood_dE = 0, zero global teacher loss, full 16-wire birth permutation)
// ============================================================================

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "core/streamdna_v94.hpp"
#include "core/world2d_v94.hpp"

using namespace streamdna94;

static constexpr int GPU_BLOCK_THREADS   = 64;
static constexpr int GPU_MAX_H_SMEM      = 96;
static constexpr int GPU_WORLD_MAX_NODES = 128;
static constexpr int GPU_STREAM_MAX_N    = 256;
static constexpr int GPU_MAX_AGENTS_K    = 3;
static constexpr int GPU_STREAM_D        = 16;

struct GpuDnaV94Smem {
  int H_c, H_l;
  float c_w1[GPU_MAX_H_SMEM * SD9_C_IN];
  float c_w2[SD9_C_OUT * GPU_MAX_H_SMEM];
  float l_w1[GPU_MAX_H_SMEM * SD9_L_IN];
  float l_w2[SD9_L_OUT * GPU_MAX_H_SMEM];

  __device__ __forceinline__ void eval_vertex(
      float u_i, float cur_i, float x_in_i, float h_prev_i,
      float rate_i, float blood_dE, float blood_E,
      float &leak_o, float &drive_o, float &th_o,
      float &noise_o, float &rdec_o, float &trophic_o, float &dend_o) const {
    float x[SD9_C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, 1.0f};
    float o[SD9_C_OUT] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < H_c; ++h) {
      const float *wh = &c_w1[h * SD9_C_IN];
      float z = 0.0f;
      #pragma unroll
      for (int j = 0; j < SD9_C_IN; ++j) z = __fmaf_rn(wh[j], x[j], z);
      float a = sd9_silu(z);
      #pragma unroll
      for (int q = 0; q < SD9_C_OUT; ++q) o[q] = __fmaf_rn(c_w2[q * H_c + h], a, o[q]);
    }
    leak_o    = sd9_sig(o[0]);
    drive_o   = o[1];
    th_o      = sd9_softplus(o[2]);
    noise_o   = 0.25f * sd9_sig(o[3]);
    rdec_o    = sd9_sig(o[4]);
    trophic_o = o[5];
#ifdef SD94_NO_DENDRITE
    dend_o    = 0.0f;
#else
    dend_o    = sd9_tanh(o[6]);
#endif
  }

  __device__ __forceinline__ void eval_edge(
      float h_pre, float h_post, float u_post, float cur_post, float dend_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float x[SD9_L_IN] = {h_pre, h_post, u_post, cur_post, dend_post, w_ij, s1_ij, s2_ij, blood_dE, 1.0f};
    float o[SD9_L_OUT] = {0.0f, 0.0f, 0.0f};
    for (int h = 0; h < H_l; ++h) {
      const float *wh = &l_w1[h * SD9_L_IN];
      float z = 0.0f;
      #pragma unroll
      for (int j = 0; j < SD9_L_IN; ++j) z = __fmaf_rn(wh[j], x[j], z);
      float a = sd9_silu(z);
      #pragma unroll
      for (int q = 0; q < SD9_L_OUT; ++q) o[q] = __fmaf_rn(l_w2[q * H_l + h], a, o[q]);
    }
    dw_o  = 0.25f * sd9_tanh(o[0]);
    ds1_o = 0.25f * sd9_tanh(o[1]);
    ds2_o = 0.25f * sd9_tanh(o[2]);
  }
};

struct GpuV94WorldResult {
  float fitness;
  float cum_net_energy;
  float energy_final;
  float total_brain_atp;
  float total_ingested;
  float spawned_food_energy;
  float remaining_edible_energy;
  float weight_l1_delta;
  int   ticks_alive;
  int   repro_count;
  int   food_eaten;
  int   toxin_eaten;
  int   awake_final;
  int   mitosis_total;
  int   apoptosis_total;
};

struct GpuV94StreamResult {
  float cos_q1;
  float cos_q4;
  float r2_q1;
  float r2_q4;
  float mse_q1;
  float mse_q4;
  float ood_silence_ratio;
  float weight_l1_delta;
  int   awake_final;
  int   mitosis_total;
};

struct GpuV94AgentNodeState {
  float    u[GPU_WORLD_MAX_NODES];
  float    h[GPU_WORLD_MAX_NODES];
  float    h_prev[GPU_WORLD_MAX_NODES];
  float    cur[GPU_WORLD_MAX_NODES];
  float    rate[GPU_WORLD_MAX_NODES];
  float    trophic[GPU_WORLD_MAX_NODES];
  float    dend[GPU_WORLD_MAX_NODES];
  uint64_t uid[GPU_WORLD_MAX_NODES];
  uint8_t  alive[GPU_WORLD_MAX_NODES];
  int      active_idx[GPU_WORLD_MAX_NODES];
  int      n_awake;
  int      n_hid;
  uint64_t tick;
};

// ============================================================================
// Kernel 1: Embodied World2DV94 Evolution Kernel
// ============================================================================
__global__ void eval_v94_world_kernel(
    const float *__restrict__ pop_dna,
    int pop, int worlds, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, int max_ticks, int num_agents,
    int backward_mix, uint64_t gen_seed,
    float *__restrict__ d_W_T,
    float *__restrict__ d_S1_T,
    float *__restrict__ d_S2_T,
    GpuV94AgentNodeState *__restrict__ d_nodes,
    GpuV94WorldResult *__restrict__ out_res)
{
  const int life_id = blockIdx.x;
  const int total_lives = pop * worlds;
  if (life_id >= total_lives) return;

  const int cand_id  = life_id / worlds;
  const int world_id = life_id % worlds;
  const int tid      = threadIdx.x;
  const int prior_off = (stage >= 2) ? int(gen_seed % uint64_t(stage - 1)) : 0;
  const int w_stage   = (backward_mix != 0 && stage >= 2 && (world_id & 7) >= 5)
      ? (1 + ((prior_off + (world_id / 8) * 3 + ((world_id & 7) - 5)) % (stage - 1)))
      : stage;
  const int na_cap = (num_agents < 1) ? 1 : (num_agents > GPU_MAX_AGENTS_K ? GPU_MAX_AGENTS_K : num_agents);
  const int na     = (w_stage >= 5) ? na_cap : 1;

  __shared__ GpuDnaV94Smem s_dna;
  __shared__ World2DV9     s_world;
  __shared__ float         s_x_bnd[W9_N_BND];
  __shared__ float         s_raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  __shared__ float         s_brain_atp[W9_MAX_AGENTS];
  __shared__ float         s_u[GPU_WORLD_MAX_NODES];
  __shared__ float         s_h[GPU_WORLD_MAX_NODES];
  __shared__ float         s_hprev[GPU_WORLD_MAX_NODES];
  __shared__ float         s_cur[GPU_WORLD_MAX_NODES];
  __shared__ float         s_rate[GPU_WORLD_MAX_NODES];
  __shared__ float         s_trophic[GPU_WORLD_MAX_NODES];
  __shared__ float         s_dend[GPU_WORLD_MAX_NODES];
  __shared__ uint64_t      s_uid[GPU_WORLD_MAX_NODES];
  __shared__ uint8_t       s_alive[GPU_WORLD_MAX_NODES];
  __shared__ int           s_active_idx[GPU_WORLD_MAX_NODES];
  __shared__ float         s_spike_red[GPU_BLOCK_THREADS];
  __shared__ float         s_spike_tot;
  __shared__ int           s_n_awake;
  __shared__ int           s_n_hid;
  __shared__ int           s_best_p;
  __shared__ int           s_dorm_k;
  __shared__ int           s_mitosis_tot;
  __shared__ int           s_apoptosis_tot;
  __shared__ int           s_prewarm_ticks;
  __shared__ uint64_t      s_brain_tick;

  const float *src_dna = &pop_dna[size_t(cand_id) * dna_floats];
  if (tid == 0) {
    s_dna.H_c = hc;
    s_dna.H_l = hl;
    s_mitosis_tot = 0;
    s_apoptosis_tot = 0;
  }
  const int n_cw1 = hc * SD9_C_IN;
  const int n_cw2 = SD9_C_OUT * hc;
  const int n_lw1 = hl * SD9_L_IN;
  const int n_lw2 = SD9_L_OUT * hl;
  const int off_cw2 = n_cw1;
  const int off_lw1 = off_cw2 + n_cw2;
  const int off_lw2 = off_lw1 + n_lw1;

  for (int i = tid; i < n_cw1; i += GPU_BLOCK_THREADS) s_dna.c_w1[i] = src_dna[i];
  for (int i = tid; i < n_cw2; i += GPU_BLOCK_THREADS) s_dna.c_w2[i] = src_dna[off_cw2 + i];
  for (int i = tid; i < n_lw1; i += GPU_BLOCK_THREADS) s_dna.l_w1[i] = src_dna[off_lw1 + i];
  for (int i = tid; i < n_lw2; i += GPU_BLOCK_THREADS) s_dna.l_w2[i] = src_dna[off_lw2 + i];

  const uint64_t world_seed = sd9_world_seed(gen_seed, world_id);
  if (tid == 0) {
    WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(w_stage);
    s_world.init_world(world_seed, wcfg, na);
    s_prewarm_ticks = (w_stage >= 5 && na >= 2) ? wcfg.elder_prewarm_ticks : 0;
  }
  __syncthreads();

  const BrainEnergyConfig ecfg = BrainEnergyConfig::defaults();
  const int n_init = (W9_N_BND + n_init_hid > n_max) ? n_max : (W9_N_BND + n_init_hid);
  const size_t nn = size_t(n_max) * size_t(n_max);

  for (int a = 0; a < na; ++a) {
    const size_t ag_slot  = size_t(life_id) * na_cap + a;
    const size_t syn_base = ag_slot * nn;
    const uint64_t bseed  = sd9_brain_seed(world_seed, a);

    for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
      uint8_t al = (i < n_init) ? uint8_t(1) : uint8_t(0);
      uint64_t ui = sd9_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
      s_alive[i]      = al;
      s_uid[i]        = ui;
      s_u[i]          = 0.0f;
      s_h[i]          = 0.0f;
      s_hprev[i]      = 0.0f;
      s_cur[i]        = 0.0f;
      s_rate[i]       = 0.0f;
      s_trophic[i]    = 0.0f;
      s_dend[i]       = 0.0f;
      s_active_idx[i] = (i < n_init) ? i : 0;
    }
    if (tid == 0) {
      s_n_awake    = n_init;
      s_n_hid      = n_init - W9_N_BND;
      s_brain_tick = 0;
    }
    __syncthreads();

    for (int j = 0; j < n_max; ++j) {
      uint8_t al_j = s_alive[j];
      uint64_t uj = s_uid[j];
      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
        size_t idx = syn_base + size_t(j) * n_max + i;
        d_S1_T[idx] = 0.0f;
        d_S2_T[idx] = 0.0f;
        if (al_j && s_alive[i] && i != j) {
          d_W_T[idx] = 0.35f * sd9_hash_normal(s_uid[i], uj);
        } else {
          d_W_T[idx] = 0.0f;
        }
      }
    }
    if (na > 1) {
      GpuV94AgentNodeState &ns = d_nodes[ag_slot];
      for (int i = tid; i < GPU_WORLD_MAX_NODES; i += GPU_BLOCK_THREADS) {
        if (i < n_max) {
          ns.u[i] = s_u[i]; ns.h[i] = s_h[i]; ns.h_prev[i] = s_hprev[i];
          ns.cur[i] = s_cur[i]; ns.rate[i] = s_rate[i]; ns.trophic[i] = s_trophic[i];
          ns.dend[i] = s_dend[i]; ns.uid[i] = s_uid[i]; ns.alive[i] = s_alive[i];
          ns.active_idx[i] = s_active_idx[i];
        } else {
          ns.u[i] = 0.0f; ns.h[i] = 0.0f; ns.h_prev[i] = 0.0f;
          ns.cur[i] = 0.0f; ns.rate[i] = 0.0f; ns.trophic[i] = 0.0f; ns.dend[i] = 0.0f;
          ns.uid[i] = 0ULL; ns.alive[i] = 0; ns.active_idx[i] = 0;
        }
      }
      if (tid == 0) { ns.n_awake = s_n_awake; ns.n_hid = s_n_hid; ns.tick = 0; }
    }
    __syncthreads();
  }

  const int total_ticks = s_prewarm_ticks + max_ticks;
  for (int t = 0; t < total_ticks; ++t) {
    if (s_prewarm_ticks > 0 && t == s_prewarm_ticks) {
      if (tid == 0) s_world.spawn_focal_newborn();
      __syncthreads();
    }
    if (s_world.focal_spawned && !s_world.agents[0].alive) break;

    for (int a = 0; a < na; ++a) {
      if (tid == 0) {
        for (int m = 0; m < W9_N_MOT; ++m) s_raw_motors[a][m] = 0.0f;
        s_brain_atp[a] = 0.0f;
      }
      __syncthreads();
      if (!s_world.agents[a].alive) continue;

      const size_t ag_slot  = size_t(life_id) * na_cap + a;
      const size_t syn_base = ag_slot * nn;

      if (na > 1) {
        const GpuV94AgentNodeState &ns = d_nodes[ag_slot];
        for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
          s_u[i] = ns.u[i]; s_h[i] = ns.h[i]; s_hprev[i] = ns.h_prev[i];
          s_cur[i] = ns.cur[i]; s_rate[i] = ns.rate[i]; s_trophic[i] = ns.trophic[i];
          s_dend[i] = ns.dend[i]; s_uid[i] = ns.uid[i]; s_alive[i] = ns.alive[i];
          s_active_idx[i] = ns.active_idx[i];
        }
        if (tid == 0) { s_n_awake = ns.n_awake; s_n_hid = ns.n_hid; s_brain_tick = ns.tick; }
      }
      if (tid == 0) s_world.build_brain_input(a, s_x_bnd);
      __syncthreads();

      const float blood_dE = sd9_tanh(s_world.agents[a].last_dE);
      const float blood_E  = sd9_tanh(s_world.agents[a].energy / s_world.cfg.e_ref - 1.0f);
      const float raw_E    = s_world.agents[a].energy;
      const int   n_aw     = s_n_awake;
      const uint64_t btick = s_brain_tick;

      __shared__ float s_inv_rms_wk;
      __shared__ int   s_n_fire_prev;
      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) s_hprev[i] = s_h[i];
      __syncthreads();
      if (tid == 0) {
        float ep = 0.0f;
        int nfp = 0;
        for (int i = 0; i < n_max; ++i) {
          float hp = s_hprev[i];
          if (hp != 0.0f) { nfp++; ep = __fmaf_rn(hp, hp, ep); }
        }
        s_n_fire_prev = nfp;
        s_inv_rms_wk = 1.0f / sqrtf(ep + 1.0f);
      }
      __syncthreads();
      const float inv_rms = s_inv_rms_wk;

      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
        if (!s_alive[i]) { s_cur[i] = 0.0f; continue; }
        float acc = 0.0f;
        for (int aj = 0; aj < n_aw; ++aj) {
          int j = s_active_idx[aj];
          float hj = s_hprev[j];
          if (hj == 0.0f) continue;
          acc = __fmaf_rn(d_W_T[syn_base + size_t(j) * n_max + i], hj, acc);
        }
        s_cur[i] = acc * inv_rms;
      }
      __syncthreads();

      float local_spike = 0.0f;
      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
        if (!s_alive[i]) {
          s_u[i] = 0.0f; s_h[i] = 0.0f; s_rate[i] = 0.0f; s_trophic[i] = 0.0f; s_dend[i] = 0.0f;
          continue;
        }
        float x_in = (i < W9_N_BND) ? s_x_bnd[i] : 0.0f;
        float leak, drv, th, namp, rdec, tr, dn;
        s_dna.eval_vertex(s_u[i], s_cur[i], x_in, s_hprev[i], s_rate[i], blood_dE, blood_E,
                          leak, drv, th, namp, rdec, tr, dn);
        float eps = sd9_hash_normal(s_uid[i], btick + 1ULL);
        float un  = sd9_clamp(__fmaf_rn(1.0f - leak, s_u[i], __fmaf_rn(namp, eps, drv)), -5.0f, 5.0f);
        float hn  = 0.0f;
        if (un > th)       hn = sd9_tanh(un - th);
        else if (un < -th) hn = sd9_tanh(un + th);
        s_u[i]       = un;
        s_h[i]       = hn;
        s_rate[i]    = __fmaf_rn(rdec, s_rate[i], (1.0f - rdec) * sd9_abs(hn));
        s_trophic[i] = tr;
        s_dend[i]    = dn;
        local_spike += sd9_abs(hn);
      }
      s_spike_red[tid] = local_spike;
      __syncthreads();

      if (tid == 0) {
        s_world.extract_motor_raw(a, s_h, s_raw_motors[a]);
        float ssum = 0.0f;
        for (int k = 0; k < GPU_BLOCK_THREADS; ++k) ssum += s_spike_red[k];
        s_spike_tot = ssum;
      }

      const float mup_dw_scale = inv_rms;
      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
        if (!s_alive[i]) continue;
        const float hi = s_h[i], ui = s_u[i], ci = s_cur[i], di = s_dend[i];
        for (int aj = 0; aj < n_aw; ++aj) {
          int j = s_active_idx[aj];
          if (i == j) continue;
          size_t idx = syn_base + size_t(j) * n_max + i;
          float wij  = d_W_T[idx];
          float s1ij = d_S1_T[idx];
          float s2ij = d_S2_T[idx];
          float dw, ds1, ds2;
          s_dna.eval_edge(s_hprev[j], hi, ui, ci, di, wij, s1ij, s2ij, blood_dE, dw, ds1, ds2);
          d_W_T[idx]  = sd9_clamp(wij  + mup_dw_scale * dw, -4.0f, 4.0f);
          d_S1_T[idx] = sd9_clamp(s1ij + ds1, -4.0f, 4.0f);
          d_S2_T[idx] = sd9_clamp(s2ij + ds2, -4.0f, 4.0f);
        }
      }
      __syncthreads();

      if (tid == 0) {
        int best_p = -1;
        float best_tr = 0.0f;
        for (int ai = 0; ai < n_aw; ++ai) {
          int i = s_active_idx[ai];
          if (s_trophic[i] > best_tr || (s_trophic[i] == best_tr && best_p >= 0 && s_uid[i] > s_uid[best_p])) {
            best_tr = s_trophic[i];
            best_p  = i;
          }
        }
        int dorm_k = -1;
        const int pool_cap = (n_max - W9_N_BND > 24) ? (n_max - W9_N_BND) : 24;
        const float eff_mitosis_cost = ecfg.mitosis_cost * (24.0f / float(pool_cap));
        if (best_p >= 0 && raw_E >= eff_mitosis_cost) {
          for (int k = W9_N_BND; k < n_max; ++k) {
            if (!s_alive[k] && (dorm_k < 0 || s_uid[k] > s_uid[dorm_k])) dorm_k = k;
          }
          if (dorm_k >= 0) {
            s_alive[dorm_k]   = uint8_t(1);
            s_u[dorm_k]       = 0.0f;
            s_h[dorm_k]       = 0.0f;
            s_hprev[dorm_k]   = 0.0f;
            s_cur[dorm_k]     = 0.0f;
            s_rate[dorm_k]    = 0.0f;
            s_trophic[dorm_k] = 0.0f;
            s_dend[dorm_k]    = 0.0f;
            s_uid[dorm_k]     = sd9_mix64(s_uid[best_p] ^ ((btick + 1ULL) * 0x9e3779b97f4a7c15ULL));
            s_n_hid++;
            if (a == 0) s_mitosis_tot++;
          }
        }
        s_best_p = best_p;
        s_dorm_k = dorm_k;
      }
      __syncthreads();

      if (s_dorm_k >= 0) {
        const int dk = s_dorm_k;
        const int bp = s_best_p;
        const uint64_t udk = s_uid[dk];
        for (int m = tid; m < n_max; m += GPU_BLOCK_THREADS) {
          size_t out_idx = syn_base + size_t(dk) * n_max + m;
          d_W_T[out_idx]  = 0.0f;
          d_S1_T[out_idx] = 0.0f;
          d_S2_T[out_idx] = 0.0f;
          size_t in_idx = syn_base + size_t(m) * n_max + dk;
          d_S1_T[in_idx] = 0.0f;
          d_S2_T[in_idx] = 0.0f;
          if (s_alive[m] && m != dk) {
            d_W_T[in_idx] = 0.5f * d_W_T[syn_base + size_t(m) * n_max + bp]
                          + 0.15f * sd9_hash_normal(udk, s_uid[m]);
          } else {
            d_W_T[in_idx] = 0.0f;
          }
        }
      }
      __syncthreads();

      if (tid == 0) {
        bool dirty = (s_dorm_k >= 0);
        for (int ai = 0; ai < n_aw; ++ai) {
          int i = s_active_idx[ai];
          if (i < W9_N_BND || i == s_dorm_k) continue;
          if (s_h[i] == 0.0f && s_rate[i] < 1e-3f && s_trophic[i] < ecfg.apoptosis_th) {
            s_alive[i] = uint8_t(0);
            s_u[i] = s_h[i] = s_hprev[i] = s_cur[i] = s_rate[i] = s_trophic[i] = s_dend[i] = 0.0f;
            for (int m = 0; m < n_max; ++m) {
              d_W_T[syn_base + size_t(i) * n_max + m] = 0.0f;
              d_W_T[syn_base + size_t(m) * n_max + i] = 0.0f;
              d_S1_T[syn_base + size_t(i) * n_max + m] = 0.0f;
              d_S1_T[syn_base + size_t(m) * n_max + i] = 0.0f;
              d_S2_T[syn_base + size_t(i) * n_max + m] = 0.0f;
              d_S2_T[syn_base + size_t(m) * n_max + i] = 0.0f;
            }
            s_n_hid--;
            if (a == 0) s_apoptosis_tot++;
            dirty = true;
          }
        }
        if (dirty) {
          int cnt = 0;
          for (int i = 0; i < n_max; ++i) if (s_alive[i]) s_active_idx[cnt++] = i;
          for (int i = cnt; i < n_max; ++i) s_active_idx[i] = 0;
          s_n_awake = cnt;
        }
        const int pool_cap2 = (n_max - W9_N_BND > 24) ? (n_max - W9_N_BND) : 24;
        const float eff_mit_paid = (s_dorm_k >= 0) ? (ecfg.mitosis_cost * (24.0f / float(pool_cap2))) : 0.0f;
        const float hid_frac  = float(s_n_hid) / float((n_max - W9_N_BND) > 0 ? (n_max - W9_N_BND) : 1);
        const float mean_spk  = s_spike_tot / float(n_aw > 0 ? n_aw : 1);
        const float fire_frac = float(s_n_fire_prev) / float(n_aw > 0 ? n_aw : 1);
        s_brain_atp[a] = (24.0f * ecfg.c_cell_maint) * hid_frac
                       + (48.0f * ecfg.c_spike_cost) * mean_spk
                       + (2304.0f * ecfg.c_syn_cost) * fire_frac
                       + eff_mit_paid;
        s_brain_tick = btick + 1ULL;
      }
      __syncthreads();

      if (na > 1) {
        GpuV94AgentNodeState &ns = d_nodes[ag_slot];
        for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
          ns.u[i] = s_u[i]; ns.h[i] = s_h[i]; ns.h_prev[i] = s_hprev[i];
          ns.cur[i] = s_cur[i]; ns.rate[i] = s_rate[i]; ns.trophic[i] = s_trophic[i];
          ns.dend[i] = s_dend[i]; ns.uid[i] = s_uid[i]; ns.alive[i] = s_alive[i];
          ns.active_idx[i] = s_active_idx[i];
        }
        if (tid == 0) { ns.n_awake = s_n_awake; ns.n_hid = s_n_hid; ns.tick = s_brain_tick; }
        __syncthreads();
      }
    }

    if (tid == 0) s_world.step_world(s_raw_motors, s_brain_atp);
    __syncthreads();
  }

  // v9.2 Horizon Stomach Settlement: close undigested-toxin lottery cleanly!
  if (tid == 0) s_world.finalize_horizon_stomach();
  __syncthreads();

  __shared__ float s_wdelta_part[GPU_BLOCK_THREADS];
  {
    const size_t syn_base0 = size_t(life_id) * na_cap * nn;
    const uint64_t bseed0  = sd9_brain_seed(world_seed, 0);
    const int n_aw0 = (na > 1) ? d_nodes[size_t(life_id) * na_cap].n_awake : s_n_awake;
    const int *act0 = (na > 1) ? d_nodes[size_t(life_id) * na_cap].active_idx : s_active_idx;
    const uint64_t *uid0 = (na > 1) ? d_nodes[size_t(life_id) * na_cap].uid : s_uid;
    float local_dw = 0.0f;
    for (int ai = tid; ai < n_aw0; ai += GPU_BLOCK_THREADS) {
      int i = act0[ai];
      uint64_t ui = uid0[i];
      for (int aj = 0; aj < n_aw0; ++aj) {
        int j = act0[aj];
        if (i == j) continue;
        float w_cur = d_W_T[syn_base0 + size_t(j) * n_max + i];
        float w_ref = sd9_birth_weight_ref(bseed0, n_init, i, j, ui, uid0[j]);
        local_dw += fabsf(w_cur - w_ref);
      }
    }
    s_wdelta_part[tid] = local_dw;
    __syncthreads();
    if (tid == 0) {
      float w_l1_delta = 0.0f;
      for (int k = 0; k < GPU_BLOCK_THREADS; ++k) w_l1_delta += s_wdelta_part[k];
      const OrganismBody &ag = s_world.agents[0];
      GpuV94WorldResult r{};
      r.cum_net_energy          = ag.cum_net_energy;
      r.energy_final            = ag.energy;
      r.total_brain_atp         = ag.total_brain_atp;
      r.total_ingested          = ag.total_ingested;
      r.spawned_food_energy     = s_world.total_spawned_food_energy;
      r.remaining_edible_energy = s_world.remaining_edible_energy();
      r.weight_l1_delta         = w_l1_delta;
      r.ticks_alive             = ag.ticks_alive;
      r.repro_count             = ag.repro_count;
      r.food_eaten              = ag.food_eaten;
      r.toxin_eaten             = ag.toxin_eaten;
      r.awake_final             = n_aw0;
      r.mitosis_total           = s_mitosis_tot;
      r.apoptosis_total         = s_apoptosis_tot;
      float fit                 = sd9_physical_fitness(ag);
      r.fitness                 = isfinite(fit) ? fit : -1e6f;
      out_res[life_id]          = r;
    }
  }
}

// ============================================================================
// Kernel 2: 16-D Causal Continuous Sensory Stream Kernel (Exact Bridge Parity!)
// ============================================================================
__global__ void eval_v94_stream_kernel(
    const float *__restrict__ pop_dna,
    int pop, int streams, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int n_ticks, int sil_ticks,
    int enable_wire_perm, uint64_t gen_seed,
    float *__restrict__ d_W_T,
    float *__restrict__ d_S1_T,
    float *__restrict__ d_S2_T,
    GpuV94StreamResult *__restrict__ out_res)
{
  const int life_id = blockIdx.x;
  const int total_lives = pop * streams;
  if (life_id >= total_lives) return;

  const int cand_id   = life_id / streams;
  const int stream_id = life_id % streams;
  const int tid       = threadIdx.x;

  __shared__ GpuDnaV94Smem s_dna;
  __shared__ float         s_u[GPU_STREAM_MAX_N];
  __shared__ float         s_h[GPU_STREAM_MAX_N];
  __shared__ float         s_hprev[GPU_STREAM_MAX_N];
  __shared__ float         s_cur[GPU_STREAM_MAX_N];
  __shared__ float         s_rate[GPU_STREAM_MAX_N];
  __shared__ float         s_trophic[GPU_STREAM_MAX_N];
  __shared__ float         s_dend[GPU_STREAM_MAX_N];
  __shared__ uint64_t      s_uid[GPU_STREAM_MAX_N];
  __shared__ uint8_t       s_alive[GPU_STREAM_MAX_N];
  __shared__ int           s_active_idx[GPU_STREAM_MAX_N];
  __shared__ int           s_perm[GPU_STREAM_D];
  __shared__ float         s_freq[4];
  __shared__ float         s_phase[4];
  __shared__ float         s_mix[GPU_STREAM_D][4];
  __shared__ float         s_x_bnd[GPU_STREAM_D];
  __shared__ float         s_targ[GPU_STREAM_D];
  __shared__ int           s_n_awake;
  __shared__ int           s_n_hid;
  __shared__ float         s_wdelta_part[GPU_BLOCK_THREADS];

  const float *src_dna = &pop_dna[size_t(cand_id) * dna_floats];
  if (tid == 0) {
    s_dna.H_c = hc;
    s_dna.H_l = hl;
  }
  const int n_cw1 = hc * SD9_C_IN;
  const int n_cw2 = SD9_C_OUT * hc;
  const int n_lw1 = hl * SD9_L_IN;
  const int n_lw2 = SD9_L_OUT * hl;
  const int off_cw2 = n_cw1;
  const int off_lw1 = off_cw2 + n_cw2;
  const int off_lw2 = off_lw1 + n_lw1;

  for (int i = tid; i < n_cw1; i += GPU_BLOCK_THREADS) s_dna.c_w1[i] = src_dna[i];
  for (int i = tid; i < n_cw2; i += GPU_BLOCK_THREADS) s_dna.c_w2[i] = src_dna[off_cw2 + i];
  for (int i = tid; i < n_lw1; i += GPU_BLOCK_THREADS) s_dna.l_w1[i] = src_dna[off_lw1 + i];
  for (int i = tid; i < n_lw2; i += GPU_BLOCK_THREADS) s_dna.l_w2[i] = src_dna[off_lw2 + i];

  const uint64_t seed  = sd9_world_seed(gen_seed, stream_id);
  const uint64_t bseed = sd9_mix64(seed ^ 0x55551111ULL);
  const int n_init = (GPU_STREAM_D + n_init_hid > n_max) ? n_max : (GPU_STREAM_D + n_init_hid);
  const size_t nn = size_t(n_max) * size_t(n_max);
  const size_t syn_base = size_t(life_id) * nn;

  if (tid == 0) {
    for (int i = 0; i < GPU_STREAM_D; ++i) s_perm[i] = i;
    if (enable_wire_perm) {
      uint64_t ps = sd9_mix64(seed ^ 0x1234abcdULL);
      for (int i = GPU_STREAM_D - 1; i > 0; --i) {
        ps = sd9_mix64(ps + 0x9e3779b97f4a7c15ULL);
        int j = int(ps % uint64_t(i + 1));
        int tmp = s_perm[i]; s_perm[i] = s_perm[j]; s_perm[j] = tmp;
      }
    }
    for (int k = 0; k < 4; ++k) {
      s_freq[k]  = 0.14f + 0.18f * sd9_u01(sd9_mix64(seed + uint64_t(k * 17 + 3)));
      s_phase[k] = 6.2831853f * sd9_u01(sd9_mix64(seed + uint64_t(k * 29 + 7)));
    }
    for (int c = 0; c < GPU_STREAM_D; ++c) {
      float n2 = 0.0f;
      for (int k = 0; k < 4; ++k) {
        s_mix[c][k] = sd9_hash_normal(seed + 101ULL, uint64_t(c * 7 + k));
        n2 += s_mix[c][k] * s_mix[c][k];
      }
      float inv = 1.0f / sqrtf(n2 + 1e-8f);
      for (int k = 0; k < 4; ++k) s_mix[c][k] *= inv;
    }
    s_n_awake = n_init;
    s_n_hid   = n_init - GPU_STREAM_D;
  }

  for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
    uint8_t al = (i < n_init) ? uint8_t(1) : uint8_t(0);
    uint64_t ui = sd9_mix64(bseed ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
    s_alive[i] = al; s_uid[i] = ui;
    s_u[i] = 0.0f; s_h[i] = 0.0f; s_hprev[i] = 0.0f; s_cur[i] = 0.0f;
    s_rate[i] = 0.0f; s_trophic[i] = 0.0f; s_dend[i] = 0.0f;
    s_active_idx[i] = (i < n_init) ? i : 0;
  }
  __syncthreads();

  for (int j = 0; j < n_max; ++j) {
    uint8_t al_j = s_alive[j];
    uint64_t uj = s_uid[j];
    for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
      size_t idx = syn_base + size_t(j) * n_max + i;
      d_S1_T[idx] = 0.0f;
      d_S2_T[idx] = 0.0f;
      if (al_j && s_alive[i] && i != j) {
        d_W_T[idx] = 0.35f * sd9_hash_normal(s_uid[i], uj);
      } else {
        d_W_T[idx] = 0.0f;
      }
    }
  }
  __syncthreads();

  const int qlen = n_ticks / 4;
  float cos_q1 = 0.0f, cos_q4 = 0.0f, mse_q1 = 0.0f, mse_q4 = 0.0f, var_q1 = 0.0f, var_q4 = 0.0f;
  int cnt_q1 = 0, cnt_q4 = 0;
  float act_rms_sum = 0.0f, sil_rms_sum = 0.0f;
  int act_cnt = 0, sil_cnt = 0;
  const BrainEnergyConfig ecfg = BrainEnergyConfig::defaults();

  for (int t = 0; t < n_ticks + sil_ticks; ++t) {
    const int n_aw = s_n_awake;
    const bool is_sil = (t >= n_ticks);
    if (tid == 0) {
      float lat[4];
      for (int k = 0; k < 4; ++k) lat[k] = is_sil ? 0.0f : sinf(s_phase[k] + float(t) * s_freq[k]);
      for (int c = 0; c < GPU_STREAM_D; ++c) {
        float v = 0.0f;
        for (int k = 0; k < 4; ++k) v += s_mix[c][k] * lat[k];
        s_targ[c] = v;
        s_x_bnd[s_perm[c]] = v;
      }
    }
    __shared__ float s_inv_rms_sk;
    for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
      s_hprev[i] = s_h[i];
    }
    __syncthreads();
    if (tid == 0) {
      float ep = 0.0f;
      for (int i = 0; i < n_max; ++i) ep = __fmaf_rn(s_hprev[i], s_hprev[i], ep);
      s_inv_rms_sk = 1.0f / sqrtf(ep + 1.0f);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms_sk;

    // Pre-observation activity-normalized synaptic current I[i]
    for (int ai = tid; ai < n_aw; ai += GPU_BLOCK_THREADS) {
      int i = s_active_idx[ai];
      float acc = 0.0f;
      for (int aj = 0; aj < n_aw; ++aj) {
        int j = s_active_idx[aj];
        float hj = s_hprev[j];
        if (hj == 0.0f) continue;
        acc = __fmaf_rn(d_W_T[syn_base + size_t(j) * n_max + i], hj, acc);
      }
      s_cur[i] = acc * inv_rms;
    }
    __syncthreads();

    // Score strictly causal pre-observation s_cur[s_perm[c]] against s_targ[c]
    if (tid == 0) {
      float dot = 0.0f, np2 = 0.0f, nt2 = 0.0f, se = 0.0f;
      for (int c = 0; c < GPU_STREAM_D; ++c) {
        float p = s_cur[s_perm[c]];
        float y = s_targ[c];
        dot += p * y; np2 += p * p; nt2 += y * y;
        float d = p - y; se += d * d;
      }
      float mse = se / float(GPU_STREAM_D);
      float rms = sqrtf(np2 / float(GPU_STREAM_D));
      if (!is_sil && t >= 2) {
        float cs = (np2 > 1e-12f && nt2 > 1e-12f) ? (dot / sqrtf(np2 * nt2)) : 0.0f;
        if (t < qlen) {
          cos_q1 += cs; mse_q1 += mse; var_q1 += nt2 / float(GPU_STREAM_D); cnt_q1++;
        } else if (t >= n_ticks - qlen) {
          cos_q4 += cs; mse_q4 += mse; var_q4 += nt2 / float(GPU_STREAM_D); cnt_q4++;
          act_rms_sum += rms; act_cnt++;
        }
      } else if (is_sil) {
        sil_rms_sum += rms; sil_cnt++;
      }
    }

    // Vertex Cell C_theta (blood_dE = 0, blood_E = 0 -> 100% local self-supervised!)
    for (int ai = tid; ai < n_aw; ai += GPU_BLOCK_THREADS) {
      int i = s_active_idx[ai];
      float x_in = (i < GPU_STREAM_D) ? s_x_bnd[i] : 0.0f;
      float leak, drv, th, namp, rdec, tr, dn;
      s_dna.eval_vertex(s_u[i], s_cur[i], x_in, s_hprev[i], s_rate[i], 0.0f, 0.0f,
                        leak, drv, th, namp, rdec, tr, dn);
      float eps = sd9_hash_normal(s_uid[i], uint64_t(t) + 1ULL);
      float un  = sd9_clamp(__fmaf_rn(1.0f - leak, s_u[i], __fmaf_rn(namp, eps, drv)), -5.0f, 5.0f);
      float hn  = 0.0f;
      if (un > th)       hn = sd9_tanh(un - th);
      else if (un < -th) hn = sd9_tanh(un + th);
      s_u[i]       = un;
      s_h[i]       = hn;
      s_rate[i]    = __fmaf_rn(rdec, s_rate[i], (1.0f - rdec) * sd9_abs(hn));
      s_trophic[i] = tr;
      s_dend[i]    = dn;
    }
    __syncthreads();

    // Edge Cell L_phi (blood_dE = 0, muP 32 / n_aw fan-in scaling!)
    const float mup_dw_scale = inv_rms;
    for (int ai = tid; ai < n_aw; ai += GPU_BLOCK_THREADS) {
      int i = s_active_idx[ai];
      const float hi = s_h[i], ui = s_u[i], ci = s_cur[i], di = s_dend[i];
      for (int aj = 0; aj < n_aw; ++aj) {
        int j = s_active_idx[aj];
        if (i == j) continue;
        size_t idx = syn_base + size_t(j) * n_max + i;
        float wij  = d_W_T[idx];
        float s1ij = d_S1_T[idx];
        float s2ij = d_S2_T[idx];
        float dw, ds1, ds2;
        s_dna.eval_edge(s_hprev[j], hi, ui, ci, di, wij, s1ij, s2ij, 0.0f, dw, ds1, ds2);
        d_W_T[idx]  = sd9_clamp(wij  + mup_dw_scale * dw, -4.0f, 4.0f);
        d_S1_T[idx] = sd9_clamp(s1ij + ds1, -4.0f, 4.0f);
        d_S2_T[idx] = sd9_clamp(s2ij + ds2, -4.0f, 4.0f);
      }
    }
    __syncthreads();

    // Exact apoptosis parity with StreamBrainV9::step() (raw_E = 0 -> mitosis off, apoptosis active!)
    if (tid == 0) {
      bool dirty = false;
      for (int ai = 0; ai < n_aw; ++ai) {
        int i = s_active_idx[ai];
        if (i < GPU_STREAM_D) continue;
        if (s_h[i] == 0.0f && s_rate[i] < 1e-3f && s_trophic[i] < ecfg.apoptosis_th) {
          s_alive[i] = uint8_t(0);
          s_u[i] = s_h[i] = s_hprev[i] = s_cur[i] = s_rate[i] = s_trophic[i] = s_dend[i] = 0.0f;
          for (int m = 0; m < n_max; ++m) {
            d_W_T[syn_base + size_t(i) * n_max + m] = 0.0f;
            d_W_T[syn_base + size_t(m) * n_max + i] = 0.0f;
            d_S1_T[syn_base + size_t(i) * n_max + m] = 0.0f;
            d_S1_T[syn_base + size_t(m) * n_max + i] = 0.0f;
            d_S2_T[syn_base + size_t(i) * n_max + m] = 0.0f;
            d_S2_T[syn_base + size_t(m) * n_max + i] = 0.0f;
          }
          s_n_hid--;
          dirty = true;
        }
      }
      if (dirty) {
        int cnt = 0;
        for (int i = 0; i < n_max; ++i) if (s_alive[i]) s_active_idx[cnt++] = i;
        for (int i = cnt; i < n_max; ++i) s_active_idx[i] = 0;
        s_n_awake = cnt;
      }
    }
    __syncthreads();
  }

  const int n_aw_end = s_n_awake;
  float local_dw = 0.0f;
  for (int ai = tid; ai < n_aw_end; ai += GPU_BLOCK_THREADS) {
    int i = s_active_idx[ai];
    uint64_t ui = s_uid[i];
    for (int aj = 0; aj < n_aw_end; ++aj) {
      int j = s_active_idx[aj];
      if (i == j) continue;
      float w_cur = d_W_T[syn_base + size_t(j) * n_max + i];
      float w_ref = sd9_birth_weight_ref(bseed, n_init, i, j, ui, s_uid[j]);
      local_dw += fabsf(w_cur - w_ref);
    }
  }
  s_wdelta_part[tid] = local_dw;
  __syncthreads();
  if (tid == 0) {
    float w_l1_delta = 0.0f;
    for (int k = 0; k < GPU_BLOCK_THREADS; ++k) w_l1_delta += s_wdelta_part[k];
    GpuV94StreamResult r{};
    r.cos_q1 = cnt_q1 ? (cos_q1 / float(cnt_q1)) : 0.0f;
    r.cos_q4 = cnt_q4 ? (cos_q4 / float(cnt_q4)) : 0.0f;
    r.mse_q1 = cnt_q1 ? (mse_q1 / float(cnt_q1)) : 0.0f;
    r.mse_q4 = cnt_q4 ? (mse_q4 / float(cnt_q4)) : 0.0f;
    r.r2_q1  = (cnt_q1 && var_q1 > 1e-12f) ? (1.0f - mse_q1 / var_q1) : 0.0f;
    r.r2_q4  = (cnt_q4 && var_q4 > 1e-12f) ? (1.0f - mse_q4 / var_q4) : 0.0f;
    float act_rms = act_cnt ? (act_rms_sum / float(act_cnt)) : 1e-8f;
    float sil_rms = sil_cnt ? (sil_rms_sum / float(sil_cnt)) : 0.0f;
    r.ood_silence_ratio = sil_rms / (act_rms + 1e-8f);
    r.weight_l1_delta   = w_l1_delta;
    r.awake_final       = n_aw_end;
    r.mitosis_total     = 0;
    out_res[life_id] = r;
  }
}

struct GpuV94Workspace {
  int cap_pop, cap_worlds, cap_n_max, cap_agents, cap_dna_floats;
  float                 *d_dna;
  float                 *d_W_T;
  float                 *d_S1_T;
  float                 *d_S2_T;
  GpuV94AgentNodeState  *d_nodes;
  GpuV94WorldResult     *d_world_res;
  GpuV94StreamResult    *d_stream_res;
};

extern "C" {

int v94_gpu_dna_floats(int hc, int hl) { return StreamDNAv9::float_count(hc, hl); }
int v94_gpu_has_dendrite() {
#ifdef SD94_NO_DENDRITE
  return 0;
#else
  return 1;
#endif
}

GpuV94Workspace *v94_gpu_create(int pop, int worlds, int dna_floats, int n_max, int num_agents) {
  if (pop <= 0 || worlds <= 0 || dna_floats <= 0 || n_max < 16 || n_max > GPU_STREAM_MAX_N ||
      (n_max % SD9_TILE) != 0 || num_agents < 1 || num_agents > GPU_MAX_AGENTS_K) {
    return nullptr;
  }
  auto *ws = new GpuV94Workspace();
  ws->cap_pop = pop; ws->cap_worlds = worlds; ws->cap_n_max = n_max;
  ws->cap_agents = num_agents; ws->cap_dna_floats = dna_floats;
  ws->d_dna = ws->d_W_T = ws->d_S1_T = ws->d_S2_T = nullptr;
  ws->d_nodes = nullptr; ws->d_world_res = nullptr; ws->d_stream_res = nullptr;

  size_t total_lives = size_t(pop) * size_t(worlds);
  size_t total_syn   = total_lives * size_t(num_agents) * size_t(n_max) * size_t(n_max);
  if (cudaMalloc(&ws->d_dna,        size_t(pop) * size_t(dna_floats) * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&ws->d_W_T,        total_syn * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&ws->d_S1_T,       total_syn * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&ws->d_S2_T,       total_syn * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&ws->d_nodes,      total_lives * size_t(num_agents) * sizeof(GpuV94AgentNodeState)) != cudaSuccess ||
      cudaMalloc(&ws->d_world_res,  total_lives * sizeof(GpuV94WorldResult)) != cudaSuccess ||
      cudaMalloc(&ws->d_stream_res, total_lives * sizeof(GpuV94StreamResult)) != cudaSuccess) {
    cudaFree(ws->d_dna); cudaFree(ws->d_W_T); cudaFree(ws->d_S1_T); cudaFree(ws->d_S2_T);
    cudaFree(ws->d_nodes); cudaFree(ws->d_world_res); cudaFree(ws->d_stream_res);
    delete ws;
    return nullptr;
  }
  return ws;
}

void v94_gpu_destroy(GpuV94Workspace *ws) {
  if (!ws) return;
  cudaFree(ws->d_dna); cudaFree(ws->d_W_T); cudaFree(ws->d_S1_T); cudaFree(ws->d_S2_T);
  cudaFree(ws->d_nodes); cudaFree(ws->d_world_res); cudaFree(ws->d_stream_res);
  delete ws;
}

int v94_gpu_eval_world_gen(
    GpuV94Workspace *ws, const float *h_pop_dna,
    int pop, int worlds, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, int max_ticks, int num_agents,
    int backward_mix, uint64_t gen_seed, GpuV94WorldResult *h_out_res) {
  if (!ws || !h_pop_dna || !h_out_res) return -1;
  if (pop <= 0 || worlds <= 0 || pop > ws->cap_pop || worlds > ws->cap_worlds) return -2;
  if (hc <= 0 || hl <= 0 || hc > GPU_MAX_H_SMEM || hl > GPU_MAX_H_SMEM) return -3;
  if (dna_floats != StreamDNAv9::float_count(hc, hl) || dna_floats > ws->cap_dna_floats) return -4;
  if (n_max < W9_N_BND || n_max > GPU_WORLD_MAX_NODES || n_max > ws->cap_n_max || (n_max % SD9_TILE) != 0) return -5;
  if (n_init_hid < 0 || n_init_hid > n_max - W9_N_BND) return -5;
  if (num_agents < 1 || num_agents > ws->cap_agents || stage < 1 || stage > 6 || max_ticks <= 0) return -6;

  size_t total_lives = size_t(pop) * size_t(worlds);
  if (cudaMemcpy(ws->d_dna, h_pop_dna, size_t(pop) * size_t(dna_floats) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
    return -7;

  eval_v94_world_kernel<<<int(total_lives), GPU_BLOCK_THREADS>>>(
      ws->d_dna, pop, worlds, dna_floats, hc, hl,
      n_max, n_init_hid, stage, max_ticks, num_agents,
      backward_mix, gen_seed, ws->d_W_T, ws->d_S1_T, ws->d_S2_T, ws->d_nodes, ws->d_world_res);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) { std::fprintf(stderr, "[v94_gpu world] launch: %s\n", cudaGetErrorString(err)); return -8; }
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) { std::fprintf(stderr, "[v94_gpu world] sync: %s\n", cudaGetErrorString(err)); return -9; }
  if (cudaMemcpy(h_out_res, ws->d_world_res, total_lives * sizeof(GpuV94WorldResult), cudaMemcpyDeviceToHost) != cudaSuccess)
    return -10;
  for (size_t i = 0; i < total_lives; ++i) {
    if (!std::isfinite(h_out_res[i].fitness) || !std::isfinite(h_out_res[i].cum_net_energy)) return -11;
  }
  return 0;
}

int v94_gpu_eval_stream_gen(
    GpuV94Workspace *ws, const float *h_pop_dna,
    int pop, int streams, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int n_ticks, int sil_ticks,
    int enable_wire_perm, uint64_t gen_seed, GpuV94StreamResult *h_out_res) {
  if (!ws || !h_pop_dna || !h_out_res) return -1;
  if (pop <= 0 || streams <= 0 || pop > ws->cap_pop || streams > ws->cap_worlds) return -2;
  if (hc <= 0 || hl <= 0 || hc > GPU_MAX_H_SMEM || hl > GPU_MAX_H_SMEM) return -3;
  if (dna_floats != StreamDNAv9::float_count(hc, hl) || dna_floats > ws->cap_dna_floats) return -4;
  if (n_max < GPU_STREAM_D || n_max > GPU_STREAM_MAX_N || n_max > ws->cap_n_max || (n_max % SD9_TILE) != 0) return -5;
  if (n_init_hid < 0 || n_init_hid > n_max - GPU_STREAM_D || n_ticks < 16 || sil_ticks < 0) return -6;

  size_t total_lives = size_t(pop) * size_t(streams);
  if (cudaMemcpy(ws->d_dna, h_pop_dna, size_t(pop) * size_t(dna_floats) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
    return -7;

  eval_v94_stream_kernel<<<int(total_lives), GPU_BLOCK_THREADS>>>(
      ws->d_dna, pop, streams, dna_floats, hc, hl,
      n_max, n_init_hid, n_ticks, sil_ticks,
      enable_wire_perm, gen_seed, ws->d_W_T, ws->d_S1_T, ws->d_S2_T, ws->d_stream_res);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) { std::fprintf(stderr, "[v94_gpu stream] launch: %s\n", cudaGetErrorString(err)); return -8; }
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) { std::fprintf(stderr, "[v94_gpu stream] sync: %s\n", cudaGetErrorString(err)); return -9; }
  if (cudaMemcpy(h_out_res, ws->d_stream_res, total_lives * sizeof(GpuV94StreamResult), cudaMemcpyDeviceToHost) != cudaSuccess)
    return -10;
  for (size_t i = 0; i < total_lives; ++i) {
    if (!std::isfinite(h_out_res[i].cos_q4) || !std::isfinite(h_out_res[i].r2_q4)) return -11;
  }
  return 0;
}

void v94_gpu_duplicate_dna_2x(
    const float *src, int hc, int hl, float *dst, float jitter_eps, uint64_t seed) {
  StreamDNAv9::duplicate_2x(src, hc, hl, dst, jitter_eps, seed);
}

} // extern "C"
