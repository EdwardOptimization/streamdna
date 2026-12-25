// ============================================================================
// StreamDNA v9.0 — Extreme-Throughput 100% GPU-Resident CUDA Evolution Engine
//
// Performance & Parity Contract (RTX 5090 / Blackwell Optimized):
//   * Supports variable DNA widths H_c, H_l up to 96 (1 KB -> 2 KB -> 4 KB ->
//     8.3 KB neutral gene duplication H = 10 -> 20 -> 40 -> 80) in __shared__.
//   * Exact algorithmic & seed parity with core/streamdna_v9.hpp + world2d_v9.hpp:
//       - Shared sd9_world_seed() / sd9_brain_seed() derivation
//       - Identical FMA membrane association & post-apoptosis ATP accounting
//       - Stage 5+ real elder online pre-warm (`elder_prewarm_ticks`) before
//         spawning naive focal newborn (agent 0)
//       - Shared sd9_physical_fitness(ag) (ZERO psychological proxy rewards,
//         ZERO internal-state peeking!)
//   * Full bounds, dimension, cudaMemcpy, kernel-launch & isfinite guards.
// ============================================================================

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "core/streamdna_v9.hpp"
#include "core/world2d_v9.hpp"

using namespace streamdna9;

static constexpr int GPU_BLOCK_THREADS = 64;
static constexpr int GPU_MAX_H_SMEM    = 96; // Supports H = 10 -> 20 -> 40 -> 80 (8,320 B) in SRAM
static constexpr int GPU_MAX_N_NODES   = 128;
static constexpr int GPU_MAX_AGENTS_K  = 3;

struct GpuDnaSmem {
  int H_c, H_l;
  float c_w1[GPU_MAX_H_SMEM * SD9_C_IN];
  float c_w2[SD9_C_OUT * GPU_MAX_H_SMEM];
  float l_w1[GPU_MAX_H_SMEM * SD9_L_IN];
  float l_w2[SD9_L_OUT * GPU_MAX_H_SMEM];

  __device__ __forceinline__ void eval_vertex(
      float u_i, float cur_i, float x_in_i, float h_prev_i,
      float rate_i, float blood_dE, float blood_E,
      float &leak_o, float &drive_o, float &th_o,
      float &noise_o, float &rdec_o, float &trophic_o) const {
    float x[SD9_C_IN] = {u_i, cur_i, x_in_i, h_prev_i, rate_i, blood_dE, blood_E, 1.0f};
    float o[SD9_C_OUT] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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
  }

  __device__ __forceinline__ void eval_edge(
      float h_pre, float h_post, float u_post, float cur_post,
      float w_ij, float s1_ij, float s2_ij, float blood_dE,
      float &dw_o, float &ds1_o, float &ds2_o) const {
    float x[SD9_L_IN] = {h_pre, h_post, u_post, cur_post, w_ij, s1_ij, s2_ij, blood_dE, 1.0f};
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
    dw_o  = 0.10f * sd9_tanh(o[0]);
    ds1_o = 0.25f * sd9_tanh(o[1]);
    ds2_o = 0.25f * sd9_tanh(o[2]);
  }
};

struct GpuLifeResult {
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

struct GpuAgentNodeState {
  float    u[GPU_MAX_N_NODES];
  float    h[GPU_MAX_N_NODES];
  float    h_prev[GPU_MAX_N_NODES];
  float    cur[GPU_MAX_N_NODES];
  float    rate[GPU_MAX_N_NODES];
  float    trophic[GPU_MAX_N_NODES];
  uint64_t uid[GPU_MAX_N_NODES];
  uint8_t  alive[GPU_MAX_N_NODES];
  int      active_idx[GPU_MAX_N_NODES];
  int      n_awake;
  int      n_hid;
  uint64_t tick;
};

__global__ void eval_v9_phylogeny_kernel(
    const float *__restrict__ pop_dna,
    int pop, int worlds, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, int max_ticks, int num_agents,
    int backward_mix, uint64_t gen_seed,
    float *__restrict__ d_W_T,
    float *__restrict__ d_S1_T,
    float *__restrict__ d_S2_T,
    GpuAgentNodeState *__restrict__ d_nodes,
    GpuLifeResult *__restrict__ out_res)
{
  const int life_id = blockIdx.x;
  const int total_lives = pop * worlds;
  if (life_id >= total_lives) return;

  const int cand_id  = life_id / worlds;
  const int world_id = life_id % worlds;
  const int tid      = threadIdx.x;
  // Backward-inclusive multi-stage sampling: 5/8 worlds at target stage, 3/8 cycling ALL prior Stages 1..(stage-1)
  // uniformly across generations via gen_seed (identical across all candidates within each generation!).
  const int prior_off = (stage >= 2) ? int(gen_seed % uint64_t(stage - 1)) : 0;
  const int w_stage   = (backward_mix != 0 && stage >= 2 && (world_id & 7) >= 5)
      ? (1 + ((prior_off + (world_id / 8) * 3 + ((world_id & 7) - 5)) % (stage - 1)))
      : stage;
  const int na_cap   = (num_agents < 1) ? 1 : (num_agents > GPU_MAX_AGENTS_K ? GPU_MAX_AGENTS_K : num_agents);
  const int na       = (w_stage >= 5) ? na_cap : 1;

  __shared__ GpuDnaSmem s_dna;
  __shared__ World2DV9  s_world;
  __shared__ float      s_x_bnd[W9_N_BND];
  __shared__ float      s_raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  __shared__ float      s_brain_atp[W9_MAX_AGENTS];
  __shared__ float      s_u[GPU_MAX_N_NODES];
  __shared__ float      s_h[GPU_MAX_N_NODES];
  __shared__ float      s_hprev[GPU_MAX_N_NODES];
  __shared__ float      s_cur[GPU_MAX_N_NODES];
  __shared__ float      s_rate[GPU_MAX_N_NODES];
  __shared__ float      s_trophic[GPU_MAX_N_NODES];
  __shared__ uint64_t   s_uid[GPU_MAX_N_NODES];
  __shared__ uint8_t    s_alive[GPU_MAX_N_NODES];
  __shared__ int        s_active_idx[GPU_MAX_N_NODES];
  __shared__ float      s_spike_red[GPU_BLOCK_THREADS];
  __shared__ float      s_spike_tot;
  __shared__ int        s_n_awake;
  __shared__ int        s_n_hid;
  __shared__ int        s_best_p;
  __shared__ int        s_dorm_k;
  __shared__ int        s_mitosis_tot;
  __shared__ int        s_apoptosis_tot;
  __shared__ int        s_prewarm_ticks;
  __shared__ uint64_t   s_brain_tick;

  // 1. Cooperative load of candidate DNA into __shared__ SRAM (supports up to H=96 / 9.9 KB)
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

  // 2. Shared deterministic world seed (exact parity with CPU bridge!)
  const uint64_t world_seed = sd9_world_seed(gen_seed, world_id);
  if (tid == 0) {
    WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(w_stage);
    s_world.init_world(world_seed, wcfg, na);
    s_prewarm_ticks = (w_stage >= 5 && na >= 2) ? wcfg.elder_prewarm_ticks : 0;
  }
  __syncthreads();

  const BrainEnergyConfig ecfg = BrainEnergyConfig::defaults();
  const int n_init = (W9_N_BND + n_init_hid > n_max) ? n_max : (W9_N_BND + n_init_hid);
  const float w_scale = 1.0f / sqrtf(float(n_init > 1 ? n_init : 1));
  const size_t nn = size_t(n_max) * size_t(n_max);

  // 3. Initialize all agents' brains (exact sd9_brain_seed parity + full active_idx tail zero-init)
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
          d_W_T[idx] = 0.25f * w_scale * sd9_hash_normal(s_uid[i], uj);
        } else {
          d_W_T[idx] = 0.0f;
        }
      }
    }
    if (na > 1) {
      GpuAgentNodeState &ns = d_nodes[ag_slot];
      for (int i = tid; i < GPU_MAX_N_NODES; i += GPU_BLOCK_THREADS) {
        if (i < n_max) {
          ns.u[i] = s_u[i]; ns.h[i] = s_h[i]; ns.h_prev[i] = s_hprev[i];
          ns.cur[i] = s_cur[i]; ns.rate[i] = s_rate[i]; ns.trophic[i] = s_trophic[i];
          ns.uid[i] = s_uid[i]; ns.alive[i] = s_alive[i]; ns.active_idx[i] = s_active_idx[i];
        } else {
          ns.u[i] = 0.0f; ns.h[i] = 0.0f; ns.h_prev[i] = 0.0f;
          ns.cur[i] = 0.0f; ns.rate[i] = 0.0f; ns.trophic[i] = 0.0f;
          ns.uid[i] = 0ULL; ns.alive[i] = 0; ns.active_idx[i] = 0;
        }
      }
      if (tid == 0) { ns.n_awake = s_n_awake; ns.n_hid = s_n_hid; ns.tick = 0; }
    }
    __syncthreads();
  }

  // 4. Fused GPU-Resident Rollout: [0..prewarm-1] elders live & learn online, then focal spawns!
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
        const GpuAgentNodeState &ns = d_nodes[ag_slot];
        for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
          s_u[i] = ns.u[i]; s_h[i] = ns.h[i]; s_hprev[i] = ns.h_prev[i];
          s_cur[i] = ns.cur[i]; s_rate[i] = ns.rate[i]; s_trophic[i] = ns.trophic[i];
          s_uid[i] = ns.uid[i]; s_alive[i] = ns.alive[i]; s_active_idx[i] = ns.active_idx[i];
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

      // 4.1 Shift h -> h_prev
      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) s_hprev[i] = s_h[i];
      __syncthreads();

      // 4.2 Coalesced Synaptic Current I[i] = sum_{j in active_idx} W_T[j, i] * h_prev[j]
      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
        if (!s_alive[i]) { s_cur[i] = 0.0f; continue; }
        float acc = 0.0f;
        for (int aj = 0; aj < n_aw; ++aj) {
          int j = s_active_idx[aj];
          float hj = s_hprev[j];
          if (hj == 0.0f) continue;
          acc = __fmaf_rn(d_W_T[syn_base + size_t(j) * n_max + i], hj, acc);
        }
        s_cur[i] = acc;
      }
      __syncthreads();

      // 4.3 Parallel Homogeneous Vertex Cell C_theta (exact FMA association parity!)
      float local_spike = 0.0f;
      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
        if (!s_alive[i]) {
          s_u[i] = 0.0f; s_h[i] = 0.0f; s_rate[i] = 0.0f; s_trophic[i] = 0.0f;
          continue;
        }
        float x_in = (i < W9_N_BND) ? s_x_bnd[i] : 0.0f;
        float leak, drv, th, namp, rdec, tr;
        s_dna.eval_vertex(s_u[i], s_cur[i], x_in, s_hprev[i], s_rate[i], blood_dE, blood_E,
                          leak, drv, th, namp, rdec, tr);
        float eps = sd9_hash_normal(s_uid[i], btick + 1ULL);
        float un  = sd9_clamp(__fmaf_rn(1.0f - leak, s_u[i], __fmaf_rn(namp, eps, drv)), -5.0f, 5.0f);
        float hn  = 0.0f;
        if (un > th)       hn = sd9_tanh(un - th);
        else if (un < -th) hn = sd9_tanh(un + th);
        s_u[i]       = un;
        s_h[i]       = hn;
        s_rate[i]    = __fmaf_rn(rdec, s_rate[i], (1.0f - rdec) * sd9_abs(hn));
        s_trophic[i] = tr;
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

      // 4.4 Coalesced Parallel Signed Edge Cell L_phi (strictly awake edges ONLY!)
      for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
        if (!s_alive[i]) continue;
        const float hi = s_h[i], ui = s_u[i], ci = s_cur[i];
        for (int aj = 0; aj < n_aw; ++aj) {
          int j = s_active_idx[aj];
          if (i == j) continue;
          size_t idx = syn_base + size_t(j) * n_max + i;
          float wij  = d_W_T[idx];
          float s1ij = d_S1_T[idx];
          float s2ij = d_S2_T[idx];
          float dw, ds1, ds2;
          s_dna.eval_edge(s_hprev[j], hi, ui, ci, wij, s1ij, s2ij, blood_dE, dw, ds1, ds2);
          d_W_T[idx]  = sd9_clamp(wij  + dw,  -4.0f, 4.0f);
          d_S1_T[idx] = sd9_clamp(s1ij + ds1, -4.0f, 4.0f);
          d_S2_T[idx] = sd9_clamp(s2ij + ds2, -4.0f, 4.0f);
        }
      }
      __syncthreads();

      // 4.5 Mitosis Selection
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
        if (best_p >= 0 && raw_E >= ecfg.mitosis_cost) {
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
            s_uid[dorm_k]     = sd9_mix64(s_uid[best_p] ^ ((btick + 1ULL) * 0x9e3779b97f4a7c15ULL));
            s_n_hid++;
            if (a == 0) s_mitosis_tot++;
          }
        }
        s_best_p = best_p;
        s_dorm_k = dorm_k;
      }
      __syncthreads();

      // Parallel zero-shock mitosis synapse attachment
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
                          + 0.05f * sd9_hash_normal(udk, s_uid[m]);
          } else {
            d_W_T[in_idx] = 0.0f;
          }
        }
      }
      __syncthreads();

      // 4.6 Apoptosis + Compact active_idx Rebuild + POST-APOPTOSIS Physical Brain ATP (Exact CPU Parity!)
      if (tid == 0) {
        bool dirty = (s_dorm_k >= 0);
        for (int ai = 0; ai < n_aw; ++ai) {
          int i = s_active_idx[ai];
          if (i < W9_N_BND || i == s_dorm_k) continue;
          if (s_h[i] == 0.0f && s_rate[i] < 1e-3f && s_trophic[i] < ecfg.apoptosis_th) {
            s_alive[i] = uint8_t(0);
            s_u[i] = s_h[i] = s_hprev[i] = s_cur[i] = s_rate[i] = s_trophic[i] = 0.0f;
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
        // Strictly AFTER apoptosis (preserving pre-growth active_edges evaluated this tick!)
        int active_edges = n_aw * (n_aw > 0 ? n_aw - 1 : 0);
        float mit_paid = (s_dorm_k >= 0) ? ecfg.mitosis_cost : 0.0f;
        s_brain_atp[a] = ecfg.c_cell_maint * float(s_n_hid)
                       + ecfg.c_spike_cost * s_spike_tot
                       + ecfg.c_syn_cost * float(active_edges)
                       + mit_paid;
        s_brain_tick = btick + 1ULL;
      }
      __syncthreads();

      if (na > 1) {
        GpuAgentNodeState &ns = d_nodes[ag_slot];
        for (int i = tid; i < n_max; i += GPU_BLOCK_THREADS) {
          ns.u[i] = s_u[i]; ns.h[i] = s_h[i]; ns.h_prev[i] = s_hprev[i];
          ns.cur[i] = s_cur[i]; ns.rate[i] = s_rate[i]; ns.trophic[i] = s_trophic[i];
          ns.uid[i] = s_uid[i]; ns.alive[i] = s_alive[i]; ns.active_idx[i] = s_active_idx[i];
        }
        if (tid == 0) { ns.n_awake = s_n_awake; ns.n_hid = s_n_hid; ns.tick = s_brain_tick; }
        __syncthreads();
      }
    }

    if (tid == 0) s_world.step_world(s_raw_motors, s_brain_atp);
    __syncthreads();
  }

  // 5. Compute lightweight awake-synapse plasticity checksum & write immutable physical fitness!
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
      GpuLifeResult r{};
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

struct GpuV9Workspace {
  int cap_pop, cap_worlds, cap_n_max, cap_agents, cap_dna_floats;
  float             *d_dna;
  float             *d_W_T;
  float             *d_S1_T;
  float             *d_S2_T;
  GpuAgentNodeState *d_nodes;
  GpuLifeResult     *d_res;
};

extern "C" {

int v9_gpu_max_h() { return GPU_MAX_H_SMEM; }
int v9_gpu_max_n() { return GPU_MAX_N_NODES; }

GpuV9Workspace *v9_gpu_create(int pop, int worlds, int dna_floats, int n_max, int num_agents) {
  if (pop <= 0 || worlds <= 0 || dna_floats <= 0 || n_max < W9_N_BND || n_max > GPU_MAX_N_NODES ||
      (n_max % SD9_TILE) != 0 || num_agents < 1 || num_agents > GPU_MAX_AGENTS_K) {
    return nullptr;
  }
  auto *ws = new GpuV9Workspace();
  ws->cap_pop        = pop;
  ws->cap_worlds     = worlds;
  ws->cap_n_max      = n_max;
  ws->cap_agents     = num_agents;
  ws->cap_dna_floats = dna_floats;
  ws->d_dna = ws->d_W_T = ws->d_S1_T = ws->d_S2_T = nullptr;
  ws->d_nodes = nullptr; ws->d_res = nullptr;

  size_t total_lives = size_t(pop) * size_t(worlds);
  size_t total_syn   = total_lives * size_t(num_agents) * size_t(n_max) * size_t(n_max);
  if (cudaMalloc(&ws->d_dna,   size_t(pop) * size_t(dna_floats) * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&ws->d_W_T,   total_syn * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&ws->d_S1_T,  total_syn * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&ws->d_S2_T,  total_syn * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&ws->d_nodes, total_lives * size_t(num_agents) * sizeof(GpuAgentNodeState)) != cudaSuccess ||
      cudaMalloc(&ws->d_res,   total_lives * sizeof(GpuLifeResult)) != cudaSuccess) {
    cudaFree(ws->d_dna); cudaFree(ws->d_W_T); cudaFree(ws->d_S1_T);
    cudaFree(ws->d_S2_T); cudaFree(ws->d_nodes); cudaFree(ws->d_res);
    delete ws;
    return nullptr;
  }
  return ws;
}

void v9_gpu_destroy(GpuV9Workspace *ws) {
  if (!ws) return;
  cudaFree(ws->d_dna);
  cudaFree(ws->d_W_T);
  cudaFree(ws->d_S1_T);
  cudaFree(ws->d_S2_T);
  cudaFree(ws->d_nodes);
  cudaFree(ws->d_res);
  delete ws;
}

int v9_gpu_eval_generation(
    GpuV9Workspace *ws, const float *h_pop_dna,
    int pop, int worlds, int dna_floats, int hc, int hl,
    int n_max, int n_init_hid, int stage, int max_ticks, int num_agents,
    int backward_mix, uint64_t gen_seed, GpuLifeResult *h_out_res) {
  if (!ws || !h_pop_dna || !h_out_res) return -1;
  if (pop <= 0 || worlds <= 0 || pop > ws->cap_pop || worlds > ws->cap_worlds) return -2;
  if (hc <= 0 || hl <= 0 || hc > GPU_MAX_H_SMEM || hl > GPU_MAX_H_SMEM) return -3;
  if (dna_floats != StreamDNAv9::float_count(hc, hl) || dna_floats > ws->cap_dna_floats) return -4;
  if (n_max < W9_N_BND || n_max > ws->cap_n_max || (n_max % SD9_TILE) != 0) return -5;
  if (n_init_hid < 0 || n_init_hid > n_max - W9_N_BND) return -5;
  if (num_agents < 1 || num_agents > ws->cap_agents || stage < 1 || stage > 6 || max_ticks <= 0) return -6;
  if (backward_mix != 0 && backward_mix != 1) return -6;

  size_t total_lives = size_t(pop) * size_t(worlds);
  if (cudaMemcpy(ws->d_dna, h_pop_dna, size_t(pop) * size_t(dna_floats) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
    return -7;
  }

  eval_v9_phylogeny_kernel<<<int(total_lives), GPU_BLOCK_THREADS>>>(
      ws->d_dna, pop, worlds, dna_floats, hc, hl,
      n_max, n_init_hid, stage, max_ticks, num_agents,
      backward_mix, gen_seed, ws->d_W_T, ws->d_S1_T, ws->d_S2_T, ws->d_nodes, ws->d_res);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[v9_gpu] launch error: %s\n", cudaGetErrorString(err));
    return -8;
  }
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[v9_gpu] sync error: %s\n", cudaGetErrorString(err));
    return -9;
  }
  if (cudaMemcpy(h_out_res, ws->d_res, total_lives * sizeof(GpuLifeResult), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return -10;
  }
  for (size_t i = 0; i < total_lives; ++i) {
    if (!std::isfinite(h_out_res[i].fitness) || !std::isfinite(h_out_res[i].cum_net_energy)) return -11;
  }
  return 0;
}

void v9_gpu_duplicate_dna_2x(
    const float *src, int hc, int hl, float *dst, float jitter_eps, uint64_t seed) {
  StreamDNAv9::duplicate_2x(src, hc, hl, dst, jitter_eps, seed);
}

} // extern "C"
