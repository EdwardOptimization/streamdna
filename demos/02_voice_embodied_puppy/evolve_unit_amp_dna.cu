// CUDA GPU outer-evolution evaluator for UNMODIFIED core/unified_cortex.hpp (v3.2, 1,292 B).
// Evolves general 20D Euclidean-amplitude motor imitation + 4-phase cyclic gait + 2-phase ballistic
// jump + anti-forgetting + FULL-AMPLITUDE 2-hop silent recall + OOD silence on RANDOM synthetic
// orthogonal bodies & random patterns (ZERO MuJoCo, ZERO Mandarin audio!).
// The evolved 1,292 B DNA then transfers ZERO-SHOT to the real 3D MuJoCo 4.2.0 Voice-Embodied Puppy!

#include "../../core/unified_cortex.hpp"
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>

using Cortex20 = streamdna::UnifiedCortex<20, 20, 0, 32, 256, 32>;

__device__ static void make_rand_pat(streamdna::Rng &rng, float out[20], bool aud_part, bool prop_part, float amp) {
  for (int j = 0; j < 20; j++) out[j] = 0.5f;
  if (aud_part) {
    float v[12], n2 = 0.0f;
    for (int j = 0; j < 12; j++) { v[j] = rng.normal(); n2 += v[j] * v[j]; }
    float s = sqrtf(n2 + 1e-9f);
    for (int j = 0; j < 12; j++) out[j] = 0.5f + amp * tanhf(2.5f * v[j] / s);
  }
  if (prop_part) {
    float v[8], n2 = 0.0f;
    for (int j = 0; j < 8; j++) { v[j] = rng.normal(); n2 += v[j] * v[j]; }
    float s = sqrtf(n2 + 1e-9f);
    for (int j = 0; j < 8; j++) out[12 + j] = 0.5f + amp * tanhf(2.5f * v[j] / s);
  }
}

__global__ void eval_kernel(const float *pop_dna, Cortex20 *pool, int pop_n,
                            unsigned long long base_seed, int n_worlds, float *out_fit) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = pop_n * n_worlds;
  if (tid >= total) return;
  int p = tid / n_worlds;
  int w = tid % n_worlds;

  const float *dna = pop_dna + (size_t)p * streamdna::GENOME_FLOATS;
  Cortex20 *c = &pool[tid];
  c->init(dna, 63, 32, 20);

  streamdna::Rng rng(base_seed + (unsigned long long)w * 9973ULL);

  // Random 20-DoF permutation (8 limb + 12 vocal channels mixed blindly!)
  int perm[20], inv[20];
  for (int i = 0; i < 20; i++) perm[i] = i;
  for (int i = 19; i > 0; i--) {
    int j = (int)(rng.next_u64() % (unsigned long long)(i + 1));
    int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
  }
  for (int i = 0; i < 20; i++) inv[perm[i]] = i;

  // Random 8x8 sign-permuted limb body + 12x12 Householder orthogonal vocal body
  float sgn_l[8];
  for (int i = 0; i < 8; i++) sgn_l[i] = (rng.uniform() < 0.5f) ? 1.0f : -1.0f;
  float hv[12], hn2 = 0.0f;
  for (int i = 0; i < 12; i++) { hv[i] = rng.normal(); hn2 += hv[i] * hv[i]; }
  float Q[12][12];
  for (int r = 0; r < 12; r++)
    for (int k = 0; k < 12; k++)
      Q[r][k] = ((r == k) ? 1.0f : 0.0f) - 2.0f * hv[r] * hv[k] / (hn2 + 1e-12f);

  float pos[20]{}, vel[20]{}, u[20]{}, nz[20]{}, z20[20]{}, obs[20];
  for (int j = 0; j < 20; j++) obs[j] = 0.5f;

  auto phys_step = [&](const float u_b[20]) {
    float u_p[20], np[20];
    for (int i = 0; i < 20; i++) u_p[i] = u_b[inv[i]];
    for (int i = 0; i < 20; i++) {
      float p_old = pos[inv[i]];
      np[i] = p_old + 0.38f * (u_p[i] - p_old);
    }
    for (int i = 0; i < 20; i++) {
      float p_b = np[perm[i]];
      vel[i] = p_b - pos[i];
      pos[i] = p_b;
    }
    for (int r = 0; r < 12; r++) {
      float s = 0.0f;
      for (int k = 0; k < 12; k++) s += Q[r][k] * np[8 + k];
      obs[r] = streamdna::sd_clamp(0.5f + 0.42f * s, 0.02f, 0.98f);
    }
    for (int i = 0; i < 8; i++) {
      obs[12 + i] = streamdna::sd_clamp(0.5f + 0.42f * sgn_l[i] * np[i], 0.02f, 0.98f);
    }
  };

  // Phase 0: Spontaneous free-play babbling (400 ticks)
  for (int t = 0; t < 400; t++) {
    for (int i = 0; i < 20; i++) nz[i] = rng.normal();
    c->step(z20, z20, obs, nullptr, pos, vel, nz, true, u);
    phys_step(u);
  }

  // Generate 5 random auditory cues + sit + 4 cyclic gait poses + crouch + launch (9-column density!)
  float aud[5][20], sit_t[20], gait_t[4][20], cr_t[20], la_t[20];
  for (int k = 0; k < 5; k++) make_rand_pat(rng, aud[k], true, false, 0.38f);
  make_rand_pat(rng, sit_t, false, true, 0.34f);
  for (int k = 0; k < 4; k++) make_rand_pat(rng, gait_t[k], false, true, 0.28f);
  make_rand_pat(rng, cr_t,  false, true, 0.34f);
  make_rand_pat(rng, la_t,  false, true, 0.34f);

  float gait_cue[4][20], cr_cue[20], aud0_noisy[20];
  for (int k = 0; k < 4; k++)
    for (int j = 0; j < 20; j++)
      gait_cue[k][j] = (j < 12) ? aud[1][j] : gait_t[k][j];
  for (int j = 0; j < 20; j++) cr_cue[j] = (j < 12) ? aud[2][j] : cr_t[j];
  for (int j = 0; j < 20; j++) {
    aud0_noisy[j] = (j < 12) ? streamdna::sd_clamp(aud[0][j] + 0.035f * rng.normal(), 0.02f, 0.98f) : 0.5f;
  }

  auto train_pair = [&](const float cue[20], const float demo[20], int rounds) {
    for (int rd = 0; rd < rounds; rd++) {
      c->reset_episode();
      for (int i = 0; i < 20; i++) { pos[i] = vel[i] = 0.0f; obs[i] = 0.5f; }
      for (int t = 0; t < 4; t++) {
        c->step(cue, demo, obs, nullptr, pos, vel, z20, true, u);
        phys_step(u);
      }
      for (int t = 0; t < 16; t++) {
        for (int i = 0; i < 20; i++) nz[i] = rng.normal();
        c->step(cue, z20, obs, nullptr, pos, vel, nz, true, u);
        phys_step(u);
      }
    }
  };

  train_pair(aud[0], sit_t, 12);                  // Block 1: Static posture (Sit)
  for (int k = 0; k < 4; k++)                     // Block 2: 4-phase cyclic closed-loop gait (Run)
    train_pair(gait_cue[k], gait_t[(k + 1) % 4], 8);
  train_pair(aud[2], cr_t,  12);                  // Block 3a: Ballistic phase 1 (Stand -> Crouch)
  train_pair(cr_cue, la_t,  12);                  // Block 3b: Ballistic phase 2 (Crouch -> Launch)
  train_pair(aud[3], aud[0], 18);                 // Block 4: Pure auditory 2-hop link (Bell -> Sit)

  auto eval_motor = [&](const float cue[20], const float tgt[20], int &st_out) -> float {
    c->reset_episode();
    for (int i = 0; i < 20; i++) { pos[i] = vel[i] = 0.0f; obs[i] = 0.5f; }
    int settle = 0;
    for (int t = 0; t < 24; t++) {
      c->step(cue, z20, obs, nullptr, pos, vel, z20, false, u);
      phys_step(u);
      float amax = 0.0f;
      for (int i = 0; i < 20; i++) amax = streamdna::sd_max(amax, fabsf(u[i]));
      if (amax > 1e-4f && ++settle >= 12) break;
    }
    st_out = c->silent_steps_count;
    float err2 = 0.0f, ref2 = 0.0f;
    for (int j = 12; j < 20; j++) {
      float e = obs[j] - tgt[j];
      float r = tgt[j] - 0.5f;
      err2 += e * e; ref2 += r * r;
    }
    float rel = sqrtf(err2 / (ref2 + 1e-9f));
    return streamdna::sd_clamp(1.0f - rel, 0.0f, 1.0f);
  };

  int st0 = 0, st0n = 0, st_g = 0, st_cr = 0, st_la = 0, st_bell = 0;
  float s0       = eval_motor(aud[0], sit_t, st0);
  float s0_noisy = eval_motor(aud0_noisy, sit_t, st0n);
  float s_gait = 0.0f;
  int gait_st_sum = 0;
  for (int k = 0; k < 4; k++) {
    s_gait += eval_motor(gait_cue[k], gait_t[(k + 1) % 4], st_g);
    gait_st_sum += st_g;
  }
  s_gait *= 0.25f;
  float s_cr   = eval_motor(aud[2], cr_t, st_cr);
  float s_la   = eval_motor(cr_cue, la_t, st_la);
  float s_bell = eval_motor(aud[3], sit_t, st_bell);

  // OOD silence check
  c->reset_episode();
  for (int i = 0; i < 20; i++) { pos[i] = vel[i] = 0.0f; obs[i] = 0.5f; }
  float ood_u = 0.0f;
  for (int t = 0; t < 8; t++) {
    c->step(aud[4], z20, obs, nullptr, pos, vel, z20, false, u);
    for (int i = 0; i < 20; i++) ood_u = streamdna::sd_max(ood_u, fabsf(u[i]));
  }
  float ood_sc = expf(-10.0f * ood_u);
  float listen_pen = 0.45f * c->max_listen_u_seen;
  float think_bonus = (st_bell >= 1 && st_bell <= 6 && c->max_silent_u_seen == 0.0f) ? 0.65f : 0.0f;
  float direct_bonus = (st0 == 0 && gait_st_sum == 0 && st_cr == 0 && st_la == 0) ? 0.55f : 0.0f;

  float motor_avg = (s0 + s0_noisy + s_gait + s_cr + s_la) * 0.2f;
  float fit = 3.5f * motor_avg + 2.5f * s_cr * s_la + 3.5f * s0 * s_bell * s_bell
            + 2.0f * s_bell + 1.2f * ood_sc + think_bonus + direct_bonus - listen_pen;
  fit /= (1.0f + 0.012f * (c->atp_total / 1000.0f));
  out_fit[tid] = fit;
}

static float *d_pop = nullptr;
static float *d_fit = nullptr;
static Cortex20 *d_pool = nullptr;
static int g_cap = 0;

extern "C" void eval_pop_cuda(const float *pop_dna, int pop_n, unsigned long long base_seed,
                              int n_worlds, double *out_fit) {
  int total = pop_n * n_worlds;
  if (total > g_cap) {
    cudaDeviceSetLimit(cudaLimitStackSize, 32768);
    if (d_pop) cudaFree(d_pop);
    if (d_fit) cudaFree(d_fit);
    if (d_pool) cudaFree(d_pool);
    cudaMalloc(&d_pop, (size_t)pop_n * streamdna::GENOME_FLOATS * sizeof(float));
    cudaMalloc(&d_fit, (size_t)total * sizeof(float));
    cudaMalloc(&d_pool, (size_t)total * sizeof(Cortex20));
    g_cap = total;
  }
  cudaMemcpy(d_pop, pop_dna, (size_t)pop_n * streamdna::GENOME_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  int blk = 64;
  int grd = (total + blk - 1) / blk;
  eval_kernel<<<grd, blk>>>(d_pop, d_pool, pop_n, base_seed, n_worlds, d_fit);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA ERROR: %s\n", cudaGetErrorString(err));
    exit(1);
  }
  float *h_fit = new float[total];
  cudaMemcpy(h_fit, d_fit, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  for (int p = 0; p < pop_n; p++) {
    double acc = 0.0;
    for (int w = 0; w < n_worlds; w++) acc += (double)h_fit[p * n_worlds + w];
    out_fit[p] = acc / (double)n_worlds;
  }
  delete[] h_fit;
}
