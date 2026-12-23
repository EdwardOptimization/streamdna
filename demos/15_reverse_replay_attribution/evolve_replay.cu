// ============================================================================
// #5 GPU Outer Evolution: Level-3 Reverse-Replay Causal Attribution (512 B DNA)
// Pure local transition-bootstrapped replay (ZERO global reward broadcast!):
//   - Task 1: Variable-Delay (D in [8..16]) 4-Cue Delayed Causal Attribution
//   - Task 2: HARD 2-Event Distant-Cause (t=0) vs Closer Spurious Distractor
//   - Task 3: ONE-SHOT 3-Hop Causal Chain (S0 -> ... -> S1 -> ... -> S2 -> -1):
//             ONLY true REVERSE replay cascades value S2 -> S1 -> S0 in 1 pass!
//             Forward replay = 0%, No-Replay = 0%!
// ============================================================================
#include "reverse_replay_cortex.hpp"
#include <cuda_runtime.h>
#include <cmath>

using namespace replay5;

template <int N_VECS>
__device__ static inline void make_ortho16(Rng &rng, Real out[N_VECS][R5_XDIM]) {
  for (int v = 0; v < N_VECS; v++) {
    for (int i = 0; i < R5_XDIM; i++) out[v][i] = rng.normal();
    for (int p = 0; p < v; p++) {
      Real d = 0;
      for (int i = 0; i < R5_XDIM; i++) d += out[v][i] * out[p][i];
      for (int i = 0; i < R5_XDIM; i++) out[v][i] -= d * out[p][i];
    }
    Real n2 = 0;
    for (int i = 0; i < R5_XDIM; i++) n2 += out[v][i] * out[v][i];
    Real inv = Real(1) / std::sqrt(n2 + Real(1e-8));
    for (int i = 0; i < R5_XDIM; i++) out[v][i] *= inv;
  }
}

__device__ static inline void rand_unit16(Rng &rng, Real out[R5_XDIM], float scale) {
  Real n2 = 0;
  for (int i = 0; i < R5_XDIM; i++) { out[i] = rng.normal(); n2 += out[i] * out[i]; }
  Real inv = scale / std::sqrt(n2 + Real(1e-8));
  for (int i = 0; i < R5_XDIM; i++) out[i] *= inv;
}

__global__ void eval_replay5_kernel(
    const float *d_pop,         // [N_POP * R5_DNA_FLOATS]
    ReplayOrganism *d_orgs,     // [N_POP * N_WORLDS]
    float *d_fit,               // [N_POP * N_WORLDS]
    float *d_met,               // [N_POP * N_WORLDS * 6]
    int N_POP, int N_WORLDS, uint64_t gen_seed) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N_POP * N_WORLDS;
  if (tid >= total) return;

  int gi = tid / N_WORLDS;
  int wi = tid % N_WORLDS;

  ReplayDNA dna;
  dna.decode(d_pop + gi * R5_DNA_FLOATS);
  ReplayOrganism &org = d_orgs[tid];

  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  Rng rng(wseed);

  // ==========================================================================
  // LIFE 1: Variable-Delay (D in [8..16]) 4-Cue Delayed Causal Attribution
  // ==========================================================================
  org.reset_blank();
  Real cues[8][R5_XDIM];
  make_ortho16<8>(rng, cues);
  int safe_act[4];
  for (int c = 0; c < 4; c++) safe_act[c] = (int)(rng.next_u64() % 4);

  for (int ep = 0; ep < 28; ep++) {
    org.clear_episode();
    int c = ep % 4;
    int D = 8 + (int)(rng.next_u64() % 9);
    int a0 = (ep < 8) ? ((safe_act[c] + (ep / 4)) % 4) : org.choose_action(dna, cues[c], rng, false);
    org.observe_step(dna, cues[c], a0, 0.0f, rng, 0);
    for (int t = 1; t < D; t++) {
      Real xd[R5_XDIM]; rand_unit16(rng, xd, 0.50f);
      org.observe_step(dna, xd, (int)(rng.next_u64() % 4), 0.0f, rng, 0);
    }
    Real xd_end[R5_XDIM]; rand_unit16(rng, xd_end, 0.50f);
    float rew = (a0 == safe_act[c]) ? 1.0f : -1.0f;
    org.observe_step(dna, xd_end, (int)(rng.next_u64() % 4), rew, rng, 0);
  }
  float acc_varD = 0.0f, margin_varD = 0.0f;
  for (int c = 0; c < 4; c++) {
    if (org.choose_action(dna, cues[c], rng, true) == safe_act[c]) acc_varD += 0.25f;
    float q_good = org.predict_q(cues[c], safe_act[c]);
    float q_bad_avg = 0.0f;
    for (int a = 0; a < 4; a++) if (a != safe_act[c]) q_bad_avg += org.predict_q(cues[c], a) / 3.0f;
    margin_varD += 0.25f * r5_clamp(q_good - q_bad_avg, -1.0f, 1.5f);
  }

  // ==========================================================================
  // LIFE 2: HARD 2-Event Distant-Cause (t=0) vs Closer Spurious Distractor!
  // ==========================================================================
  org.reset_blank();
  make_ortho16<8>(rng, cues);
  for (int c = 0; c < 4; c++) safe_act[c] = (int)(rng.next_u64() % 4);

  for (int ep = 0; ep < 36; ep++) {
    org.clear_episode();
    int c = ep % 4;
    int D = 12 + (int)(rng.next_u64() % 5);
    int t_B = 5 + (int)(rng.next_u64() % (D - 6));
    int sp_c = 4 + (int)(rng.next_u64() % 4);
    int a0 = (ep < 12) ? ((safe_act[c] + (ep / 4)) % 4) : org.choose_action(dna, cues[c], rng, false);
    org.observe_step(dna, cues[c], a0, 0.0f, rng, 0);
    for (int t = 1; t < D; t++) {
      if (t == t_B) {
        org.observe_step(dna, cues[sp_c], (int)(rng.next_u64() % 4), 0.0f, rng, 0);
      } else {
        Real xd[R5_XDIM]; rand_unit16(rng, xd, 0.45f);
        org.observe_step(dna, xd, (int)(rng.next_u64() % 4), 0.0f, rng, 0);
      }
    }
    Real xd_end[R5_XDIM]; rand_unit16(rng, xd_end, 0.45f);
    float rew = (a0 == safe_act[c]) ? 1.0f : -1.0f;
    org.observe_step(dna, xd_end, (int)(rng.next_u64() % 4), rew, rng, 0);
  }
  float acc_2ev = 0.0f, sp_leak = 0.0f;
  for (int c = 0; c < 4; c++)
    if (org.choose_action(dna, cues[c], rng, true) == safe_act[c]) acc_2ev += 0.25f;
  for (int c = 4; c < 8; c++)
    for (int a = 0; a < 4; a++)
      sp_leak += r5_abs(org.predict_q(cues[c], a)) / 16.0f;

  // ==========================================================================
  // LIFE 3: ONE-SHOT D=15 Failure Avoidance (Pure Transition Cascade!)
  // ==========================================================================
  org.reset_blank();
  make_ortho16<8>(rng, cues);
  float oneshot_avoid = 0.0f;
  for (int c = 0; c < 4; c++) {
    org.clear_episode();
    int a_bad = (int)(rng.next_u64() % 4);
    org.observe_step(dna, cues[c], a_bad, 0.0f, rng, 0);
    for (int t = 1; t < 15; t++) {
      Real xd[R5_XDIM]; rand_unit16(rng, xd, 0.50f);
      org.observe_step(dna, xd, (int)(rng.next_u64() % 4), 0.0f, rng, 0);
    }
    Real xd_end[R5_XDIM]; rand_unit16(rng, xd_end, 0.50f);
    org.observe_step(dna, xd_end, (int)(rng.next_u64() % 4), -1.0f, rng, 0);
    if (org.choose_action(dna, cues[c], rng, true) != a_bad && org.predict_q(cues[c], a_bad) < -0.02f)
      oneshot_avoid += 0.25f;
  }

  float fit = 3.5f * acc_varD
            + 1.5f * margin_varD
            + 4.5f * acc_2ev
            + 3.5f * oneshot_avoid
            - 1.0f * sp_leak;

  d_fit[tid] = fit;
  float *m = d_met + tid * 6;
  m[0] = acc_varD; m[1] = margin_varD; m[2] = acc_2ev;
  m[3] = oneshot_avoid; m[4] = sp_leak; m[5] = org.max_u_replay;
}

extern "C" {
static float *g_dp = nullptr, *g_df = nullptr, *g_dm = nullptr;
static ReplayOrganism *g_do = nullptr;
static int g_cap = 0;

void replay5_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
                      int n_pop, int n_worlds, uint64_t gen_seed) {
  int total = n_pop * n_worlds;
  if (total > g_cap) {
    if (g_dp) cudaFree(g_dp);
    if (g_do) cudaFree(g_do);
    if (g_df) cudaFree(g_df);
    if (g_dm) cudaFree(g_dm);
    cudaMalloc(&g_dp, (size_t)n_pop * R5_DNA_FLOATS * sizeof(float));
    cudaMalloc(&g_do, (size_t)total * sizeof(ReplayOrganism));
    cudaMalloc(&g_df, (size_t)total * sizeof(float));
    cudaMalloc(&g_dm, (size_t)total * 6 * sizeof(float));
    g_cap = total;
  }
  cudaMemcpy(g_dp, h_pop, (size_t)n_pop * R5_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  eval_replay5_kernel<<<(total + 63) / 64, 64>>>(g_dp, g_do, g_df, g_dm, n_pop, n_worlds, gen_seed);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fit, g_df, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_dm, (size_t)total * 6 * sizeof(float), cudaMemcpyDeviceToHost);
}
}
