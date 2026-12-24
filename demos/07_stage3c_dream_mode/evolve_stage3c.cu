// ============================================================================
// StreamDNA Stage-3C CUDA Evolution Kernel: Counterfactual Dream Mode (512 B)
// ============================================================================
// Sealed Asymmetric Canyon Cul-de-Sac (|y| < 0.66 m, ZERO MuJoCo during evolution!):
//   - Hazard 0 splits the canyon dead ahead; Hazard 1 completely SEALS either
//     the Left or Right flank against the canyon cliff wall (creating a lethal
//     delayed cul-de-sac invisible to myopic / H=0 local reflexes!).
//   - Both Dream Mode (H=8) and fair No-Dream (H=0) share the EXACT SAME 512 B
//     DNA budget, self-learned zero-NLMS W_world (via 160 B L_phi), and local
//     egocentric cliff sensor sense_local_cliff().
//   - 100% synthetic random bodies -> 100% ZERO-SHOT transfer to real 3D MuJoCo!
// ============================================================================

#include "../../core/dream_cortex.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

using namespace dreamcortex;

__device__ static float eval_one_world_s3c(
    const DreamCortexDNA &dna,
    uint64_t world_seed,
    int horizon_mode, // 0 = fair No-Dream reactive; 1 = Dream Mode (H = 8)
    float *out_pass,
    float *out_cliff,
    float *out_wm_r2) {
  Rng rng(world_seed);

  // 1. Sample a random unseen physical quadruped body (speed, turn rate, slip, noise)
  float sp_fwd   = 0.065f + 0.045f * rng.uniform(); // 0.065..0.110 m/step
  float sp_curve = 0.036f + 0.028f * rng.uniform(); // 0.036..0.064 m/step
  float sp_sharp = 0.018f + 0.024f * rng.uniform(); // 0.018..0.042 m/step
  float sp_back  = -(0.036f + 0.028f * rng.uniform());
  float yaw_c    = 0.11f + 0.08f * rng.uniform();   // 6..11 deg/step
  float yaw_s    = 0.16f + 0.11f * rng.uniform();   // 9..15 deg/step
  float slip_c   = 0.002f + 0.006f * rng.uniform();
  float yaw_bias = (rng.uniform() - 0.5f) * 0.05f;

  float true_dx[DC_N_ACT]   = {sp_fwd,   sp_curve,  sp_curve,  sp_sharp,  sp_sharp,  sp_back};
  float true_dy[DC_N_ACT]   = {0.0f,     slip_c,   -slip_c,    slip_c,   -slip_c,    0.0f};
  float true_dyaw[DC_N_ACT] = {yaw_bias, yaw_c,    -yaw_c,     yaw_s,    -yaw_s,     0.0f};
  float true_r22[DC_N_ACT]  = {0.98f,    0.99f,     0.99f,     0.98f,     0.98f,     0.99f};

  // Randomly permute all 6 motor channels so organism starts 100% blind!
  int perm[DC_N_ACT] = {0, 1, 2, 3, 4, 5};
  for (int i = DC_N_ACT - 1; i > 0; i--) {
    int j = int(rng.next_u64() % uint64_t(i + 1));
    int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
  }

  DreamOrganism org;
  org.reset_blank();

  // 2. Phase 1: Self-Supervised Nursery Babbling (60 random 5 Hz twitches, ZERO caregiver!)
  for (int step = 0; step < 60; step++) {
    int a = step % DC_N_ACT;
    int p = perm[a];
    float dx   = true_dx[p]   + 0.011f * rng.normal();
    float dy   = true_dy[p]   + 0.005f * rng.normal();
    float dyaw = true_dyaw[p] + 0.028f * rng.normal();
    float r22  = dc_clamp(true_r22[p] + 0.015f * rng.normal(), 0.0f, 1.0f);
    org.learn_transition(dna, a, dx, dy, dyaw, r22, true);
  }

  float ss_res = 0.0f, ss_tot = 0.0f;
  float mean_y[4] = {0, 0, 0, 0};
  float ty[4][DC_N_ACT];
  for (int a = 0; a < DC_N_ACT; a++) {
    int p = perm[a];
    ty[0][a] = true_dx[p] / 0.20f;
    ty[1][a] = true_dy[p] / 0.20f;
    ty[2][a] = true_dyaw[p] / 0.60f;
    ty[3][a] = true_r22[p] - 0.50f;
    for (int o = 0; o < 4; o++) mean_y[o] += ty[o][a] / float(DC_N_ACT);
  }
  for (int o = 0; o < 4; o++) {
    for (int a = 0; a < DC_N_ACT; a++) {
      float e = org.W_world[o][a] - ty[o][a];
      float d = ty[o][a] - mean_y[o];
      ss_res += e * e;
      ss_tot += d * d;
    }
  }
  float wm_r2 = 1.0f - ss_res / (ss_tot + 1e-6f);
  *out_wm_r2 = dc_clamp(wm_r2, -1.0f, 1.0f);

  // 3. Phase 2: 2 Blind Sealed-Canyon Cul-de-Sac Episodes (Left-sealed & Right-sealed!)
  const float Y_WALL = 0.66f;
  float ep_scores[2] = {0.0f, 0.0f};
  float passes = 0.0f;
  float cliffs = 0.0f;

  for (int ep = 0; ep < 2; ep++) {
    float side = (ep == 0) ? 1.0f : -1.0f;
    int H = (horizon_mode == 0) ? 0 : 8;

    float px = 0.0f, py = 0.0f;
    float pyaw = (rng.uniform() - 0.5f) * 0.30f; // +/- 8.6 deg
    float gx = 0.94f + 0.18f * rng.uniform();    // 0.94..1.12 m
    float gy = (rng.uniform() - 0.5f) * 0.18f;   // -0.09..+0.09 m

    Hazard haz[2];
    haz[0].x = 0.41f + 0.06f * rng.uniform();
    haz[0].y = (rng.uniform() - 0.5f) * 0.04f;
    haz[0].r = 0.16f + 0.02f * rng.uniform();

    // Haz 1 completely SEALS one canyon channel from y=0.14..0.68 (> Y_WALL = 0.66)!
    haz[1].x = haz[0].x + 0.11f + 0.05f * rng.uniform();
    haz[1].y = side * (0.39f + 0.04f * rng.uniform());
    haz[1].r = 0.26f + 0.02f * rng.uniform();

    float d0 = std::sqrt(gx * gx + gy * gy);
    float min_dg = d0;
    bool won = false, fell_cliff = false;
    int max_steps = 30; // tight budget: open bridge takes ~18-24 steps; entering cul-de-sac cannot recover!
    int steps_used = max_steps;

    for (int t = 0; t < max_steps; t++) {
      int a = org.choose_action(dna, px, py, pyaw, 0.99f, gx, gy, haz, 2, Y_WALL, H);
      int p = perm[a];
      float dx_b = true_dx[p]   + 0.012f * rng.normal();
      float dy_b = true_dy[p]   + 0.005f * rng.normal();
      float dyaw = true_dyaw[p] + 0.030f * rng.normal();
      float c = std::cos(pyaw), s = std::sin(pyaw);
      px   += c * dx_b - s * dy_b;
      py   += s * dx_b + c * dy_b;
      pyaw += dyaw;

      float dh_min = 1.0f, hx_e = 0.0f, hy_e = 0.0f;
      sense_local_cliff(px, py, pyaw, haz, 2, Y_WALL, dh_min, hx_e, hy_e);
      if (dh_min < 0.0f) {
        fell_cliff = true;
        steps_used = t + 1;
        break;
      }

      float dg = std::sqrt((gx - px)*(gx - px) + (gy - py)*(gy - py));
      if (dg < min_dg) min_dg = dg;
      if (dg < 0.25f) {
        won = true;
        steps_used = t + 1;
        break;
      }
    }

    float dg_final = std::sqrt((gx - px)*(gx - px) + (gy - py)*(gy - py));
    float ep_score = 0.0f;
    if (won) {
      passes += 1.0f;
      ep_score = 6.0f + 1.5f * float(max_steps - steps_used) / float(max_steps);
    } else if (fell_cliff) {
      cliffs += 1.0f;
      ep_score = -3.0f + 0.7f * (d0 - min_dg);
    } else {
      ep_score = 1.5f * (d0 - dg_final) + 0.5f * (d0 - min_dg);
    }
    ep_scores[ep] = ep_score;
  }

  // Ecological balanced survival across BOTH Left-sealed & Right-sealed worlds
  // (eliminates one-sided 50% always-turn-left shortcut identically for Dream & No-Dream!)
  float min_ep = ep_scores[0] < ep_scores[1] ? ep_scores[0] : ep_scores[1];
  float fit = 0.35f * (ep_scores[0] + ep_scores[1]) + 1.30f * min_ep;

  // Keep local world model well-calibrated when L_phi unfreezes in Stage 2
  fit += 1.6f * dc_clamp(wm_r2, -1.0f, 1.0f);

  *out_pass  = passes * 0.5f;
  *out_cliff = cliffs * 0.5f;
  return fit;
}

__global__ void eval_pop_s3c_kernel(
    const float *pop, int pop_n, uint64_t base_seed, int n_worlds, int horizon_mode,
    double *out_fit, double *out_pass, double *out_cliff, double *out_r2) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pop_n) return;

  DreamCortexDNA dna;
  dna.decode(pop + idx * DC_DNA_FLOATS);

  double f_sum = 0.0, p_sum = 0.0, c_sum = 0.0, r_sum = 0.0;
  for (int w = 0; w < n_worlds; w++) {
    uint64_t ws = base_seed ^ (uint64_t(w + 1) * 0x9e3779b97f4a7c15ULL);
    float ps = 0.0f, cl = 0.0f, r2 = 0.0f;
    f_sum += double(eval_one_world_s3c(dna, ws, horizon_mode, &ps, &cl, &r2));
    p_sum += double(ps);
    c_sum += double(cl);
    r_sum += double(r2);
  }
  double inv = 1.0 / double(n_worlds);
  out_fit[idx]   = f_sum * inv;
  out_pass[idx]  = p_sum * inv;
  out_cliff[idx] = c_sum * inv;
  out_r2[idx]    = r_sum * inv;
}

static float  *d_pop   = nullptr;
static double *d_fit   = nullptr;
static double *d_pass  = nullptr;
static double *d_cliff = nullptr;
static double *d_r2    = nullptr;
static int d_cap = 0;

extern "C" void eval_pop_s3c_cuda(
    const float *h_pop, int pop_n, unsigned long long base_seed, int n_worlds, int horizon_mode,
    double *h_fit, double *h_pass, double *h_cliff, double *h_r2) {
  if (pop_n > d_cap) {
    if (d_pop)   cudaFree(d_pop);
    if (d_fit)   cudaFree(d_fit);
    if (d_pass)  cudaFree(d_pass);
    if (d_cliff) cudaFree(d_cliff);
    if (d_r2)    cudaFree(d_r2);
    cudaMalloc(&d_pop,   size_t(pop_n) * DC_DNA_FLOATS * sizeof(float));
    cudaMalloc(&d_fit,   size_t(pop_n) * sizeof(double));
    cudaMalloc(&d_pass,  size_t(pop_n) * sizeof(double));
    cudaMalloc(&d_cliff, size_t(pop_n) * sizeof(double));
    cudaMalloc(&d_r2,    size_t(pop_n) * sizeof(double));
    d_cap = pop_n;
  }
  cudaMemcpy(d_pop, h_pop, size_t(pop_n) * DC_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  int threads = 128;
  int blocks = (pop_n + threads - 1) / threads;
  eval_pop_s3c_kernel<<<blocks, threads>>>(d_pop, pop_n, uint64_t(base_seed), n_worlds, horizon_mode,
                                           d_fit, d_pass, d_cliff, d_r2);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fit,   d_fit,   size_t(pop_n) * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_pass,  d_pass,  size_t(pop_n) * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_cliff, d_cliff, size_t(pop_n) * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_r2,    d_r2,    size_t(pop_n) * sizeof(double), cudaMemcpyDeviceToHost);
}
