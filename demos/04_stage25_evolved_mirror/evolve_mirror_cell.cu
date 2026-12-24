// Stage-2.5 Blade #1 — Pure Zero-Crutch Evolved Local Mirror Cell (40 floats = 160 B)
// Evolves a NAKED 4->8->1 bias-free SiLU synaptic cell from mu = 0.0:
//     dw = 0.45 * tanh( sum_{h=0..7} v_h * SiLU(a_h*x_pre + b_h*y_post + c_h*y_pred + d_h*(0.25*w)) )
// ZERO hand-written NLMS (no err = y - pred, no x * err, no global 1 / (eps + ||x||^2)),
// ZERO presynaptic activity gate, ZERO algebraic subtraction trick, ZERO synthetic regularizers.
// Pure natural selection across 8 physical worlds (clean, high-inverse-gain, 1,200-tick unrefreshed
// sparse multi-modal silence, total idle silence, +-3.0 outlier spikes, and mid-life motor rewiring).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

__host__ __device__ static inline float sd_clamp(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
__host__ __device__ static inline float sd_silu(float z) {
  float s = 1.0f / (1.0f + expf(-sd_clamp(z, -16.0f, 16.0f)));
  return z * s;
}

struct Rng {
  unsigned long long s;
  __host__ __device__ Rng(unsigned long long seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  __host__ __device__ inline unsigned long long next_u64() {
    unsigned long long z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  __host__ __device__ inline float uniform() { return (float)(next_u64() >> 40) * (1.0f / 16777216.0f); }
  __host__ __device__ inline float normal() {
    float u1 = uniform(), u2 = uniform();
    if (u1 < 1e-6f) u1 = 1e-6f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
  }
};

// 100% PURE NAKED 4->8->1 bias-free SiLU cell (40 floats = 160 B). ZERO crutches!
__host__ __device__ static inline float eval_cell(const float *phi, float x_pre, float y_post, float y_pred, float w) {
  float s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = 0.25f * w;
  float acc = 0.0f;
  for (int h = 0; h < 8; h++) {
    float z = phi[h*4 + 0]*s0 + phi[h*4 + 1]*s1 + phi[h*4 + 2]*s2 + phi[h*4 + 3]*s3;
    acc += phi[32 + h] * sd_silu(z);
  }
  return 0.45f * tanhf(acc);
}

__device__ static float eval_one_world(const float *phi, unsigned long long seed, int w_id) {
  Rng rng(seed);
  // 8 natural physical worlds:
  // 0: Clean 8D coupled
  // 1: High-inverse-gain 12D coupled (gain=0.28 -> ||dorsal_W|| ~ 3.6/sqrt(12))
  // 2: Sparse 20D (limbs+vocal): 320t full -> 1200t limbs-only (vocal silent, NO refresh!)
  // 3: Sparse 20D (limbs+vocal): 320t full -> 1200t vocal-only (limbs silent, NO refresh!)
  // 4: 6% +-3.0 outlier spikes 12D
  // 5: Mid-life motor rewiring 12D
  // 6: Hard 16D (+-3.0 spikes + mid-life rewiring)
  // 7: Sparse 20D + spikes + 600t limbs-only + 400t total idle silence (u=0, obs=0)
  const int   dims[8]  = {  8, 12, 16, 16, 12, 12, 16, 16 };
  const bool  spks[8]  = {  0,  0,  0,  0,  1,  0,  1,  1 };
  const bool  rew[8]   = {  0,  0,  0,  0,  0,  1,  1,  0 };
  const bool  spar[8]  = {  0,  0,  1,  1,  0,  0,  0,  1 };
  const int   hold[8]  = {  3,  3,  3,  1,  3,  3,  3,  3 };
  const float gains[8] = { 0.42f, 0.28f, 0.42f, 0.35f, 0.42f, 0.55f, 0.45f, 0.40f };

  int dim = dims[w_id];
  bool noisy_spikes = spks[w_id];
  bool midlife_rewire = rew[w_id];
  bool sparse_modal = spar[w_id];
  int hold_ticks = hold[w_id];
  float gain = gains[w_id];

  float B[20][20]{};
  if (sparse_modal && dim == 16) {
    for (int i = 0; i < 16; i++) B[i][i] = (rng.uniform() < 0.5f) ? 1.0f : -1.0f;
    for (int rep = 0; rep < 2; rep++) {
      float hv[8], hn2 = 0.0f;
      for (int i = 0; i < 8; i++) { hv[i] = rng.normal(); hn2 += hv[i]*hv[i]; }
      float tmp[8][8]{};
      for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++) {
          float dot = 0.0f;
          for (int k = 0; k < 8; k++) dot += hv[r] * hv[k] * B[k][c];
          tmp[r][c] = B[r][c] - 2.0f * dot / (hn2 + 1e-12f);
        }
      for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) B[r][c] = tmp[r][c];
    }
    for (int rep = 0; rep < 2; rep++) {
      float hv[8], hn2 = 0.0f;
      for (int i = 0; i < 8; i++) { hv[i] = rng.normal(); hn2 += hv[i]*hv[i]; }
      float tmp[8][8]{};
      for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++) {
          float dot = 0.0f;
          for (int k = 0; k < 8; k++) dot += hv[r] * hv[k] * B[8+k][8+c];
          tmp[r][c] = B[8+r][8+c] - 2.0f * dot / (hn2 + 1e-12f);
        }
      for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) B[8+r][8+c] = tmp[r][c];
    }
  } else {
    for (int i = 0; i < dim; i++) B[i][i] = (rng.uniform() < 0.5f) ? 1.0f : -1.0f;
    for (int rep = 0; rep < 3; rep++) {
      float hv[20], hn2 = 0.0f;
      for (int i = 0; i < dim; i++) { hv[i] = rng.normal(); hn2 += hv[i]*hv[i]; }
      float tmp[20][20]{};
      for (int r = 0; r < dim; r++)
        for (int c = 0; c < dim; c++) {
          float dot = 0.0f;
          for (int k = 0; k < dim; k++) dot += hv[r] * hv[k] * B[k][c];
          tmp[r][c] = B[r][c] - 2.0f * dot / (hn2 + 1e-12f);
        }
      for (int r = 0; r < dim; r++) for (int c = 0; c < dim; c++) B[r][c] = tmp[r][c];
    }
  }

  float fwd_W[20][20]{}, dorsal_W[20][20]{};
  float pos[20]{}, u_prev[20]{};

  auto run_phase = [&](int n_ticks, int mask_mode) {
    // mask_mode: 0=all active, 1=limbs-only (0..7), 2=vocal-only (8..19), 3=total idle silence (all 0)
    for (int t = 0; t < n_ticks; t++) {
      float obs_c[20];
      for (int j = 0; j < dim; j++) {
        float s = 0.0f;
        for (int i = 0; i < dim; i++) s += B[j][i] * pos[i];
        obs_c[j] = gain * s;
        if (noisy_spikes && mask_mode != 3 && rng.uniform() < 0.06f) {
          obs_c[j] += (rng.uniform() < 0.5f ? 3.0f : -3.0f);
        }
      }
      float vel2 = 0.0f;
      for (int i = 0; i < dim; i++) { float d = u_prev[i] - pos[i]; vel2 += d*d; }
      float w_st = expf(-1.5f * vel2 / (float)dim);
      if (t > 0) {
        for (int j = 0; j < dim; j++) {
          float pred = 0.0f;
          for (int i = 0; i < dim; i++) pred += fwd_W[j][i] * u_prev[i];
          for (int i = 0; i < dim; i++) {
            float dw = w_st * eval_cell(phi, u_prev[i], obs_c[j], pred, fwd_W[j][i]);
            fwd_W[j][i] = sd_clamp(fwd_W[j][i] + dw, -3.0f, 3.0f);
          }
        }
        for (int i = 0; i < dim; i++) {
          float pred = 0.0f;
          for (int j = 0; j < dim; j++) pred += dorsal_W[i][j] * obs_c[j];
          for (int j = 0; j < dim; j++) {
            float dw = w_st * eval_cell(phi, obs_c[j], u_prev[i], pred, dorsal_W[i][j]);
            dorsal_W[i][j] = sd_clamp(dorsal_W[i][j] + dw, -4.0f, 4.0f);
          }
        }
      }
      if (t % hold_ticks == 0) {
        for (int i = 0; i < dim; i++) {
          bool active = (mask_mode == 0) || (mask_mode == 1 && i < 8) || (mask_mode == 2 && i >= 8);
          u_prev[i] = active ? sd_clamp(0.55f * rng.normal(), -1.0f, 1.0f) : 0.0f;
        }
      }
      float alpha = (hold_ticks == 1) ? 0.42f : 0.55f;
      for (int i = 0; i < dim; i++) pos[i] = pos[i] + alpha * (u_prev[i] - pos[i]);
    }
  };

  run_phase(320, 0);
  if (w_id == 2) {
    // 800 ticks limbs-only while vocal is 100% silent — NO vocal refresh!
    for (int i = 0; i < dim; i++) { pos[i] = 0.0f; u_prev[i] = 0.0f; }
    run_phase(800, 1);
  } else if (w_id == 3) {
    // 800 ticks vocal-only while limbs are 100% silent — NO limb refresh!
    for (int i = 0; i < dim; i++) { pos[i] = 0.0f; u_prev[i] = 0.0f; }
    run_phase(800, 2);
  } else if (w_id == 7) {
    for (int i = 0; i < dim; i++) { pos[i] = 0.0f; u_prev[i] = 0.0f; }
    run_phase(450, 1);
    for (int i = 0; i < dim; i++) { pos[i] = 0.0f; u_prev[i] = 0.0f; }
    run_phase(350, 3);
  }
  if (midlife_rewire) {
    for (int r = 0; r < dim; r++) { float tmp = B[r][0]; B[r][0] = -B[r][1]; B[r][1] = tmp; }
    run_phase(200, 0);
  }

  float fwd_err2 = 0.0f, fwd_ref2 = 0.0f, inv_err2 = 0.0f, inv_ref2 = 0.0f;
  for (int k = 0; k < 24; k++) {
    float u_t[20], obs_t[20], pred_u[20];
    for (int i = 0; i < dim; i++) {
      bool on = (!sparse_modal) || (k < 12 ? (i < 8) : (i >= 8));
      u_t[i] = on ? sd_clamp(0.55f * rng.normal(), -0.9f, 0.9f) : 0.0f;
    }
    for (int j = 0; j < dim; j++) {
      float s = 0.0f;
      for (int i = 0; i < dim; i++) s += B[j][i] * u_t[i];
      obs_t[j] = gain * s;
    }
    for (int j = 0; j < dim; j++) {
      float p = 0.0f;
      for (int i = 0; i < dim; i++) p += fwd_W[j][i] * u_t[i];
      fwd_err2 += (p - obs_t[j])*(p - obs_t[j]);
      fwd_ref2 += obs_t[j]*obs_t[j];
    }
    for (int i = 0; i < dim; i++) {
      float p = 0.0f;
      for (int j = 0; j < dim; j++) p += dorsal_W[i][j] * obs_t[j];
      pred_u[i] = sd_clamp(p, -1.0f, 1.0f);
    }
    for (int j = 0; j < dim; j++) {
      float s = 0.0f;
      for (int i = 0; i < dim; i++) s += B[j][i] * pred_u[i];
      float got_o = gain * s;
      inv_err2 += (got_o - obs_t[j])*(got_o - obs_t[j]);
      inv_ref2 += obs_t[j]*obs_t[j];
    }
  }
  float fwd_s = sd_clamp(1.0f - sqrtf(fwd_err2 / (fwd_ref2 + 1e-9f)), -1.0f, 1.0f);
  float inv_s = sd_clamp(1.0f - sqrtf(inv_err2 / (inv_ref2 + 1e-9f)), -1.0f, 1.0f);
  float f_pos = fwd_s > 0.0f ? fwd_s : 0.0f;
  float i_pos = inv_s > 0.0f ? inv_s : 0.0f;
  return 0.45f * fwd_s + 0.45f * inv_s + 0.60f * f_pos * i_pos;
}

__global__ void mirror_kernel(const float *pop, int pop_n, unsigned long long base_seed, float *out_fit) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = pop_n * 8;
  if (tid >= total) return;
  // Warp-coherent layout: every thread in a warp executes the EXACT same world w!
  int w = tid / pop_n;
  int p = tid % pop_n;
  const float *phi = pop + (size_t)p * 40;
  out_fit[p * 8 + w] = eval_one_world(phi, base_seed + (unsigned long long)w * 9973ULL, w);
}

static float *d_pop = nullptr, *d_fit = nullptr;
static int g_cap = 0;

extern "C" void eval_mirror_cuda(const float *h_pop, int pop_n, unsigned long long base_seed, double *h_out) {
  int total = pop_n * 8;
  if (total > g_cap) {
    cudaDeviceSetLimit(cudaLimitStackSize, 16384);
    if (d_pop) cudaFree(d_pop);
    if (d_fit) cudaFree(d_fit);
    cudaMalloc(&d_pop, (size_t)pop_n * 40 * sizeof(float));
    cudaMalloc(&d_fit, (size_t)total * sizeof(float));
    g_cap = total;
  }
  cudaMemcpy(d_pop, h_pop, (size_t)pop_n * 40 * sizeof(float), cudaMemcpyHostToDevice);
  int blk = 32, grd = (total + blk - 1) / blk;
  mirror_kernel<<<grd, blk>>>(d_pop, pop_n, base_seed, d_fit);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) { fprintf(stderr, "CUDA ERR: %s\n", cudaGetErrorString(err)); exit(1); }
  float *h_all = new float[total];
  cudaMemcpy(h_all, d_fit, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  for (int p = 0; p < pop_n; p++) {
    double acc = 0.0;
    for (int w = 0; w < 8; w++) acc += (double)h_all[p*8 + w];
    h_out[p] = acc / 8.0;
  }
  delete[] h_all;
}
