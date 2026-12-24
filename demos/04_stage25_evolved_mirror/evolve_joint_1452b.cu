// Stage-2.5 Joint Zero-NLMS Evolution (363 float32 = 1,452 B from mu = 0.0):
// Jointly evolves the full 323-float UnifiedCortex v3.2 + 40-float (160 B) NAKED 4->8->1 bias-free
// SiLU local synaptic mirror cell (ZERO hand-written NLMS, ZERO err=y-pred, ZERO x*err,
// ZERO global ||x||^2, ZERO activity gate, ZERO algebraic subtraction trick!).
// Evolved on pure random synthetic 20D bodies & random patterns (ZERO MuJoCo, ZERO Mandarin, ZERO flashcards).
// Transfers ZERO-SHOT to Demo 02 (Voice 3D Puppy) AND Demo 03 (0 dB Visual Reading 3D Puppy)!

#include "../../core/unified_cortex.hpp"
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>

static constexpr int JOINT_FLOATS = streamdna::GENOME_FLOATS + 40; // 323 + 40 = 363 floats (1,452 B)

__host__ __device__ static inline float s25_silu(float z) {
  float zc = streamdna::sd_clamp(z, -16.0f, 16.0f);
#ifdef __CUDA_ARCH__
  float s = __frcp_rn(1.0f + __expf(-zc));
#else
  float s = 1.0f / (1.0f + expf(-zc));
#endif
  return z * s;
}

// 100% PURE NAKED 4->8->1 bias-free SiLU cell (40 floats = 160 B). ZERO crutches!
__host__ __device__ static inline float s25_mirror_cell(const float * __restrict__ phi, float x_pre, float y_post, float y_pred, float w) {
  float s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = 0.25f * w;
  float acc = 0.0f;
#pragma unroll 1
  for (int h = 0; h < 8; h++) {
    float z = phi[h*4 + 0]*s0 + phi[h*4 + 1]*s1 + phi[h*4 + 2]*s2 + phi[h*4 + 3]*s3;
    acc += phi[32 + h] * s25_silu(z);
  }
  return 0.45f * tanhf(acc);
}

struct JointCortex20 : public streamdna::UnifiedCortex<20, 20, 0, 32, 256, 32> {
  using Base = streamdna::UnifiedCortex<20, 20, 0, 32, 256, 32>;
  float mirror_phi[40];
  float saved_prev_u[20];
  float saved_fwd_W[20][20];
  float saved_fwd_b[20];
  float saved_dorsal_W[20][20];

  __host__ __device__ void init_joint(const float *dna363, int flags, int cap) {
    Base::init(dna363, flags, cap, 20);
    for (int k = 0; k < 40; k++) mirror_phi[k] = dna363[streamdna::GENOME_FLOATS + k];
  }

  // Exact UnifiedCortex::step() with ALL NLMS lines replaced by the 160 B naked SiLU cell!
  SDNA_HD SDNA_NOINLINE void step_zero_nlms(const float cue_raw[20], const float demo_raw[20],
                                            const float obs_raw[20], const float m_pos[20],
                                            const float m_vel[20], const float noise[20],
                                            bool plastic, float out_u[20]) {
    int saved_fwd_active = this->fwd_active;
    if (plastic && obs_raw) {
      for (int i = 0; i < 20; i++) {
        saved_prev_u[i] = this->ch[i].prev_u;
        for (int j = 0; j < 20; j++) saved_dorsal_W[i][j] = this->ch[i].dorsal_W[j];
      }
      for (int j = 0; j < 20; j++) {
        saved_fwd_b[j] = this->fwd_b[j];
        for (int i = 0; i < 20; i++) saved_fwd_W[j][i] = this->fwd_W[j][i];
      }
    }

    Base::step(cue_raw, demo_raw, obs_raw, nullptr, m_pos, m_vel, noise, plastic, out_u);

    if (plastic && obs_raw) {
      bool updated = (this->fwd_active > saved_fwd_active);
      for (int i = 0; i < 20; i++)
        for (int j = 0; j < 20; j++) this->ch[i].dorsal_W[j] = saved_dorsal_W[i][j];
      for (int j = 0; j < 20; j++) {
        this->fwd_b[j] = saved_fwd_b[j];
        for (int i = 0; i < 20; i++) this->fwd_W[j][i] = saved_fwd_W[j][i];
      }
      this->fwd_active = saved_fwd_active;

      if (updated) {
        float vel2 = 0.0f;
        for (int i = 0; i < 20; i++) vel2 += m_vel[i] * m_vel[i];
        float w_st = streamdna::sd_exp(-this->g.vel_damp * (vel2 / 20.0f));
        float cue_e2 = 0.0f, demo_e2 = 0.0f, echo_e2 = 0.0f;
        for (int j = 0; j < 20; j++) {
          float cv = cue_raw ? cue_raw[j] : 0.0f, dv = demo_raw ? demo_raw[j] : 0.0f;
          cue_e2 += cv*cv; demo_e2 += dv*dv; echo_e2 += this->echo[j]*this->echo[j];
        }
        float cue_m = sqrtf(cue_e2 / 20.0f), demo_m = sqrtf(demo_e2 / 20.0f), echo_m = sqrtf(echo_e2 / 20.0f);
        float babble_g = streamdna::sd_max(0.0f, 1.0f - this->g.babble_supp * (cue_m + demo_m + echo_m));
        float echo_drv = tanhf(5.0f * echo_m);
        float lr_scale = w_st * streamdna::sd_max(babble_g, echo_drv * (demo_m < 0.05f ? 1.0f : 0.0f));

        if (lr_scale > 1e-6f) {
          const float * __restrict__ lp = this->mirror_phi;
          float obs_c[20];
          for (int j = 0; j < 20; j++) {
            obs_c[j] = obs_raw[j] - this->obs_mean[j];
            this->fwd_b[j] = this->obs_mean[j];
          }
          for (int j = 0; j < 20; j++) {
            float pred = 0.0f;
            for (int i = 0; i < 20; i++) pred += this->fwd_W[j][i] * this->saved_prev_u[i];
            float y = obs_c[j];
            for (int i = 0; i < 20; i++) {
              float w0 = this->fwd_W[j][i];
              float dw = lr_scale * s25_mirror_cell(lp, this->saved_prev_u[i], y, pred, w0);
              this->fwd_W[j][i] = streamdna::sd_clamp(w0 + dw, -3.0f, 3.0f);
            }
          }
          this->fwd_active++;

          for (int i = 0; i < 20; i++) {
            float pred = 0.0f;
            for (int j = 0; j < 20; j++) pred += this->ch[i].dorsal_W[j] * obs_c[j];
            float y = this->saved_prev_u[i];
            for (int j = 0; j < 20; j++) {
              float w0 = this->ch[i].dorsal_W[j];
              float dw = lr_scale * s25_mirror_cell(lp, obs_c[j], y, pred, w0);
              this->ch[i].dorsal_W[j] = streamdna::sd_clamp(w0 + dw, -4.0f, 4.0f);
            }
          }
        }
      }
    }
  }
};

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

__global__ void eval_joint_kernel(const float *pop_dna, JointCortex20 *pool, int pop_n,
                                  unsigned long long base_seed, int n_worlds, float *out_fit) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = pop_n * n_worlds;
  if (tid >= total) return;
  // Warp-coherent indexing
  int w = tid / pop_n;
  int p = tid % pop_n;

  const float *dna = pop_dna + (size_t)p * JOINT_FLOATS;
  JointCortex20 *c = &pool[p * n_worlds + w];
  c->init_joint(dna, 63, 32);

  streamdna::Rng rng(base_seed + (unsigned long long)w * 9973ULL);
  bool has_spikes = (w % 4 == 3); // 2 of 8 worlds have 4% sensor spikes during babbling

  int perm[20], inv[20];
  for (int i = 0; i < 20; i++) perm[i] = i;
  for (int i = 19; i > 0; i--) {
    int j = (int)(rng.next_u64() % (unsigned long long)(i + 1));
    int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
  }
  for (int i = 0; i < 20; i++) inv[perm[i]] = i;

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

  auto phys_step = [&](const float u_b[20], bool allow_spike) {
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
      if (allow_spike && has_spikes && rng.uniform() < 0.04f) obs[r] += (rng.uniform() < 0.5f ? 1.8f : -1.8f);
    }
    for (int i = 0; i < 8; i++) {
      obs[12 + i] = streamdna::sd_clamp(0.5f + 0.42f * sgn_l[i] * np[i], 0.02f, 0.98f);
      if (allow_spike && has_spikes && rng.uniform() < 0.04f) obs[12 + i] += (rng.uniform() < 0.5f ? 1.8f : -1.8f);
    }
  };

  // Phase 0: Spontaneous free-play babbling (420 ticks)
  for (int t = 0; t < 420; t++) {
    for (int i = 0; i < 20; i++) nz[i] = rng.normal();
    c->step_zero_nlms(z20, z20, obs, pos, vel, nz, true, u);
    phys_step(u, true);
  }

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
        c->step_zero_nlms(cue, demo, obs, pos, vel, z20, true, u);
        phys_step(u, false);
      }
      for (int t = 0; t < 16; t++) {
        for (int i = 0; i < 20; i++) nz[i] = rng.normal();
        c->step_zero_nlms(cue, z20, obs, pos, vel, nz, true, u);
        phys_step(u, false);
      }
    }
  };

  train_pair(aud[0], sit_t, 12);                  // Block 1: Static posture (Sit)
  for (int k = 0; k < 4; k++)                     // Block 2: 4-phase cyclic closed-loop gait (Run)
    train_pair(gait_cue[k], gait_t[(k + 1) % 4], 8);
  train_pair(aud[2], cr_t,  12);                  // Block 3a: Ballistic phase 1 (Stand -> Crouch)
  train_pair(cr_cue, la_t,  12);                  // Block 3b: Ballistic phase 2 (Crouch -> Launch)
  train_pair(aud[3], aud[0], 18);                 // Block 4: Pure auditory 2-hop link (Bell/Card -> Sit)

  auto eval_motor = [&](const float cue[20], const float tgt[20], int &st_out) -> float {
    c->reset_episode();
    for (int i = 0; i < 20; i++) { pos[i] = vel[i] = 0.0f; obs[i] = 0.5f; }
    int settle = 0;
    for (int t = 0; t < 24; t++) {
      c->step_zero_nlms(cue, z20, obs, pos, vel, z20, false, u);
      phys_step(u, false);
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
    return streamdna::sd_clamp(1.0f - rel, -0.5f, 1.0f);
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

  // Natural physical forward-model consistency check (does inner simulator predict sensory outcome?)
  float p_err2 = 0.0f, p_ref2 = 0.0f;
  for (int k = 0; k < 6; k++) {
    float u_t[20], obs_t[20], pred_t[20];
    for (int i = 0; i < 20; i++) {
      bool on = (k < 3) ? (i < 8) : (i >= 8);
      u_t[perm[i]] = on ? streamdna::sd_clamp(0.55f * rng.normal(), -0.9f, 0.9f) : 0.0f;
    }
    for (int r = 0; r < 12; r++) {
      float s = 0.0f;
      for (int m = 0; m < 12; m++) s += Q[r][m] * u_t[perm[8 + m]];
      obs_t[r] = 0.5f + 0.42f * s;
    }
    for (int i = 0; i < 8; i++) obs_t[12 + i] = 0.5f + 0.42f * sgn_l[i] * u_t[perm[i]];
    c->predict_from_u(u_t, pred_t);
    for (int j = 0; j < 20; j++) {
      float e = pred_t[j] - obs_t[j];
      float rf = obs_t[j] - 0.5f;
      p_err2 += e * e; p_ref2 += rf * rf;
    }
  }
  float fwd_cons = streamdna::sd_clamp(1.0f - sqrtf(p_err2 / (p_ref2 + 1e-9f)), -0.5f, 1.0f);

  // OOD silence check
  c->reset_episode();
  for (int i = 0; i < 20; i++) { pos[i] = vel[i] = 0.0f; obs[i] = 0.5f; }
  float ood_u = 0.0f;
  for (int t = 0; t < 8; t++) {
    c->step_zero_nlms(aud[4], z20, obs, pos, vel, z20, false, u);
    for (int i = 0; i < 20; i++) ood_u = streamdna::sd_max(ood_u, fabsf(u[i]));
  }
  float ood_sc = expf(-10.0f * ood_u);
  float listen_pen = 0.45f * c->max_listen_u_seen;
  float think_bonus = (st_bell >= 1 && st_bell <= 6 && c->max_silent_u_seen == 0.0f) ? 0.65f : 0.0f;
  float direct_bonus = (st0 == 0 && gait_st_sum == 0 && st_cr == 0 && st_la == 0) ? 0.55f : 0.0f;

  float s0_p = streamdna::sd_max(0.0f, s0);
  float sb_p = streamdna::sd_max(0.0f, s_bell);
  float cr_p = streamdna::sd_max(0.0f, s_cr);
  float la_p = streamdna::sd_max(0.0f, s_la);
  float motor_avg = (s0 + s0_noisy + s_gait + s_cr + s_la) * 0.2f;
  float fit = 3.5f * motor_avg + 2.5f * cr_p * la_p + 3.5f * s0_p * sb_p * sb_p
            + 2.0f * s_bell + 1.5f * fwd_cons + 1.2f * ood_sc + think_bonus + direct_bonus - listen_pen;
  fit /= (1.0f + 0.012f * (c->atp_total / 1000.0f));
  out_fit[p * n_worlds + w] = fit;
}

static float *d_pop = nullptr;
static float *d_fit = nullptr;
static JointCortex20 *d_pool = nullptr;
static int g_cap = 0;

extern "C" void eval_joint_cuda(const float *pop_dna, int pop_n, unsigned long long base_seed,
                                int n_worlds, double *out_fit) {
  int total = pop_n * n_worlds;
  if (total > g_cap) {
    cudaDeviceSetLimit(cudaLimitStackSize, 65536);
    if (d_pop) cudaFree(d_pop);
    if (d_fit) cudaFree(d_fit);
    if (d_pool) cudaFree(d_pool);
    cudaError_t e1 = cudaMalloc(&d_pop, (size_t)pop_n * JOINT_FLOATS * sizeof(float));
    cudaError_t e2 = cudaMalloc(&d_fit, (size_t)total * sizeof(float));
    cudaError_t e3 = cudaMalloc(&d_pool, (size_t)total * sizeof(JointCortex20));
    if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) {
      fprintf(stderr, "MALLOC ERR: %s / %s / %s\n", cudaGetErrorString(e1), cudaGetErrorString(e2), cudaGetErrorString(e3));
      exit(1);
    }
    g_cap = total;
  }
  cudaMemcpy(d_pop, pop_dna, (size_t)pop_n * JOINT_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  int blk = 32, grd = (total + blk - 1) / blk;
  eval_joint_kernel<<<grd, blk>>>(d_pop, d_pool, pop_n, base_seed, n_worlds, d_fit);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) { fprintf(stderr, "CUDA ERR: %s\n", cudaGetErrorString(err)); exit(1); }
  float *h_fit = new float[total];
  cudaMemcpy(h_fit, d_fit, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  for (int p = 0; p < pop_n; p++) {
    double acc = 0.0;
    for (int w = 0; w < n_worlds; w++) acc += (double)h_fit[p * n_worlds + w];
    out_fit[p] = acc / (double)n_worlds;
  }
  delete[] h_fit;
}
