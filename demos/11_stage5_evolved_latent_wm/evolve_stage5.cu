// ============================================================================
// Stage-5 GPU Outer Evolution (ZERO MuJoCo!):
// Evolves the 576 B Local Nonlinear Latent Cell F_theta + 64 B scalars
// directly on multi-step rollout fidelity (1s/4s/6s R^2) AND multi-compute /
// multi-horizon canyon survival (H=4/K=20 AND H=6/K=48!) under realistic
// random physical slippage & L/R gait asymmetry!
// ============================================================================
#include "stage5_latent_sheet.hpp"
#include <cuda_runtime.h>
#include <cmath>

using namespace stage5;

struct EnvHaz { float x, y, r; };

__device__ static inline void render_ego(
    float px, float py, float pyaw, float gx, float gy,
    const EnvHaz *haz, int n_haz, float y_wall,
    Real view[S5_H * S5_W * S5_C_SENS]) {
  float c = cosf(pyaw), s = sinf(pyaw);
  for (int r = 0; r < S5_H; r++) {
    float fwd = float(S5_SELF_R - r) * 0.20f;
    for (int col = 0; col < S5_W; col++) {
      float lat = float(S5_SELF_C - col) * 0.20f;
      float wx = px + c * fwd - s * lat;
      float wy = py + s * fwd + c * lat;
      float dh = fminf(y_wall - wy, y_wall + wy);
      for (int hi = 0; hi < n_haz; hi++) {
        float d = hypotf(wx - haz[hi].x, wy - haz[hi].y) - haz[hi].r;
        if (d < dh) dh = d;
      }
      int idx = (r * S5_W + col) * S5_C_SENS;
      view[idx + 0] = __frcp_rn(1.0f + __expf(s5_clamp(10.0f * dh, -16.0f, 16.0f)));
      float dg = hypotf(wx - gx, wy - gy);
      view[idx + 1] = s5_clamp(1.0f - dg / 2.6f, 0.0f, 1.0f);
    }
  }
}

__global__ void eval_stage5_kernel(
    const float *d_pop,         // [N_POP * S5_DNA_FLOATS]
    Stage5SheetOrg *d_orgs,     // [N_POP * N_WORLDS]
    float *d_fit,               // [N_POP * N_WORLDS]
    float *d_met,               // [N_POP * N_WORLDS * 6]
    int N_POP, int N_WORLDS, uint64_t gen_seed) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N_POP * N_WORLDS;
  if (tid >= total) return;

  int gi = tid / N_WORLDS;
  int wi = tid % N_WORLDS;

  Stage5DNA dna;
  dna.decode(d_pop + gi * S5_DNA_FLOATS);
  Stage5SheetOrg &org = d_orgs[tid];
  org.reset_blank();

  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  Rng rng(wseed);

  // Unknown random 2x2 muscle rotation + speed + L/R asymmetry per blind life (ZERO MuJoCo!)
  float ang = 6.2831853f * rng.uniform();
  float cq = cosf(ang), sq = sinf(ang);
  float sc_spd = 0.78f + 0.38f * rng.uniform();
  float asym_L = 0.85f + 0.30f * rng.uniform();
  float asym_R = 0.75f + 0.35f * rng.uniform();
  auto u_to_phys = [&](const Real u[S5_UDIM], float &vfwd, float &vyaw) {
    float m0 = cq * u[0] - sq * u[1];
    float m1 = sq * u[0] + cq * u[1];
    vfwd = 0.145f * sc_spd * (0.55f + 0.45f * m0);
    vyaw = 0.34f * (m1 >= 0.0f ? asym_L * m1 : asym_R * m1);
  };

  // Phase 1: Self-Supervised Childhood Play on benign random obstacles (ZERO canyon seen!)
  // Mix short (320) & long (640) play worlds so scaling works at BOTH!
  int n_play_eps = (wi % 2 == 0) ? 24 : 40;
  Real vt[S5_H * S5_W * S5_C_SENS], vtp1[S5_H * S5_W * S5_C_SENS];
  for (int ep = 0; ep < n_play_eps; ep++) {
    EnvHaz nhaz[2] = {
      {0.4f + 1.0f * rng.uniform(), -0.5f + 1.0f * rng.uniform(), 0.22f},
      {0.4f + 1.0f * rng.uniform(), -0.5f + 1.0f * rng.uniform(), 0.22f},
    };
    float gx = 1.6f, gy = -0.4f + 0.8f * rng.uniform();
    float px = 0.0f, py = -0.3f + 0.6f * rng.uniform(), pyaw = 0.7f * rng.normal();
    for (int st = 0; st < 16; st++) {
      render_ego(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, vt);
      Real u[S5_UDIM] = {s5_clamp(0.80f * rng.normal(), -1.0f, 1.0f), s5_clamp(0.80f * rng.normal(), -1.0f, 1.0f)};
      float vf, vw; u_to_phys(u, vf, vw);
      px += cosf(pyaw) * vf + 0.015f * rng.normal();
      py += sinf(pyaw) * vf + 0.015f * rng.normal();
      pyaw += vw + 0.03f * rng.normal();
      render_ego(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, vtp1);
      const Real *sp = &vtp1[(S5_SELF_R * S5_W + S5_SELF_C) * S5_C_SENS];
      org.learn_play_step(dna, vt, u, vtp1, -2.5f * sp[0], 2.0f * sp[1]);
    }
  }

  // Eval 1: Multi-step Autoregressive Fidelity (1-step, 4-step, AND 6-step R^2 on unseen canyon!)
  float r2_1s = 0.0f, r2_4s = 0.0f, r2_6s = 0.0f;
  {
    EnvHaz thaz[2] = {{0.72f, -0.02f, 0.25f}, {0.96f, 0.42f, 0.28f}};
    float s1r = 0, s1t = 1e-6f, s4r = 0, s4t = 1e-6f, s6r = 0, s6t = 1e-6f;
    Real zc[S5_H * S5_W * S5_C_TOT], zn[S5_H * S5_W * S5_C_TOT];
    for (int s = 0; s < 4; s++) {
      float px = 0.35f * rng.uniform(), py = -0.25f + 0.5f * rng.uniform(), pyaw = 0.35f * rng.normal();
      render_ego(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, vt);
      org.encode_init(dna, vt, zc);
      for (int k = 0; k < 6; k++) {
        Real u[S5_UDIM] = {s5_clamp(0.65f * rng.normal(), -1.0f, 1.0f), s5_clamp(0.65f * rng.normal(), -1.0f, 1.0f)};
        float vf, vw; u_to_phys(u, vf, vw);
        px += cosf(pyaw) * vf; py += sinf(pyaw) * vf; pyaw += vw;
        render_ego(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, vtp1);
        org.imagine_step(dna, zc, u, zn);
        for (int i = 0; i < S5_H * S5_W * S5_C_TOT; i++) zc[i] = zn[i];
        if (k == 0 || k == 3 || k == 5) {
          float er = 0, tot = 0;
          for (int r = 1; r < S5_H - 1; r++)
            for (int c = 1; c < S5_W - 1; c++)
              for (int ch = 0; ch < S5_C_SENS; ch++) {
                float gt = vtp1[(r * S5_W + c) * S5_C_SENS + ch];
                float pr = zn[(r * S5_W + c) * S5_C_TOT + ch];
                er += (gt - pr) * (gt - pr); tot += gt * gt;
              }
          if (k == 0) { s1r += er; s1t += tot; }
          else if (k == 3) { s4r += er; s4t += tot; }
          else { s6r += er; s6t += tot; }
        }
      }
    }
    r2_1s = s5_clamp(1.0f - s1r / s1t, -1.0f, 1.0f);
    r2_4s = s5_clamp(1.0f - s4r / s4t, -1.0f, 1.0f);
    r2_6s = s5_clamp(1.0f - s6r / s6t, -1.0f, 1.0f);
  }

  // Eval 2: Unseen Asymmetric Canyon at BOTH Fast (H=4, K=16) AND Deep/High-Compute (H=6, K=48)!
  // Explicitly selects F_theta that POSITIVELY SCALES with Horizon H & Compute K!
  float pass_h4 = 0.0f, pass_h6 = 0.0f, prog_all = 0.0f;
  for (int ep = 0; ep < 2; ep++) {
    bool is_deep = (ep == 1);
    float side = ((wi + ep) % 2 == 0) ? 1.0f : -1.0f;
    EnvHaz chaz[2] = {{0.72f, -0.02f * side, 0.25f}, {0.96f, 0.42f * side, 0.28f}};
    float px = 0.0f, py = 0.0f, pyaw = 0.06f * rng.normal();
    float min_d = 1.65f;
    bool ok = false;
    for (int st = 0; st < 32; st++) {
      render_ego(px, py, pyaw, 1.65f, 0.0f, chaz, 2, 0.66f, vt);
      Real u[S5_UDIM];
      if (!is_deep) org.dream_continuous<16, 2>(dna, vt, 4, rng, u, true);
      else          org.dream_continuous<32, 3>(dna, vt, 6, rng, u, true);
      float vf, vw; u_to_phys(u, vf, vw);
      px += cosf(pyaw) * vf + 0.020f * rng.normal();
      py += sinf(pyaw) * vf + 0.020f * rng.normal();
      pyaw += vw + 0.040f * rng.normal();
      float dh = fminf(0.66f - py, 0.66f + py);
      for (int j = 0; j < 2; j++) dh = fminf(dh, hypotf(px - chaz[j].x, py - chaz[j].y) - chaz[j].r);
      if (dh < 0.0f) break;
      float d = hypotf(1.65f - px, -py);
      if (d < min_d) min_d = d;
      if (d < 0.28f) { ok = true; break; }
    }
    if (ok) { if (!is_deep) pass_h4 = 1.0f; else pass_h6 = 1.0f; }
    prog_all += 0.5f * s5_clamp((1.65f - min_d) / 1.65f, 0.0f, 1.0f);
  }

  float fit = 1.0f * r2_1s
            + 2.0f * r2_4s
            + 2.5f * r2_6s
            + 3.0f * pass_h4
            + 4.5f * pass_h6
            + 1.5f * prog_all;

  d_fit[tid] = fit;
  float *m = d_met + tid * 6;
  m[0] = r2_1s; m[1] = r2_4s; m[2] = r2_6s;
  m[3] = pass_h4; m[4] = pass_h6; m[5] = prog_all;
}

extern "C" {
static float *g_dp = nullptr, *g_df = nullptr, *g_dm = nullptr;
static Stage5SheetOrg *g_orgs = nullptr;
static int g_cap = 0;

void stage5_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
                     int n_pop, int n_worlds, uint64_t gen_seed) {
  int total = n_pop * n_worlds;
  if (total > g_cap) {
    if (g_dp) cudaFree(g_dp);
    if (g_df) cudaFree(g_df);
    if (g_dm) cudaFree(g_dm);
    if (g_orgs) cudaFree(g_orgs);
    cudaMalloc(&g_dp, (size_t)n_pop * S5_DNA_FLOATS * sizeof(float));
    cudaMalloc(&g_df, (size_t)total * sizeof(float));
    cudaMalloc(&g_dm, (size_t)total * 6 * sizeof(float));
    cudaMalloc(&g_orgs, (size_t)total * sizeof(Stage5SheetOrg));
    g_cap = total;
  }
  cudaMemcpy(g_dp, h_pop, (size_t)n_pop * S5_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  eval_stage5_kernel<<<(total + 63) / 64, 64>>>(g_dp, g_orgs, g_df, g_dm, n_pop, n_worlds, gen_seed);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fit, g_df, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_dm, (size_t)total * 6 * sizeof(float), cudaMemcpyDeviceToHost);
}
}
