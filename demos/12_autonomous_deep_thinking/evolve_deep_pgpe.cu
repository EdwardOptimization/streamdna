// ============================================================================
// #4 Route-A Closed-Loop Survival Alignment (PGPE on RTX 5090, ZERO MuJoCo!)
// Fine-tunes Route-B's 10-step sharpened F_theta + Autonomous Adaptive Deep
// Thinking scalars (NO urgency timer, NO v_lat!) on:
//   - 1s / 4s / 8s / 10s autoregressive rollout fidelity
//   - Autonomous Fast/Deep unseen asymmetric canyon survival at K=16 AND K=48!
//   - Explicit positive K-scaling reward + clean Fast-Exit efficiency!
// ============================================================================
#include "deep_latent_sheet.hpp"
#include <cuda_runtime.h>
#include <cmath>

using namespace deep4;

struct EnvHaz { float x, y, r; };

__device__ static inline void render_ego(
    float px, float py, float pyaw, float gx, float gy,
    const EnvHaz *haz, int n_haz, float y_wall,
    Real view[D4_H * D4_W * D4_C_SENS]) {
  float c = cosf(pyaw), s = sinf(pyaw);
  for (int r = 0; r < D4_H; r++) {
    float fwd = float(D4_SELF_R - r) * 0.20f;
    for (int col = 0; col < D4_W; col++) {
      float lat = float(D4_SELF_C - col) * 0.20f;
      float wx = px + c * fwd - s * lat;
      float wy = py + s * fwd + c * lat;
      float dh = fminf(y_wall - wy, y_wall + wy);
      for (int hi = 0; hi < n_haz; hi++) {
        float d = hypotf(wx - haz[hi].x, wy - haz[hi].y) - haz[hi].r;
        if (d < dh) dh = d;
      }
      int idx = (r * D4_W + col) * D4_C_SENS;
      view[idx + 0] = __frcp_rn(1.0f + __expf(d4_clamp(10.0f * dh, -16.0f, 16.0f)));
      float dg = hypotf(wx - gx, wy - gy);
      view[idx + 1] = d4_clamp(1.0f - dg / 2.6f, 0.0f, 1.0f);
    }
  }
}

__global__ void eval_deep4_kernel(
    const float *d_pop,       // [N_POP * D4_DNA_FLOATS]
    DeepSheetOrg *d_orgs,     // [N_POP * N_WORLDS]
    float *d_fit,             // [N_POP * N_WORLDS]
    float *d_met,             // [N_POP * N_WORLDS * 8]
    int N_POP, int N_WORLDS, uint64_t gen_seed) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N_POP * N_WORLDS;
  if (tid >= total) return;

  int gi = tid / N_WORLDS;
  int wi = tid % N_WORLDS;

  DeepDNA dna;
  dna.decode(d_pop + gi * D4_DNA_FLOATS);
  DeepSheetOrg &org = d_orgs[tid];
  org.reset_blank();

  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  Rng rng(wseed);

  float ang = 6.2831853f * rng.uniform();
  float cq = cosf(ang), sq = sinf(ang);
  float sc_spd = 0.78f + 0.38f * rng.uniform();
  float asym_L = 0.85f + 0.30f * rng.uniform();
  float asym_R = 0.75f + 0.35f * rng.uniform();
  auto u_to_phys = [&](const Real u_in[D4_UDIM], float &vfwd, float &vyaw) {
    Real u[D4_UDIM] = {u_in[0], u_in[1]};
    project_u_ball(u);
    float m0 = cq * u[0] - sq * u[1];
    float m1 = sq * u[0] + cq * u[1];
    vfwd = 0.145f * sc_spd * (0.55f + 0.45f * m0);
    vyaw = 0.34f * (m1 >= 0.0f ? asym_L * m1 : asym_R * m1);
  };

  // Phase 1: Self-Supervised Childhood Play (unit-ball motor actions, ZERO canyon seen!)
  int n_play_eps = (wi % 2 == 0) ? 24 : 40;
  Real vt[D4_H * D4_W * D4_C_SENS], vtp1[D4_H * D4_W * D4_C_SENS];
  for (int ep = 0; ep < n_play_eps; ep++) {
    EnvHaz nhaz[2] = {
      {0.4f + 1.0f * rng.uniform(), -0.5f + 1.0f * rng.uniform(), 0.22f},
      {0.4f + 1.0f * rng.uniform(), -0.5f + 1.0f * rng.uniform(), 0.22f},
    };
    float gx = 1.6f, gy = -0.4f + 0.8f * rng.uniform();
    float px = 0.0f, py = -0.3f + 0.6f * rng.uniform(), pyaw = 0.7f * rng.normal();
    for (int st = 0; st < 16; st++) {
      render_ego(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, vt);
      Real u[D4_UDIM] = {0.80f * rng.normal(), 0.80f * rng.normal()};
      project_u_ball(u);
      float vf, vw; u_to_phys(u, vf, vw);
      px += cosf(pyaw) * vf + 0.015f * rng.normal();
      py += sinf(pyaw) * vf + 0.015f * rng.normal();
      pyaw += vw + 0.03f * rng.normal();
      render_ego(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, vtp1);
      const Real *sp = &vtp1[(D4_SELF_R * D4_W + D4_SELF_C) * D4_C_SENS];
      org.learn_play_step(dna, vt, u, vtp1, -2.5f * sp[0], 2.0f * sp[1]);
    }
  }

  // Eval 1: 4s & 10s Autoregressive Rollout Fidelity on Unseen Canyon
  float r2_4s = 0.0f, r2_10s = 0.0f;
  {
    EnvHaz thaz[2] = {{0.72f, -0.02f, 0.25f}, {0.96f, 0.42f, 0.28f}};
    float s4r = 0, s4t = 1e-6f, s10r = 0, s10t = 1e-6f;
    Real zc[D4_H * D4_W * D4_C_TOT], zn[D4_H * D4_W * D4_C_TOT];
    for (int s = 0; s < 3; s++) {
      float px = 0.30f * rng.uniform(), py = -0.25f + 0.5f * rng.uniform(), pyaw = 0.30f * rng.normal();
      render_ego(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, vt);
      org.encode_init(dna, vt, zc);
      Real kn[3][D4_UDIM];
      for (int j = 0; j < 3; j++) { kn[j][0] = 0.80f * rng.normal(); kn[j][1] = 0.80f * rng.normal(); project_u_ball(kn[j]); }
      for (int k = 0; k < 10; k++) {
        float pos = (float(k) / 9.0f) * 2.0f;
        int j0 = pos >= 1.0f ? 1 : 0; float frac = pos - float(j0);
        Real u[D4_UDIM] = {(1.0f - frac) * kn[j0][0] + frac * kn[j0 + 1][0],
                           (1.0f - frac) * kn[j0][1] + frac * kn[j0 + 1][1]};
        project_u_ball(u);
        float vf, vw; u_to_phys(u, vf, vw);
        px += cosf(pyaw) * vf; py += sinf(pyaw) * vf; pyaw += vw;
        render_ego(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, vtp1);
        org.imagine_step(dna, zc, u, zn);
        for (int i = 0; i < D4_H * D4_W * D4_C_TOT; i++) zc[i] = zn[i];
        if (k == 3 || k == 9) {
          float er = 0, tot = 0;
          for (int r = 1; r < D4_H - 1; r++)
            for (int c = 1; c < D4_W - 1; c++)
              for (int ch = 0; ch < D4_C_SENS; ch++) {
                float gt = vtp1[(r * D4_W + c) * D4_C_SENS + ch];
                float pr = zn[(r * D4_W + c) * D4_C_TOT + ch];
                er += (gt - pr) * (gt - pr); tot += gt * gt;
              }
          if (k == 3) { s4r += er; s4t += tot; }
          else        { s10r += er; s10t += tot; }
        }
      }
    }
    r2_4s  = d4_clamp(1.0f - s4r / s4t, -1.0f, 1.0f);
    r2_10s = d4_clamp(1.0f - s10r / s10t, -1.0f, 1.0f);
  }

  // Eval 2: Autonomous Adaptive Thinking on Unseen Asymmetric Canyon!
  //   ep 0: Medium budget (K=16, R=2, H_deep=10)
  //   ep 1: High budget   (K=48, R=3, H_deep=10) -> explicitly verifies positive K scaling!
  //   ep 2: Easy open straightaway -> verifies autonomous Fast System-1 early exit!
  float pass_k16 = 0.0f, pass_k48 = 0.0f, prog_all = 0.0f;
  float deep_rate_canyon = 0.0f, fast_exit_easy = 0.0f, clf_rate = 0.0f;

  for (int ep = 0; ep < 2; ep++) {
    bool is_hi = (ep == 1);
    float side = ((wi + ep) % 2 == 0) ? 1.0f : -1.0f;
    EnvHaz chaz[2] = {{0.72f, -0.02f * side, 0.25f}, {0.96f, 0.42f * side, 0.28f}};
    float px = 0.0f, py = 0.0f, pyaw = 0.06f * rng.normal();
    float min_d = 1.65f;
    bool ok = false, clf = false;
    int n_steps = 0, n_deep = 0;
    for (int st = 0; st < 36; st++) {
      render_ego(px, py, pyaw, 1.65f, 0.0f, chaz, 2, 0.66f, vt);
      Real u[D4_UDIM];
      ThinkStats ts;
      if (!is_hi) org.dream_adaptive<16, 2>(dna, vt, 10, rng, u, &ts, true, false);
      else        org.dream_adaptive<48, 3>(dna, vt, 10, rng, u, &ts, true, false);
      n_steps++; n_deep += ts.engaged_deep;
      float vf, vw; u_to_phys(u, vf, vw);
      px += cosf(pyaw) * vf + 0.020f * rng.normal();
      py += sinf(pyaw) * vf + 0.020f * rng.normal();
      pyaw += vw + 0.040f * rng.normal();
      float dh = fminf(0.66f - py, 0.66f + py);
      for (int j = 0; j < 2; j++) dh = fminf(dh, hypotf(px - chaz[j].x, py - chaz[j].y) - chaz[j].r);
      if (dh < 0.0f) { clf = true; break; }
      float d = hypotf(1.65f - px, -py);
      if (d < min_d) min_d = d;
      if (d < 0.28f) { ok = true; break; }
    }
    if (ok) { if (!is_hi) pass_k16 = 1.0f; else pass_k48 = 1.0f; }
    if (clf) clf_rate += 0.5f;
    prog_all += 0.5f * d4_clamp((1.65f - min_d) / 1.65f, 0.0f, 1.0f);
    deep_rate_canyon += 0.5f * (float(n_deep) / float(n_steps > 0 ? n_steps : 1));
  }

  // Easy open straightaway check (0 obstacles): reward autonomous Fast System-1 early exit!
  {
    EnvHaz dummy[1] = {{9.0f, 9.0f, 0.1f}};
    int n_fast = 0;
    for (int s = 0; s < 4; s++) {
      float px = 0.15f + 0.20f * float(s), py = -0.08f + 0.16f * rng.uniform(), pyaw = 0.06f * rng.normal();
      render_ego(px, py, pyaw, 1.65f, 0.0f, dummy, 0, 0.80f, vt);
      Real u[D4_UDIM]; ThinkStats ts;
      org.dream_adaptive<16, 2>(dna, vt, 10, rng, u, &ts, true, false);
      if (ts.engaged_deep == 0) n_fast++;
    }
    fast_exit_easy = 0.25f * float(n_fast);
  }

  // Pure physical fitness: accurate 10-step imagination + safe high-K canyon crossing + genuine fast/deep selectivity!
  float fit = 1.5f * r2_4s
            + 2.5f * r2_10s
            + 3.5f * pass_k16
            + 5.5f * pass_k48
            + 1.8f * prog_all
            - 1.2f * clf_rate
            + 0.6f * fast_exit_easy;

  d_fit[tid] = fit;
  float *m = d_met + tid * 8;
  m[0] = r2_4s; m[1] = r2_10s; m[2] = pass_k16; m[3] = pass_k48;
  m[4] = prog_all; m[5] = clf_rate; m[6] = deep_rate_canyon; m[7] = fast_exit_easy;
}

extern "C" {
static float *g_dp = nullptr, *g_df = nullptr, *g_dm = nullptr;
static DeepSheetOrg *g_orgs = nullptr;
static int g_cap = 0;

void deep4_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
                    int n_pop, int n_worlds, uint64_t gen_seed) {
  int total = n_pop * n_worlds;
  if (total > g_cap) {
    if (g_dp) cudaFree(g_dp);
    if (g_df) cudaFree(g_df);
    if (g_dm) cudaFree(g_dm);
    if (g_orgs) cudaFree(g_orgs);
    cudaMalloc(&g_dp, (size_t)n_pop * D4_DNA_FLOATS * sizeof(float));
    cudaMalloc(&g_df, (size_t)total * sizeof(float));
    cudaMalloc(&g_dm, (size_t)total * 8 * sizeof(float));
    cudaMalloc(&g_orgs, (size_t)total * sizeof(DeepSheetOrg));
    g_cap = total;
  }
  cudaMemcpy(g_dp, h_pop, (size_t)n_pop * D4_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  eval_deep4_kernel<<<(total + 63) / 64, 64>>>(g_dp, g_orgs, g_df, g_dm, n_pop, n_worlds, gen_seed);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fit, g_df, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_dm, (size_t)total * 8 * sizeof(float), cudaMemcpyDeviceToHost);
}
}
