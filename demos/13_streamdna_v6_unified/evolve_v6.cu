// ============================================================================
// StreamDNA v6.0 GPU Outer Evolution (EXACTLY 1,024 B = 1.0 KB Unified DNA!)
// Evolves ONE single unified organism across ALL 5 pillars + multi-horizon /
// multi-compute Anytime Iterative Thinking (H=7, K=16 & K=48) with:
//   - STRICTLY FROZEN Stage-1 256 B Homeostatic NMDA L_phi3
//   - Route-B sharpened 576 B F_theta (10-step R^2 = +0.93..+0.94)
//   - ZERO urgency timer, ZERO v_lat, ZERO maxp_w, ZERO 2-tier switch!
// ============================================================================
#include "../../core/streamdna_v6.hpp"
#include <cuda_runtime.h>
#include <cmath>

using namespace streamdna6;

struct Ortho4 {
  Real Q[4][4];
  __device__ void init(Rng &rng) {
    for (int r = 0; r < 4; r++)
      for (int c = 0; c < 4; c++) Q[r][c] = rng.normal();
    for (int r = 0; r < 4; r++) {
      for (int p = 0; p < r; p++) {
        Real d = 0;
        for (int c = 0; c < 4; c++) d += Q[r][c] * Q[p][c];
        for (int c = 0; c < 4; c++) Q[r][c] -= d * Q[p][c];
      }
      Real n2 = 0;
      for (int c = 0; c < 4; c++) n2 += Q[r][c] * Q[r][c];
      Real inv = Real(1) / std::sqrt(n2 + Real(1e-8));
      for (int c = 0; c < 4; c++) Q[r][c] *= inv;
    }
  }
};

__device__ static inline void render_vis8(const Ortho4 &O, int cls, Real img[SD6_SP_DIM],
                                          Rng *noise_rng, int occ_quad) {
  static const int OBJP[8][4] = {
    {0, 1, 2, 3}, {1, 0, 3, 2}, {2, 3, 0, 1}, {3, 2, 1, 0},
    {0, 2, 1, 3}, {1, 3, 0, 2},
    {2, 0, 3, 1}, {3, 1, 2, 0}
  };
  for (int q = 0; q < 4; q++) {
    int qr = q / 2, qc = q % 2;
    int pid = OBJP[cls][q];
    for (int sq = 0; sq < 4; sq++) {
      int sr = sq / 2, sc = sq % 2;
      int sid = pid ^ sq;
      for (int dr = 0; dr < 2; dr++)
        for (int dc = 0; dc < 2; dc++) {
          int r = qr * 4 + sr * 2 + dr;
          int c = qc * 4 + sc * 2 + dc;
          int base = (r * 8 + c) * 4;
          if (q == occ_quad) {
            for (int ch = 0; ch < 4; ch++) img[base + ch] = Real(0);
          } else {
            int col_idx = sid ^ (dr * 2 + dc);
            for (int ch = 0; ch < 4; ch++) {
              Real v = O.Q[ch][col_idx];
              if (noise_rng) v += Real(0.06) * noise_rng->normal();
              img[base + ch] = v;
            }
          }
        }
    }
  }
}

template <int N_VECS, int DIM>
__device__ static inline void make_ortho(Rng &rng, Real out[N_VECS][DIM]) {
  for (int v = 0; v < N_VECS; v++) {
    for (int i = 0; i < DIM; i++) out[v][i] = rng.normal();
    for (int p = 0; p < v; p++) {
      Real d = 0;
      for (int i = 0; i < DIM; i++) d += out[v][i] * out[p][i];
      for (int i = 0; i < DIM; i++) out[v][i] -= d * out[p][i];
    }
    Real n2 = 0;
    for (int i = 0; i < DIM; i++) n2 += out[v][i] * out[v][i];
    Real inv = Real(1) / std::sqrt(n2 + Real(1e-8));
    for (int i = 0; i < DIM; i++) out[v][i] *= inv;
  }
}

__device__ static inline Real cos_sim(const Real *a, const Real *b, int n) {
  Real d = 0, na = 0, nb = 0;
  for (int i = 0; i < n; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / (std::sqrt(na * nb) + Real(1e-8));
}

struct EnvHaz { float x, y, r; };

__device__ static inline void render_ego_view(
    float px, float py, float pyaw, float gx, float gy,
    const EnvHaz *haz, int n_haz, float y_wall,
    Real view[SD6_FLOW_H * SD6_FLOW_W * SD6_C_SENS]) {
  float c = cosf(pyaw), s = sinf(pyaw);
  for (int r = 0; r < SD6_FLOW_H; r++) {
    float fwd = float(SD6_SELF_R - r) * 0.20f;
    for (int col = 0; col < SD6_FLOW_W; col++) {
      float lat = float(SD6_SELF_C - col) * 0.20f;
      float wx = px + c * fwd - s * lat;
      float wy = py + s * fwd + c * lat;
      float dh = fminf(y_wall - wy, y_wall + wy);
      for (int hi = 0; hi < n_haz; hi++) {
        float d = hypotf(wx - haz[hi].x, wy - haz[hi].y) - haz[hi].r;
        if (d < dh) dh = d;
      }
      int idx = (r * SD6_FLOW_W + col) * SD6_C_SENS;
      view[idx + 0] = __frcp_rn(1.0f + __expf(sd6_clamp(10.0f * dh, -16.0f, 16.0f)));
      float dg = hypotf(wx - gx, wy - gy);
      view[idx + 1] = sd6_clamp(1.0f - dg / 2.6f, 0.0f, 1.0f);
    }
  }
}

__global__ void eval_v6_kernel(
    const float *d_pop,         // [N_POP * SD6_DNA_FLOATS]
    StreamOrganismV6 *d_orgs,   // [N_POP * N_WORLDS]
    float *d_fit,               // [N_POP * N_WORLDS]
    float *d_met,               // [N_POP * N_WORLDS * 12]
    int N_POP, int N_WORLDS, uint64_t gen_seed) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N_POP * N_WORLDS;
  if (tid >= total) return;

  int gi = tid / N_WORLDS;
  int wi = tid % N_WORLDS;

  StreamDNAv6 dna;
  dna.decode(d_pop + gi * SD6_DNA_FLOATS, false);

  StreamOrganismV6 &org = d_orgs[tid];
  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  Rng rng(wseed);
  org.reset_blank(wseed ^ 0x123456789ULL);

  Ortho4 O;
  O.init(rng);
  Real ba_vecs[4][SD6_BA_DIM], bb_vecs[3][SD6_BB_DIM];
  make_ortho<4, SD6_BA_DIM>(rng, ba_vecs);
  make_ortho<3, SD6_BB_DIM>(rng, bb_vecs);

  Real x0[SD6_L0_DIM], xhat[SD6_L0_DIM];
  auto zero_x0 = [&]() { for (int i = 0; i < SD6_L0_DIM; i++) x0[i] = 0.0f; };

  // Phase 1: Unsupervised Compositional 8x8x4 Double-XOR Vision
  for (int ep = 0; ep < 8; ep++)
    for (int c = 0; c < 6; c++) { zero_x0(); render_vis8(O, c, x0, &rng, -1); org.settle_cycle(dna, x0, xhat, 3, 8, true, true, false); }
  for (int ep = 0; ep < 3; ep++)
    for (int c = 6; c < 8; c++) { zero_x0(); render_vis8(O, c, x0, &rng, -1); org.settle_cycle(dna, x0, xhat, 3, 8, true, true, false); }

  // Phase 2: Direct Bundle-A <-> Bundle-B Motor Binding
  for (int ep = 0; ep < 10; ep++)
    for (int c = 0; c < 3; c++) {
      zero_x0();
      for (int i = 0; i < SD6_BA_DIM; i++) x0[SD6_SP_DIM + i] = ba_vecs[c][i];
      for (int i = 0; i < SD6_BB_DIM; i++) x0[SD6_SP_DIM + SD6_BA_DIM + i] = bb_vecs[c][i];
      org.settle_cycle(dna, x0, xhat, 3, 8, true, true, false);
    }

  // Phase 3: Silent Reading Lessons (Spatial Card <-> Bundle-A)
  for (int ep = 0; ep < 10; ep++)
    for (int c = 0; c < 3; c++) {
      zero_x0(); render_vis8(O, c, x0, &rng, -1);
      for (int i = 0; i < SD6_BA_DIM; i++) x0[SD6_SP_DIM + i] = ba_vecs[c][i];
      org.settle_cycle(dna, x0, xhat, 3, 8, true, true, false);
    }

  // Phase 4: Self-Supervised L3 Lateral Fast<->Slow Temporal Binding
  for (int ep = 0; ep < 8; ep++)
    for (int c = 0; c < 6; c++) {
      org.reset_temporal_memory();
      zero_x0(); render_vis8(O, c, x0, &rng, -1);
      org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
      for (int t = 0; t < 4; t++) org.step_temporal_wm(dna, org.L3.h, (t == 3));
    }

  // Phase 5: Childhood Play in Safe Random Obstacle Nursery (unit-ball motor actions, ZERO canyon seen!)
  float ang = 6.2831853f * rng.uniform();
  float cq = cosf(ang), sq = sinf(ang);
  float sc_spd = 0.78f + 0.38f * rng.uniform();
  float asym_L = 0.85f + 0.30f * rng.uniform();
  float asym_R = 0.75f + 0.35f * rng.uniform();
  auto u_to_phys = [&](const Real u_in[SD6_UDIM], float &vfwd, float &vyaw) {
    Real u[SD6_UDIM] = {u_in[0], u_in[1]};
    project_u_ball(u);
    float m0 = cq * u[0] - sq * u[1];
    float m1 = sq * u[0] + cq * u[1];
    vfwd = 0.145f * sc_spd * (0.55f + 0.45f * m0);
    vyaw = 0.34f * (m1 >= 0.0f ? asym_L * m1 : asym_R * m1);
  };
  Real vt[SD6_FLOW_H * SD6_FLOW_W * SD6_C_SENS], vtp1[SD6_FLOW_H * SD6_FLOW_W * SD6_C_SENS];
  int n_play_eps = (wi % 2 == 0) ? 24 : 40;
  for (int ep = 0; ep < n_play_eps; ep++) {
    EnvHaz nhaz[2] = {
      {0.4f + 1.0f * rng.uniform(), -0.5f + 1.0f * rng.uniform(), 0.22f},
      {0.4f + 1.0f * rng.uniform(), -0.5f + 1.0f * rng.uniform(), 0.22f},
    };
    float gx = 1.6f, gy = -0.4f + 0.8f * rng.uniform();
    float px = 0.0f, py = -0.3f + 0.6f * rng.uniform(), pyaw = 0.7f * rng.normal();
    for (int st = 0; st < 16; st++) {
      render_ego_view(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, vt);
      Real u[SD6_UDIM] = {0.80f * rng.normal(), 0.80f * rng.normal()};
      project_u_ball(u);
      float vf, vw; u_to_phys(u, vf, vw);
      px += cosf(pyaw) * vf + 0.015f * rng.normal();
      py += sinf(pyaw) * vf + 0.015f * rng.normal();
      pyaw += vw + 0.030f * rng.normal();
      render_ego_view(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, vtp1);
      const Real *sp = &vtp1[(SD6_SELF_R * SD6_FLOW_W + SD6_SELF_C) * SD6_C_SENS];
      org.learn_play_step(dna, vt, u, vtp1, -2.5f * sp[0], 2.0f * sp[1]);
    }
  }

  // ---- Eval Pillars 1-4 ----
  Real prot[8][SD6_L3_K];
  for (int c = 0; c < 8; c++) {
    for (int k = 0; k < SD6_L3_K; k++) prot[c][k] = 0.0f;
    for (int s = 0; s < 2; s++) {
      zero_x0(); render_vis8(O, c, x0, &rng, -1);
      org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
      for (int k = 0; k < SD6_L3_K; k++) prot[c][k] += 0.5f * org.L3.h[k];
    }
  }
  auto probe_cls = [&]() -> int {
    int bc = 0; float bs = -1e9f;
    for (int c = 0; c < 8; c++) {
      float cs = cos_sim(org.L3.h, prot[c], SD6_L3_K);
      if (cs > bs) { bs = cs; bc = c; }
    }
    return bc;
  };
  float vis_base = 0, vis_nov = 0, vis_occ = 0, ss_res = 0, ss_tot = 0;
  for (int c = 0; c < 6; c++) { zero_x0(); render_vis8(O, c, x0, &rng, -1); org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false); if (probe_cls() == c) vis_base += 1.0f / 6.0f; }
  for (int c = 6; c < 8; c++) { zero_x0(); render_vis8(O, c, x0, &rng, -1); org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false); if (probe_cls() == c) vis_nov += 0.5f; }
  for (int c = 0; c < 6; c++) {
    int oq = (c + wi) % 4;
    Real clean[SD6_SP_DIM]; render_vis8(O, c, clean, nullptr, -1);
    zero_x0(); render_vis8(O, c, x0, &rng, oq);
    org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
    if (probe_cls() == c) vis_occ += 1.0f / 6.0f;
    int qr = oq / 2, qc = oq % 2;
    for (int dr = 0; dr < 4; dr++)
      for (int dc = 0; dc < 4; dc++) {
        int base = ((qr * 4 + dr) * 8 + (qc * 4 + dc)) * 4;
        for (int ch = 0; ch < 4; ch++) {
          float gt = clean[base + ch], pr = xhat[base + ch];
          ss_res += (gt - pr) * (gt - pr); ss_tot += gt * gt;
        }
      }
  }
  float occ_r2 = 1.0f - ss_res / (ss_tot + 1e-6f);

  float voice_acc = 0, read2_acc = 0, ood_sil = 0;
  auto match_bb = [&](const Real out[SD6_L0_DIM], int c) -> bool {
    const Real *ob = out + SD6_SP_DIM + SD6_BA_DIM;
    float n2 = 0; for (int i = 0; i < SD6_BB_DIM; i++) n2 += ob[i] * ob[i];
    if (n2 < 0.02f) return false;
    int best = 0; float bc = -1e9f;
    for (int k = 0; k < 3; k++) { float cs = cos_sim(ob, bb_vecs[k], SD6_BB_DIM); if (cs > bc) { bc = cs; best = k; } }
    return best == c && bc > 0.35f;
  };
  for (int c = 0; c < 3; c++) {
    Real out[SD6_L0_DIM], mut = 0;
    zero_x0(); for (int i = 0; i < SD6_BA_DIM; i++) x0[SD6_SP_DIM + i] = ba_vecs[c][i];
    org.think_and_gate(dna, x0, out, mut, 1, true);
    if (match_bb(out, c)) voice_acc += 1.0f / 3.0f;
    zero_x0(); render_vis8(O, c, x0, &rng, -1);
    org.think_and_gate(dna, x0, out, mut, 2, true);
    if (match_bb(out, c)) read2_acc += 1.0f / 3.0f;
  }
  {
    Real out[SD6_L0_DIM], mut = 0;
    zero_x0(); for (int i = 0; i < SD6_BA_DIM; i++) x0[SD6_SP_DIM + i] = ba_vecs[3][i];
    org.think_and_gate(dna, x0, out, mut, 2, true);
    float n2 = 0; for (int i = 0; i < SD6_BB_DIM; i++) n2 += out[SD6_SP_DIM + SD6_BA_DIM + i] * out[SD6_SP_DIM + SD6_BA_DIM + i];
    if (n2 == 0.0f) ood_sil += 0.5f;
    zero_x0(); for (int i = 0; i < SD6_SP_DIM; i++) x0[i] = 0.55f * rng.normal();
    org.think_and_gate(dna, x0, out, mut, 2, true);
    n2 = 0; for (int i = 0; i < SD6_BB_DIM; i++) n2 += out[SD6_SP_DIM + SD6_BA_DIM + i] * out[SD6_SP_DIM + SD6_BA_DIM + i];
    if (n2 == 0.0f) ood_sil += 0.5f;
  }

  float wm_3s = 0;
  Real zh[SD6_L3_K]; for (int k = 0; k < SD6_L3_K; k++) zh[k] = 0.0f;
  for (int tr = 0; tr < 8; tr++) {
    int cue = (tr + wi) % 6, mp = tr % 4;
    int strm[4]; int di = 0;
    for (int p = 0; p < 4; p++) strm[p] = (p == mp) ? cue : (cue + 1 + di++) % 6;
    org.reset_temporal_memory();
    for (int t = 0; t < 4; t++) {
      zero_x0(); render_vis8(O, cue, x0, &rng, -1);
      org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
      org.step_temporal_wm(dna, org.L3.h, false);
    }
    for (int t = 0; t < 75; t++) org.step_temporal_wm(dna, zh, false);
    int bp = 0; float bsc = -1e9f;
    for (int p = 0; p < 4; p++) {
      float sc = 0.0f;
      for (int t = 0; t < 3; t++) {
        zero_x0(); render_vis8(O, strm[p], x0, &rng, -1);
        org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
        sc = org.step_temporal_wm(dna, org.L3.h, false);
      }
      if (sc > bsc) { bsc = sc; bp = p; }
      for (int g = 0; g < 4; g++) org.step_temporal_wm(dna, zh, false);
    }
    if (bp == mp) wm_3s += 1.0f / 8.0f;
  }

  // ---- Eval Pillar 5: Multi-Step Latent Rollout (7s) + Pure Anytime Canyon Survival (K=16 & K=48) ----
  float r2_7s = 0.0f;
  {
    EnvHaz thaz[2] = {{0.72f, -0.02f, 0.25f}, {0.96f, 0.42f, 0.28f}};
    float s7r = 0, s7t = 1e-6f;
    Real zc[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT], zn[SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT];
    for (int s = 0; s < 3; s++) {
      float px = 0.30f * rng.uniform(), py = -0.25f + 0.5f * rng.uniform(), pyaw = 0.30f * rng.normal();
      render_ego_view(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, vt);
      org.encode_init(dna, vt, zc);
      Real kn[3][SD6_UDIM];
      for (int j = 0; j < 3; j++) { kn[j][0] = 0.80f * rng.normal(); kn[j][1] = 0.80f * rng.normal(); project_u_ball(kn[j]); }
      for (int k = 0; k < 7; k++) {
        float pos = (float(k) / 6.0f) * 2.0f;
        int j0 = pos >= 1.0f ? 1 : 0; float frac = pos - float(j0);
        Real u[SD6_UDIM] = {(1.0f - frac) * kn[j0][0] + frac * kn[j0 + 1][0],
                            (1.0f - frac) * kn[j0][1] + frac * kn[j0 + 1][1]};
        project_u_ball(u);
        float vf, vw; u_to_phys(u, vf, vw);
        px += cosf(pyaw) * vf; py += sinf(pyaw) * vf; pyaw += vw;
        render_ego_view(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, vtp1);
        org.imagine_step(dna, zc, u, zn);
        for (int i = 0; i < SD6_FLOW_H * SD6_FLOW_W * SD6_C_TOT; i++) zc[i] = zn[i];
        if (k == 6) {
          for (int r = 1; r < SD6_FLOW_H - 1; r++)
            for (int c = 1; c < SD6_FLOW_W - 1; c++)
              for (int ch = 0; ch < SD6_C_SENS; ch++) {
                float gt = vtp1[(r * SD6_FLOW_W + c) * SD6_C_SENS + ch];
                float pr = zn[(r * SD6_FLOW_W + c) * SD6_C_TOT + ch];
                s7r += (gt - pr) * (gt - pr); s7t += gt * gt;
              }
        }
      }
    }
    r2_7s = sd6_clamp(1.0f - s7r / s7t, -1.0f, 1.0f);
  }

  float pass_k16 = 0.0f, pass_k48 = 0.0f, prog_all = 0.0f, clf_rate = 0.0f;
  for (int ep = 0; ep < 2; ep++) {
    bool is_hi = (ep == 1);
    float side = ((wi + ep) % 2 == 0) ? 1.0f : -1.0f;
    EnvHaz chaz[2] = {{0.72f, -0.02f * side, 0.25f}, {0.96f, 0.42f * side, 0.28f}};
    float px = 0.0f, py = 0.0f, pyaw = 0.06f * rng.normal();
    float min_d = 1.65f;
    bool ok = false, clf = false;
    for (int st = 0; st < 32; st++) {
      render_ego_view(px, py, pyaw, 1.65f, 0.0f, chaz, 2, 0.66f, vt);
      Real u[SD6_UDIM], mut = 0;
      if (!is_hi) org.dream_anytime<16, 2, 3>(dna, vt, 7, rng, u, mut, nullptr, true);
      else        org.dream_anytime<48, 3, 3>(dna, vt, 7, rng, u, mut, nullptr, true);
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
    prog_all += 0.5f * sd6_clamp((1.65f - min_d) / 1.65f, 0.0f, 1.0f);
  }

  float fit = 1.5f * vis_base
            + 1.5f * vis_nov
            + 2.0f * vis_occ
            + 1.5f * sd6_clamp(occ_r2, -0.5f, 1.0f)
            + 1.5f * voice_acc
            + 2.5f * read2_acc
            + 1.5f * ood_sil
            + 2.5f * wm_3s
            + 2.5f * r2_7s
            + 3.5f * pass_k16
            + 5.5f * pass_k48
            + 1.5f * prog_all
            - 0.8f * clf_rate;

  d_fit[tid] = fit;
  float *m = d_met + tid * 12;
  m[0] = vis_base; m[1] = vis_nov; m[2] = vis_occ; m[3] = occ_r2;
  m[4] = voice_acc; m[5] = read2_acc; m[6] = ood_sil; m[7] = wm_3s;
  m[8] = r2_7s; m[9] = pass_k16; m[10] = pass_k48; m[11] = clf_rate;
}

extern "C" {
static float *g_dp = nullptr, *g_df = nullptr, *g_dm = nullptr;
static StreamOrganismV6 *g_do = nullptr;
static int g_cap = 0;

void sdv6_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
                   int n_pop, int n_worlds, uint64_t gen_seed) {
  int total = n_pop * n_worlds;
  if (total > g_cap) {
    if (g_dp) cudaFree(g_dp);
    if (g_do) cudaFree(g_do);
    if (g_df) cudaFree(g_df);
    if (g_dm) cudaFree(g_dm);
    cudaMalloc(&g_dp, (size_t)n_pop * SD6_DNA_FLOATS * sizeof(float));
    cudaMalloc(&g_do, (size_t)total * sizeof(StreamOrganismV6));
    cudaMalloc(&g_df, (size_t)total * sizeof(float));
    cudaMalloc(&g_dm, (size_t)total * 12 * sizeof(float));
    g_cap = total;
  }
  cudaMemcpy(g_dp, h_pop, (size_t)n_pop * SD6_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  int threads = 32;
  int blocks = (total + threads - 1) / threads;
  eval_v6_kernel<<<blocks, threads>>>(g_dp, g_do, g_df, g_dm, n_pop, n_worlds, gen_seed);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fit, g_df, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_dm, (size_t)total * 12 * sizeof(float), cudaMemcpyDeviceToHost);
}
}
