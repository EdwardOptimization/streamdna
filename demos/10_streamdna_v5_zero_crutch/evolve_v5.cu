// ============================================================================
// StreamDNA v5.0: GPU Outer-Evolution Evaluator (384 B Zero-Crutch DNA)
// Evaluates ALL 5 pillars inside ONE SINGLE continuous lifetime per organism:
//   1. Hierarchical 8x8x4 Double-XOR Vision (external read-only probe + Occ R^2)
//   2. Direct Bundle-A -> Bundle-B Motor Completion (1 cycle)
//   3. Modality-Free Silent Self-Feedback Reading (2 cycles, u_think===0) +
//      Branchless relu_tanh Exact-0 OOD Silence
//   4. Local-PV L3 4-Object Rapid Stream WM across 3.0s Silence (ZERO W_l23_l5!)
//   5. Pure Sensory-Latent Optical-Flow Childhood Play -> Unseen Canyon Continuous
//      Dream Mode (ZERO cos/sin, ZERO A*A enum, ZERO D_psi, ZERO MuJoCo!)
// ============================================================================

#include "../../core/streamdna.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

using namespace streamdna;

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

__device__ static inline void render_vis8(const Ortho4 &O, int cls, Real img[SD_SP_DIM],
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

// Environment egocentric retina renderer ONLY (NEVER called inside StreamOrganism!)
__device__ static inline void render_ego_view(
    float px, float py, float pyaw, float gx, float gy,
    const EnvHaz *haz, int n_haz, float y_wall,
    Real view[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C]) {
  float c = cosf(pyaw), s = sinf(pyaw);
  for (int r = 0; r < SD_FLOW_H; r++) {
    float fwd = float(SD_SELF_R - r) * 0.20f;
    for (int col = 0; col < SD_FLOW_W; col++) {
      float lat = float(SD_SELF_C - col) * 0.20f;
      float wx = px + c * fwd - s * lat;
      float wy = py + s * fwd + c * lat;
      float dh = fminf(y_wall - wy, y_wall + wy);
      for (int hi = 0; hi < n_haz; hi++) {
        float d = hypotf(wx - haz[hi].x, wy - haz[hi].y) - haz[hi].r;
        if (d < dh) dh = d;
      }
      int idx = (r * SD_FLOW_W + col) * SD_FLOW_C;
      view[idx + 0] = __frcp_rn(1.0f + __expf(sd_clamp(10.0f * dh, -16.0f, 16.0f)));
      float dg = hypotf(wx - gx, wy - gy);
      view[idx + 1] = sd_clamp(1.0f - dg / 2.6f, 0.0f, 1.0f);
    }
  }
}

__global__ void eval_v5_kernel(
    const float *d_pop,       // [N_POP * SD_DNA_FLOATS]
    StreamOrganism *d_orgs,   // [N_POP * N_WORLDS]
    float *d_fit,             // [N_POP * N_WORLDS]
    float *d_met,             // [N_POP * N_WORLDS * 10]
    int N_POP, int N_WORLDS, uint64_t gen_seed) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N_POP * N_WORLDS;
  if (tid >= total) return;

  int gi = tid / N_WORLDS;
  int wi = tid % N_WORLDS;

  StreamDNA dna;
  dna.decode(d_pop + gi * SD_DNA_FLOATS, false);

  StreamOrganism &org = d_orgs[tid];
  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  Rng rng(wseed);
  org.reset_blank(wseed ^ 0x123456789ULL);

  Ortho4 O;
  O.init(rng);
  Real ba_vecs[4][SD_BA_DIM]; // 0..2 commands, 3 OOD
  Real bb_vecs[3][SD_BB_DIM]; // 0..2 continuous muscles
  make_ortho<4, SD_BA_DIM>(rng, ba_vecs);
  make_ortho<3, SD_BB_DIM>(rng, bb_vecs);

  Real x0[SD_L0_DIM], xhat[SD_L0_DIM];
  auto zero_x0 = [&]() { for (int i = 0; i < SD_L0_DIM; i++) x0[i] = 0.0f; };

  // ==========================================================================
  // ONE CONTINUOUS LIFETIME — ALL 5 PILLARS ON ONE ZERO-CRUTCH ORGANISM!
  // ==========================================================================
  // Phase 1: Unsupervised Compositional 8x8x4 Double-XOR Vision (ZERO labels!)
  for (int ep = 0; ep < 8; ep++) {
    for (int c = 0; c < 6; c++) {
      zero_x0(); render_vis8(O, c, x0, &rng, -1);
      org.settle_cycle(dna, x0, xhat, 3, 8, true, true, false);
    }
  }
  for (int ep = 0; ep < 3; ep++) {
    for (int c = 6; c < 8; c++) {
      zero_x0(); render_vis8(O, c, x0, &rng, -1);
      org.settle_cycle(dna, x0, xhat, 3, 8, true, true, false);
    }
  }

  // Phase 2: Direct Bundle-A <-> Bundle-B Motor Binding
  for (int ep = 0; ep < 10; ep++) {
    for (int c = 0; c < 3; c++) {
      zero_x0();
      for (int i = 0; i < SD_BA_DIM; i++) x0[SD_SP_DIM + i] = ba_vecs[c][i];
      for (int i = 0; i < SD_BB_DIM; i++) x0[SD_SP_DIM + SD_BA_DIM + i] = bb_vecs[c][i];
      org.settle_cycle(dna, x0, xhat, 3, 8, true, true, false);
    }
  }

  // Phase 3: Silent Reading Lessons (Spatial Card <-> Bundle-A, Bundle-B = 0!)
  for (int ep = 0; ep < 10; ep++) {
    for (int c = 0; c < 3; c++) {
      zero_x0();
      render_vis8(O, c, x0, &rng, -1);
      for (int i = 0; i < SD_BA_DIM; i++) x0[SD_SP_DIM + i] = ba_vecs[c][i];
      org.settle_cycle(dna, x0, xhat, 3, 8, true, true, false);
    }
  }

  // Phase 4: Self-Supervised L3 Lateral Fast<->Slow Temporal Binding (ZERO W_l23_l5!)
  for (int ep = 0; ep < 8; ep++) {
    for (int c = 0; c < 6; c++) {
      org.reset_temporal_memory();
      zero_x0(); render_vis8(O, c, x0, &rng, -1);
      org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
      for (int t = 0; t < 4; t++) org.step_temporal_wm(dna, org.L3.h, (t == 3));
    }
  }

  // Phase 5: Childhood Play in Safe Random Obstacle Nursery (ZERO canyon seen!)
  // Unknown random 2x2 orthogonal continuous muscle rotation + generic physical L/R asymmetry
  // & ground-slippage jitter per blind life (ZERO MuJoCo during evolution!)
  float ang = 6.2831853f * rng.uniform();
  float cq = cosf(ang), sq = sinf(ang);
  float sc_spd = 0.85f + 0.30f * rng.uniform();
  float asym_L = 0.85f + 0.30f * rng.uniform();
  float asym_R = 0.72f + 0.35f * rng.uniform();
  auto u_to_phys = [&](const Real u[SD_UDIM], float &vfwd, float &vyaw) {
    float m0 = cq * u[0] - sq * u[1];
    float m1 = sq * u[0] + cq * u[1];
    vfwd = 0.16f * sc_spd * (0.55f + 0.45f * m0);
    vyaw = 0.38f * (m1 >= 0.0f ? asym_L * m1 : asym_R * m1);
  };
  Real vt[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C], vtp1[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C];
  for (int ep = 0; ep < 36; ep++) {
    EnvHaz nhaz[2] = {
      {0.4f + 1.0f * rng.uniform(), -0.5f + 1.0f * rng.uniform(), 0.22f},
      {0.4f + 1.0f * rng.uniform(), -0.5f + 1.0f * rng.uniform(), 0.22f},
    };
    float gx = 1.6f, gy = -0.4f + 0.8f * rng.uniform();
    float px = 0.0f, py = -0.3f + 0.6f * rng.uniform(), pyaw = 0.7f * rng.normal();
    for (int st = 0; st < 16; st++) {
      render_ego_view(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, vt);
      Real u[SD_UDIM] = {sd_clamp(0.75f * rng.normal(), -1.0f, 1.0f), sd_clamp(0.75f * rng.normal(), -1.0f, 1.0f)};
      float vf, vw; u_to_phys(u, vf, vw);
      px += cosf(pyaw) * vf + 0.015f * rng.normal();
      py += sinf(pyaw) * vf + 0.015f * rng.normal();
      pyaw += vw + 0.03f * rng.normal();
      render_ego_view(px, py, pyaw, gx, gy, nhaz, 2, 0.80f, vtp1);
      const Real *sp = &vtp1[(SD_SELF_R * SD_FLOW_W + SD_SELF_C) * SD_FLOW_C];
      org.learn_sensory_flow(dna, vt, u, vtp1, -2.5f * sp[0], 2.0f * sp[1]);
    }
  }

  // ==========================================================================
  // BLIND MULTI-PILLAR EVALUATION (ZERO classifier inside brain!)
  // ==========================================================================
  // 1. External read-only centroid probe on frozen L3.h (2 probe shots per class)
  Real prot[8][SD_L3_K];
  for (int c = 0; c < 8; c++) {
    for (int k = 0; k < SD_L3_K; k++) prot[c][k] = 0.0f;
    for (int s = 0; s < 2; s++) {
      zero_x0(); render_vis8(O, c, x0, &rng, -1);
      org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
      for (int k = 0; k < SD_L3_K; k++) prot[c][k] += 0.5f * org.L3.h[k];
    }
  }
  auto probe_cls = [&]() -> int {
    int bc = 0; float bs = -1e9f;
    for (int c = 0; c < 8; c++) {
      float cs = cos_sim(org.L3.h, prot[c], SD_L3_K);
      if (cs > bs) { bs = cs; bc = c; }
    }
    return bc;
  };
  float vis_base = 0.0f, vis_nov = 0.0f, vis_occ = 0.0f;
  for (int c = 0; c < 6; c++) {
    zero_x0(); render_vis8(O, c, x0, &rng, -1);
    org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
    if (probe_cls() == c) vis_base += 1.0f / 6.0f;
  }
  for (int c = 6; c < 8; c++) {
    zero_x0(); render_vis8(O, c, x0, &rng, -1);
    org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
    if (probe_cls() == c) vis_nov += 1.0f / 2.0f;
  }
  float ss_res = 0.0f, ss_tot = 0.0f;
  for (int c = 0; c < 6; c++) {
    int oq = (c + wi) % 4;
    Real clean[SD_SP_DIM];
    render_vis8(O, c, clean, nullptr, -1);
    zero_x0(); render_vis8(O, c, x0, &rng, oq);
    org.settle_cycle(dna, x0, xhat, 3, 8, true, false, false);
    if (probe_cls() == c) vis_occ += 1.0f / 6.0f;
    int qr = oq / 2, qc = oq % 2;
    for (int dr = 0; dr < 4; dr++)
      for (int dc = 0; dc < 4; dc++) {
        int base = ((qr * 4 + dr) * 8 + (qc * 4 + dc)) * 4;
        for (int ch = 0; ch < 4; ch++) {
          float gt = clean[base + ch], pr = xhat[base + ch];
          ss_res += (gt - pr) * (gt - pr);
          ss_tot += gt * gt;
        }
      }
  }
  float occ_r2 = 1.0f - ss_res / (ss_tot + 1e-6f);

  // 2 & 3. Direct Bundle-A -> B (1 cycle), Modality-Free 2-Cycle Reading, & Branchless Exact-0 OOD!
  float voice_acc = 0.0f, read2_acc = 0.0f, ood_sil = 0.0f;
  auto match_bb = [&](const Real out[SD_L0_DIM], int c) -> bool {
    const Real *ob = out + SD_SP_DIM + SD_BA_DIM;
    float n2 = 0.0f; for (int i = 0; i < SD_BB_DIM; i++) n2 += ob[i] * ob[i];
    if (n2 < 0.02f) return false;
    int best = 0; float bc = -1e9f;
    for (int k = 0; k < 3; k++) {
      float cs = cos_sim(ob, bb_vecs[k], SD_BB_DIM);
      if (cs > bc) { bc = cs; best = k; }
    }
    return best == c && bc > 0.35f;
  };
  for (int c = 0; c < 3; c++) {
    Real out[SD_L0_DIM], mut = 0;
    zero_x0();
    for (int i = 0; i < SD_BA_DIM; i++) x0[SD_SP_DIM + i] = ba_vecs[c][i];
    org.think_and_gate(dna, x0, out, mut, 1, true);
    if (match_bb(out, c)) voice_acc += 1.0f / 3.0f;

    zero_x0(); render_vis8(O, c, x0, &rng, -1);
    org.think_and_gate(dna, x0, out, mut, 2, true);
    if (match_bb(out, c)) read2_acc += 1.0f / 3.0f;
  }
  {
    Real out[SD_L0_DIM], mut = 0;
    zero_x0();
    for (int i = 0; i < SD_BA_DIM; i++) x0[SD_SP_DIM + i] = ba_vecs[3][i];
    org.think_and_gate(dna, x0, out, mut, 2, true);
    float n2 = 0.0f; for (int i = 0; i < SD_BB_DIM; i++) n2 += out[SD_SP_DIM + SD_BA_DIM + i] * out[SD_SP_DIM + SD_BA_DIM + i];
    if (n2 == 0.0f) ood_sil += 0.5f;

    zero_x0();
    for (int i = 0; i < SD_SP_DIM; i++) x0[i] = 0.55f * rng.normal();
    org.think_and_gate(dna, x0, out, mut, 2, true);
    n2 = 0.0f; for (int i = 0; i < SD_BB_DIM; i++) n2 += out[SD_SP_DIM + SD_BA_DIM + i] * out[SD_SP_DIM + SD_BA_DIM + i];
    if (n2 == 0.0f) ood_sil += 0.5f;
  }

  // 4. Local-PV 4-Object Rapid Stream WM across 75 ticks (3.0s) Silence (ZERO W_l23_l5!)
  float wm_3s = 0.0f;
  Real zh[SD_L3_K]; for (int k = 0; k < SD_L3_K; k++) zh[k] = 0.0f;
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

  // 5. Pure Sensory-Latent Unseen Canyon Continuous Dreaming (ZERO cos/sin, ZERO A*A, ZERO D_psi!)
  float flow_r2 = 0.0f, dream_pass = 0.0f, dream_prog = 0.0f;
  {
    EnvHaz thaz[2] = {{0.72f, -0.02f, 0.25f}, {0.96f, 0.42f, 0.28f}};
    float fr = 0.0f, ft = 1e-6f;
    Real vhat[SD_FLOW_H * SD_FLOW_W * SD_FLOW_C];
    for (int s = 0; s < 8; s++) {
      float px = 1.1f * rng.uniform(), py = -0.35f + 0.7f * rng.uniform(), pyaw = 0.5f * rng.normal();
      render_ego_view(px, py, pyaw, 1.65f, 0.0f, thaz, 2, 0.66f, vt);
      Real u[SD_UDIM] = {sd_clamp(0.6f * rng.normal(), -1.0f, 1.0f), sd_clamp(0.6f * rng.normal(), -1.0f, 1.0f)};
      float vf, vw; u_to_phys(u, vf, vw);
      render_ego_view(px + cosf(pyaw)*vf, py + sinf(pyaw)*vf, pyaw + vw, 1.65f, 0.0f, thaz, 2, 0.66f, vtp1);
      Real vh = 0;
      org.imagine_flow_step(vt, u, vhat, vh);
      for (int r = 1; r < SD_FLOW_H - 1; r++)
        for (int c = 1; c < SD_FLOW_W - 1; c++)
          for (int ch = 0; ch < SD_FLOW_C; ch++) {
            int idx = (r * SD_FLOW_W + c) * SD_FLOW_C + ch;
            float d = vtp1[idx] - vhat[idx];
            fr += d * d; ft += vtp1[idx] * vtp1[idx];
          }
    }
    flow_r2 = 1.0f - fr / ft;
  }
  for (int ep = 0; ep < 2; ep++) {
    float side = ((wi + ep) % 2 == 0) ? 1.0f : -1.0f;
    EnvHaz chaz[2] = {{0.72f, -0.02f * side, 0.25f}, {0.96f, 0.42f * side, 0.28f}};
    float px = 0.0f, py = 0.0f, pyaw = 0.06f * rng.normal();
    float init_d = 1.65f, min_d = init_d;
    bool ok = false;
    for (int st = 0; st < 28; st++) {
      render_ego_view(px, py, pyaw, 1.65f, 0.0f, chaz, 2, 0.66f, vt);
      Real u[SD_UDIM], mut = 0;
      org.dream_continuous<20, 3, 2>(dna, vt, 4, rng, u, mut, true);
      float vf, vw; u_to_phys(u, vf, vw);
      px += cosf(pyaw) * vf + 0.025f * rng.normal();
      py += sinf(pyaw) * vf + 0.025f * rng.normal();
      pyaw += vw + 0.045f * rng.normal();
      float dh = fminf(0.66f - py, 0.66f + py);
      for (int j = 0; j < 2; j++) dh = fminf(dh, hypotf(px - chaz[j].x, py - chaz[j].y) - chaz[j].r);
      if (dh < 0.0f) break;
      float d = hypotf(1.65f - px, -py);
      if (d < min_d) min_d = d;
      if (d < 0.26f) { ok = true; break; }
    }
    if (ok) dream_pass += 0.5f;
    dream_prog += sd_clamp((init_d - min_d) / init_d, 0.0f, 1.0f) * 0.5f;
  }

  float fit = 1.5f * vis_base
            + 1.5f * vis_nov
            + 2.0f * vis_occ
            + 1.5f * sd_clamp(occ_r2, -0.5f, 1.0f)
            + 1.5f * voice_acc
            + 2.5f * read2_acc
            + 1.5f * ood_sil
            + 2.5f * wm_3s
            + 1.5f * sd_clamp(flow_r2, -0.5f, 1.0f)
            + 4.0f * dream_pass
            + 1.5f * dream_prog;

  d_fit[tid] = fit;
  float *m = d_met + tid * 10;
  m[0] = vis_base;
  m[1] = vis_nov;
  m[2] = vis_occ;
  m[3] = occ_r2;
  m[4] = voice_acc;
  m[5] = read2_acc;
  m[6] = ood_sil;
  m[7] = wm_3s;
  m[8] = flow_r2;
  m[9] = dream_pass;
}

extern "C" {
static float *g_dp = nullptr, *g_df = nullptr, *g_dm = nullptr;
static StreamOrganism *g_do = nullptr;
static int g_cap = 0;

void sdv5_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
                   int n_pop, int n_worlds, uint64_t gen_seed) {
  int total = n_pop * n_worlds;
  if (total > g_cap) {
    if (g_dp) cudaFree(g_dp);
    if (g_do) cudaFree(g_do);
    if (g_df) cudaFree(g_df);
    if (g_dm) cudaFree(g_dm);
    cudaMalloc(&g_dp, (size_t)n_pop * SD_DNA_FLOATS * sizeof(float));
    cudaMalloc(&g_do, (size_t)total * sizeof(StreamOrganism));
    cudaMalloc(&g_df, (size_t)total * sizeof(float));
    cudaMalloc(&g_dm, (size_t)total * 10 * sizeof(float));
    g_cap = total;
  }
  cudaMemcpy(g_dp, h_pop, (size_t)n_pop * SD_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  int threads = 32;
  int blocks = (total + threads - 1) / threads;
  eval_v5_kernel<<<blocks, threads>>>(g_dp, g_do, g_df, g_dm, n_pop, n_worlds, gen_seed);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fit, g_df, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_dm, (size_t)total * 10 * sizeof(float), cudaMemcpyDeviceToHost);
}
} // extern "C"
