// ============================================================================
// StreamDNA v4.0: GPU Outer-Evolution Evaluator for Grand-Unified StreamBrain
// Supports 3-Stage Biological Phylogeny (ZERO MuJoCo, ZERO sign priors!):
//   mode = 0 (Full 5-Pillar Unified Lifetime, Stages 1 & 3):
//     1. Hierarchical 8x8x4 Double-XOR Vision (Base, 3-Shot Novel, 25% Occ + R^2)
//     2. Direct Voice -> Muscle Top-Down Completion
//     3. 2-Hop 0 dB Silent Visual Reading (u_think === 0.0) & Open-Set OOD Silence
//     4. 4-Object Rapid Stream Working Memory across 3.0s Silence (L3 morphogen)
//     5. Self-Supervised Nursery World Model + Sparse 5 Hz Synthetic Canyon Dreaming
//   mode = 1 (Focused Stage-2 Dream Critic Emergence on StreamBrain's own Top-Down WM):
//     Self-Supervised Nursery Babbling inside L1-L2-L3 -> cache_imagined_physics ->
//     6 blind Sealed Asymmetric Canyon episodes/world (48 canyons/genome!)
// ============================================================================

#include "../../core/stream_brain.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

using namespace streambrain;

struct Ortho4 {
  Real Q[4][4];
  SB4_HD void init(Rng &rng) {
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

// Pure arithmetic Double-XOR 8x8x4 renderer (zero __constant__ pointer hazards!)
// Identical bit-for-bit to S_PAT / PART_S / OBJ_P in run_streambrain_benchmark.py!
__device__ static inline void render_vis8(const Ortho4 &O, int cls, Real img[SB4_VIS_DIM],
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

// Synthetic random quadruped body for 100% MuJoCo-free evolution (zero-shot transfer to real 3D MuJoCo!)
struct SynthBody {
  Real dx[SB4_N_ACT], dy[SB4_N_ACT], dyaw[SB4_N_ACT], r22[SB4_N_ACT];
  __device__ void init(Rng &rng) {
    Real b_dx[6]   = {0.16f,  0.11f,  0.11f,  0.02f,  0.02f, -0.10f};
    Real b_dy[6]   = {0.00f,  0.03f, -0.03f,  0.01f, -0.01f,  0.00f};
    Real b_dyaw[6] = {0.00f,  0.26f, -0.26f,  0.46f, -0.46f,  0.00f};
    Real b_r22[6]  = {0.96f,  0.94f,  0.94f,  0.93f,  0.93f,  0.92f};
    Real sc_lin = 0.72f + 0.56f * rng.uniform();
    Real sc_yaw = 0.75f + 0.50f * rng.uniform();
    int perm[6] = {0, 1, 2, 3, 4, 5};
    for (int i = 5; i > 0; i--) {
      int j = (int)(rng.next_u64() % (uint64_t)(i + 1));
      int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (int a = 0; a < 6; a++) {
      int p = perm[a];
      dx[a]   = b_dx[p] * sc_lin + 0.012f * rng.normal();
      dy[a]   = b_dy[p] * sc_lin + 0.010f * rng.normal();
      dyaw[a] = b_dyaw[p] * sc_yaw + 0.025f * rng.normal();
      r22[a]  = sb4_clamp(b_r22[p] + 0.02f * rng.normal(), 0.2f, 0.99f);
    }
  }
};

__device__ static inline void run_canyon_eval(
    const StreamBrain &brain, const StreamBrainDNA &dna,
    const Real pred_delta[SB4_N_ACT][4], const SynthBody &sbody,
    Rng &rng, int wi, int n_eps,
    float &dream_pass, float &dream_cliff, float &dream_prog) {
  dream_pass = 0.0f; dream_cliff = 0.0f; dream_prog = 0.0f;
  float inv_n = 1.0f / (float)n_eps;
  for (int ep = 0; ep < n_eps; ep++) {
    float side = ((wi + ep) % 2 == 0) ? 1.0f : -1.0f;
    Hazard haz[2];
    haz[0] = {0.72f + 0.06f * rng.normal(), -0.02f * side, 0.25f};
    haz[1] = {0.96f + 0.05f * rng.normal(),  0.42f * side, 0.28f};
    float y_wall = 0.66f;
    float gx = 1.65f, gy = 0.0f;
    float px = 0.0f, py = 0.0f, pyaw = 0.08f * rng.normal();
    float init_d = std::sqrt((gx - px)*(gx - px) + (gy - py)*(gy - py));
    float min_d = init_d;
    bool hit_cliff = false, reached = false;

    for (int st = 0; st < 28; st++) {
      Real mut = 0;
      int a = brain.dream_select_action(dna, pred_delta, px, py, pyaw, gx, gy, haz, 2, y_wall, 6, mut);
      float cn = std::cos(pyaw), sn = std::sin(pyaw);
      float dx = sbody.dx[a] + 0.008f * rng.normal();
      float dy = sbody.dy[a] + 0.008f * rng.normal();
      float dw = sbody.dyaw[a] + 0.015f * rng.normal();
      px += cn * dx - sn * dy;
      py += sn * dx + cn * dy;
      pyaw += dw;

      float dh, hx, hy;
      sense_local_cliff(px, py, pyaw, haz, 2, y_wall, dh, hx, hy);
      if (dh < 0.0f) { hit_cliff = true; break; }
      float d = std::sqrt((gx - px)*(gx - px) + (gy - py)*(gy - py));
      if (d < min_d) min_d = d;
      if (d < 0.25f) { reached = true; break; }
    }
    if (reached) dream_pass += inv_n;
    if (hit_cliff) dream_cliff += inv_n;
    dream_prog += sb4_clamp((init_d - min_d) / init_d, 0.0f, 1.0f) * inv_n;
  }
}

__global__ void eval_streambrain_kernel(
    const float *d_pop,         // [N_POP * SB4_DNA_FLOATS]
    StreamBrain *d_brains,      // [N_POP * N_WORLDS]
    float *d_fit,               // [N_POP * N_WORLDS]
    float *d_metrics,           // [N_POP * N_WORLDS * 10]
    int N_POP, int N_WORLDS, uint64_t gen_seed, int mode) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N_POP * N_WORLDS;
  if (tid >= total) return;

  int gi = tid / N_WORLDS;
  int wi = tid % N_WORLDS;

  StreamBrainDNA dna;
  dna.decode(d_pop + gi * SB4_DNA_FLOATS, false);

  StreamBrain &brain = d_brains[tid];
  uint64_t wseed = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
  Rng rng(wseed);
  brain.reset_blank(wseed ^ 0xabcdef123456ULL);

  SynthBody sbody;
  sbody.init(rng);
  BoundaryFrame fr, pred;

  // ==========================================================================
  // MODE 1: Focused Stage-2 Dream Critic Evolution on StreamBrain's own WM
  // ==========================================================================
  if (mode == 1) {
    for (int ep = 0; ep < 9; ep++) {
      for (int a = 0; a < SB4_N_ACT; a++) {
        fr.zero();
        fr.mot[a] = 1.0f;
        fr.bod[0] = sbody.dx[a]   / 0.20f + 0.03f * rng.normal();
        fr.bod[1] = sbody.dy[a]   / 0.20f + 0.03f * rng.normal();
        fr.bod[2] = sbody.dyaw[a] / 0.60f + 0.03f * rng.normal();
        fr.bod[3] = (sbody.r22[a] - 0.50f) + 0.02f * rng.normal();
        brain.settle_cycle(dna, fr, pred, 3, 8, true, true, false);
      }
    }
    Real pred_delta[SB4_N_ACT][4];
    brain.cache_imagined_physics(dna, pred_delta, true);
    float p_res = 0.0f, p_tot = 0.0f;
    for (int a = 0; a < SB4_N_ACT; a++) {
      float gt[4] = {sbody.dx[a]/0.20f, sbody.dy[a]/0.20f, sbody.dyaw[a]/0.60f, sbody.r22[a]-0.50f};
      for (int j = 0; j < 4; j++) {
        float d = gt[j] - pred_delta[a][j];
        p_res += d * d; p_tot += gt[j] * gt[j];
      }
    }
    float phys_r2 = 1.0f - p_res / (p_tot + 1e-6f);

    float dream_pass, dream_cliff, dream_prog;
    run_canyon_eval(brain, dna, pred_delta, sbody, rng, wi, 6, dream_pass, dream_cliff, dream_prog);

    d_fit[tid] = 4.0f * dream_pass - 1.5f * dream_cliff + 1.5f * dream_prog;
    float *m = d_metrics + tid * 10;
    for (int i = 0; i < 8; i++) m[i] = 0.0f;
    m[8] = phys_r2;
    m[9] = dream_pass;
    return;
  }

  // ==========================================================================
  // MODE 0: FULL 5-PILLAR UNIFIED LIFETIME ON ONE LIVING StreamBrain!
  // ==========================================================================
  Ortho4 O;
  O.init(rng);
  Real aud_vecs[4][SB4_AUD_DIM];
  Real mot_vecs[3][SB4_MOT_DIM];
  make_ortho<4, SB4_AUD_DIM>(rng, aud_vecs);
  make_ortho<3, SB4_MOT_DIM>(rng, mot_vecs);

  // Phase 1: Compositional 8x8x4 Double-XOR Vision
  for (int ep = 0; ep < 8; ep++) {
    for (int c = 0; c < 6; c++) {
      fr.zero(); render_vis8(O, c, fr.vis, &rng, -1);
      brain.settle_cycle(dna, fr, pred, 3, 8, true, true, false);
      brain.train_vis_cls(dna, c, 1.0f);
    }
  }
  for (int ep = 0; ep < 3; ep++) {
    for (int c = 6; c < 8; c++) {
      fr.zero(); render_vis8(O, c, fr.vis, &rng, -1);
      brain.settle_cycle(dna, fr, pred, 3, 8, true, true, false);
      brain.train_vis_cls(dna, c, 1.5f);
    }
  }

  // Phase 2: Direct Voice <-> Muscle Motor Learning
  for (int ep = 0; ep < 10; ep++) {
    for (int c = 0; c < 3; c++) {
      fr.zero();
      for (int i = 0; i < SB4_AUD_DIM; i++) fr.aud[i] = aud_vecs[c][i];
      for (int i = 0; i < SB4_MOT_DIM; i++) fr.mot[i] = mot_vecs[c][i];
      brain.settle_cycle(dna, fr, pred, 3, 8, true, true, false);
    }
  }

  // Phase 3: Silent Reading Lessons (Card <-> Word, ZERO MUSCLES!)
  for (int ep = 0; ep < 10; ep++) {
    for (int c = 0; c < 3; c++) {
      fr.zero(); render_vis8(O, c, fr.vis, &rng, -1);
      for (int i = 0; i < SB4_AUD_DIM; i++) fr.aud[i] = aud_vecs[c][i];
      brain.settle_cycle(dna, fr, pred, 3, 8, true, true, false);
    }
  }

  // Phase 4: Self-Supervised Open-Floor Nursery Babbling (6 motor channels <-> 4D physics delta)
  for (int ep = 0; ep < 9; ep++) {
    for (int a = 0; a < SB4_N_ACT; a++) {
      fr.zero();
      fr.mot[a] = 1.0f;
      fr.bod[0] = sbody.dx[a]   / 0.20f + 0.03f * rng.normal();
      fr.bod[1] = sbody.dy[a]   / 0.20f + 0.03f * rng.normal();
      fr.bod[2] = sbody.dyaw[a] / 0.60f + 0.03f * rng.normal();
      fr.bod[3] = (sbody.r22[a] - 0.50f) + 0.02f * rng.normal();
      brain.settle_cycle(dna, fr, pred, 3, 8, true, true, false);
    }
  }

  // Phase 5: Self-Supervised L3 Lateral Fast<->Slow Binding
  for (int ep = 0; ep < 8; ep++) {
    for (int c = 0; c < 6; c++) {
      brain.reset_temporal_memory();
      fr.zero(); render_vis8(O, c, fr.vis, &rng, -1);
      brain.settle_cycle(dna, fr, pred, 3, 8, true, false, false);
      for (int t = 0; t < 4; t++) brain.step_temporal_wm(dna, brain.L3.h, (t == 3));
    }
  }

  // --- Blind Evaluation across ALL 5 pillars ---
  float vis_base = 0.0f, vis_nov = 0.0f, vis_occ = 0.0f;
  for (int c = 0; c < 6; c++) {
    fr.zero(); render_vis8(O, c, fr.vis, &rng, -1);
    brain.settle_cycle(dna, fr, pred, 3, 8, true, false, false);
    if (brain.predict_vis_cls() == c) vis_base += 1.0f / 6.0f;
  }
  for (int c = 6; c < 8; c++) {
    fr.zero(); render_vis8(O, c, fr.vis, &rng, -1);
    brain.settle_cycle(dna, fr, pred, 3, 8, true, false, false);
    if (brain.predict_vis_cls() == c) vis_nov += 1.0f / 2.0f;
  }
  float ss_res = 0.0f, ss_tot = 0.0f;
  for (int c = 0; c < 6; c++) {
    int oq = (c + wi) % 4;
    Real clean[SB4_VIS_DIM];
    render_vis8(O, c, clean, nullptr, -1);
    fr.zero(); render_vis8(O, c, fr.vis, &rng, oq);
    brain.settle_cycle(dna, fr, pred, 3, 8, true, false, false);
    if (brain.predict_vis_cls() == c) vis_occ += 1.0f / 6.0f;
    int qr = oq / 2, qc = oq % 2;
    for (int dr = 0; dr < 4; dr++)
      for (int dc = 0; dc < 4; dc++) {
        int base = ((qr * 4 + dr) * 8 + (qc * 4 + dc)) * 4;
        for (int ch = 0; ch < 4; ch++) {
          float gt = clean[base + ch], pr = pred.vis[base + ch];
          ss_res += (gt - pr) * (gt - pr);
          ss_tot += gt * gt;
        }
      }
  }
  float occ_r2 = 1.0f - ss_res / (ss_tot + 1e-6f);

  float voice_acc = 0.0f;
  for (int c = 0; c < 3; c++) {
    fr.zero();
    for (int i = 0; i < SB4_AUD_DIM; i++) fr.aud[i] = aud_vecs[c][i];
    Real u_out[SB4_MOT_DIM], mut = 0;
    brain.read_and_act(dna, fr, u_out, mut, true, true);
    int best = 0; float bc = -1e9f;
    for (int k = 0; k < 3; k++) {
      float cs = cos_sim(u_out, mot_vecs[k], SB4_MOT_DIM);
      if (cs > bc) { bc = cs; best = k; }
    }
    float un = 0; for (int i = 0; i < SB4_MOT_DIM; i++) un += u_out[i] * u_out[i];
    if (best == c && bc > 0.35f && un > 0.02f) voice_acc += 1.0f / 3.0f;
  }

  float read2_acc = 0.0f, ood_sil = 0.0f;
  for (int c = 0; c < 3; c++) {
    fr.zero(); render_vis8(O, c, fr.vis, &rng, -1);
    Real u2[SB4_MOT_DIM], mut = 0;
    brain.read_and_act(dna, fr, u2, mut, true, true);
    int best = 0; float bc = -1e9f;
    for (int k = 0; k < 3; k++) {
      float cs = cos_sim(u2, mot_vecs[k], SB4_MOT_DIM);
      if (cs > bc) { bc = cs; best = k; }
    }
    float un = 0; for (int i = 0; i < SB4_MOT_DIM; i++) un += u2[i] * u2[i];
    if (best == c && bc > 0.35f && un > 0.02f) read2_acc += 1.0f / 3.0f;
  }
  {
    fr.zero();
    for (int i = 0; i < SB4_AUD_DIM; i++) fr.aud[i] = aud_vecs[3][i];
    Real uo[SB4_MOT_DIM], mut = 0;
    brain.read_and_act(dna, fr, uo, mut, true, true);
    float un = 0; for (int i = 0; i < SB4_MOT_DIM; i++) un += uo[i] * uo[i];
    if (un < 1e-6f) ood_sil += 0.5f;

    fr.zero();
    for (int i = 0; i < SB4_VIS_DIM; i++) fr.vis[i] = 0.55f * rng.normal();
    brain.read_and_act(dna, fr, uo, mut, true, true);
    un = 0; for (int i = 0; i < SB4_MOT_DIM; i++) un += uo[i] * uo[i];
    if (un < 1e-6f) ood_sil += 0.5f;
  }

  float wm_3s = 0.0f;
  Real zero_h[SB4_L3_K];
  for (int k = 0; k < SB4_L3_K; k++) zero_h[k] = 0.0f;
  for (int tr = 0; tr < 8; tr++) {
    int cue = (tr + wi) % 6;
    int match_pos = tr % 4;
    int stream[4];
    int d_idx = 0;
    for (int p = 0; p < 4; p++) {
      if (p == match_pos) stream[p] = cue;
      else { stream[p] = (cue + 1 + d_idx) % 6; d_idx++; }
    }
    brain.reset_temporal_memory();
    for (int t = 0; t < 4; t++) {
      fr.zero(); render_vis8(O, cue, fr.vis, &rng, -1);
      brain.settle_cycle(dna, fr, pred, 3, 8, true, false, false);
      brain.step_temporal_wm(dna, brain.L3.h, false);
    }
    for (int t = 0; t < 75; t++) brain.step_temporal_wm(dna, zero_h, false);
    int best_p = 0; float best_sc = -1e9f;
    for (int p = 0; p < 4; p++) {
      float sc = 0.0f;
      for (int t = 0; t < 3; t++) {
        fr.zero(); render_vis8(O, stream[p], fr.vis, &rng, -1);
        brain.settle_cycle(dna, fr, pred, 3, 8, true, false, false);
        sc = brain.step_temporal_wm(dna, brain.L3.h, false);
      }
      if (sc > best_sc) { best_sc = sc; best_p = p; }
      for (int g = 0; g < 4; g++) brain.step_temporal_wm(dna, zero_h, false);
    }
    if (best_p == match_pos) wm_3s += 1.0f / 8.0f;
  }

  Real pred_delta[SB4_N_ACT][4];
  brain.cache_imagined_physics(dna, pred_delta, true);
  float p_res = 0.0f, p_tot = 0.0f;
  for (int a = 0; a < SB4_N_ACT; a++) {
    float gt[4] = {sbody.dx[a]/0.20f, sbody.dy[a]/0.20f, sbody.dyaw[a]/0.60f, sbody.r22[a]-0.50f};
    for (int j = 0; j < 4; j++) {
      float d = gt[j] - pred_delta[a][j];
      p_res += d * d; p_tot += gt[j] * gt[j];
    }
  }
  float phys_r2 = 1.0f - p_res / (p_tot + 1e-6f);

  float dream_pass = 0.0f, dream_cliff = 0.0f, dream_prog = 0.0f;
  if (mode == 2) {
    // Stage 3 full joint co-adaptation: includes 4 canyons per world!
    run_canyon_eval(brain, dna, pred_delta, sbody, rng, wi, 4, dream_pass, dream_cliff, dream_prog);
  }

  float fit = 1.5f * vis_base
            + 1.5f * vis_nov
            + 2.0f * vis_occ
            + 1.5f * sb4_clamp(occ_r2, -0.5f, 1.0f)
            + 1.5f * voice_acc
            + 2.5f * read2_acc
            + 1.5f * ood_sil
            + 3.0f * wm_3s
            + 1.5f * sb4_clamp(phys_r2, -0.5f, 1.0f);
  if (mode == 2) {
    fit += 4.5f * dream_pass - 1.5f * dream_cliff + 1.0f * dream_prog;
  }

  d_fit[tid] = fit;
  float *m = d_metrics + tid * 10;
  m[0] = vis_base;
  m[1] = vis_nov;
  m[2] = vis_occ;
  m[3] = occ_r2;
  m[4] = voice_acc;
  m[5] = read2_acc;
  m[6] = ood_sil;
  m[7] = wm_3s;
  m[8] = phys_r2;
  m[9] = dream_pass;
}

extern "C" {

static float *g_d_pop = nullptr;
static StreamBrain *g_d_brains = nullptr;
static float *g_d_fit = nullptr;
static float *g_d_met = nullptr;
static int g_cap = 0;

void sb4_gpu_eval(const float *h_pop, float *h_fit, float *h_met,
                  int n_pop, int n_worlds, uint64_t gen_seed, int mode) {
  int total = n_pop * n_worlds;
  if (total > g_cap) {
    if (g_d_pop) cudaFree(g_d_pop);
    if (g_d_brains) cudaFree(g_d_brains);
    if (g_d_fit) cudaFree(g_d_fit);
    if (g_d_met) cudaFree(g_d_met);
    cudaMalloc(&g_d_pop, (size_t)n_pop * SB4_DNA_FLOATS * sizeof(float));
    cudaMalloc(&g_d_brains, (size_t)total * sizeof(StreamBrain));
    cudaMalloc(&g_d_fit, (size_t)total * sizeof(float));
    cudaMalloc(&g_d_met, (size_t)total * 10 * sizeof(float));
    g_cap = total;
  }
  cudaMemcpy(g_d_pop, h_pop, (size_t)n_pop * SB4_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  int threads = 32;
  int blocks = (total + threads - 1) / threads;
  eval_streambrain_kernel<<<blocks, threads>>>(g_d_pop, g_d_brains, g_d_fit, g_d_met,
                                               n_pop, n_worlds, gen_seed, mode);
  cudaDeviceSynchronize();
  cudaMemcpy(h_fit, g_d_fit, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_met, g_d_met, (size_t)total * 10 * sizeof(float), cudaMemcpyDeviceToHost);
}

} // extern "C"
