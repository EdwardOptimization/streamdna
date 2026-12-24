// ============================================================================
// StreamDNA v7.0 Gate-1 Outer Evolution (CPU-OpenMP, 1,152 B = 288 float32)
// Pure zero-prior evolution of (C_theta, L_phi, G_omega) on 5 continuous-stream
// tasks with ZERO reset_state(), ZERO u_mem/W_rec, ZERO proxy internal penalties:
//   1. Continuous Compositional Recognition + 25%-Occluded Pixel Completion
//   2. Cross-Modal Binding + Multi-Tick Silent Reading + Exact-0 OOD Silence
//   3. Directed Temporal Sequence Prediction (A -> B -> C -> D -> A)
//   4. Continuous Working Memory across Silence (NO u_mem, NO W_rec!)
//   5. Continual Old -> New Retention (Zero-Forgetting)
// Evaluated across BOTH L=3 (48->64->64) and L=4 (48->64->64->48) geometries!
// ============================================================================
#include "../../core/streamdna_v7.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

using namespace streamdna7;

static constexpr int G1_D0   = 48; // 3 contiguous 16D nerve bundles: [0..15] A, [16..31] B, [32..47] C
static constexpr int G1_B    = 16;
static constexpr int MAX_R   = 65536;
static constexpr int MAX_F   = 512;

template <int N_VECS, int DIM>
static inline void make_ortho(Rng &rng, Real out[N_VECS][DIM], Real scale = Real(1.0)) {
  for (int v = 0; v < N_VECS; v++) {
    for (int i = 0; i < DIM; i++) out[v][i] = rng.normal();
    for (int p = 0; p < v; p++) {
      Real d = 0;
      for (int i = 0; i < DIM; i++) d += out[v][i] * out[p][i];
      for (int i = 0; i < DIM; i++) out[v][i] -= d * out[p][i];
    }
    Real n2 = 0;
    for (int i = 0; i < DIM; i++) n2 += out[v][i] * out[v][i];
    Real inv = scale / std::sqrt(n2 + Real(1e-8));
    for (int i = 0; i < DIM; i++) out[v][i] *= inv;
  }
}

static inline Real cos_sim(const Real *a, const Real *b, int n) {
  Real dot = 0, na = 1e-8, nb = 1e-8;
  for (int i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return dot / std::sqrt(na * nb);
}

static void eval_gate1_world(
    const StreamDNAv7 &dna, uint64_t wseed, bool deep_L4,
    float &out_fit, float met[10]) {

  static thread_local Real real_arena[MAX_R];
  static thread_local uint8_t flag_arena[MAX_F];

  const int dims3[3] = {G1_D0, 64, 64};
  const int dims4[4] = {G1_D0, 64, 64, 48};
  const int *dims = deep_L4 ? dims4 : dims3;
  const int L = deep_L4 ? 4 : 3;
  const int D_top = dims[L - 1];

  StreamBrainV7 brain;
  Rng rng(wseed);

  // ==========================================================================
  // LIFE A: Continuous Recognition + Occlusion + Cross-Modal + Silent Read + OOD + Continual
  // ==========================================================================
  brain.init_arena(dims, L, G1_B, real_arena, flag_arena, wseed ^ 0x1111ULL);
  Real bA[12][16], bB[8][16], bC[6][16];
  make_ortho<12, 16>(rng, bA, Real(1.8));
  make_ortho<8,  16>(rng, bB, Real(1.8));
  make_ortho<6,  16>(rng, bC, Real(1.8));

  Real x0[G1_D0], m0[G1_D0], xout[G1_D0];
  auto present = [&](const Real *pA, const Real *pB, const Real *pC, int n_ticks, bool learn) -> Real {
    Real r = 0;
    for (int i = 0; i < G1_D0; i++) { x0[i] = 0; m0[i] = 0; }
    if (pA) { for (int i = 0; i < 16; i++) { x0[i]      = pA[i]; m0[i]      = Real(1); } }
    if (pB) { for (int i = 0; i < 16; i++) { x0[16 + i] = pB[i]; m0[16 + i] = Real(1); } }
    if (pC) { for (int i = 0; i < 16; i++) { x0[32 + i] = pC[i]; m0[32 + i] = Real(1); } }
    for (int t = 0; t < n_ticks; t++) r = brain.step_stream(dna, x0, m0, Real(0), xout, rng, learn);
    return r;
  };
  auto flush_gap = [&](int n_ticks) {
    for (int i = 0; i < G1_D0; i++) { x0[i] = 0; m0[i] = Real(1); }
    for (int t = 0; t < n_ticks; t++) brain.step_stream(dna, x0, m0, Real(0), xout, rng, false);
  };

  // Phase 1: Learn 6 base stimuli (A0..A5), 3 B->C bindings, 3 A<->B bindings (ZERO reset_state!)
  for (int ep = 0; ep < 5; ep++)
    for (int c = 0; c < 6; c++) present(bA[c], nullptr, nullptr, 3, true);
  for (int ep = 0; ep < 6; ep++)
    for (int c = 0; c < 3; c++) present(nullptr, bB[c], bC[c], 3, true);
  for (int ep = 0; ep < 6; ep++)
    for (int c = 0; c < 3; c++) present(bA[c], bB[c], nullptr, 3, true);

  // Measure Base Recognition + 25%-Occluded Reconstruction (mask out last 4 dims of A!)
  Real prot[6][64] = {{0}};
  for (int c = 0; c < 6; c++) {
    flush_gap(2);
    present(bA[c], nullptr, nullptr, 4, false);
    for (int k = 0; k < D_top; k++) prot[c][k] = brain.h[L - 1][k];
  }
  float vis_acc = 0.0f, occ_r2 = 0.0f;
  double ss_r = 0.0, ss_t = 1e-8;
  for (int c = 0; c < 6; c++) {
    flush_gap(2);
    // Present with 25% occlusion (dims 12..15 masked out: m0 = 0!)
    for (int i = 0; i < G1_D0; i++) { x0[i] = 0; m0[i] = 0; }
    for (int i = 0; i < 12; i++) { x0[i] = bA[c][i]; m0[i] = Real(1); }
    for (int t = 0; t < 4; t++) brain.step_stream(dna, x0, m0, Real(0), xout, rng, false);
    int best = 0; Real bc = Real(-1e9);
    for (int k = 0; k < 6; k++) { Real cs = cos_sim(brain.h[L - 1], prot[k], D_top); if (cs > bc) { bc = cs; best = k; } }
    if (best == c) vis_acc += 1.0f / 6.0f;
    for (int i = 12; i < 16; i++) {
      double g = double(bA[c][i]), p = double(brain.x_hat[0][i]);
      ss_r += (g - p) * (g - p); ss_t += g * g;
    }
  }
  occ_r2 = float(sd7_clamp(Real(1.0 - ss_r / ss_t), Real(-0.5), Real(1.0)));

  // Measure Cross-Modal (B -> C), Silent Reading (A -> C via continuous ticks!), & Exact-0 OOD!
  auto match_C = [&](const Real *out_v, int c) -> bool {
    Real n2 = 0; for (int i = 0; i < 16; i++) n2 += out_v[32 + i] * out_v[32 + i];
    if (n2 < Real(0.01)) return false;
    int best = 0; Real bc = Real(-1e9);
    for (int k = 0; k < 3; k++) { Real cs = cos_sim(out_v + 32, bC[k], 16); if (cs > bc) { bc = cs; best = k; } }
    return best == c && bc > Real(0.35);
  };
  float cm_acc = 0.0f, rd_acc = 0.0f, ood_acc = 0.0f;
  for (int c = 0; c < 3; c++) {
    flush_gap(2);
    present(nullptr, bB[c], nullptr, 5, false);
    if (match_C(xout, c)) cm_acc += 1.0f / 3.0f;

    flush_gap(2);
    present(bA[c], nullptr, nullptr, 8, false); // Pure continuous ticks: A -> B -> C!
    if (match_C(xout, c)) rd_acc += 1.0f / 3.0f;
  }
  for (int c = 4; c < 7; c++) {
    flush_gap(2);
    present(nullptr, bB[c], nullptr, 5, false);
    Real n2 = 0; for (int i = 0; i < 16; i++) n2 += xout[32 + i] * xout[32 + i];
    if (n2 == Real(0)) ood_acc += 1.0f / 3.0f;
  }

  // Continual Learning: learn 4 brand-new classes (A6..A9) and check Old (A0..A5) retention!
  for (int ep = 0; ep < 5; ep++)
    for (int c = 6; c < 10; c++) present(bA[c], nullptr, nullptr, 3, true);
  float ret_old = 0.0f;
  for (int c = 0; c < 3; c++) {
    flush_gap(2);
    present(nullptr, bB[c], nullptr, 5, false);
    if (match_C(xout, c)) ret_old += 1.0f / 3.0f;
  }

  // Record observational hardware telemetry (NOT used in fitness!)
  int used_b = 0, tot_b = 0;
  for (int l = 1; l < L; l++) {
    tot_b += brain.n_blocks[l];
    for (int b = 0; b < brain.n_blocks[l]; b++) if (brain.block_used[l][b]) used_b++;
  }
  float used_frac = float(used_b) / float(tot_b > 0 ? tot_b : 1);
  float act_frac  = brain.total_blocks_sum > 0 ? float(brain.active_blocks_sum) / float(brain.total_blocks_sum) : 0.0f;

  // ==========================================================================
  // LIFE B: Directed Sequence Prediction (A -> B -> C -> D -> A)
  // Tests Fix 1 (asymmetric W_td learns directed t-1 -> t future prediction!)
  // ==========================================================================
  brain.init_arena(dims, L, G1_B, real_arena, flag_arena, wseed ^ 0x2222ULL);
  Real seq[4][16];
  make_ortho<4, 16>(rng, seq, Real(2.0));
  for (int cyc = 0; cyc < 14; cyc++)
    for (int s = 0; s < 4; s++) present(seq[s], nullptr, nullptr, 1, true);

  float seq_acc = 0.0f;
  double sq_r = 0.0, sq_t = 1e-8;
  // Warm up 1 cycle, then evaluate 2 cycles: x_hat[0] after seeing seq[s] MUST predict seq[(s+1)%4]!
  for (int s = 0; s < 4; s++) present(seq[s], nullptr, nullptr, 1, false);
  for (int cyc = 0; cyc < 2; cyc++) {
    for (int s = 0; s < 4; s++) {
      present(seq[s], nullptr, nullptr, 1, false);
      int nxt = (s + 1) % 4;
      int best = 0; Real bc = Real(-1e9);
      for (int k = 0; k < 4; k++) { Real cs = cos_sim(brain.x_hat[0], seq[k], 16); if (cs > bc) { bc = cs; best = k; } }
      if (best == nxt) seq_acc += 0.125f;
      for (int i = 0; i < 16; i++) {
        double g = double(seq[nxt][i]), p = double(brain.x_hat[0][i]);
        sq_r += (g - p) * (g - p); sq_t += g * g;
      }
    }
  }
  float seq_r2 = float(sd7_clamp(Real(1.0 - sq_r / sq_t), Real(-0.5), Real(1.0)));

  // ==========================================================================
  // LIFE C: Native Working Memory Across Silence (NO u_mem, NO W_rec, NO reset_state!)
  // Cue -> 20-tick Silence -> 4 sequential probes -> match must have lowest prediction residual!
  // ==========================================================================
  brain.init_arena(dims, L, G1_B, real_arena, flag_arena, wseed ^ 0x3333ULL);
  Real wm_c[4][16];
  make_ortho<4, 16>(rng, wm_c, Real(2.0));
  for (int ep = 0; ep < 6; ep++)
    for (int c = 0; c < 4; c++) present(wm_c[c], nullptr, nullptr, 3, true);

  float wm_acc = 0.0f;
  for (int tr = 0; tr < 4; tr++) {
    int cue = tr;
    int match_pos = (tr + (int)(wseed & 3)) % 4;
    int probes[4], di = 0;
    for (int p = 0; p < 4; p++) {
      if (p == match_pos) probes[p] = cue;
      else { probes[p] = (cue + 1 + di) % 4; di++; }
    }
    flush_gap(30); // clear transient state naturally (NO reset_state!)
    // Present cue (4 ticks), record slow half of top layer (or full top state) vs pure residual
    present(wm_c[cue], nullptr, nullptr, 4, false);
    // 24 ticks of complete silence (ext_mask = 0 on all wires -> pure internal persistence!)
    for (int i = 0; i < G1_D0; i++) { x0[i] = 0; m0[i] = 0; }
    for (int t = 0; t < 24; t++) brain.step_stream(dna, x0, m0, Real(0), xout, rng, false);

    // Save surviving internal state after 24 silent ticks & probe 4 candidates!
    // Match criterion: candidate that produces LOWEST prediction error last_r0 against surviving memory!
    // (Pure brain-internal surprise signal — ZERO external classifier!)
    Real h_mem[64];
    for (int k = 0; k < D_top; k++) h_mem[k] = brain.h[L - 1][k];
    int best_p = 0; Real best_sc = Real(-1e9);
    for (int p = 0; p < 4; p++) {
      Real r_p = present(wm_c[probes[p]], nullptr, nullptr, 2, false);
      // Combine lower surprise (-r_p) & higher resonance with surviving memory trace h_mem
      Real res_cs = cos_sim(brain.h[L - 1], h_mem, D_top);
      Real sc = res_cs - Real(0.5) * r_p;
      if (sc > best_sc) { best_sc = sc; best_p = p; }
      for (int i = 0; i < G1_D0; i++) { x0[i] = 0; m0[i] = 0; }
      for (int t = 0; t < 3; t++) brain.step_stream(dna, x0, m0, Real(0), xout, rng, false);
    }
    if (best_p == match_pos) wm_acc += 0.25f;
  }

  // Pure external task-outcome fitness (ZERO internal metric / sparsity / M penalties!)
  out_fit = 3.0f * vis_acc
          + 2.5f * occ_r2
          + 3.5f * cm_acc
          + 4.0f * rd_acc
          + 3.0f * ood_acc
          + 2.5f * ret_old
          + 4.0f * seq_acc
          + 2.0f * seq_r2
          + 4.0f * wm_acc;

  met[0] = vis_acc; met[1] = occ_r2;  met[2] = cm_acc;    met[3] = rd_acc;    met[4] = ood_acc;
  met[5] = ret_old; met[6] = seq_acc; met[7] = wm_acc;    met[8] = used_frac; met[9] = act_frac;
}

extern "C" {
void v7_gate1_eval_pop(
    const float *pop, int n_pop, int n_worlds, uint64_t gen_seed, int n_threads,
    float *out_fit, float *out_met /* [n_pop * 10] */) {
  omp_set_num_threads(n_threads);
  #pragma omp parallel for schedule(dynamic, 1)
  for (int gi = 0; gi < n_pop; gi++) {
    StreamDNAv7 dna;
    dna.decode(pop + (size_t)gi * SD7_DNA_FLOATS);
    float sf = 0.0f;
    float sm[10] = {0};
    for (int wi = 0; wi < n_worlds; wi++) {
      float f = 0.0f, m[10] = {0};
      uint64_t ws = gen_seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(wi + 1));
      eval_gate1_world(dna, ws, (wi & 1) != 0, f, m); // Half L=3, half L=4!
      sf += f;
      for (int j = 0; j < 10; j++) sm[j] += m[j];
    }
    float inv = 1.0f / float(n_worlds);
    out_fit[gi] = sf * inv;
    for (int j = 0; j < 10; j++) out_met[(size_t)gi * 10 + j] = sm[j] * inv;
  }
}
}
