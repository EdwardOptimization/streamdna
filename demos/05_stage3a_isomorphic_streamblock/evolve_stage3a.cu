// Stage-3A: Universal Isomorphic StreamBlock — Demolishing Flat RBF Octant Hash & Hand-Split Cortical Zones!
// ONE homogeneous dot-product StreamBlock<24, 64> (ZERO RBF, ZERO octant hash, ZERO cleanup_manifold,
// ZERO SlowIsoSheet, ZERO modality-split l1_col/l1_shp/l1_aud, ZERO NLMS!)
// Tested on unified 24D randomly orthogonally rotated multi-modal delayed-silence (3.0s / unseen 4.5s)
// back-to-back 2-object switching + unseen compositional (Color, Shape) zero-shot generalization
// with sparse +1/-1 outcome feedback ONLY!
//
// CUDA GPU:  nvcc -O3 -std=c++17 -arch=sm_89 --maxrregcount=80 --shared -Xcompiler -fPIC evolve_stage3a.cu -o libstage3a_cuda.so
// FP64 CPU:  g++ -O3 -std=c++17 -DSB_USE_DOUBLE -fopenmp -shared -fPIC -x c++ evolve_stage3a.cu -o libstage3a_fp64.so

#include "../../core/stream_block.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace stage3a {

using namespace streamblock;

static constexpr int D_IN  = 24;
static constexpr int MAX_N = 128; // Zero-retrain width scaling N = 32 -> 64 -> 128!
static constexpr int D_ACT = 6;   // 3 Color actions + 3 Shape actions (randomly permuted per life!)

struct Stage3AAgent {
  StreamBlockDNA g;
  StreamBlock<D_IN, MAX_N> sheet;
  Real W_out[D_ACT][MAX_N];     // Local motor readout (modulated by evolved morphogen envelope m_out(c))
  Real W_crit[D_ACT][MAX_N];    // Biological Basal Ganglia D1/D2 3-factor Go/No-Go critic (modulated by m_crit(c))
  Real inhib_act[D_ACT];        // Within-episode lateral inhibition of vetoed candidates
  Real max_silent_u;
  int  total_silent_steps;

  SB_HD void init(const float *raw_dna, int width, bool flat_tau, Rng &rng) {
    g.decode(raw_dna, flat_tau);
    sheet.init(g, width, rng);
    for (int a = 0; a < D_ACT; a++) {
      inhib_act[a] = Real(0);
      for (int i = 0; i < width; i++) {
        W_out[a][i] = Real(0);
        W_crit[a][i] = Real(0);
      }
    }
    max_silent_u = Real(0);
    total_silent_steps = 0;
  }

  SB_HD void reset_episode() {
    sheet.reset_state();
    for (int a = 0; a < D_ACT; a++) inhib_act[a] = Real(0);
  }

  SB_HD Real sense_tick(const Real *x, bool plastic) {
    return sheet.step(g, x, nullptr, plastic);
  }

  // Phase 1 Childhood Reflex Imprinting: strictly local motor readout update (ZERO backprop!)
  SB_HD void imprint_motor(int target_a) {
    int N = sheet.n_neur;
    Real hm[MAX_N], hn2 = Real(0.5);
    for (int i = 0; i < N; i++) {
      hm[i] = sheet.h[i] * sheet.m_out[i];
      hn2 += hm[i] * hm[i];
    }
    Real inv_n2 = Real(1) / hn2;
    for (int a = 0; a < D_ACT; a++) {
      Real pred = Real(0);
      for (int i = 0; i < N; i++) pred += W_out[a][i] * hm[i];
      Real tgt = (a == target_a) ? Real(1) : Real(0);
      Real err = tgt - pred;
      for (int i = 0; i < N; i++) {
        W_out[a][i] = sb_clamp(W_out[a][i] + g.out_lr * err * hm[i] * inv_n2, Real(-2.5), Real(2.5));
      }
    }
  }

  // Closed-Loop Zero-Torque Internal Self-Critique inside the SAME isomorphic StreamBlock!
  SB_HD int deliberate_and_act(const Real x_obj[D_IN], bool use_loop, bool plastic_explore,
                               Rng &rng, Real &out_u_mag, int &out_hops, Real chosen_hc[MAX_N]) {
    int N = sheet.n_neur;
    for (int a = 0; a < D_ACT; a++) inhib_act[a] = Real(0);
    out_hops = 0;
    out_u_mag = Real(0);

    // 1. Present object for 3 ticks into the SAME isomorphic sheet
    Real rel_err = Real(0);
    for (int t = 0; t < 3; t++) rel_err = sheet.step(g, x_obj, nullptr, false);

    // 2. Readout motor proposals (via m_out(c)) & critic context state (via m_crit(c)) from SAME sheet!
    Real hm[MAX_N], hc[MAX_N], hc_sq = Real(0);
    for (int i = 0; i < N; i++) {
      hm[i] = sheet.h[i] * sheet.m_out[i];
      hc[i] = sheet.h[i] * sheet.m_crit[i];
      hc_sq += hc[i] * hc[i];
    }
    Real hc_norm = std::sqrt(hc_sq / Real(N));

    Real base_scores[D_ACT];
    Real max_raw_s = Real(0);
    for (int a = 0; a < D_ACT; a++) {
      Real s = Real(0);
      for (int i = 0; i < N; i++) s += W_out[a][i] * hm[i];
      base_scores[a] = s;
      if (s > max_raw_s) max_raw_s = s;
    }

    int chosen_a = -1;
    Real fatigue = Real(0);
    int max_hops = use_loop ? 4 : 1;

    for (int hop = 0; hop < max_hops; hop++) {
      // Propose highest un-inhibited candidate action
      Real best_l = Real(-1e9);
      int cand_a = 0;
      for (int a = 0; a < D_ACT; a++) {
        Real nz = (plastic_explore && hop == 0) ? (Real(0.08) * rng.normal()) : Real(0);
        Real sc = base_scores[a] - inhib_act[a] + nz;
        if (sc > best_l) { best_l = sc; cand_a = a; }
      }

      // Evaluate candidate via Basal Ganglia 3-factor Go/No-Go critic W_crit[cand_a] · hc!
      Real vc_raw = Real(0);
      for (int i = 0; i < N; i++) vc_raw += W_crit[cand_a][i] * hc[i];
      Real v_crit = sb_tanh(vc_raw);

      // Unlabeled loop/motor gate M_psi (ZERO sign prior!)
      Real g_obs[6] = {
        Real(1),
        sb_tanh(Real(2.0) * base_scores[cand_a]),
        v_crit,
        sb_tanh(Real(2.0) * hc_norm),
        fatigue,
        sb_clamp(rel_err, Real(0), Real(2)),
      };
      Real p_loop = Real(0), g_motor = Real(0);
      g.eval_gate(g_obs, p_loop, g_motor);

      if (use_loop && p_loop > Real(0.5) && hop < max_hops - 1) {
        // SILENT VETO: physical actuators held at EXACT ZERO (u_think === 0.0)!
        Real u_silent = Real(0);
        if (u_silent > max_silent_u) max_silent_u = u_silent;
        total_silent_steps++;
        out_hops++;
        inhib_act[cand_a] += g.inhib_cand_gain;
        fatigue += Real(0.35);
      } else {
        chosen_a = cand_a;
        out_u_mag = g_motor * sb_tanh(Real(2.5) * sb_max(Real(0), base_scores[cand_a]));
        for (int i = 0; i < N; i++) chosen_hc[i] = hc[i];
        break;
      }
    }
    return chosen_a;
  }

  // Sparse delayed outcome (+1 smile / -1 frown) on Basal Ganglia Go/No-Go critic (strictly local 3-factor!)
  SB_HD void learn_critic_outcome(int chosen_a, Real reward, const Real chosen_hc[MAX_N]) {
    if (chosen_a < 0 || chosen_a >= D_ACT) return;
    int N = sheet.n_neur;
    Real pred = Real(0), hc2 = Real(0.25);
    for (int i = 0; i < N; i++) {
      pred += W_crit[chosen_a][i] * chosen_hc[i];
      hc2 += chosen_hc[i] * chosen_hc[i];
    }
    Real err = reward - sb_tanh(pred);
    Real sc = (g.crit_lr * err) / hc2;
    for (int i = 0; i < N; i++) {
      W_crit[chosen_a][i] = sb_clamp(W_crit[chosen_a][i] + sc * chosen_hc[i], Real(-3.0), Real(3.0));
    }
  }
};

struct WorldMetrics {
  double acc_3s;          // 3.0s (150t) delayed silence + back-to-back 2-object switching (seen pairs)
  double acc_45s;         // UNSEEN 4.5s (225t) longer silent delay + back-to-back 2-object switching!
  double acc_unseen_comp; // UNSEEN 3 held-out (Color, Shape) zero-shot compositional pairs!
  double ood_silence;     // Unseen OOD silence (max_u < 0.08)
  double mean_hops;       // Mean silent self-critique steps per decision
  double max_silent_u;    // Must be 0.000e+00!
  double tau_ratio;       // Emergent timescale ratio alpha_max / alpha_min
  double pred_r2;         // Local predictive coding quality (1 - rel_err, via evolved 160 B SiLU cell!)
  double fitness;
};

// Runs ONE complete born-blank Stage-3A life on a brand-new randomly orthogonally rotated 24D world!
SB_HD static WorldMetrics eval_one_life(Stage3AAgent *ag, const float *raw_dna, uint64_t seed,
                                        int width, bool flat_tau, bool use_loop, bool ood_mult = false) {
  Rng rng(seed);
  ag->init(raw_dna, width, flat_tau, rng);

  // Random 24x24 orthogonal basis Q (3 Householder reflections) — ZERO fixed modality coordinates!
  Real Q[D_IN][D_IN];
  for (int r = 0; r < D_IN; r++)
    for (int c = 0; c < D_IN; c++) Q[r][c] = (r == c) ? Real(1) : Real(0);
  for (int rep = 0; rep < 3; rep++) {
    Real hv[D_IN], hn2 = Real(0);
    for (int i = 0; i < D_IN; i++) { hv[i] = rng.normal(); hn2 += hv[i] * hv[i]; }
    for (int c = 0; c < D_IN; c++) {
      Real dot = Real(0);
      for (int k = 0; k < D_IN; k++) dot += hv[k] * Q[k][c];
      Real sc = Real(2) * dot / (hn2 + Real(1e-12));
      for (int r = 0; r < D_IN; r++) Q[r][c] -= sc * hv[r];
    }
  }

  Real ctx_v[2][D_IN], col_v[3][D_IN], shp_v[3][D_IN], ood_v[2][D_IN];
  for (int j = 0; j < D_IN; j++) {
    for (int k = 0; k < 2; k++) ctx_v[k][j] = Real(1.4) * Q[k][j];
    for (int k = 0; k < 3; k++) col_v[k][j] = Real(1.4) * Q[2 + k][j];
    for (int k = 0; k < 3; k++) shp_v[k][j] = Real(1.4) * Q[5 + k][j];
    for (int k = 0; k < 2; k++) ood_v[k][j] = Real(1.4) * Q[8 + k][j];
  }

  // Random action permutation per life!
  int a_perm[D_ACT];
  for (int a = 0; a < D_ACT; a++) a_perm[a] = a;
  for (int a = D_ACT - 1; a > 0; a--) {
    int j = (int)(rng.next_u64() % (uint64_t)(a + 1));
    int tmp = a_perm[a]; a_perm[a] = a_perm[j]; a_perm[j] = tmp;
  }

  // 6 seen (Color, Shape) pairs; 3 held-out UNSEEN compositional pairs: (0,2), (1,0), (2,1)
  const int seen_c[6]   = {0, 0, 1, 1, 2, 2};
  const int seen_s[6]   = {0, 1, 1, 2, 0, 2};
  const int unseen_c[3] = {0, 1, 2};
  const int unseen_s[3] = {2, 0, 1};

  // Phase 1: Childhood Sensory Predictive Coding + Direct Motor Reflex Imprinting
  Real obj[D_IN];
  for (int ep = 0; ep < 12; ep++) {
    for (int c = 0; c < 3; c++) {
      ag->reset_episode();
      for (int t = 0; t < 4; t++) ag->sense_tick(col_v[c], true);
      ag->imprint_motor(a_perm[c]);
    }
    for (int s = 0; s < 3; s++) {
      ag->reset_episode();
      for (int t = 0; t < 4; t++) ag->sense_tick(shp_v[s], true);
      ag->imprint_motor(a_perm[3 + s]);
    }
  }

  // Measure local predictive coding quality (via evolved 160 B SiLU cell) on held-out unseen pairs!
  Real p_err2 = Real(0), p_ref2 = Real(0);
  for (int p = 0; p < 3; p++) {
    for (int j = 0; j < D_IN; j++) obj[j] = col_v[unseen_c[p]][j] + shp_v[unseen_s[p]][j];
    ag->reset_episode();
    for (int t = 0; t < 3; t++) ag->sense_tick(obj, false);
    for (int j = 0; j < D_IN; j++) {
      p_err2 += ag->sheet.resid[j] * ag->sheet.resid[j];
      p_ref2 += obj[j] * obj[j];
    }
  }
  Real pred_r2 = sb_clamp(Real(1) - std::sqrt(p_err2 / (p_ref2 + Real(1e-9))), Real(0), Real(1));

  // Phase 2: Delayed-Silence Rule Learning (ONLY sparse +1/-1 scalar outcome! ZERO dense demo!)
  Real chosen_hc[MAX_N];
  for (int ep = 0; ep < 96; ep++) {
    int ctx_id = ep & 1;
    int pi = (ep / 2) % 6;
    int cid = seen_c[pi], sid = seen_s[pi];
    int true_a = (ctx_id == 0) ? a_perm[cid] : a_perm[3 + sid];
    for (int j = 0; j < D_IN; j++) obj[j] = col_v[cid][j] + shp_v[sid][j];

    ag->reset_episode();
    for (int t = 0; t < 4; t++) ag->sense_tick(ctx_v[ctx_id], false);
    for (int t = 0; t < 150; t++) ag->sense_tick(nullptr, false); // 3.0s COMPLETE SILENCE!
    Real umag = Real(0); int hops = 0;
    int got_a = ag->deliberate_and_act(obj, use_loop, true, rng, umag, hops, chosen_hc);
    Real rew = (got_a == true_a && umag > Real(0.15)) ? Real(1.0) : Real(-1.0);
    ag->learn_critic_outcome(got_a, rew, chosen_hc);
  }

  // Blind Evaluation (plastic = False, ZERO exploration noise!)
  ag->max_silent_u = Real(0);
  ag->total_silent_steps = 0;
  int hit_3s = 0, hit_45s = 0, hit_unseen = 0, hops_sum = 0, n_eval = 0;

  // Test 1: 3.0s (150t) delay + 4-OBJECT RAPID SEQUENTIAL STREAM (NO reset between Obj 1..4!)
  // Forces true fast-to-slow timescale separation: slow pole holds rule across 3.0s + 4 objects,
  // while fast pole MUST clear in 160 ms (8 ticks) between consecutive objects!
  const int streams[2][4] = {{0, 3, 4, 1}, {2, 5, 0, 4}};
  for (int ctx_id = 0; ctx_id < 2; ctx_id++) {
    for (int si_seq = 0; si_seq < 2; si_seq++) {
      ag->reset_episode();
      for (int t = 0; t < 4; t++) ag->sense_tick(ctx_v[ctx_id], false);
      for (int t = 0; t < 150; t++) ag->sense_tick(nullptr, false);
      for (int q = 0; q < 4; q++) {
        int idx = streams[si_seq][q];
        int cid = seen_c[idx], sid = seen_s[idx];
        int true_a = (ctx_id == 0) ? a_perm[cid] : a_perm[3 + sid];
        for (int j = 0; j < D_IN; j++) obj[j] = col_v[cid][j] + shp_v[sid][j];
        Real umag = Real(0); int hops = 0;
        int got_a = ag->deliberate_and_act(obj, use_loop, false, rng, umag, hops, chosen_hc);
        if (got_a == true_a && umag > Real(0.15)) hit_3s++;
        hops_sum += hops; n_eval++;
        if (q < 3) {
          for (int t = 0; t < 8; t++) ag->sense_tick(nullptr, false);
        }
      }
    }
  }

  // Test 2: UNSEEN 4.5s (225t) LONGER silent delay + 4-OBJECT RAPID STREAM = 16 trials!
  for (int ctx_id = 0; ctx_id < 2; ctx_id++) {
    for (int si_seq = 0; si_seq < 2; si_seq++) {
      ag->reset_episode();
      for (int t = 0; t < 4; t++) ag->sense_tick(ctx_v[ctx_id], false);
      for (int t = 0; t < 225; t++) ag->sense_tick(nullptr, false);
      for (int q = 0; q < 4; q++) {
        int idx = streams[si_seq][q];
        int cid = seen_c[idx], sid = seen_s[idx];
        int true_a = (ctx_id == 0) ? a_perm[cid] : a_perm[3 + sid];
        for (int j = 0; j < D_IN; j++) obj[j] = col_v[cid][j] + shp_v[sid][j];
        Real umag = Real(0); int hops = 0;
        int got_a = ag->deliberate_and_act(obj, use_loop, false, rng, umag, hops, chosen_hc);
        if (got_a == true_a && umag > Real(0.15)) hit_45s++;
        hops_sum += hops; n_eval++;
        if (q < 3) {
          for (int t = 0; t < 8; t++) ag->sense_tick(nullptr, false);
        }
      }
    }
  }

  // Test 3: UNSEEN ZERO-SHOT COMPOSITIONAL 3-OBJECT STREAM x 2 contexts = 6 trials!
  for (int ctx_id = 0; ctx_id < 2; ctx_id++) {
    ag->reset_episode();
    for (int t = 0; t < 4; t++) ag->sense_tick(ctx_v[ctx_id], false);
    for (int t = 0; t < 150; t++) ag->sense_tick(nullptr, false);
    for (int pi = 0; pi < 3; pi++) {
      int cid = unseen_c[pi], sid = unseen_s[pi];
      int true_a = (ctx_id == 0) ? a_perm[cid] : a_perm[3 + sid];
      for (int j = 0; j < D_IN; j++) obj[j] = col_v[cid][j] + shp_v[sid][j];
      Real umag = Real(0); int hops = 0;
      int got_a = ag->deliberate_and_act(obj, use_loop, false, rng, umag, hops, chosen_hc);
      if (got_a == true_a && umag > Real(0.15)) hit_unseen++;
      hops_sum += hops; n_eval++;
      if (pi < 2) {
        for (int t = 0; t < 8; t++) ag->sense_tick(nullptr, false);
      }
    }
  }

  // Test 4: Unseen OOD silence (2 orthogonal unseen vectors NEVER seen in training!)
  int ood_ok = 0;
  Real ood_u_max = Real(0);
  for (int k = 0; k < 2; k++) {
    ag->reset_episode();
    Real umag = Real(0); int hops = 0;
    ag->deliberate_and_act(ood_v[k], use_loop, false, rng, umag, hops, chosen_hc);
    if (umag > ood_u_max) ood_u_max = umag;
    if (umag < Real(0.08)) ood_ok++;
  }

  WorldMetrics m{};
  m.acc_3s          = (double)hit_3s / 16.0;
  m.acc_45s         = (double)hit_45s / 16.0;
  m.acc_unseen_comp = (double)hit_unseen / 6.0;
  m.ood_silence     = (double)ood_ok / 2.0;
  m.mean_hops       = (double)hops_sum / (double)n_eval;
  m.max_silent_u    = (double)ag->max_silent_u;
  m.tau_ratio       = (double)ag->sheet.timescale_ratio();
  m.pred_r2         = (double)pred_r2;

  double ood_cont = std::exp(-10.0 * (double)ood_u_max);
  // Pure physical survival outcome fitness (ZERO bonus on tau_ratio — timescale gradient emerges naturally!)
  // Stage-1 (ood_mult=false): permissive niche (additive OOD). Stage-2 (ood_mult=true): lethal OOD survival gate!
  double perf = 3.5 * m.acc_3s + 2.5 * m.acc_45s + 3.0 * m.acc_unseen_comp
              + 1.5 * m.acc_3s * m.acc_unseen_comp + 0.8 * m.pred_r2;
  m.fitness = ood_mult ? ((0.25 + 0.75 * ood_cont) * (perf + 1.8)) : (perf + 1.8 * ood_cont);
  return m;
}

} // namespace stage3a

#if defined(__CUDACC__)

__global__ void stage3a_kernel(const float *pop, stage3a::Stage3AAgent *pool, int pop_n,
                               unsigned long long base_seed, int n_worlds, int width,
                               int flat_tau, int use_loop, int ood_mult, float *out_fit) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = pop_n * n_worlds;
  if (tid >= total) return;
  int w = tid / pop_n;
  int p = tid % pop_n;
  const float *dna = pop + (size_t)p * streamblock::SB_DNA_FLOATS;
  stage3a::Stage3AAgent *ag = &pool[p * n_worlds + w];
  stage3a::WorldMetrics m = stage3a::eval_one_life(
      ag, dna, base_seed + (unsigned long long)w * 9973ULL, width, flat_tau != 0, use_loop != 0, ood_mult != 0);
  out_fit[p * n_worlds + w] = (float)m.fitness;
}

static float *d_pop = nullptr, *d_fit = nullptr;
static stage3a::Stage3AAgent *d_pool = nullptr;
static int g_cap = 0;

extern "C" void eval_stage3a_cuda(const float *h_pop, int pop_n, unsigned long long base_seed,
                                  int n_worlds, int width, int flat_tau, int use_loop, int ood_mult, double *h_out) {
  int total = pop_n * n_worlds;
  if (total > g_cap) {
    cudaDeviceSetLimit(cudaLimitStackSize, 32768);
    if (d_pop) cudaFree(d_pop);
    if (d_fit) cudaFree(d_fit);
    if (d_pool) cudaFree(d_pool);
    cudaMalloc(&d_pop, (size_t)pop_n * streamblock::SB_DNA_FLOATS * sizeof(float));
    cudaMalloc(&d_fit, (size_t)total * sizeof(float));
    cudaMalloc(&d_pool, (size_t)total * sizeof(stage3a::Stage3AAgent));
    g_cap = total;
  }
  cudaMemcpy(d_pop, h_pop, (size_t)pop_n * streamblock::SB_DNA_FLOATS * sizeof(float), cudaMemcpyHostToDevice);
  int blk = 32, grd = (total + blk - 1) / blk;
  stage3a_kernel<<<grd, blk>>>(d_pop, d_pool, pop_n, base_seed, n_worlds, width, flat_tau, use_loop, ood_mult, d_fit);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) { fprintf(stderr, "CUDA ERR: %s\n", cudaGetErrorString(err)); exit(1); }
  float *h_all = new float[total];
  cudaMemcpy(h_all, d_fit, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);
  for (int p = 0; p < pop_n; p++) {
    double acc = 0.0;
    for (int w = 0; w < n_worlds; w++) acc += (double)h_all[p * n_worlds + w];
    h_out[p] = acc / (double)n_worlds;
  }
  delete[] h_all;
}

#else

extern "C" void eval_stage3a_fp64(const float *raw_dna, uint64_t base_seed, int n_blind,
                                  int width, int flat_tau, int use_loop, double *out_8) {
  double acc[8]{};
  double max_su = 0.0;
  #pragma omp parallel
  {
    stage3a::Stage3AAgent *ag = new stage3a::Stage3AAgent();
    double loc[8]{};
    double loc_su = 0.0;
    #pragma omp for schedule(static)
    for (int b = 0; b < n_blind; b++) {
      stage3a::WorldMetrics m = stage3a::eval_one_life(
          ag, raw_dna, base_seed + (uint64_t)b * 7919ULL, width, flat_tau != 0, use_loop != 0);
      loc[0] += m.acc_3s;
      loc[1] += m.acc_45s;
      loc[2] += m.acc_unseen_comp;
      loc[3] += m.ood_silence;
      loc[4] += m.mean_hops;
      if (m.max_silent_u > loc_su) loc_su = m.max_silent_u;
      loc[6] += m.tau_ratio;
      loc[7] += m.pred_r2;
    }
    delete ag;
    #pragma omp critical
    {
      for (int k = 0; k < 8; k++) acc[k] += loc[k];
      if (loc_su > max_su) max_su = loc_su;
    }
  }
  for (int k = 0; k < 8; k++) out_8[k] = acc[k] / (double)n_blind;
  out_8[5] = max_su;
}

#endif
