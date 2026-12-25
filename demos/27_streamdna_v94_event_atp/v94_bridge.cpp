// StreamDNA v9.4 — IEEE FP64 CPU Bridge for Dendritic Pure-2-Cell + World2DV94 + Continuous AV/Sensory Prediction
#define SD9_USE_DOUBLE 1
#include "core/streamdna_v94.hpp"
#include "core/world2d_v94.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

using namespace streamdna94;

static std::atomic<uint64_t> g_v94_alloc_count{0};
static std::atomic<bool>     g_v94_alloc_armed{false};

void *operator new(std::size_t n) {
  if (g_v94_alloc_armed.load(std::memory_order_relaxed)) {
    g_v94_alloc_count.fetch_add(1, std::memory_order_relaxed);
  }
  void *p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

struct V94WorldOut {
  int    ticks_alive;
  int    repro_count;
  int    food_eaten;
  int    toxin_eaten;
  int    n_awake_final;
  int    mitosis_total;
  int    apoptosis_total;
  double fitness;
  double cum_net_energy;
  double max_energy_err;
  double weight_l1_delta;
  uint64_t runtime_allocs;
};

struct V94StreamOut {
  double cos_q1;
  double cos_q4;
  double r2_q1;
  double r2_q4;
  double mse_q1;
  double mse_q4;
  double ood_silence_ratio;
  double weight_l1_delta;
  int    n_awake_final;
  int    mitosis_total;
  uint64_t runtime_allocs;
};

struct V94BrainWrap {
  StreamBrainV9 brain;
  Real     *r_slab;
  uint64_t *u64_slab;
  uint8_t  *u8_slab;
};

static V94BrainWrap *mk_v94(
    const float *dna, int hc, int hl, int n_bnd, int n_max, int n_init_hid, uint64_t seed) {
  auto *b = new V94BrainWrap();
  b->r_slab   = new Real[StreamBrainV9::required_real_count(n_max)];
  b->u64_slab = new uint64_t[StreamBrainV9::required_u64_count(n_max)];
  b->u8_slab  = new uint8_t[StreamBrainV9::required_u8_count(n_max)];
  b->brain.bind_arena(n_bnd, n_max, b->r_slab, b->u64_slab, b->u8_slab);
  b->brain.init_birth(dna, hc, hl, n_init_hid, seed);
  return b;
}

static void rm_v94(V94BrainWrap *b) {
  if (!b) return;
  delete[] b->r_slab;
  delete[] b->u64_slab;
  delete[] b->u8_slab;
  delete b;
}

extern "C" {

int v94_dna_floats(int hc, int hl) { return StreamDNAv9::float_count(hc, hl); }
int v94_dna_bytes(int hc, int hl)  { return StreamDNAv9::byte_count(hc, hl); }

void v94_duplicate_dna_2x(
    const float *src, int hc, int hl, float *dst, float jitter_eps, uint64_t seed) {
  StreamDNAv9::duplicate_2x(src, hc, hl, dst, jitter_eps, seed);
}

// Run 1 World2DV94 episode (focal_mode: 0=brain, 5=passive_stone, 16=true_spin, 17=true_ballistic)
int v94_run_world(
    int focal_mode, const float *dna_raw, int hc, int hl, int n_max, int n_init_hid,
    int stage, int max_ticks, int num_agents, uint64_t base_seed, int world_idx, V94WorldOut *out) {
  if (!out) return -1;
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  wcfg.enable_wire_perm = true;
  wcfg.spawn_nutrients  = true;
  const int na = num_agents;
  uint64_t wseed = sd9_world_seed(base_seed, world_idx);

  V94BrainWrap *brains[W9_MAX_AGENTS] = {nullptr};
  if (focal_mode == 0) brains[0] = mk_v94(dna_raw, hc, hl, W9_N_BND, n_max, n_init_hid, sd9_brain_seed(wseed, 0));
  for (int a = 1; a < na; ++a) brains[a] = mk_v94(dna_raw, hc, hl, W9_N_BND, n_max, n_init_hid, sd9_brain_seed(wseed, a));
  w->init_world(wseed, wcfg, na);
  int prewarm = (stage >= 5 && na >= 2) ? wcfg.elder_prewarm_ticks : 0;

  BrainEnergyConfig bcfg = BrainEnergyConfig::defaults();
  const int n_init = (W9_N_BND + n_init_hid > n_max) ? n_max : (W9_N_BND + n_init_hid);
  const Real idle_atp   = (Real(24) * bcfg.c_cell_maint) * (Real(n_init - W9_N_BND) / Real(n_max - W9_N_BND > 0 ? n_max - W9_N_BND : 1));
  const Real active_atp = idle_atp + (Real(48) * bcfg.c_spike_cost) * Real(0.30) + (Real(2304) * bcfg.c_syn_cost) * Real(0.30);

  g_v94_alloc_count.store(0, std::memory_order_relaxed);
  g_v94_alloc_armed.store(true, std::memory_order_relaxed);

  Real x_bnd[W9_N_BND], h_bnd[W9_N_BND];
  Real raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  Real brain_atp[W9_MAX_AGENTS];
  int mit_tot = 0, apo_tot = 0;
  double max_e_err = 0.0;

  const int total_ticks = prewarm + max_ticks;
  for (int t = 0; t < total_ticks; ++t) {
    if (prewarm > 0 && t == prewarm) w->spawn_focal_newborn();
    if (w->focal_spawned && !w->agents[0].alive) break;
    for (int a = 0; a < na; ++a) {
      for (int m = 0; m < W9_N_MOT; ++m) raw_motors[a][m] = Real(0);
      brain_atp[a] = Real(0);
      if (!w->agents[a].alive) continue;
      if (a == 0 && focal_mode != 0) {
        brain_atp[0] = (focal_mode == 5) ? idle_atp : active_atp;
        if (focal_mode == 16) {
          raw_motors[0][0] = Real(-0.8) * w->agents[0].motor_sign[0];
          raw_motors[0][1] = Real(0.8)  * w->agents[0].motor_sign[1];
        } else if (focal_mode == 17) {
          raw_motors[0][0] = Real(0.8) * w->agents[0].motor_sign[0];
          raw_motors[0][1] = Real(0.8) * w->agents[0].motor_sign[1];
        }
      } else {
        w->build_brain_input(a, x_bnd);
        Real blood_dE = sd9_tanh(w->agents[a].last_dE);
        Real blood_E  = sd9_tanh(w->agents[a].energy / wcfg.e_ref - Real(1));
        BrainStepMetrics bm = brains[a]->brain.step(x_bnd, blood_dE, blood_E, w->agents[a].energy, h_bnd, false);
        w->extract_motor_raw(a, h_bnd, raw_motors[a]);
        brain_atp[a] = bm.brain_atp;
        if (a == 0) { mit_tot += bm.mitosis_events; apo_tot += bm.apoptosis_events; }
      }
    }
    w->step_world(raw_motors, brain_atp);
    if (w->focal_spawned) {
      const OrganismBody &ag = w->agents[0];
      double expected_e = wcfg.e_init + ag.total_ingested - ag.total_basal_cost
                        - ag.total_muscle_cost - ag.total_brain_atp - ag.total_damage
                        - double(ag.repro_count) * wcfg.repro_cost;
      double err = std::abs(expected_e - ag.energy_raw);
      if (err > max_e_err) max_e_err = err;
    }
  }
  w->finalize_horizon_stomach();
  if (w->focal_spawned) {
    const OrganismBody &ag = w->agents[0];
    double expected_e = wcfg.e_init + ag.total_ingested - ag.total_basal_cost
                      - ag.total_muscle_cost - ag.total_brain_atp - ag.total_damage
                      - double(ag.repro_count) * wcfg.repro_cost;
    double err = std::abs(expected_e - ag.energy_raw);
    if (err > max_e_err) max_e_err = err;
  }

  g_v94_alloc_armed.store(false, std::memory_order_relaxed);
  uint64_t allocs = g_v94_alloc_count.load(std::memory_order_relaxed);

  double wl1 = 0.0;
  if (focal_mode == 0 && brains[0]) {
    const StreamBrainV9 &br = brains[0]->brain;
    for (int ai = 0; ai < br.n_awake; ++ai) {
      int i = br.active_idx[ai];
      for (int aj = 0; aj < br.n_awake; ++aj) {
        int j = br.active_idx[aj];
        if (i == j) continue;
        Real w0 = sd9_birth_weight_ref(br.birth_seed, n_init, i, j, br.uid[i], br.uid[j]);
        wl1 += std::abs(double(br.W[i * n_max + j]) - double(w0));
      }
    }
  }

  const OrganismBody &ag = w->agents[0];
  out->ticks_alive     = ag.ticks_alive;
  out->repro_count     = ag.repro_count;
  out->food_eaten      = ag.food_eaten;
  out->toxin_eaten     = ag.toxin_eaten;
  out->n_awake_final   = (focal_mode == 0 && brains[0]) ? brains[0]->brain.n_awake : 0;
  out->mitosis_total   = mit_tot;
  out->apoptosis_total = apo_tot;
  out->fitness         = sd9_physical_fitness(ag);
  out->cum_net_energy  = ag.cum_net_energy;
  out->max_energy_err  = max_e_err;
  out->weight_l1_delta = wl1;
  out->runtime_allocs  = allocs;

  for (int a = 0; a < na; ++a) rm_v94(brains[a]);
  delete w;
  return 0;
}

// Strictly causal pre-observation 16-D continuous multi-formant sensory stream prediction!
// Every boundary wire i in [0..15] receives its permuted continuous sensory signal x_ext[perm[c]](t),
// and BEFORE x_ext(t) is read, pre_cur_bnd[perm[c]] = sum_j W[perm[c], j] * h_prev[j] provides a
// 100% causal next-frame prediction of x_ext[perm[c]](t) with ZERO lookahead and ZERO layer scaffold!
int v94_run_sensory_stream(
    const float *dna_raw, int hc, int hl, int n_max, int n_init_hid,
    int n_ticks, uint64_t seed, int enable_wire_perm, V94StreamOut *out) {
  if (!dna_raw || !out) return -1;
  constexpr int D = 16;
  V94BrainWrap *bw = mk_v94(dna_raw, hc, hl, D, n_max, n_init_hid, sd9_mix64(seed ^ 0x55551111ULL));

  // Per-life random permutation of all 16 sensory wires
  int perm[D];
  for (int i = 0; i < D; ++i) perm[i] = i;
  if (enable_wire_perm) {
    uint64_t ps = sd9_mix64(seed ^ 0x1234abcdULL);
    for (int i = D - 1; i > 0; --i) {
      ps = sd9_mix64(ps + 0x9e3779b97f4a7c15ULL);
      int j = int(ps % uint64_t(i + 1));
      int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
  }

  // Per-life randomized coupled 16-D continuous multi-formant oscillator bank (strictly unseen!)
  Real freq[4], phase[4];
  Real mix_M[D][4];
  for (int k = 0; k < 4; ++k) {
    freq[k]  = Real(0.14) + Real(0.18) * sd9_u01(sd9_mix64(seed + uint64_t(k * 17 + 3)));
    phase[k] = Real(6.2831853) * sd9_u01(sd9_mix64(seed + uint64_t(k * 29 + 7)));
  }
  for (int c = 0; c < D; ++c) {
    Real n2 = Real(0);
    for (int k = 0; k < 4; ++k) {
      mix_M[c][k] = sd9_hash_normal(seed + 101ULL, uint64_t(c * 7 + k));
      n2 += mix_M[c][k] * mix_M[c][k];
    }
    Real inv = Real(1) / std::sqrt(n2 + Real(1e-8));
    for (int k = 0; k < 4; ++k) mix_M[c][k] *= inv;
  }

  g_v94_alloc_count.store(0, std::memory_order_relaxed);
  g_v94_alloc_armed.store(true, std::memory_order_relaxed);

  Real x_bnd[D], h_bnd[D], pre_cur[D];
  const int qlen = n_ticks / 4;
  const int sil_ticks = 60;
  double cos_q1 = 0, cos_q4 = 0, mse_q1 = 0, mse_q4 = 0, var_q1 = 0, var_q4 = 0;
  int cnt_q1 = 0, cnt_q4 = 0;
  double act_rms_sum = 0, sil_rms_sum = 0;
  int act_cnt = 0, sil_cnt = 0;
  int mit_tot = 0;

  for (int t = 0; t < n_ticks + sil_ticks; ++t) {
    bool is_sil = (t >= n_ticks);
    Real lat[4];
    for (int k = 0; k < 4; ++k) {
      lat[k] = is_sil ? Real(0) : std::sin(phase[k] + Real(t) * freq[k]);
    }
    for (int i = 0; i < D; ++i) x_bnd[i] = Real(0);
    Real targ[D];
    for (int c = 0; c < D; ++c) {
      Real v = Real(0);
      for (int k = 0; k < 4; ++k) v += mix_M[c][k] * lat[k];
      targ[c] = v;
      x_bnd[perm[c]] = v;
    }

    // ZERO global teacher loss passed into blood_dE (blood_dE = 0.0 -> 100% local self-supervised!)
    BrainStepMetrics bm = bw->brain.step(
        x_bnd, Real(0), Real(0), Real(0), h_bnd, false, pre_cur);
    mit_tot += bm.mitosis_events;

    // Evaluate pre-observation causal prediction pre_cur[perm[c]] against targ[c]
    double dot = 0, np2 = 0, nt2 = 0, se = 0;
    for (int c = 0; c < D; ++c) {
      double p = double(pre_cur[perm[c]]);
      double y = double(targ[c]);
      dot += p * y; np2 += p * p; nt2 += y * y;
      se += (p - y) * (p - y);
    }
    double mse = se / double(D);
    double rms = std::sqrt(np2 / double(D));
    if (!is_sil && t >= 2) {
      double cs = (np2 > 1e-12 && nt2 > 1e-12) ? (dot / std::sqrt(np2 * nt2)) : 0.0;
      if (t < qlen) {
        cos_q1 += cs; mse_q1 += mse; var_q1 += nt2 / double(D); cnt_q1++;
      } else if (t >= n_ticks - qlen) {
        cos_q4 += cs; mse_q4 += mse; var_q4 += nt2 / double(D); cnt_q4++;
        act_rms_sum += rms; act_cnt++;
      }
    } else if (is_sil) {
      sil_rms_sum += rms; sil_cnt++;
    }
  }

  g_v94_alloc_armed.store(false, std::memory_order_relaxed);
  uint64_t allocs = g_v94_alloc_count.load(std::memory_order_relaxed);

  double wl1 = 0.0;
  const int n_init = (D + n_init_hid > n_max) ? n_max : (D + n_init_hid);
  const StreamBrainV9 &br = bw->brain;
  for (int ai = 0; ai < br.n_awake; ++ai) {
    int i = br.active_idx[ai];
    for (int aj = 0; aj < br.n_awake; ++aj) {
      int j = br.active_idx[aj];
      if (i == j) continue;
      Real w0 = sd9_birth_weight_ref(br.birth_seed, n_init, i, j, br.uid[i], br.uid[j]);
      wl1 += std::abs(double(br.W[i * n_max + j]) - double(w0));
    }
  }

  out->cos_q1 = cnt_q1 ? (cos_q1 / cnt_q1) : 0.0;
  out->cos_q4 = cnt_q4 ? (cos_q4 / cnt_q4) : 0.0;
  out->mse_q1 = cnt_q1 ? (mse_q1 / cnt_q1) : 0.0;
  out->mse_q4 = cnt_q4 ? (mse_q4 / cnt_q4) : 0.0;
  out->r2_q1  = (cnt_q1 && var_q1 > 1e-12) ? (1.0 - mse_q1 / var_q1) : 0.0;
  out->r2_q4  = (cnt_q4 && var_q4 > 1e-12) ? (1.0 - mse_q4 / var_q4) : 0.0;
  double act_rms = act_cnt ? (act_rms_sum / act_cnt) : 1e-8;
  double sil_rms = sil_cnt ? (sil_rms_sum / sil_cnt) : 0.0;
  out->ood_silence_ratio = sil_rms / (act_rms + 1e-8);
  out->weight_l1_delta = wl1;
  out->n_awake_final   = br.n_awake;
  out->mitosis_total   = mit_tot;
  out->runtime_allocs  = allocs;

  rm_v94(bw);
  return 0;
}

// Check exact permutation equivariance, tiled vs dense, mitosis zero-shock & neutral dup
int v94_probe_invariants(const float *dna_raw, int hc, int hl, double *errs_out) {
  // errs_out: [0]=perm_err, [1]=tiled_err, [2]=mitosis_shock, [3]=dup_err
  const int n_bnd = 16, n_max = 32, n_hid = 4;
  V94BrainWrap *b1 = mk_v94(dna_raw, hc, hl, n_bnd, n_max, n_hid, 424242ULL);
  V94BrainWrap *b2 = mk_v94(dna_raw, hc, hl, n_bnd, n_max, n_hid, 424242ULL);

  // 1. Lossless 0*W=0 tiled vs dense
  Real x[16], h1[16], h2[16], c1[16], c2[16];
  double max_tiled = 0.0;
  for (int t = 0; t < 25; ++t) {
    for (int i = 0; i < 16; ++i) x[i] = std::sin(0.3 * t + 0.5 * i);
    b1->brain.step(x, 0.1, 0.2, 10.0, h1, false, c1);
    b2->brain.step(x, 0.1, 0.2, 10.0, h2, true,  c2);
    for (int i = 0; i < 16; ++i) {
      max_tiled = std::max(max_tiled, std::abs(double(h1[i] - h2[i])));
      max_tiled = std::max(max_tiled, std::abs(double(c1[i] - c2[i])));
    }
  }
  rm_v94(b1); rm_v94(b2);

  // 2. Neutral duplication 2x (H -> 2H)
  int nf2 = StreamDNAv9::float_count(hc * 2, hl * 2);
  float *dna2 = new float[nf2];
  StreamDNAv9::duplicate_2x(dna_raw, hc, hl, dna2, 0.05f, 7777ULL);
  b1 = mk_v94(dna_raw, hc, hl, n_bnd, n_max, n_hid, 9999ULL);
  b2 = mk_v94(dna2, hc * 2, hl * 2, n_bnd, n_max, n_hid, 9999ULL);
  double max_dup = 0.0;
  for (int t = 0; t < 25; ++t) {
    for (int i = 0; i < 16; ++i) x[i] = std::cos(0.4 * t + 0.2 * i);
    b1->brain.step(x, -0.2, 0.3, 10.0, h1, false, c1);
    b2->brain.step(x, -0.2, 0.3, 10.0, h2, false, c2);
    for (int i = 0; i < 16; ++i) {
      max_dup = std::max(max_dup, std::abs(double(h1[i] - h2[i])));
      max_dup = std::max(max_dup, std::abs(double(c1[i] - c2[i])));
    }
  }
  delete[] dna2; rm_v94(b1); rm_v94(b2);

  // 3. Full sensory+motor boundary wire permutation equivariance
  int perm[16] = {7, 2, 15, 0, 11, 4, 9, 13, 1, 6, 14, 3, 8, 12, 5, 10};
  b1 = mk_v94(dna_raw, hc, hl, n_bnd, n_max, n_hid, 5555ULL);
  b2 = mk_v94(dna_raw, hc, hl, n_bnd, n_max, n_hid, 5555ULL);
  // Permute initial uid and W/S1/S2 rows+cols consistently to verify zero index privilege
  uint64_t uid_orig[32];
  Real W_orig[32 * 32];
  for (int i = 0; i < n_max; ++i) uid_orig[i] = b1->brain.uid[i];
  for (int i = 0; i < n_max * n_max; ++i) W_orig[i] = b1->brain.W[i];
  auto map_i = [&](int i) { return (i < 16) ? perm[i] : i; };
  for (int i = 0; i < n_max; ++i) b2->brain.uid[map_i(i)] = uid_orig[i];
  for (int i = 0; i < n_max; ++i)
    for (int j = 0; j < n_max; ++j)
      b2->brain.W[map_i(i) * n_max + map_i(j)] = W_orig[i * n_max + j];
  double max_perm = 0.0;
  Real xp[16];
  for (int t = 0; t < 25; ++t) {
    for (int i = 0; i < 16; ++i) { x[i] = std::sin(0.2 * t + 0.7 * i); xp[perm[i]] = x[i]; }
    b1->brain.step(x,  0.15, 0.1, 0.0, h1, false, c1);
    b2->brain.step(xp, 0.15, 0.1, 0.0, h2, false, c2);
    for (int i = 0; i < 16; ++i) {
      max_perm = std::max(max_perm, std::abs(double(h1[i] - h2[perm[i]])));
      max_perm = std::max(max_perm, std::abs(double(c1[i] - c2[perm[i]])));
    }
  }
  rm_v94(b1); rm_v94(b2);

  // 4. Mitosis zero-shock (compare tick immediately after awakening with W_out == 0)
  b1 = mk_v94(dna_raw, hc, hl, n_bnd, n_max, n_hid, 3333ULL);
  b2 = mk_v94(dna_raw, hc, hl, n_bnd, n_max, n_hid, 3333ULL);
  // Force 1 mitosis in b1 (raw_E=10.0) vs 0 mitosis in b2 (raw_E=0.0) on tick 0, then verify tick 1 cur[0..15] identical!
  for (int i = 0; i < 16; ++i) x[i] = 0.5;
  b1->brain.step(x, 0.0, 0.0, 10.0, h1, false, c1);
  b2->brain.step(x, 0.0, 0.0, 0.0,  h2, false, c2);
  b1->brain.step(x, 0.0, 0.0, 0.0,  h1, false, c1);
  b2->brain.step(x, 0.0, 0.0, 0.0,  h2, false, c2);
  double max_mit = 0.0;
  for (int i = 0; i < 16; ++i) max_mit = std::max(max_mit, std::abs(double(c1[i] - c2[i])));
  rm_v94(b1); rm_v94(b2);

  errs_out[0] = max_perm;
  errs_out[1] = max_tiled;
  errs_out[2] = max_mit;
  errs_out[3] = max_dup;
  return 0;
}


// Probe 5: Complete Activity-Normalized muP Width & Sparsity Invariance (N=48 -> 128 -> 512)
// Measures on a wire-equivariant sensory-responsive Pure-2-Cell genome (zero spontaneous seizure):
//   stats_out[0..2]: RMS(cur_hid) on Tick 1 at N = 48, 128, 512 under sparse 4-wire sensory drive
//   stats_out[3..5]: 1-step causal plasticity |Delta cur_bnd| at N = 48, 128, 512
int v94_probe_activity_mup(const float * /*unused*/, int /*hc*/, int /*hl*/, double *stats_out) {
  if (!stats_out) return -1;
  float raw[280] = {0};
  raw[0 * 8 + 1] = 1.2f; raw[0 * 8 + 2] = 1.4f;
  raw[1 * 8 + 1] = -1.2f; raw[1 * 8 + 2] = -1.4f;
  int cw2 = 80;
  raw[cw2 + 1 * 10 + 0] = 1.5f; raw[cw2 + 1 * 10 + 1] = -1.5f;
  raw[cw2 + 2 * 10 + 0] = -0.8f;
  raw[cw2 + 6 * 10 + 0] = 1.2f; raw[cw2 + 6 * 10 + 1] = -1.2f;
  int lw1 = cw2 + 70, lw2 = lw1 + 100;
  raw[lw1 + 0 * 10 + 0] = 1.5f; raw[lw1 + 0 * 10 + 4] = 1.5f;
  raw[lw1 + 1 * 10 + 0] = 1.5f; raw[lw1 + 1 * 10 + 4] = -1.5f;
  raw[lw2 + 0 * 10 + 0] = 1.2f; raw[lw2 + 0 * 10 + 1] = -1.2f;

  const int n_bnd = 40;
  int widths[3] = {48, 128, 512};
  for (int wi = 0; wi < 3; ++wi) {
    int n_max = widths[wi];
    int n_hid = n_max - n_bnd;
    V94BrainWrap *b_learn = mk_v94(raw, 10, 10, n_bnd, n_max, n_hid, 77777ULL + wi);
    V94BrainWrap *b_nolearn = mk_v94(raw, 10, 10, n_bnd, n_max, n_hid, 77777ULL + wi);
    for (int k = 0; k < SD9_L_OUT * 10; ++k) b_nolearn->brain.dna.l_w2[k] = Real(0);

    Real x[40] = {0}, h1[40], h2[40], c1[40], c2[40];
    for (int i = 0; i < 4; ++i) x[i] = Real(1.5);
    b_learn->brain.step(x, Real(0), Real(0), Real(0), h1, false, c1);
    b_nolearn->brain.step(x, Real(0), Real(0), Real(0), h2, false, c2);
    b_learn->brain.step(x, Real(0), Real(0), Real(0), h1, false, c1);
    b_nolearn->brain.step(x, Real(0), Real(0), Real(0), h2, false, c2);
    double hid_c2 = 0.0;
    for (int i = n_bnd; i < n_max; ++i) {
      double ci = double(b_nolearn->brain.cur[i]);
      hid_c2 += ci * ci;
    }
    stats_out[wi] = std::sqrt(hid_c2 / double(n_hid));

    b_learn->brain.step(x, Real(0), Real(0), Real(0), h1, false, c1);
    b_nolearn->brain.step(x, Real(0), Real(0), Real(0), h2, false, c2);
    double dc2 = 0.0;
    for (int i = 0; i < n_bnd; ++i) {
      double d = double(c1[i] - c2[i]);
      dc2 += d * d;
    }
    stats_out[3 + wi] = std::sqrt(dc2 / double(n_bnd));
    rm_v94(b_learn);
    rm_v94(b_nolearn);
  }
  return 0;
}
} // extern "C"
