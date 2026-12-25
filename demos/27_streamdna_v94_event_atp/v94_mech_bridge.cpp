// StreamDNA v9.4 — Unified IEEE FP64 Mechanistic & 3D Cross-Universe Audit Bridge
// Covers:
//   1. World2DV94 mechanistic counters (crevice_food_eaten, solo_armored_cracked,
//      heavy_coop_cracked, tool_grasp_ticks, Stage-5 3-arm Social DiD, Stage-6 focal
//      acoustic-mute ablation, body-frame true_spin & true_ballistic, exact horizon settlement)
//   2. 3D MuJoCo zero-retrain cross-universe step API (Receptor AGC + perm_all + 0 malloc)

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

static std::atomic<uint64_t> g_m93_alloc_count{0};
static std::atomic<bool>     g_m93_alloc_armed{false};

void *operator new(std::size_t n) {
  if (g_m93_alloc_armed.load(std::memory_order_relaxed)) {
    g_m93_alloc_count.fetch_add(1, std::memory_order_relaxed);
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

struct V94MechOut {
  int    ticks_alive;
  int    repro_count;
  int    food_eaten;
  int    toxin_eaten;
  int    shells_cracked;
  int    crevice_food_eaten;
  int    solo_armored_cracked;
  int    heavy_coop_cracked;
  int    focal_solo_cracked;
  int    focal_coop_cracked;
  int    tool_grasp_ticks;
  int    n_awake_final;
  int    mitosis_total;
  int    apoptosis_total;
  double fitness;
  double cum_net_energy;
  double acoustic_peak;
  double max_energy_err;
  int    elders_alive_at_birth;
  uint64_t runtime_allocs;
};

struct BrainWrap93 {
  StreamBrainV9 brain;
  Real     *r_slab;
  uint64_t *u64_slab;
  uint8_t  *u8_slab;
};

static BrainWrap93 *mk_b93(
    const float *dna, int hc, int hl, int n_bnd, int n_max, int n_init_hid, uint64_t seed) {
  auto *b = new BrainWrap93();
  b->r_slab   = new Real[StreamBrainV9::required_real_count(n_max)];
  b->u64_slab = new uint64_t[StreamBrainV9::required_u64_count(n_max)];
  b->u8_slab  = new uint8_t[StreamBrainV9::required_u8_count(n_max)];
  b->brain.bind_arena(n_bnd, n_max, b->r_slab, b->u64_slab, b->u8_slab);
  b->brain.init_birth(dna, hc, hl, n_init_hid, seed);
  return b;
}

static void rm_b93(BrainWrap93 *b) {
  if (!b) return;
  delete[] b->r_slab;
  delete[] b->u64_slab;
  delete[] b->u8_slab;
  delete b;
}

static constexpr int CU93_MAX_BND = 64;

static inline double cu93_apply_agc(double raw_val, double &mean_st, double &var_st) {
  constexpr double a_dc = 0.002, a_var = 0.02;
  mean_st = (1.0 - a_dc) * mean_st + a_dc * raw_val;
  double c = raw_val - mean_st;
  var_st = (1.0 - a_var) * var_st + a_var * (c * c);
  return sd9_tanh(c / std::sqrt(var_st + 0.04));
}

static inline void cu93_init_perm(int n_bnd, uint64_t seed, int *perm_out) {
  for (int i = 0; i < n_bnd; ++i) perm_out[i] = i;
  uint64_t st = seed ^ 0x517cc1b727220a95ULL;
  for (int i = n_bnd - 1; i > 0; --i) {
    st = sd9_mix64(st + uint64_t(i + 1));
    int j = int(st % uint64_t(i + 1));
    int tmp = perm_out[i]; perm_out[i] = perm_out[j]; perm_out[j] = tmp;
  }
}

struct V94CrossBrain {
  StreamBrainV9 brain;
  int n_sens, n_mot, n_bnd, n_max, hc, hl;
  double   *r_slab;
  uint64_t *u64_slab;
  uint8_t  *u8_slab;
  int    perm_all[CU93_MAX_BND];
  double agc_mean[CU93_MAX_BND];
  double agc_var[CU93_MAX_BND];
  double x_buf[CU93_MAX_BND];
  double h_buf[CU93_MAX_BND];
  uint64_t step_allocs;
};

static inline void zero_lphi_dna93(float *dna_copy, int hc, int hl) {
  int l_w2_off = hc * (SD9_C_IN + SD9_C_OUT) + hl * SD9_L_IN;
  for (int i = 0; i < SD9_L_OUT * hl; ++i) dna_copy[l_w2_off + i] = 0.0f;
}

extern "C" {

int v94_mech_run_episode(
    int focal_mode,
    const float *dna_focal, const float *dna_elder, int hc, int hl,
    int n_max, int n_init_hid, int stage, int max_ticks, int num_agents,
    int social_arm, int mute_acoustic, uint64_t base_seed, int world_idx,
    V94MechOut *out) {
  if (!out) return -1;
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  wcfg.enable_wire_perm = true;
  wcfg.spawn_nutrients  = true;
  const int na = num_agents;
  uint64_t wseed = sd9_world_seed(base_seed, world_idx);

  BrainWrap93 *brains[W9_MAX_AGENTS] = {nullptr};
  if (focal_mode == 0) {
    brains[0] = mk_b93(dna_focal, hc, hl, W9_N_BND, n_max, n_init_hid, sd9_brain_seed(wseed, 0));
  }
  for (int a = 1; a < na; ++a) {
    brains[a] = mk_b93(dna_elder, hc, hl, W9_N_BND, n_max, n_init_hid, sd9_brain_seed(wseed, a));
  }
  w->init_world(wseed, wcfg, na);
  int prewarm = (stage >= 5 && na >= 2) ? wcfg.elder_prewarm_ticks : 0;

  BrainEnergyConfig bcfg = BrainEnergyConfig::defaults();
  const int n_init = (W9_N_BND + n_init_hid > n_max) ? n_max : (W9_N_BND + n_init_hid);
  const Real idle_atp   = (Real(24) * bcfg.c_cell_maint) * (Real(n_init - W9_N_BND) / Real(n_max - W9_N_BND > 0 ? n_max - W9_N_BND : 1));
  const Real active_atp = idle_atp + (Real(48) * bcfg.c_spike_cost) * Real(0.30) + (Real(2304) * bcfg.c_syn_cost) * Real(0.30);

  g_m93_alloc_count.store(0, std::memory_order_relaxed);
  g_m93_alloc_armed.store(true, std::memory_order_relaxed);

  Real x_bnd[W9_N_BND], h_bnd[W9_N_BND];
  Real raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  Real brain_atp[W9_MAX_AGENTS];
  Real ac_save_curr[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  Real ac_save_prev[W9_ACOUSTIC_G * W9_ACOUSTIC_G];

  int mitosis_tot = 0, apoptosis_tot = 0, elders_at_birth = 0;
  int crevice_eaten = 0, solo_cracked = 0, coop_cracked = 0, focal_solo = 0, focal_coop = 0, tool_grasp = 0;
  double max_e_err = 0.0, ac_peak = 0.0;
  if (prewarm == 0) {
    for (int a = 1; a < na; ++a) if (w->agents[a].alive) elders_at_birth++;
  }

  const int total_ticks = prewarm + max_ticks;
  for (int t = 0; t < total_ticks; ++t) {
    if (prewarm > 0 && t == prewarm) {
      w->spawn_focal_newborn();
      if (social_arm == 1) {
        for (int a = 1; a < na; ++a) {
          if (w->agents[a].alive) {
            brains[a]->brain.init_birth(dna_elder, hc, hl, n_init_hid, sd9_brain_seed(wseed, a + 100));
          }
        }
      } else if (social_arm == 2) {
        for (int a = 1; a < na; ++a) w->agents[a].alive = 0;
      }
      elders_at_birth = 0;
      for (int a = 1; a < na; ++a) if (w->agents[a].alive) elders_at_birth++;
    }
    if (w->focal_spawned && !w->agents[0].alive) break;

    const int crev_idx = w->crevice_food_idx;
    const bool crev_was_active = (w->focal_spawned && crev_idx >= 0 && crev_idx < W9_MAX_BODIES && w->bodies[crev_idx].active);
    const int prev_food0 = w->agents[0].food_eaten;
    uint8_t had_shell[W9_MAX_BODIES];
    uint8_t was_coop[W9_MAX_BODIES];
    uint8_t focal_near[W9_MAX_BODIES];
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      had_shell[bi]  = (w->bodies[bi].active && w->bodies[bi].shell_hp > Real(0)) ? 1 : 0;
      was_coop[bi]   = w->bodies[bi].is_heavy_coop;
      focal_near[bi] = 0;
      if (had_shell[bi] && w->focal_spawned && w->agents[0].alive) {
        Real ax, ay, bx, by, rb, cx, cy;
        capsule_geom(w->bodies[bi], ax, ay, bx, by, rb);
        closest_pt_seg(w->agents[0].x, w->agents[0].y, ax, ay, bx, by, cx, cy);
        Real dx = cx - w->agents[0].x, dy = cy - w->agents[0].y;
        Real reach = w->agents[0].r_body + rb + Real(0.55);
        if (dx * dx + dy * dy <= reach * reach) focal_near[bi] = 1;
      }
    }
    if (w->focal_spawned && w->agents[0].alive) {
      int gb = w->agents[0].grasped_body;
      if (gb >= 0 && gb < W9_MAX_BODIES && w->bodies[gb].active && !w->bodies[gb].is_edible) {
        tool_grasp++;
      }
    }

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
        if (a == 0 && mute_acoustic != 0) {
          std::memcpy(ac_save_curr, w->ac_curr, sizeof(ac_save_curr));
          std::memcpy(ac_save_prev, w->ac_prev, sizeof(ac_save_prev));
          Real sw_save = w->agents[0].self_vocal_wave;
          Real psw_save = w->agents[0].prev_self_vocal_wave;
          std::memset(w->ac_curr, 0, sizeof(ac_save_curr));
          std::memset(w->ac_prev, 0, sizeof(ac_save_prev));
          w->agents[0].self_vocal_wave = Real(0);
          w->agents[0].prev_self_vocal_wave = Real(0);
          w->build_brain_input(0, x_bnd);
          std::memcpy(w->ac_curr, ac_save_curr, sizeof(ac_save_curr));
          std::memcpy(w->ac_prev, ac_save_prev, sizeof(ac_save_prev));
          w->agents[0].self_vocal_wave = sw_save;
          w->agents[0].prev_self_vocal_wave = psw_save;
        } else {
          w->build_brain_input(a, x_bnd);
        }
        Real blood_dE = sd9_tanh(w->agents[a].last_dE);
        Real blood_E  = sd9_tanh(w->agents[a].energy / wcfg.e_ref - Real(1));
        BrainStepMetrics bm = brains[a]->brain.step(
            x_bnd, blood_dE, blood_E, w->agents[a].energy, h_bnd, false);
        w->extract_motor_raw(a, h_bnd, raw_motors[a]);
        brain_atp[a] = bm.brain_atp;
        if (a == 0) {
          mitosis_tot   += bm.mitosis_events;
          apoptosis_tot += bm.apoptosis_events;
        }
      }
    }

    w->step_world(raw_motors, brain_atp);

    if (w->focal_spawned) {
      if (crev_was_active && !w->bodies[crev_idx].active && w->agents[0].food_eaten > prev_food0) {
        crevice_eaten++;
      }
      for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
        if (had_shell[bi] && (!w->bodies[bi].active || w->bodies[bi].shell_hp <= Real(0))) {
          if (was_coop[bi]) {
            coop_cracked++;
            if (focal_near[bi]) focal_coop++;
          } else {
            solo_cracked++;
            if (focal_near[bi]) focal_solo++;
          }
        }
      }
      const OrganismBody &ag = w->agents[0];
      double expected_e = wcfg.e_init + ag.total_ingested - ag.total_basal_cost
                        - ag.total_muscle_cost - ag.total_brain_atp - ag.total_damage
                        - double(ag.repro_count) * wcfg.repro_cost;
      double err = std::abs(expected_e - ag.energy_raw);
      if (err > max_e_err) max_e_err = err;
    }
    if (stage >= 6) {
      for (int k = 0; k < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++k) {
        double av = std::abs(w->ac_curr[k]);
        if (av > ac_peak) ac_peak = av;
      }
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

  g_m93_alloc_armed.store(false, std::memory_order_relaxed);
  uint64_t allocs = g_m93_alloc_count.load(std::memory_order_relaxed);

  const OrganismBody &ag = w->agents[0];
  out->ticks_alive           = ag.ticks_alive;
  out->repro_count           = ag.repro_count;
  out->food_eaten            = ag.food_eaten;
  out->toxin_eaten           = ag.toxin_eaten;
  out->shells_cracked        = ag.shells_cracked;
  out->crevice_food_eaten    = crevice_eaten;
  out->solo_armored_cracked  = solo_cracked;
  out->heavy_coop_cracked    = coop_cracked;
  out->focal_solo_cracked    = focal_solo;
  out->focal_coop_cracked    = focal_coop;
  out->tool_grasp_ticks      = tool_grasp;
  out->n_awake_final         = (focal_mode == 0 && brains[0]) ? brains[0]->brain.n_awake : 0;
  out->mitosis_total         = mitosis_tot;
  out->apoptosis_total       = apoptosis_tot;
  out->fitness               = sd9_physical_fitness(ag);
  out->cum_net_energy        = ag.cum_net_energy;
  out->acoustic_peak         = ac_peak;
  out->max_energy_err        = max_e_err;
  out->elders_alive_at_birth = elders_at_birth;
  out->runtime_allocs        = allocs;

  for (int a = 0; a < na; ++a) rm_b93(brains[a]);
  delete w;
  return 0;
}

V94CrossBrain *v94cu_create(
    const float *dna_raw, int hc, int hl,
    int n_sens, int n_mot, int n_max, int n_init_hid,
    int enable_wire_perm, int zero_plasticity, uint64_t seed) {
  int n_bnd = n_sens + n_mot;
  if (!dna_raw || n_bnd <= 0 || n_bnd > CU93_MAX_BND) return nullptr;
  if (n_max < n_bnd || n_max > SD9_MAX_NODES || (n_max % SD9_TILE) != 0) return nullptr;
  if (n_init_hid < 0 || n_init_hid > n_max - n_bnd) return nullptr;

  auto *cb = new V94CrossBrain();
  cb->n_sens = n_sens; cb->n_mot = n_mot; cb->n_bnd = n_bnd;
  cb->n_max = n_max; cb->hc = hc; cb->hl = hl; cb->step_allocs = 0;
  cb->r_slab   = new Real[StreamBrainV9::required_real_count(n_max)];
  cb->u64_slab = new uint64_t[StreamBrainV9::required_u64_count(n_max)];
  cb->u8_slab  = new uint8_t[StreamBrainV9::required_u8_count(n_max)];

  int nf = StreamDNAv9::float_count(hc, hl);
  float *dna_use = new float[nf];
  std::memcpy(dna_use, dna_raw, size_t(nf) * sizeof(float));
  if (zero_plasticity) zero_lphi_dna93(dna_use, hc, hl);

  cb->brain.bind_arena(n_bnd, n_max, cb->r_slab, cb->u64_slab, cb->u8_slab);
  cb->brain.init_birth(dna_use, hc, hl, n_init_hid, seed ? seed : 1ULL);
  delete[] dna_use;

  if (enable_wire_perm) cu93_init_perm(n_bnd, seed ^ 0xa5a5a5a5a5a5a5a5ULL, cb->perm_all);
  else for (int i = 0; i < n_bnd; ++i) cb->perm_all[i] = i;
  for (int i = 0; i < CU93_MAX_BND; ++i) {
    cb->agc_mean[i] = 0.0; cb->agc_var[i] = 1.0; cb->x_buf[i] = 0.0; cb->h_buf[i] = 0.0;
  }
  return cb;
}

void v94cu_destroy(V94CrossBrain *cb) {
  if (!cb) return;
  delete[] cb->r_slab; delete[] cb->u64_slab; delete[] cb->u8_slab; delete cb;
}

void v94cu_freeze_plasticity(V94CrossBrain *cb) {
  if (!cb) return;
  for (int i = 0; i < SD9_L_OUT * cb->hl; ++i) cb->brain.dna.l_w2[i] = Real(0);
}

void v94cu_step(
    V94CrossBrain *cb, const double *raw_sens,
    double blood_dE, double blood_E, double raw_E,
    double *raw_mot_out, double *brain_atp_out, int *n_awake_out, uint64_t *allocs_out) {
  if (!cb) return;
  g_m93_alloc_count.store(0, std::memory_order_relaxed);
  g_m93_alloc_armed.store(true, std::memory_order_relaxed);
  for (int i = 0; i < cb->n_bnd; ++i) cb->x_buf[i] = 0.0;
  for (int s = 0; s < cb->n_sens; ++s) {
    double v = cu93_apply_agc(raw_sens[s], cb->agc_mean[s], cb->agc_var[s]);
    cb->x_buf[cb->perm_all[s]] = v;
  }
  BrainStepMetrics met = cb->brain.step(cb->x_buf, blood_dE, blood_E, raw_E, cb->h_buf, false);
  for (int m = 0; m < cb->n_mot; ++m) raw_mot_out[m] = cb->h_buf[cb->perm_all[cb->n_sens + m]];
  g_m93_alloc_armed.store(false, std::memory_order_relaxed);
  cb->step_allocs += g_m93_alloc_count.load(std::memory_order_relaxed);
  if (brain_atp_out) *brain_atp_out = met.brain_atp;
  if (n_awake_out)   *n_awake_out   = met.n_awake_total;
  if (allocs_out)    *allocs_out    = cb->step_allocs;
}

} // extern "C"
