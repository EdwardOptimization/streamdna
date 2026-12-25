// StreamDNA v9.1 Tier-1B Read-Only Mechanistic Diagnostic Bridge (IEEE FP64)
// ZERO edits to frozen core/streamdna_v9.hpp or core/world2d_v9.hpp!
// Adds exact per-episode mechanistic instrumentation:
//   - crevice_food_eaten (Stage 4 unbypassable alcove target ingested by focal agent 0)
//   - solo_armored_cracked vs heavy_coop_cracked (separates Stage 4 solo shells from Stage 6 heavy coop prey)
//   - tool_grasp_ticks (focal agent grasping a non-edible rigid body)
//   - focal acoustic ear-mute ablation (temporarily zeros acoustic wave field ONLY during agent 0's build_brain_input)
//   - body-frame matched baselines applied POST-motor_sign:
//       mode 5  = passive_stone
//       mode 16 = true_spin_in_place   (raw = (-0.8*sign0, +0.8*sign1))
//       mode 17 = true_ballistic_cruise (raw = (+0.8*sign0, +0.8*sign1))

#define SD9_USE_DOUBLE 1
#include "core/streamdna_v9.hpp"
#include "core/world2d_v9.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

using namespace streamdna9;

static std::atomic<uint64_t> g_t1_alloc_count{0};
static std::atomic<bool>     g_t1_alloc_armed{false};

void *operator new(std::size_t n) {
  if (g_t1_alloc_armed.load(std::memory_order_relaxed)) {
    g_t1_alloc_count.fetch_add(1, std::memory_order_relaxed);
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

struct V9MechOut {
  int    ticks_alive;
  int    repro_count;
  int    food_eaten;
  int    toxin_eaten;
  int    shells_cracked;
  int    crevice_food_eaten;
  int    solo_armored_cracked;
  int    heavy_coop_cracked;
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

struct BrainWrap {
  StreamBrainV9 brain;
  Real     *r_slab;
  uint64_t *u64_slab;
  uint8_t  *u8_slab;
};

static BrainWrap *mk_brain(
    const float *dna, int hc, int hl, int n_max, int n_init_hid, uint64_t seed) {
  auto *b = new BrainWrap();
  b->r_slab   = new Real[StreamBrainV9::required_real_count(n_max)];
  b->u64_slab = new uint64_t[StreamBrainV9::required_u64_count(n_max)];
  b->u8_slab  = new uint8_t[StreamBrainV9::required_u8_count(n_max)];
  b->brain.bind_arena(W9_N_BND, n_max, b->r_slab, b->u64_slab, b->u8_slab);
  b->brain.init_birth(dna, hc, hl, n_init_hid, seed);
  return b;
}

static void rm_brain(BrainWrap *b) {
  if (!b) return;
  delete[] b->r_slab;
  delete[] b->u64_slab;
  delete[] b->u8_slab;
  delete b;
}

extern "C" {

// Unified mechanistic episode runner:
//   focal_mode == 0 : evolved brain (`dna_focal`, optionally `mute_acoustic = 1`)
//   focal_mode == 5 : passive_stone (idle ATP)
//   focal_mode == 16: true_spin_in_place (post-motor_sign, active ATP)
//   focal_mode == 17: true_ballistic_cruise (post-motor_sign, active ATP)
//   social_arm: 0 = experienced_elder, 1 = naive_peer, 2 = absent_peer
int v9_mech_run_episode(
    int focal_mode,
    const float *dna_focal, const float *dna_elder, int hc, int hl,
    int n_max, int n_init_hid, int stage, int max_ticks, int num_agents,
    int social_arm, int mute_acoustic, uint64_t base_seed, int world_idx,
    V9MechOut *out) {
  if (!out) return -1;
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  wcfg.enable_wire_perm = true;
  wcfg.spawn_nutrients  = true;
  const int na = num_agents;
  uint64_t wseed = sd9_world_seed(base_seed, world_idx);

  BrainWrap *brains[W9_MAX_AGENTS] = {nullptr};
  if (focal_mode == 0) {
    brains[0] = mk_brain(dna_focal, hc, hl, n_max, n_init_hid, sd9_brain_seed(wseed, 0));
  }
  for (int a = 1; a < na; ++a) {
    brains[a] = mk_brain(dna_elder, hc, hl, n_max, n_init_hid, sd9_brain_seed(wseed, a));
  }
  w->init_world(wseed, wcfg, na);
  int prewarm = (stage >= 5 && na >= 2) ? wcfg.elder_prewarm_ticks : 0;

  BrainEnergyConfig bcfg = BrainEnergyConfig::defaults();
  const int n_init = (W9_N_BND + n_init_hid > n_max) ? n_max : (W9_N_BND + n_init_hid);
  const Real idle_atp   = bcfg.c_cell_maint * Real(n_init - W9_N_BND) + bcfg.c_syn_cost * Real(n_init * (n_init - 1));
  const Real active_atp = idle_atp + bcfg.c_spike_cost * Real(15.0);

  g_t1_alloc_count.store(0, std::memory_order_relaxed);
  g_t1_alloc_armed.store(true, std::memory_order_relaxed);

  Real x_bnd[W9_N_BND], h_bnd[W9_N_BND];
  Real raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  Real brain_atp[W9_MAX_AGENTS];
  Real ac_save_curr[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  Real ac_save_prev[W9_ACOUSTIC_G * W9_ACOUSTIC_G];

  int mitosis_tot = 0, apoptosis_tot = 0, elders_at_birth = 0;
  int crevice_eaten = 0, solo_cracked = 0, coop_cracked = 0, tool_grasp = 0;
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

    // Pre-step snapshots for mechanistic attribution
    const int crev_idx = w->crevice_food_idx;
    const bool crev_was_active = (w->focal_spawned && crev_idx >= 0 && crev_idx < W9_MAX_BODIES && w->bodies[crev_idx].active);
    const int prev_food0 = w->agents[0].food_eaten;
    uint8_t had_shell[W9_MAX_BODIES];
    uint8_t was_coop[W9_MAX_BODIES];
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      had_shell[bi] = (w->bodies[bi].active && w->bodies[bi].shell_hp > Real(0)) ? 1 : 0;
      was_coop[bi]  = w->bodies[bi].is_heavy_coop;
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
          // True body-frame spin in place (cancels random motor_sign!)
          raw_motors[0][0] = Real(-0.8) * w->agents[0].motor_sign[0];
          raw_motors[0][1] = Real(0.8)  * w->agents[0].motor_sign[1];
        } else if (focal_mode == 17) {
          // True body-frame ballistic straight cruise (cancels random motor_sign!)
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
          if (was_coop[bi]) coop_cracked++;
          else solo_cracked++;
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

  g_t1_alloc_armed.store(false, std::memory_order_relaxed);
  uint64_t allocs = g_t1_alloc_count.load(std::memory_order_relaxed);

  const OrganismBody &ag = w->agents[0];
  out->ticks_alive          = ag.ticks_alive;
  out->repro_count          = ag.repro_count;
  out->food_eaten           = ag.food_eaten;
  out->toxin_eaten          = ag.toxin_eaten;
  out->shells_cracked       = ag.shells_cracked;
  out->crevice_food_eaten   = crevice_eaten;
  out->solo_armored_cracked = solo_cracked;
  out->heavy_coop_cracked   = coop_cracked;
  out->tool_grasp_ticks     = tool_grasp;
  out->n_awake_final        = (focal_mode == 0 && brains[0]) ? brains[0]->brain.n_awake : 0;
  out->mitosis_total        = mitosis_tot;
  out->apoptosis_total      = apoptosis_tot;
  out->fitness              = sd9_physical_fitness(ag);
  out->cum_net_energy       = ag.cum_net_energy;
  out->acoustic_peak        = ac_peak;
  out->max_energy_err       = max_e_err;
  out->elders_alive_at_birth = elders_at_birth;
  out->runtime_allocs       = allocs;

  for (int a = 0; a < na; ++a) rm_brain(brains[a]);
  delete w;
  return 0;
}

} // extern "C"
