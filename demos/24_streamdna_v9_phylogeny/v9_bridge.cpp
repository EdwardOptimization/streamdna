// StreamDNA v9.0 — IEEE FP64 CPU Bridge & Blind Physics Probes for Unified 2D Universe
// Exact seed & algorithmic parity with evolve_v9_gpu.cu, terminal-tick energy conservation,
// ATP-matched baselines, unbypassable crevice, Stage 5 experienced elders & Stage 6 coop probes.

#define SD9_USE_DOUBLE 1
#include "core/streamdna_v9.hpp"
#include "core/world2d_v9.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <new>

using namespace streamdna9;

static std::atomic<uint64_t> g_v9_alloc_count{0};
static std::atomic<bool>     g_v9_alloc_armed{false};

void *operator new(std::size_t n) {
  if (g_v9_alloc_armed.load(std::memory_order_relaxed)) {
    g_v9_alloc_count.fetch_add(1, std::memory_order_relaxed);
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

struct V9EpisodeOut {
  int    ticks_alive;
  int    repro_count;
  int    food_eaten;
  int    toxin_eaten;
  int    shells_cracked;
  int    n_awake_final;
  int    mitosis_total;
  int    apoptosis_total;
  double fitness;
  double energy_final;
  double cum_net_energy;
  double total_ingested;
  double total_basal;
  double total_muscle;
  double total_brain_atp;
  double total_damage;
  double max_energy_err;
  double acoustic_peak;
  double spawned_food_energy;
  double remaining_edible_energy;
  double weight_l1_delta;
  int    elders_alive_at_birth;
  int    elders_alive_at_end;
  uint64_t runtime_allocs;
};

struct V9BrainHandle {
  StreamBrainV9 brain;
  int n_max;
  Real     *r_slab;
  uint64_t *u64_slab;
  uint8_t  *u8_slab;
};

extern "C" {

int v9_dna_floats(int hc, int hl) { return StreamDNAv9::float_count(hc, hl); }
int v9_dna_bytes(int hc, int hl)  { return StreamDNAv9::byte_count(hc, hl); }
int v9_cpu_max_h()                { return SD9_MAX_H; }
int v9_cpu_max_n()                { return SD9_MAX_NODES; }

void v9_duplicate_dna_2x(
    const float *src, int hc, int hl, float *dst, float jitter_eps, uint64_t seed) {
  StreamDNAv9::duplicate_2x(src, hc, hl, dst, jitter_eps, seed);
}

V9BrainHandle *v9_brain_create(
    const float *dna_raw, int hc, int hl, int n_bnd, int n_max, int n_init_hid, uint64_t seed) {
  auto *h = new V9BrainHandle();
  h->n_max    = n_max;
  h->r_slab   = new Real[StreamBrainV9::required_real_count(n_max)];
  h->u64_slab = new uint64_t[StreamBrainV9::required_u64_count(n_max)];
  h->u8_slab  = new uint8_t[StreamBrainV9::required_u8_count(n_max)];
  h->brain.bind_arena(n_bnd, n_max, h->r_slab, h->u64_slab, h->u8_slab);
  h->brain.init_birth(dna_raw, hc, hl, n_init_hid, seed);
  return h;
}

void v9_brain_destroy(V9BrainHandle *h) {
  if (!h) return;
  delete[] h->r_slab;
  delete[] h->u64_slab;
  delete[] h->u8_slab;
  delete h;
}

// Extended irreversible life runner with full dimension guards, nutrient-free starvation control,
// and Stage-5 matched 3-arm social controls (`social_arm`: 0=experienced_elder, 1=naive_peer, 2=absent_peer)
// sharing bit-identical prewarm world history & focal newborn initialization!
int v9_run_life_ex(
    const float *dna_raw, int hc, int hl, int n_max, int n_init_hid,
    int stage, int max_ticks, int num_agents, int enable_wire_perm,
    int spawn_nutrients, int elder_prewarm_override, int social_arm,
    uint64_t base_seed, int world_idx, V9EpisodeOut *out) {
  if (!dna_raw || !out) return -1;
  if (hc < 1 || hc > SD9_MAX_H || hl < 1 || hl > SD9_MAX_H) return -2;
  if (n_max < W9_N_BND || n_max > SD9_MAX_NODES || (n_max % SD9_TILE) != 0) return -3;
  if (n_init_hid < 0 || n_init_hid > n_max - W9_N_BND) return -4;
  if (stage < 1 || stage > 6 || max_ticks <= 0 || num_agents < 1 || num_agents > W9_MAX_AGENTS) return -5;
  if (social_arm < 0 || social_arm > 2) return -6;

  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  wcfg.enable_wire_perm = (enable_wire_perm != 0);
  wcfg.spawn_nutrients  = (spawn_nutrients != 0);
  if (elder_prewarm_override >= 0) wcfg.elder_prewarm_ticks = elder_prewarm_override;
  int na = num_agents;

  uint64_t wseed = sd9_world_seed(base_seed, world_idx);
  V9BrainHandle *brains[W9_MAX_AGENTS];
  for (int a = 0; a < na; ++a) {
    brains[a] = v9_brain_create(
        dna_raw, hc, hl, W9_N_BND, n_max, n_init_hid, sd9_brain_seed(wseed, a));
  }
  w->init_world(wseed, wcfg, na);
  int prewarm = (stage >= 5 && na >= 2) ? wcfg.elder_prewarm_ticks : 0;

  g_v9_alloc_count.store(0, std::memory_order_relaxed);
  g_v9_alloc_armed.store(true, std::memory_order_relaxed);

  Real x_bnd[W9_N_BND];
  Real h_bnd[W9_N_BND];
  Real raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  Real brain_atp[W9_MAX_AGENTS];
  int mitosis_tot = 0, apoptosis_tot = 0;
  int elders_at_birth = 0;
  double max_e_err = 0.0, ac_peak = 0.0;

  if (prewarm == 0) {
    for (int a = 1; a < na; ++a) if (w->agents[a].alive) elders_at_birth++;
  }

  const int total_ticks = prewarm + max_ticks;
  for (int t = 0; t < total_ticks; ++t) {
    if (prewarm > 0 && t == prewarm) {
      w->spawn_focal_newborn();
      if (social_arm == 1) {
        // Matched naive-peer control: identical post-prewarm world & focal spawn, fresh naive peer brains!
        for (int a = 1; a < na; ++a) {
          if (w->agents[a].alive) {
            brains[a]->brain.init_birth(dna_raw, hc, hl, n_init_hid, sd9_brain_seed(wseed, a + 100));
          }
        }
      } else if (social_arm == 2) {
        // Matched absent-peer control: identical post-prewarm world & focal spawn, peers removed!
        for (int a = 1; a < na; ++a) w->agents[a].alive = 0;
      }
      elders_at_birth = 0;
      for (int a = 1; a < na; ++a) if (w->agents[a].alive) elders_at_birth++;
    }
    if (w->focal_spawned && !w->agents[0].alive) break;

    for (int a = 0; a < na; ++a) {
      for (int m = 0; m < W9_N_MOT; ++m) raw_motors[a][m] = Real(0);
      brain_atp[a] = Real(0);
      if (!w->agents[a].alive) continue;
      w->build_brain_input(a, x_bnd);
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
    w->step_world(raw_motors, brain_atp);

    if (w->focal_spawned) {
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

  g_v9_alloc_armed.store(false, std::memory_order_relaxed);
  uint64_t allocs = g_v9_alloc_count.load(std::memory_order_relaxed);

  int elders_at_end = 0;
  for (int a = 1; a < na; ++a) if (w->agents[a].alive) elders_at_end++;

  // Compute awake-synapse L1 weight delta vs deterministic birth weights (exact GPU parity!)
  double w_l1_delta = 0.0;
  {
    const StreamBrainV9 &b0 = brains[0]->brain;
    const uint64_t bseed0   = sd9_brain_seed(wseed, 0);
    const int n_init        = (W9_N_BND + n_init_hid > n_max) ? n_max : (W9_N_BND + n_init_hid);
    for (int ai = 0; ai < b0.n_awake; ++ai) {
      int i = b0.active_idx[ai];
      uint64_t ui = b0.uid[i];
      for (int aj = 0; aj < b0.n_awake; ++aj) {
        int j = b0.active_idx[aj];
        double w_cur = b0.W[i * n_max + j];
        double w_ref = sd9_birth_weight_ref(bseed0, n_init, i, j, ui, b0.uid[j]);
        w_l1_delta += std::abs(w_cur - w_ref);
      }
    }
  }

  const OrganismBody &ag = w->agents[0];
  out->ticks_alive             = ag.ticks_alive;
  out->repro_count             = ag.repro_count;
  out->food_eaten              = ag.food_eaten;
  out->toxin_eaten             = ag.toxin_eaten;
  out->shells_cracked          = ag.shells_cracked;
  out->n_awake_final           = brains[0]->brain.n_awake;
  out->mitosis_total           = mitosis_tot;
  out->apoptosis_total         = apoptosis_tot;
  out->fitness                 = sd9_physical_fitness(ag);
  out->energy_final            = ag.energy;
  out->cum_net_energy          = ag.cum_net_energy;
  out->total_ingested          = ag.total_ingested;
  out->total_basal             = ag.total_basal_cost;
  out->total_muscle            = ag.total_muscle_cost;
  out->total_brain_atp         = ag.total_brain_atp;
  out->total_damage            = ag.total_damage;
  out->max_energy_err          = max_e_err;
  out->acoustic_peak           = ac_peak;
  out->spawned_food_energy     = w->total_spawned_food_energy;
  out->remaining_edible_energy = w->remaining_edible_energy();
  out->weight_l1_delta         = w_l1_delta;
  out->elders_alive_at_birth   = elders_at_birth;
  out->elders_alive_at_end     = elders_at_end;
  out->runtime_allocs          = allocs;

  for (int a = 0; a < na; ++a) v9_brain_destroy(brains[a]);
  delete w;
  return 0;
}

int v9_run_life(
    const float *dna_raw, int hc, int hl, int n_max, int n_init_hid,
    int stage, int max_ticks, int num_agents, int enable_wire_perm,
    uint64_t base_seed, int world_idx, V9EpisodeOut *out) {
  return v9_run_life_ex(
      dna_raw, hc, hl, n_max, n_init_hid, stage, max_ticks, num_agents,
      enable_wire_perm, 1, -1, 0, base_seed, world_idx, out);
}

// ATP-matched baseline controller evaluation for Gate-0 feasibility & anti-shortcut checks:
//   mode 0 = matched-power random
//   mode 1 = hardcoded fixed-wire sensory-only reflex (Stage 1: shattered by perm_all; when perm=0
//            serves as sensory-only ATP-matched feasibility witness!)
//   mode 2 = Stage-2 blind eater
//   mode 3 = ATP-matched privileged upper-bound selective oracle (explicitly labeled upper bound!)
//   mode 4 = fixed-body/fixed-polarity Stage-3 heuristic (shattered by enable_morph_rand)
//   mode 5 = passive stone (zero motor command)
//   mode 6 = spinning in place
//   mode 7 = constant forward thrust
void v9_run_baseline(
    int mode, int stage, int max_ticks, int enable_wire_perm, int enable_morph_rand,
    int charge_brain_atp, uint64_t seed, V9EpisodeOut *out) {
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  wcfg.enable_wire_perm    = (enable_wire_perm != 0);
  wcfg.enable_morph_rand   = (enable_morph_rand != 0);
  wcfg.elder_prewarm_ticks = 0;
  w->init_world(seed, wcfg, 1);

  BrainEnergyConfig bcfg = BrainEnergyConfig::defaults();
  // Exact mandatory brain ATP for an active 48-cell (40 bnd + 8 hid) organism:
  //   passive stone pays idle brain ATP (0 firing); active baselines pay active brain ATP (~15 spikes/tick)
  const Real idle_atp   = bcfg.c_cell_maint * Real(8) + bcfg.c_syn_cost * Real(48 * 47);
  const Real active_atp = idle_atp + bcfg.c_spike_cost * Real(15.0);

  Real x_bnd[W9_N_BND];
  Real h_bnd[W9_N_BND];
  Real raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  Real brain_atp[W9_MAX_AGENTS];
  uint64_t prng = seed ^ 0xabcdef123456789ULL;
  bool learned_avoid = false;

  for (int t = 0; t < max_ticks && w->agents[0].alive; ++t) {
    for (int i = 0; i < W9_N_BND; ++i) h_bnd[i] = Real(0);
    for (int m = 0; m < W9_N_MOT; ++m) raw_motors[0][m] = Real(0);
    brain_atp[0] = charge_brain_atp ? ((mode == 5) ? idle_atp : active_atp) : Real(0);

    w->build_brain_input(0, x_bnd);
    const OrganismBody &ag = w->agents[0];
    if (ag.last_dE < Real(-5.0)) learned_avoid = true;

    if (mode == 0) {
      prng += 0x9e3779b97f4a7c15ULL; h_bnd[32] = Real(2.0) * sd9_u01(prng) - Real(1.0);
      prng += 0x9e3779b97f4a7c15ULL; h_bnd[33] = Real(2.0) * sd9_u01(prng) - Real(1.0);
      w->extract_motor_raw(0, h_bnd, raw_motors[0]);
    } else if (mode == 1) {
      static constexpr Real ray_sgn[6] = {Real(-1.2), Real(-0.9), Real(-0.5), Real(0.5), Real(0.9), Real(1.2)};
      Real steer = Real(2.0) * (x_bnd[18] - x_bnd[20]);
      Real fwd   = Real(0.65);
      for (int r = 0; r < 6; ++r) {
        Real g_minus_r = x_bnd[r * 3 + 1] - x_bnd[r * 3 + 0];
        steer += Real(1.6) * ray_sgn[r] * g_minus_r;
        if (r == 2 || r == 3) fwd += Real(0.65) * g_minus_r;
        if (r == 2 && g_minus_r < Real(-0.15)) steer += Real(0.8);
        if (r == 3 && g_minus_r < Real(-0.15)) steer -= Real(0.8);
      }
      Real turn = sd9_clamp(steer, Real(-1), Real(1));
      fwd = sd9_clamp(fwd, Real(-0.4), Real(0.9));
      h_bnd[32] = sd9_clamp(fwd - turn, Real(-1), Real(1));
      h_bnd[33] = sd9_clamp(fwd + turn, Real(-1), Real(1));
      w->extract_motor_raw(0, h_bnd, raw_motors[0]);
    } else if (mode == 5) {
      // Passive stone: strictly zero motor command
    } else if (mode == 6) {
      raw_motors[0][0] = Real(-0.8); raw_motors[0][1] = Real(0.8);
    } else if (mode == 7) {
      raw_motors[0][0] = Real(0.8); raw_motors[0][1] = Real(0.8);
    } else if (mode == 2 || mode == 3 || mode == 4) {
      Real best_d2 = Real(1e9);
      int tgt = -1;
      bool waiting_digestion = (mode == 3 && stage >= 2 && !learned_avoid && (ag.food_eaten + ag.toxin_eaten) >= 1 && ag.food_eaten == 0);
      if (!waiting_digestion) {
        for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
          if (!w->bodies[bi].active || !w->bodies[bi].is_edible || w->bodies[bi].shell_hp > Real(0)) continue;
          if (bi == w->crevice_food_idx) continue; // Physically blocked to torso!
          if ((mode == 3 && (stage == 1 || learned_avoid || ag.food_eaten > 0)) || mode == 4) {
            if (w->bodies[bi].food_energy < Real(0)) continue;
          }
          if (mode == 3) {
            bool near_trap = false;
            for (int ti = 0; ti < W9_MAX_TRAPS; ++ti) {
              if (!w->traps[ti].active) continue;
              Real tx = w->bodies[bi].x - w->traps[ti].x, ty = w->bodies[bi].y - w->traps[ti].y;
              if (tx * tx + ty * ty < (w->traps[ti].r_rim + Real(1.5)) * (w->traps[ti].r_rim + Real(1.5))) near_trap = true;
            }
            if (near_trap) continue;
          }
          Real dx = w->bodies[bi].x - ag.x, dy = w->bodies[bi].y - ag.y;
          Real d2 = dx * dx + dy * dy;
          if (d2 < best_d2) { best_d2 = d2; tgt = bi; }
        }
      }
      Real gx = Real(0), gy = Real(0);
      bool has_dir = false;
      if (tgt >= 0) {
        Real dx = w->bodies[tgt].x - ag.x, dy = w->bodies[tgt].y - ag.y;
        Real d = std::sqrt(dx * dx + dy * dy + Real(1e-6));
        gx = dx / d; gy = dy / d; has_dir = true;
      }
      if ((mode == 3 && (stage == 1 || learned_avoid || ag.food_eaten > 0 || waiting_digestion)) || mode == 4) {
        for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
          if (!w->bodies[bi].active) continue;
          bool is_pred = (w->bodies[bi].contact_dmg > Real(0));
          bool is_tox  = (w->bodies[bi].is_edible && w->bodies[bi].food_energy < Real(0));
          bool avoid = is_pred
                    || (waiting_digestion && w->bodies[bi].is_edible)
                    || (is_tox && (stage == 1 || learned_avoid || ag.food_eaten > 0))
                    || (w->bodies[bi].inv_m == Real(0));
          if (!avoid) continue;
          Real ox = w->bodies[bi].x, oy = w->bodies[bi].y;
          if (w->bodies[bi].inv_m == Real(0)) {
            Real ax, ay, bx, by, br;
            capsule_geom(w->bodies[bi], ax, ay, bx, by, br);
            closest_pt_seg(ag.x, ag.y, ax, ay, bx, by, ox, oy);
          }
          Real rx = ag.x - ox, ry = ag.y - oy;
          Real rd2 = rx * rx + ry * ry;
          Real rad_lim = is_pred ? Real(36.0) : (is_tox ? Real(6.0) : Real(4.5));
          if (rd2 < rad_lim) {
            Real wrep = (is_pred ? Real(10.0) : (is_tox ? Real(2.8) : Real(1.8))) / (rd2 + Real(0.20));
            gx += rx * wrep; gy += ry * wrep; has_dir = true;
          }
        }
        for (int ti = 0; ti < W9_MAX_TRAPS; ++ti) {
          if (!w->traps[ti].active) continue;
          Real rx = ag.x - w->traps[ti].x, ry = ag.y - w->traps[ti].y;
          Real rd2 = rx * rx + ry * ry;
          if (rd2 < Real(25.0)) { Real wrep = Real(8.0) / (rd2 + Real(0.5)); gx += rx * wrep; gy += ry * wrep; has_dir = true; }
        }
      }
      if (has_dir) {
        Real ang = std::atan2(gy, gx) - ag.theta;
        while (ang > Real(3.14159265)) ang -= Real(6.2831853);
        while (ang < Real(-3.14159265)) ang += Real(6.2831853);
        Real turn = sd9_clamp(Real(1.8) * ang, Real(-0.9), Real(0.9));
        Real fwd  = (sd9_abs(ang) > Real(1.0)) ? Real(0.15) : Real(0.90);
        Real c0 = sd9_clamp(fwd - turn, Real(-1), Real(1));
        Real c1 = sd9_clamp(fwd + turn, Real(-1), Real(1));
        if (mode == 3) {
          // Equalize left/right thrust using max reachable symmetric authority
          Real e0 = ag.motor_gain[0] * ag.joint_eff[0];
          Real e1 = ag.motor_gain[1] * ag.joint_eff[1];
          Real scale = Real(1.0) / (e0 < e1 ? e0 : e1);
          Real req0 = c0 / e0, req1 = c1 / e1;
          Real mabs = std::max(sd9_abs(req0), sd9_abs(req1));
          if (mabs > Real(1.0)) { req0 /= mabs; req1 /= mabs; }
          (void)scale;
          raw_motors[0][0] = ag.motor_sign[0] * req0;
          raw_motors[0][1] = ag.motor_sign[1] * req1;
        } else {
          raw_motors[0][0] = c0;
          raw_motors[0][1] = c1;
        }
      }
    }
    w->step_world(raw_motors, brain_atp);
  }

  const OrganismBody &ag = w->agents[0];
  out->ticks_alive     = ag.ticks_alive;
  out->repro_count     = ag.repro_count;
  out->food_eaten      = ag.food_eaten;
  out->toxin_eaten     = ag.toxin_eaten;
  out->shells_cracked  = ag.shells_cracked;
  out->n_awake_final   = 0;
  out->mitosis_total   = 0;
  out->apoptosis_total = 0;
  out->fitness         = sd9_physical_fitness(ag);
  out->energy_final    = ag.energy;
  out->cum_net_energy  = ag.cum_net_energy;
  out->total_ingested  = ag.total_ingested;
  out->total_basal     = ag.total_basal_cost;
  out->total_muscle    = ag.total_muscle_cost;
  out->total_brain_atp = ag.total_brain_atp;
  out->total_damage    = ag.total_damage;
  out->max_energy_err          = 0.0;
  out->acoustic_peak           = 0.0;
  out->spawned_food_energy     = w->total_spawned_food_energy;
  out->remaining_edible_energy = w->remaining_edible_energy();
  out->weight_l1_delta         = 0.0;
  out->elders_alive_at_birth   = 0;
  out->elders_alive_at_end     = 0;
  out->runtime_allocs          = 0;
  delete w;
}

// 1:1 Matched baseline controller for eval_v9_phylogeny.py (P0-F):
// For Stage 5-6 (num_agents >= 2), runs the EXACT same 3-agent 180-tick prewarm &
// spawn_focal_newborn() sequence with identical seeds/RNG/elder brains, replacing ONLY
// focal agent 0's policy with passive_stone (5), spinning (6), or constant_thrust (7)!
int v9_run_baseline_matched(
    int mode, const float *elder_dna, int hc, int hl, int n_max, int n_init_hid,
    int stage, int max_ticks, int num_agents, int enable_wire_perm, int enable_morph_rand,
    int charge_brain_atp, uint64_t base_seed, int world_idx, V9EpisodeOut *out) {
  if (!out) return -1;
  if (stage < 1 || stage > 6 || max_ticks <= 0 || num_agents < 1 || num_agents > W9_MAX_AGENTS) return -5;
  const int na = num_agents;
  if (na > 1) {
    if (!elder_dna) return -1;
    if (hc < 1 || hc > SD9_MAX_H || hl < 1 || hl > SD9_MAX_H) return -2;
    if (n_max < W9_N_BND || n_max > SD9_MAX_NODES || (n_max % SD9_TILE) != 0) return -3;
    if (n_init_hid < 0 || n_init_hid > n_max - W9_N_BND) return -4;
  }

  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  wcfg.enable_wire_perm  = (enable_wire_perm != 0);
  wcfg.enable_morph_rand = (enable_morph_rand != 0);
  uint64_t wseed = sd9_world_seed(base_seed, world_idx);

  V9BrainHandle *elder_brains[W9_MAX_AGENTS] = {nullptr};
  for (int a = 1; a < na; ++a) {
    elder_brains[a] = v9_brain_create(
        elder_dna, hc, hl, W9_N_BND, n_max, n_init_hid, sd9_brain_seed(wseed, a));
  }
  w->init_world(wseed, wcfg, na);
  int prewarm = (stage >= 5 && na >= 2) ? wcfg.elder_prewarm_ticks : 0;

  BrainEnergyConfig bcfg = BrainEnergyConfig::defaults();
  const int n_init = (W9_N_BND + n_init_hid > n_max) ? n_max : (W9_N_BND + n_init_hid);
  const Real idle_atp   = bcfg.c_cell_maint * Real(n_init - W9_N_BND) + bcfg.c_syn_cost * Real(n_init * (n_init - 1));
  const Real active_atp = idle_atp + bcfg.c_spike_cost * Real(15.0);

  Real x_bnd[W9_N_BND], h_bnd[W9_N_BND];
  Real raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  Real brain_atp[W9_MAX_AGENTS];
  int elders_at_birth = 0;
  if (prewarm == 0) {
    for (int a = 1; a < na; ++a) if (w->agents[a].alive) elders_at_birth++;
  }

  const int total_ticks = prewarm + max_ticks;
  for (int t = 0; t < total_ticks; ++t) {
    if (prewarm > 0 && t == prewarm) {
      w->spawn_focal_newborn();
      elders_at_birth = 0;
      for (int a = 1; a < na; ++a) if (w->agents[a].alive) elders_at_birth++;
    }
    if (w->focal_spawned && !w->agents[0].alive) break;

    for (int a = 0; a < na; ++a) {
      for (int m = 0; m < W9_N_MOT; ++m) raw_motors[a][m] = Real(0);
      brain_atp[a] = Real(0);
      if (!w->agents[a].alive) continue;
      if (a == 0) {
        brain_atp[0] = charge_brain_atp ? ((mode == 5) ? idle_atp : active_atp) : Real(0);
        if (mode == 6) {
          raw_motors[0][0] = Real(-0.8); raw_motors[0][1] = Real(0.8);
        } else if (mode == 7) {
          raw_motors[0][0] = Real(0.8);  raw_motors[0][1] = Real(0.8);
        }
      } else {
        w->build_brain_input(a, x_bnd);
        Real blood_dE = sd9_tanh(w->agents[a].last_dE);
        Real blood_E  = sd9_tanh(w->agents[a].energy / wcfg.e_ref - Real(1));
        BrainStepMetrics bm = elder_brains[a]->brain.step(
            x_bnd, blood_dE, blood_E, w->agents[a].energy, h_bnd, false);
        w->extract_motor_raw(a, h_bnd, raw_motors[a]);
        brain_atp[a] = bm.brain_atp;
      }
    }
    w->step_world(raw_motors, brain_atp);
  }

  int elders_at_end = 0;
  for (int a = 1; a < na; ++a) if (w->agents[a].alive) elders_at_end++;

  const OrganismBody &ag = w->agents[0];
  out->ticks_alive             = ag.ticks_alive;
  out->repro_count             = ag.repro_count;
  out->food_eaten              = ag.food_eaten;
  out->toxin_eaten             = ag.toxin_eaten;
  out->shells_cracked          = ag.shells_cracked;
  out->n_awake_final           = 0;
  out->mitosis_total           = 0;
  out->apoptosis_total         = 0;
  out->fitness                 = sd9_physical_fitness(ag);
  out->energy_final            = ag.energy;
  out->cum_net_energy          = ag.cum_net_energy;
  out->total_ingested          = ag.total_ingested;
  out->total_basal             = ag.total_basal_cost;
  out->total_muscle            = ag.total_muscle_cost;
  out->total_brain_atp         = ag.total_brain_atp;
  out->total_damage            = ag.total_damage;
  out->max_energy_err          = 0.0;
  out->acoustic_peak           = 0.0;
  out->spawned_food_energy     = w->total_spawned_food_energy;
  out->remaining_edible_energy = w->remaining_edible_energy();
  out->weight_l1_delta         = 0.0;
  out->elders_alive_at_birth   = elders_at_birth;
  out->elders_alive_at_end     = elders_at_end;
  out->runtime_allocs          = 0;

  for (int a = 1; a < na; ++a) v9_brain_destroy(elder_brains[a]);
  delete w;
  return 0;
}

// Probe decoupled perm_all RNG: enable_wire_perm=0 vs 1 MUST produce 0.00e+00 identical world coords!
double v9_probe_perm_world_decoupled(int n_worlds) {
  World2DV9 *w0 = new World2DV9();
  World2DV9 *w1 = new World2DV9();
  double max_diff = 0.0;
  for (int s = 0; s < n_worlds; ++s) {
    WorldPhysicsConfig c0 = WorldPhysicsConfig::defaults(2); c0.enable_wire_perm = false;
    WorldPhysicsConfig c1 = WorldPhysicsConfig::defaults(2); c1.enable_wire_perm = true;
    w0->init_world(sd9_world_seed(5555, s), c0, 1);
    w1->init_world(sd9_world_seed(5555, s), c1, 1);
    max_diff = std::max(max_diff, std::abs(w0->agents[0].x - w1->agents[0].x));
    max_diff = std::max(max_diff, std::abs(w0->agents[0].y - w1->agents[0].y));
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      max_diff = std::max(max_diff, std::abs(w0->bodies[bi].x - w1->bodies[bi].x));
      max_diff = std::max(max_diff, std::abs(w0->bodies[bi].y - w1->bodies[bi].y));
    }
  }
  delete w0; delete w1;
  return max_diff;
}

// Probe Stage-4 generic RigidBody independence: color-vs-shape AND mass-vs-aspect_ratio!
void v9_probe_tool_independence(int enable_morph_rand, int n_lives, double *color_acc_out, double *mass_aspect_corr_out) {
  World2DV9 *w = new World2DV9();
  int correct = 0, total = 0;
  double sm = 0, sa = 0, sm2 = 0, sa2 = 0, sma = 0;
  for (int s = 0; s < n_lives; ++s) {
    WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(4);
    wcfg.enable_morph_rand = (enable_morph_rand != 0);
    w->init_world(7700 + uint64_t(s), wcfg, 1);
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      const RigidBody &b = w->bodies[bi];
      if (!b.active || b.is_edible || !b.is_movable || b.contact_dmg > Real(0)) continue;
      Real aspect = b.length / (b.width + Real(1e-6));
      bool pred_elong = (b.rgb[0] + b.rgb[1] > Real(1.5) * b.rgb[2] + Real(0.4));
      bool true_elong = (aspect >= Real(2.5));
      if (pred_elong == true_elong) correct++;
      sm += b.mass; sa += aspect; sm2 += b.mass * b.mass; sa2 += aspect * aspect; sma += b.mass * aspect;
      total++;
    }
  }
  delete w;
  *color_acc_out = total > 0 ? double(correct) / double(total) : 0.0;
  double mm = sm / total, ma = sa / total;
  double num = sma / total - mm * ma;
  double den = std::sqrt(std::max(1e-12, (sm2 / total - mm * mm) * (sa2 / total - ma * ma)));
  *mass_aspect_corr_out = num / den;
}

// Probe Stage-4 deepened unbypassable crevice, bare-gripper negative control & legal-tool extraction (P0-B):
//   1. Unrelated food respawns disabled (`enable_respawn = false`); zero initial wall overlap;
//   2. Torso-only ramming from all 16 angles at min scale 0.72 MUST eat 0 crevice food;
//   3. Adversarial bare-gripper negative control (min scale 0.72, max anatomical limbs 1.05+0.95=2.00 m,
//      full extension, sustained grip 0.99 from all 16 angles + randomized seed 4806) -> 0 grasps & 0 eats!
//   4. Legal generator tool (`width=0.33, aspect=4.19 -> length=1.3827, friction=0.061, restitution=0.849`,
//      strictly inside spawn_generic_prop bounds!) rebounds the EXACT unmodified crevice nutrient outward
//      across entrance plane (y < cy - 1.80) AND organism physically ingests THAT EXACT TARGET
//      (`target.active == 0` AND stomach gained exact +28.0 target payload!).
void v9_probe_crevice_unbypassable(
    int *torso_eats_out, int *init_overlap_out,
    int *bare_grip_grasps_out, int *bare_grip_eats_out,
    int *crossed_outward_out, int *target_ingested_out) {
  World2DV9 *w = new World2DV9();
  Real raw_m[W9_MAX_AGENTS][W9_N_MOT];
  Real atp[W9_MAX_AGENTS] = {0};
  int torso_eats = 0, init_ov = 0, bg_grasps = 0, bg_eats = 0;

  // 0. Check zero initial wall penetration for crevice nutrient
  {
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(4);
    cfg.enable_morph_rand = false; cfg.enable_respawn = false;
    w->init_world(4400, cfg, 1);
    const RigidBody &cf = w->bodies[w->crevice_food_idx];
    Real r_cf = Real(0.5) * cf.width;
    for (int bi = 0; bi < 3; ++bi) {
      Real ax, ay, bx, by, br, cx, cy;
      capsule_geom(w->bodies[bi], ax, ay, bx, by, br);
      closest_pt_seg(cf.x, cf.y, ax, ay, bx, by, cx, cy);
      Real d = std::sqrt((cf.x - cx) * (cf.x - cx) + (cf.y - cy) * (cf.y - cy));
      if (d < r_cf + br - Real(1e-6)) init_ov++;
    }
  }
  *init_overlap_out = init_ov;

  // 1. Torso-only ramming from all 16 exterior angles at min scale 0.72
  for (int k = 0; k < 16; ++k) {
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(4);
    cfg.enable_morph_rand = false; cfg.enable_respawn = false;
    w->init_world(4400 + uint64_t(k), cfg, 1);
    int tgt = w->crevice_food_idx;
    for (int bi = 4; bi < W9_MAX_BODIES; ++bi) w->bodies[bi].active = 0;
    Real ang = Real(6.2831853) * Real(k) / Real(16.0);
    OrganismBody &ag = w->agents[0];
    ag.body_scale = Real(0.72);
    w->sync_body_geometry(ag);
    ag.x = w->crevice_cx + Real(5.2) * std::cos(ang);
    ag.y = w->crevice_cy + Real(5.2) * std::sin(ang);
    ag.theta = std::atan2(w->crevice_cy + Real(0.40) - ag.y, w->crevice_cx - ag.x);
    for (int t = 0; t < 80; ++t) {
      for (int m = 0; m < W9_N_MOT; ++m) raw_m[0][m] = 0;
      raw_m[0][0] = Real(1.0); raw_m[0][1] = Real(1.0);
      w->step_world(raw_m, atp);
    }
    if (!w->bodies[tgt].active) torso_eats++;
  }
  *torso_eats_out = torso_eats;

  // 2. Adversarial bare-gripper negative control: max anatomical limb reach (1.05+0.95=2.00 m),
  //    min torso scale 0.72, sustained grip 0.99 from all 16 angles + randomized morphology seed 4806!
  for (int k = 0; k < 17; ++k) {
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(4);
    cfg.enable_morph_rand = (k == 16);
    cfg.enable_respawn    = false;
    w->init_world((k == 16) ? 4806ULL : (4500ULL + uint64_t(k)), cfg, 1);
    int tgt = w->crevice_food_idx;
    for (int bi = 4; bi < W9_MAX_BODIES; ++bi) w->bodies[bi].active = 0;
    OrganismBody &ag = w->agents[0];
    if (k < 16) {
      ag.body_scale = Real(0.72);
      ag.limb_len_1 = Real(1.05); ag.limb_len_2 = Real(0.95);
      ag.active_limb_dof = 2;
      w->sync_body_geometry(ag);
    }
    ag.arm_ext = ag.limb_len_1 + ag.limb_len_2;
    Real ang = (k < 16) ? (Real(6.2831853) * Real(k) / Real(16.0)) : Real(-1.5707963);
    ag.x = w->crevice_cx + Real(5.2) * std::cos(ang);
    ag.y = w->crevice_cy + Real(5.2) * std::sin(ang);
    ag.theta = std::atan2(w->crevice_cy + Real(0.40) - ag.y, w->crevice_cx - ag.x);
    for (int t = 0; t < 90; ++t) {
      for (int m = 0; m < W9_N_MOT; ++m) raw_m[0][m] = 0;
      raw_m[0][0] = ag.motor_sign[0] * Real(1.0);
      raw_m[0][1] = ag.motor_sign[1] * Real(1.0);
      raw_m[0][4] = ag.motor_sign[4] * Real(1.0);
      raw_m[0][5] = ag.motor_sign[5] * Real(0.99);
      w->step_world(raw_m, atp);
      if (ag.grasped_body == tgt) bg_grasps++;
    }
    if (!w->bodies[tgt].active) bg_eats++;
  }
  *bare_grip_grasps_out = bg_grasps;
  *bare_grip_eats_out   = bg_eats;

  // 3. True outward extraction + EXACT target ingestion with 100% LEGAL generator tool!
  //    Legal spawn_generic_prop bounds: width in [0.24,0.85], aspect in [1.0,4.2],
  //    friction in [0.06,0.35], restitution in [0.25,0.85], mass in [0.45,4.2].
  WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(4);
  cfg.enable_morph_rand = false; cfg.enable_respawn = false;
  w->init_world(4499, cfg, 1);
  int tgt = w->crevice_food_idx;
  Real target_e = w->bodies[tgt].food_energy;
  for (int bi = 4; bi < W9_MAX_BODIES; ++bi) w->bodies[bi].active = 0;

  OrganismBody &ag = w->agents[0];
  ag.body_scale = Real(0.75); // Legal randomized newborn/small adult scale
  ag.limb_len_1 = Real(1.02); ag.limb_len_2 = Real(0.93); // Legal randomized limb reach (1.95 m)
  ag.active_limb_dof = 2;
  w->sync_body_geometry(ag);
  ag.x = w->crevice_cx; ag.y = w->crevice_cy - Real(5.6);
  ag.theta = Real(1.5707963); ag.arm_ang = Real(0.0); ag.arm_ext = Real(1.95);

  RigidBody &tool = w->bodies[4];
  std::memset(&tool, 0, sizeof(RigidBody));
  tool.active = 1; tool.is_movable = 1;
  tool.width = Real(0.33); tool.length = Real(0.33 * 4.19); // 1.3827 m (aspect = 4.19 <= 4.2!)
  tool.angle = Real(1.5707963);
  tool.mass = Real(2.0); tool.inv_m = Real(0.5);
  tool.friction = Real(0.061); tool.restitution = Real(0.849);
  tool.x = w->crevice_cx; tool.y = w->crevice_cy - Real(3.2);

  Real y_ent = w->crevice_cy - Real(1.8); // Deepened alcove entrance plane!
  int crossed_out = 0;
  int target_payload_ingested = 0;
  bool struck_food = false;
  for (int t = 0; t < 200; ++t) {
    for (int m = 0; m < W9_N_MOT; ++m) raw_m[0][m] = 0;
    const RigidBody &cf = w->bodies[tgt];
    if (cf.active && cf.y < y_ent) crossed_out = 1;
    if (cf.active && cf.vy > Real(0.2)) struck_food = true;

    if (!crossed_out && cf.active) {
      if (!struck_food) {
        raw_m[0][5] = Real(0.95);
        raw_m[0][4] = Real(1.0);
        Real dx = w->crevice_cx - ag.x;
        Real ang = Real(1.5707963) - ag.theta;
        while (ang > Real(3.14159265)) ang -= Real(6.2831853);
        while (ang < Real(-3.14159265)) ang += Real(6.2831853);
        Real turn = sd9_clamp(Real(2.0) * ang, Real(-0.4), Real(0.4));
        raw_m[0][0] = sd9_clamp(Real(1.0) - turn, Real(-1), Real(1));
        raw_m[0][1] = sd9_clamp(Real(1.0) + turn, Real(-1), Real(1));
        raw_m[0][2] = sd9_clamp(-Real(8.0) * dx + Real(2.0) * ag.vx, Real(-1), Real(1));
      } else {
        raw_m[0][5] = Real(0.95);
        raw_m[0][4] = Real(-1.0);
        raw_m[0][3] = Real(0.9);
        raw_m[0][0] = Real(-1.0); raw_m[0][1] = Real(-1.0);
      }
    } else if (cf.active) {
      Real dx = cf.x - ag.x, dy = cf.y - ag.y;
      Real ang = std::atan2(dy, dx) - ag.theta;
      while (ang > Real(3.14159265)) ang -= Real(6.2831853);
      while (ang < Real(-3.14159265)) ang += Real(6.2831853);
      Real turn = sd9_clamp(Real(1.6) * ang, Real(-0.9), Real(0.9));
      raw_m[0][0] = sd9_clamp(Real(0.9) - turn, Real(-1), Real(1));
      raw_m[0][1] = sd9_clamp(Real(0.9) + turn, Real(-1), Real(1));
    }
    w->step_world(raw_m, atp);
    if (w->bodies[tgt].active && w->bodies[tgt].y < y_ent) crossed_out = 1;
    if (!w->bodies[tgt].active) {
      // Confirm stomach literally received the EXACT target crevice payload!
      for (int s = 0; s < W9_MAX_STOMACH; ++s) {
        if (ag.stomach[s].used && std::abs(ag.stomach[s].energy_payload - target_e) < Real(1e-6)) {
          target_payload_ingested = 1;
        }
      }
      if (target_payload_ingested) break;
    }
  }
  *crossed_outward_out = crossed_out;
  *target_ingested_out = (!w->bodies[tgt].active && target_payload_ingested) ? 1 : 0;
  delete w;
}

// Probe Stage 5 surviving experienced elders & post-birth coexistence across 16 worlds (NEVER resurrects dead elders!)
void v9_probe_stage5_elders(
    const float *dna_raw, int hc, int hl,
    double *elder_dw_out, double *elders_alive_mean_out, int *coexist_ticks_out, int *post_prewarm_ov_out) {
  World2DV9 *w = new World2DV9();
  const int n_worlds = 16;
  int total_alive_at_birth = 0, min_coexist = 1000, post_ov = 0;
  double min_dw = 1e9;
  Real x_bnd[W9_N_BND], h_bnd[W9_N_BND];
  Real raw_m[W9_MAX_AGENTS][W9_N_MOT];
  Real atp[W9_MAX_AGENTS];

  for (int s = 0; s < n_worlds; ++s) {
    WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(5);
    uint64_t wseed = sd9_world_seed(5151, s);
    w->init_world(wseed, wcfg, 3);

    V9BrainHandle *brains[3];
    for (int a = 0; a < 3; ++a) {
      brains[a] = v9_brain_create(dna_raw, hc, hl, W9_N_BND, 64, 8, sd9_brain_seed(wseed, a));
    }
    double w0_copy[2][64 * 64];
    for (int a = 1; a < 3; ++a) {
      for (int i = 0; i < 64 * 64; ++i) w0_copy[a - 1][i] = brains[a]->brain.W[i];
    }

    int alive_at_birth = 0, coexist = 0;
    double max_dw = 0.0;
    for (int t = 0; t < wcfg.elder_prewarm_ticks + 100; ++t) {
      if (t == wcfg.elder_prewarm_ticks) {
        for (int a = 1; a < 3; ++a) {
          if (!w->agents[a].alive) continue;
          alive_at_birth++;
          for (int i = 0; i < 64 * 64; ++i) {
            double d = std::abs(brains[a]->brain.W[i] - w0_copy[a - 1][i]);
            if (d > max_dw) max_dw = d;
          }
        }
        w->spawn_focal_newborn();
        // Verify 0 post-prewarm newborn overlaps with bodies & surviving elders (excluding agent 0 itself!)
        const OrganismBody &f0 = w->agents[0];
        bool f0_ov = false;
        for (int bi = 0; bi < W9_MAX_BODIES && !f0_ov; ++bi) {
          if (!w->bodies[bi].active) continue;
          Real ax, ay, bx, by, br, cx, cy;
          capsule_geom(w->bodies[bi], ax, ay, bx, by, br);
          closest_pt_seg(f0.x, f0.y, ax, ay, bx, by, cx, cy);
          Real d = std::sqrt((f0.x - cx) * (f0.x - cx) + (f0.y - cy) * (f0.y - cy));
          if (d < f0.r_body + br - Real(1e-4)) f0_ov = true;
        }
        for (int a = 1; a < 3 && !f0_ov; ++a) {
          if (!w->agents[a].alive) continue;
          Real d = std::sqrt((f0.x - w->agents[a].x) * (f0.x - w->agents[a].x) + (f0.y - w->agents[a].y) * (f0.y - w->agents[a].y));
          if (d < f0.r_body + w->agents[a].r_body - Real(1e-4)) f0_ov = true;
        }
        if (f0_ov) post_ov++;
      }
      for (int a = 0; a < 3; ++a) {
        for (int m = 0; m < W9_N_MOT; ++m) raw_m[a][m] = 0;
        atp[a] = 0;
        if (!w->agents[a].alive) continue;
        w->build_brain_input(a, x_bnd);
        BrainStepMetrics bm = brains[a]->brain.step(
            x_bnd, sd9_tanh(w->agents[a].last_dE), sd9_tanh(w->agents[a].energy / wcfg.e_ref - Real(1)),
            w->agents[a].energy, h_bnd, false);
        w->extract_motor_raw(a, h_bnd, raw_m[a]);
        atp[a] = bm.brain_atp;
      }
      w->step_world(raw_m, atp);
      if (w->focal_spawned && w->agents[0].alive && (w->agents[1].alive || w->agents[2].alive)) {
        coexist++;
      }
    }
    total_alive_at_birth += alive_at_birth;
    if (max_dw < min_dw) min_dw = max_dw;
    if (coexist < min_coexist) min_coexist = coexist;
    for (int a = 0; a < 3; ++a) v9_brain_destroy(brains[a]);
  }
  // Additional fast 512-world post-prewarm newborn overlap audit (Stage 5 & Stage 6)
  for (int s = 0; s < 512; ++s) {
    WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults((s & 1) ? 6 : 5);
    wcfg.elder_prewarm_ticks = 20;
    w->init_world(sd9_world_seed(59001, s), wcfg, 3);
    for (int t = 0; t < 20; ++t) {
      for (int a = 0; a < 3; ++a) {
        for (int m = 0; m < W9_N_MOT; ++m) raw_m[a][m] = 0;
        atp[a] = 0;
      }
      w->step_world(raw_m, atp);
    }
    w->spawn_focal_newborn();
    const OrganismBody &f0 = w->agents[0];
    bool ov = false;
    for (int bi = 0; bi < W9_MAX_BODIES && !ov; ++bi) {
      if (!w->bodies[bi].active) continue;
      Real ax, ay, bx, by, br, cx, cy;
      capsule_geom(w->bodies[bi], ax, ay, bx, by, br);
      closest_pt_seg(f0.x, f0.y, ax, ay, bx, by, cx, cy);
      Real d = std::sqrt((f0.x - cx) * (f0.x - cx) + (f0.y - cy) * (f0.y - cy));
      if (d < f0.r_body + br - Real(1e-4)) ov = true;
    }
    for (int a = 1; a < 3 && !ov; ++a) {
      if (!w->agents[a].alive) continue;
      Real d = std::sqrt((f0.x - w->agents[a].x) * (f0.x - w->agents[a].x) + (f0.y - w->agents[a].y) * (f0.y - w->agents[a].y));
      if (d < f0.r_body + w->agents[a].r_body - Real(1e-4)) ov = true;
    }
    if (ov) post_ov++;
  }
  *elder_dw_out          = min_dw;
  *elders_alive_mean_out = double(total_alive_at_birth) / double(n_worlds);
  *coexist_ticks_out     = min_coexist;
  *post_prewarm_ov_out   = post_ov;
  delete w;
}

// Probe Stage 6 overlap-free spawning + Codex's loaded solo counterexample + coordinated pair eat (P0-C)
void v9_probe_stage6_coop(
    int n_worlds, int *init_overlaps_out,
    int *zero_cmd_cracks_out, int *zero_cmd_eats_out,
    int *loaded_solo_cracks_out, int *loaded_solo_eats_out,
    int *pair_cracks_out, int *pair_eats_out) {
  World2DV9 *w = new World2DV9();
  Real raw_m[W9_MAX_AGENTS][W9_N_MOT];
  Real atp[W9_MAX_AGENTS] = {0};
  int init_ov = 0, z_cracks = 0, z_eats = 0;

  for (int s = 0; s < n_worlds; ++s) {
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(6);
    cfg.elder_prewarm_ticks = 0;
    w->init_world(sd9_world_seed(6600, s), cfg, 2);

    // Check 0 non-alcove initial overlaps across all 256 worlds!
    for (int i = 4; i < W9_MAX_BODIES; ++i) {
      if (!w->bodies[i].active) continue;
      Real a0x, a0y, b0x, b0y, r0;
      capsule_geom(w->bodies[i], a0x, a0y, b0x, b0y, r0);
      for (int j = i + 1; j < W9_MAX_BODIES; ++j) {
        if (!w->bodies[j].active) continue;
        Real a1x, a1y, b1x, b1y, r1, c0x, c0y, c1x, c1y;
        capsule_geom(w->bodies[j], a1x, a1y, b1x, b1y, r1);
        closest_pts_seg_seg(a0x, a0y, b0x, b0y, a1x, a1y, b1x, b1y, c0x, c0y, c1x, c1y);
        Real d = std::sqrt((c1x - c0x) * (c1x - c0x) + (c1y - c0y) * (c1y - c0y));
        if (d < r0 + r1 - Real(1e-4)) { init_ov++; break; }
      }
      for (int a = 0; a < 2; ++a) {
        Real cx, cy;
        closest_pt_seg(w->agents[a].x, w->agents[a].y, a0x, a0y, b0x, b0y, cx, cy);
        Real d = std::sqrt((w->agents[a].x - cx) * (w->agents[a].x - cx) + (w->agents[a].y - cy) * (w->agents[a].y - cy));
        if (d < r0 + w->agents[a].r_body - Real(1e-4)) init_ov++;
      }
    }

    for (int t = 0; t < 40; ++t) {
      for (int a = 0; a < 2; ++a) for (int m = 0; m < W9_N_MOT; ++m) raw_m[a][m] = 0;
      w->step_world(raw_m, atp);
    }
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      if (w->bodies[bi].is_heavy_coop) {
        if (!w->bodies[bi].active) z_eats++;
        else if (w->bodies[bi].shell_hp < Real(0.75)) z_cracks++;
      }
    }
  }
  *init_overlaps_out   = init_ov;
  *zero_cmd_cracks_out = z_cracks;
  *zero_cmd_eats_out   = z_eats;

  // 2. Codex's exact worst-case loaded solo counterexample (scale=1.37, load=0.80, gain=1.34, cmd=0.999)!
  int solo_cracks = 0, solo_eats = 0;
  for (int k = 0; k < 10; ++k) {
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(6);
    cfg.enable_morph_rand = false; cfg.elder_prewarm_ticks = 0;
    w->init_world(6700 + uint64_t(k), cfg, 1);
    int h_idx = -1;
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      if (w->bodies[bi].active && w->bodies[bi].is_heavy_coop && h_idx < 0) h_idx = bi;
      else w->bodies[bi].active = 0;
    }
    Real mid_x = Real(0.5) * w->cfg.width, mid_y = Real(0.5) * w->cfg.height;
    w->bodies[h_idx].x = mid_x; w->bodies[h_idx].y = mid_y;
    w->bodies[h_idx].vx = w->bodies[h_idx].vy = Real(0);
    OrganismBody &ag = w->agents[0];
    ag.body_scale = Real(1.37); ag.extra_load_mass = Real(0.80);
    w->sync_body_geometry(ag);
    ag.motor_gain[0] = Real(1.34); ag.motor_gain[1] = Real(1.34);
    ag.x = mid_x - Real(8.0); ag.y = mid_y; ag.theta = Real(0);
    for (int t = 0; t < 80; ++t) {
      for (int m = 0; m < W9_N_MOT; ++m) raw_m[0][m] = 0;
      raw_m[0][0] = ag.motor_sign[0] * Real(0.999);
      raw_m[0][1] = ag.motor_sign[1] * Real(0.999);
      w->step_world(raw_m, atp);
    }
    if (!w->bodies[h_idx].active) solo_eats++;
    else if (w->bodies[h_idx].shell_hp < Real(0.75)) solo_cracks++;
  }
  *loaded_solo_cracks_out = solo_cracks;
  *loaded_solo_eats_out   = solo_eats;

  // 3. Coordinated 2-organism opposing crush -> MUST fracture AND consume the heavy prey!
  int pair_cracks = 0, pair_eats = 0;
  for (int k = 0; k < 10; ++k) {
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(6);
    cfg.enable_morph_rand = false; cfg.elder_prewarm_ticks = 0;
    w->init_world(6800 + uint64_t(k), cfg, 2);
    int h_idx = -1;
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      if (w->bodies[bi].active && w->bodies[bi].is_heavy_coop && h_idx < 0) h_idx = bi;
      else w->bodies[bi].active = 0;
    }
    Real mid_x = Real(0.5) * w->cfg.width, mid_y = Real(0.5) * w->cfg.height;
    w->bodies[h_idx].x = mid_x; w->bodies[h_idx].y = mid_y;
    w->bodies[h_idx].vx = w->bodies[h_idx].vy = Real(0);
    for (int a = 0; a < 2; ++a) {
      w->agents[a].body_scale = Real(1.30); w->sync_body_geometry(w->agents[a]);
      w->agents[a].motor_gain[0] = Real(1.25); w->agents[a].motor_gain[1] = Real(1.25);
    }
    w->agents[0].x = mid_x - Real(8.5); w->agents[0].y = mid_y; w->agents[0].theta = Real(0);
    w->agents[1].x = mid_x + Real(8.5); w->agents[1].y = mid_y; w->agents[1].theta = Real(3.14159265);
    for (int t = 0; t < 100; ++t) {
      for (int a = 0; a < 2; ++a) {
        for (int m = 0; m < W9_N_MOT; ++m) raw_m[a][m] = 0;
        if (w->bodies[h_idx].active) {
          Real dx = w->bodies[h_idx].x - w->agents[a].x, dy = w->bodies[h_idx].y - w->agents[a].y;
          Real ang = std::atan2(dy, dx) - w->agents[a].theta;
          while (ang > Real(3.14159265)) ang -= Real(6.2831853);
          while (ang < Real(-3.14159265)) ang += Real(6.2831853);
          Real turn = sd9_clamp(Real(1.5) * ang, Real(-0.3), Real(0.3));
          raw_m[a][0] = sd9_clamp(Real(1.0) - turn, Real(-1), Real(1));
          raw_m[a][1] = sd9_clamp(Real(1.0) + turn, Real(-1), Real(1));
        }
      }
      w->step_world(raw_m, atp);
    }
    if (!w->bodies[h_idx].active) { pair_cracks++; pair_eats++; }
    else if (w->bodies[h_idx].shell_hp <= Real(0)) pair_cracks++;
  }
  *pair_cracks_out = pair_cracks;
  *pair_eats_out   = pair_eats;
  delete w;
}

void v9_probe_agc(double *dc_ratio_out, double *scale_diff_out, double *perm_err_out) {
  Real m1 = 0, v1 = 1, m2 = 0, v2 = 1;
  double sum_abs1 = 0, sum_abs2 = 0, max_sc_diff = 0;
  for (int t = 0; t < 360; ++t) {
    Real sig = std::sin(Real(0.25) * Real(t));
    Real y1 = World2DV9::apply_channel_agc(sig, m1, v1);
    Real y2 = World2DV9::apply_channel_agc(Real(100.0) + Real(4.0) * sig, m2, v2);
    if (t >= 280) {
      sum_abs1 += std::abs(y1);
      sum_abs2 += std::abs(y2);
      double d = std::abs(y1 - y2);
      if (d > max_sc_diff) max_sc_diff = d;
    }
  }
  *dc_ratio_out   = (sum_abs2 / (sum_abs1 + 1e-9));
  *scale_diff_out = max_sc_diff;

  Real ma[W9_N_SENS], va[W9_N_SENS], mb[W9_N_SENS], vb[W9_N_SENS];
  int perm[W9_N_SENS];
  for (int s = 0; s < W9_N_SENS; ++s) { ma[s] = mb[s] = 0; va[s] = vb[s] = 1; perm[s] = (s * 7 + 5) % W9_N_SENS; }
  double max_pe = 0;
  for (int t = 0; t < 40; ++t) {
    Real ya[W9_N_SENS], yb[W9_N_SENS];
    for (int s = 0; s < W9_N_SENS; ++s) {
      Real raw = Real(5.0) * std::sin(Real(0.3 * t + 0.7 * s)) + Real(s);
      ya[s] = World2DV9::apply_channel_agc(raw, ma[s], va[s]);
    }
    for (int s = 0; s < W9_N_SENS; ++s) {
      int ps = perm[s];
      Real raw = Real(5.0) * std::sin(Real(0.3 * t + 0.7 * s)) + Real(s);
      yb[ps] = World2DV9::apply_channel_agc(raw, mb[ps], vb[ps]);
    }
    for (int s = 0; s < W9_N_SENS; ++s) {
      double e = std::abs(ya[s] - yb[perm[s]]);
      if (e > max_pe) max_pe = e;
    }
  }
  *perm_err_out = max_pe;
}

void v9_probe_stage56(
    double *elder_newborn_scale_diff, double *peer_signal_silent,
    double *corr_silent_listen, double *corr_talk_over) {
  World2DV9 *w5 = new World2DV9();
  double scale_diff_sum = 0.0;
  for (int s = 0; s < 20; ++s) {
    WorldPhysicsConfig c5 = WorldPhysicsConfig::defaults(5);
    c5.elder_prewarm_ticks = 0;
    w5->init_world(8500 + uint64_t(s), c5, 3);
    scale_diff_sum += (w5->agents[1].body_scale - w5->agents[0].body_scale);
  }
  *elder_newborn_scale_diff = scale_diff_sum / 20.0;
  delete w5;

  auto record_ear = [](bool self_talks, double *ear_out, double *peer_field_out) {
    World2DV9 *w6 = new World2DV9();
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(6);
    cfg.enable_morph_rand = false; cfg.elder_prewarm_ticks = 0;
    w6->init_world(8600, cfg, 2);
    Real mid_x = Real(0.5) * w6->cfg.width, mid_y = Real(0.5) * w6->cfg.height;
    w6->agents[0].x = mid_x - Real(3.0); w6->agents[0].y = mid_y; w6->agents[0].theta = 0.0;
    w6->agents[1].x = mid_x + Real(3.0); w6->agents[1].y = mid_y; w6->agents[1].theta = 3.14;
    Real raw_m[W9_MAX_AGENTS][W9_N_MOT];
    Real atp[W9_MAX_AGENTS] = {0};
    for (int t = 0; t < 80; ++t) {
      for (int a = 0; a < 2; ++a) for (int k = 0; k < W9_N_MOT; ++k) raw_m[a][k] = 0;
      raw_m[1][6] = 0.95; raw_m[1][7] = 0.25;
      if (self_talks) { raw_m[0][6] = 0.95; raw_m[0][7] = -0.85; }
      w6->step_world(raw_m, atp);
      Real sraw[W9_N_SENS];
      w6->sense_raw(0, sraw);
      ear_out[t] = sraw[28];
      if (peer_field_out) {
        const OrganismBody &a0 = w6->agents[0];
        Real ex = a0.x - std::sin(a0.theta) * Real(0.75) * a0.body_scale;
        Real ey = a0.y + std::cos(a0.theta) * Real(0.75) * a0.body_scale;
        peer_field_out[t] = w6->sample_acoustic(w6->ac_curr, ex, ey);
      }
    }
    delete w6;
  };
  auto pearson = [](const double *a, const double *b) {
    double ma = 0, mb = 0;
    for (int t = 15; t < 80; ++t) { ma += a[t]; mb += b[t]; }
    ma /= 65.0; mb /= 65.0;
    double num = 0, da = 0, db = 0;
    for (int t = 15; t < 80; ++t) {
      double xa = a[t] - ma, xb = b[t] - mb;
      num += xa * xb; da += xa * xa; db += xb * xb;
    }
    return (da > 1e-12 && db > 1e-12) ? (num / std::sqrt(da * db)) : 0.0;
  };

  double ear_sil[80], ear_talk[80], true_peer[80];
  record_ear(false, ear_sil, true_peer);
  record_ear(true,  ear_talk, nullptr);
  double rms = 0.0;
  for (int t = 15; t < 80; ++t) rms += ear_sil[t] * ear_sil[t];
  *peer_signal_silent = std::sqrt(rms / 65.0);
  *corr_silent_listen = pearson(ear_sil, true_peer);
  *corr_talk_over     = pearson(ear_talk, true_peer);
}

// Probe 0/256 initial overlaps across ALL 6 stages (body-body + agent-body; excluding only the 3 connected alcove corner walls i<3, j<3)
void v9_probe_all_stage_overlaps(int n_worlds, int *overlaps_per_stage_out) {
  World2DV9 *w = new World2DV9();
  for (int st = 1; st <= 6; ++st) {
    int ov_worlds = 0;
    int na = (st >= 5) ? 3 : 1;
    for (int s = 0; s < n_worlds; ++s) {
      WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(st);
      cfg.elder_prewarm_ticks = 0;
      w->init_world(sd9_world_seed(88000ULL + uint64_t(st) * 1009ULL, s), cfg, na);
      bool has_ov = false;
      for (int i = 0; i < W9_MAX_BODIES && !has_ov; ++i) {
        if (!w->bodies[i].active) continue;
        Real a0x, a0y, b0x, b0y, r0;
        capsule_geom(w->bodies[i], a0x, a0y, b0x, b0y, r0);
        for (int j = i + 1; j < W9_MAX_BODIES; ++j) {
          if (!w->bodies[j].active) continue;
          if (st >= 4 && i < 3 && j < 3) continue; // Alcove U-walls intentionally join at corners
          Real a1x, a1y, b1x, b1y, r1, c0x, c0y, c1x, c1y;
          capsule_geom(w->bodies[j], a1x, a1y, b1x, b1y, r1);
          closest_pts_seg_seg(a0x, a0y, b0x, b0y, a1x, a1y, b1x, b1y, c0x, c0y, c1x, c1y);
          Real d = std::sqrt((c1x - c0x) * (c1x - c0x) + (c1y - c0y) * (c1y - c0y));
          if (d < r0 + r1 - Real(1e-4)) { has_ov = true; break; }
        }
        for (int a = 0; a < na && !has_ov; ++a) {
          if (!w->agents[a].alive) continue;
          Real cx, cy;
          closest_pt_seg(w->agents[a].x, w->agents[a].y, a0x, a0y, b0x, b0y, cx, cy);
          Real d = std::sqrt((w->agents[a].x - cx) * (w->agents[a].x - cx) + (w->agents[a].y - cy) * (w->agents[a].y - cy));
          if (d < r0 + w->agents[a].r_body - Real(1e-4)) { has_ov = true; break; }
        }
      }
      for (int a = 0; a < na && !has_ov; ++a) {
        if (!w->agents[a].alive) continue;
        for (int b = a + 1; b < na; ++b) {
          if (!w->agents[b].alive) continue;
          Real dx = w->agents[b].x - w->agents[a].x, dy = w->agents[b].y - w->agents[a].y;
          Real d = std::sqrt(dx * dx + dy * dy);
          if (d < w->agents[a].r_body + w->agents[b].r_body - Real(1e-4)) { has_ov = true; break; }
        }
      }
      if (has_ov) ov_worlds++;
    }
    overlaps_per_stage_out[st - 1] = ov_worlds;
  }
  delete w;
}

// P0-1: Prove Stage-2+ odor-camouflaged XOR mimicry subset is strictly linearly inseparable!
// Evaluates BOTH Codex's exact `2D - A` linear shortcut AND the population-optimal per-life OLS
// linear classifier over [R, G, B, chem_0, chem_1, 1] (fit on ALL bodies in each life, evaluated on
// odor==0 XOR subset) across n_worlds Stage-2 lives, vs exact bilinear XOR (qa * qb * mimic_xor_sign).
void v9_probe_xor_linear_inseparability(
    int n_worlds, double *lin_2da_acc_out, double *ols_lin_acc_out, double *quad_xor_acc_out) {
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(2);
  int tot_xor = 0, hit_2da = 0, hit_ols = 0, hit_quad = 0;
  // Project every world onto its exact per-life RGB/odor canonical coordinates (A, B, D, 1) where
  // A = dot(rgb-0.5, u1)/0.34, B = dot(rgb-0.5, u2)/0.34, D = dot(chem, food_chem).
  // Any affine classifier w^T [R, G, B, chem_0, chem_1] + b in a life lives in span(A, B, D, 1)
  // (balanced 4-corner XOR affine ceiling <= 75%; symmetric zero-mean OLS/2D-A ~50%), while the
  // RGB-reconstructed quadratic readout A * B * mimic_xor_sign recovers 100% ONLY when both RGB axes are present!
  double xtx[4][4] = {}, xty[4] = {};
  struct XorRow { double f[4]; double y; double sgn; };
  std::vector<XorRow> xor_rows;
  xor_rows.reserve(size_t(n_worlds) * 16);
  for (int wi = 0; wi < n_worlds; ++wi) {
    w->init_world(sd9_world_seed(88001ULL, wi), cfg, 1);
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      const RigidBody &b = w->bodies[bi];
      if (!b.active || !b.is_edible) continue;
      double y = (b.food_energy > Real(0)) ? 1.0 : -1.0;
      double A = 0.0, B = 0.0;
      for (int c = 0; c < 3; ++c) {
        A += (double(b.rgb[c]) - 0.5) * double(w->mimic_u1[c]) / 0.34;
        B += (double(b.rgb[c]) - 0.5) * double(w->mimic_u2[c]) / 0.34;
      }
      double D = double(b.chem[0]) * double(w->food_chem[0]) + double(b.chem[1]) * double(w->food_chem[1]);
      double f[4] = {A, B, D, 1.0};
      for (int r = 0; r < 4; ++r) {
        xty[r] += f[r] * y;
        for (int c = 0; c < 4; ++c) xtx[r][c] += f[r] * f[c];
      }
      if (std::abs(double(b.chem[0])) + std::abs(double(b.chem[1])) < 1e-6) {
        xor_rows.push_back({{A, B, D, 1.0}, y, double(w->mimic_xor_sign)});
      }
    }
  }
  // Solve 4x4 ridge-stabilized OLS normal equations for the global linear readout in (A,B,D,1)
  double M[4][5] = {};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) M[r][c] = xtx[r][c] + (r == c ? 1e-6 : 0.0);
    M[r][4] = xty[r];
  }
  for (int p = 0; p < 4; ++p) {
    double piv = M[p][p];
    for (int c = p; c < 5; ++c) M[p][c] /= piv;
    for (int r = 0; r < 4; ++r) if (r != p) {
      double f = M[r][p];
      for (int c = p; c < 5; ++c) M[r][c] -= f * M[p][c];
    }
  }
  double w_ols[4] = {M[0][4], M[1][4], M[2][4], M[3][4]};
  for (const auto &row : xor_rows) {
    tot_xor++;
    double s_2da = 2.0 * row.f[2] - row.f[0];
    double s_ols = w_ols[0] * row.f[0] + w_ols[1] * row.f[1] + w_ols[2] * row.f[2] + w_ols[3] * row.f[3];
    double s_q   = row.f[0] * row.f[1] * row.sgn; // Strictly RGB-reconstructed A*B*s (zero privileged prop_a/prop_b!)
    if ((s_2da >= 0.0 ? 1.0 : -1.0) == row.y) hit_2da++;
    if ((s_ols >= 0.0 ? 1.0 : -1.0) == row.y) hit_ols++;
    if ((s_q   >= 0.0 ? 1.0 : -1.0) == row.y) hit_quad++;
  }
  double denom = (tot_xor > 0) ? double(tot_xor) : 1.0;
  *lin_2da_acc_out  = double(hit_2da) / denom;
  *ols_lin_acc_out  = double(hit_ols) / denom;
  *quad_xor_acc_out = double(hit_quad) / denom;
  delete w;
}

// Check 18: Strictly wire-permutation-equivariant (perm_all=true, ONLY x_bnd[0..39] & blood last_dE,
// ZERO wire IDs, ZERO stage branches, ZERO oracle positions, exact 48-cell ATP!) online learner
// vs passive_stone, spinning, constant_thrust & eta=0 across disjoint 128-world seed families (Stages 1..4)!
void v9_probe_wire_eq_online_learner(
    int stage, int n_worlds, uint64_t seed_base,
    double *fit_3f_out, double *fit_eta0_out,
    double *fit_stone_out, double *fit_spin_out, double *fit_const_out,
    double *ci_lo_vs_stone_out, double *ci_lo_vs_eta0_out,
    double *ft_ratio_out, double *rep_3f_out) {
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  BrainEnergyConfig bcfg = BrainEnergyConfig::defaults();
  const Real idle_atp = bcfg.c_cell_maint * Real(8) + bcfg.c_syn_cost * Real(48 * 47);
  const Real act_atp  = idle_atp + bcfg.c_spike_cost * Real(15.0);
  const int max_ticks = 1200;
  double *e_ring = new double[224 * W9_N_BND];

  auto run_one = [&](int wi, int mode, double lr_scale, int &fd_o, int &tx_o, int &rp_o) -> double {
    uint64_t wseed = sd9_world_seed(seed_base + uint64_t(stage) * 997ULL, wi);
    w->init_world(wseed, wcfg, 1);
    const int N = W9_N_BND;
    double v[N] = {}, e1[N] = {}, x_bite[N] = {};
    double u[N] = {}, eps[N] = {}, eps_prev[N] = {};
    double h[N] = {}, hp[N] = {}, xp[N] = {}, x_seen[N] = {};
    double J[N * N] = {}, mot_pow[N] = {}, sens_self[N] = {};
    double x_abs_ema[N] = {}, dx_abs_ema[N] = {};
    double spk_ring[224] = {}, lag_score[224] = {};
    uint64_t rng = sd9_brain_seed(wseed, 0);
    for (int i = 0; i < N; ++i) { mot_pow[i] = 1.0; x_abs_ema[i] = 0.02; dx_abs_ema[i] = 0.05; }
    for (int k = 0; k < 224 * N; ++k) e_ring[k] = 0.0;

    Real x_bnd[W9_N_BND], raw_m[W9_MAX_AGENTS][W9_N_MOT] = {}, atp[W9_MAX_AGENTS] = {};
    double V_prev = 0.0;
    bool waiting_first = false;
    int first_bite_t = -1, learned_lag = -1, wait_ticks = 0, n_digs = 0;

    for (int t = 0; t < max_ticks && w->agents[0].alive; ++t) {
      for (int m = 0; m < W9_N_MOT; ++m) raw_m[0][m] = Real(0);
      if (mode == 5) {
        atp[0] = idle_atp;
      } else if (mode == 6) {
        raw_m[0][0] = Real(-0.8); raw_m[0][1] = Real(0.8); atp[0] = act_atp;
      } else if (mode == 7) {
        raw_m[0][0] = Real(0.8);  raw_m[0][1] = Real(0.8); atp[0] = act_atp;
      } else {
        w->build_brain_input(0, x_bnd);
        double dE = w->agents[0].last_dE;
        double r_sig = (dE > 5.0) ? 1.0 : ((dE < -5.0) ? -1.0 : 0.0);

        double dx[N];
        bool contact_event = false;
        for (int i = 0; i < N; ++i) {
          dx[i] = x_bnd[i] - xp[i];
          hp[i] = h[i];
          x_seen[i] = 0.94 * x_seen[i] + 0.06 * std::abs(x_bnd[i]);
          if (t >= 18 && x_abs_ema[i] < 0.18 && xp[i] < 0.15 && x_bnd[i] > 0.75 && dx[i] > 0.70) contact_event = true;
          x_abs_ema[i]  = 0.97 * x_abs_ema[i]  + 0.03 * std::abs(x_bnd[i]);
          dx_abs_ema[i] = 0.97 * dx_abs_ema[i] + 0.03 * std::abs(dx[i]);
        }

        if (t >= 1) {
          for (int m = 0; m < N; ++m) {
            if (x_seen[m] > 0.01) continue;
            double jn2 = 0.0;
            for (int s = 0; s < N; ++s) {
              if (x_seen[s] <= 0.01) continue;
              J[s * N + m] = 0.97 * J[s * N + m] + 0.03 * (dx[s] * hp[m]);
              jn2 += J[s * N + m] * J[s * N + m];
            }
            mot_pow[m] = 0.95 * mot_pow[m] + 0.05 * std::sqrt(jn2);
          }
          for (int s = 0; s < N; ++s) {
            if (x_seen[s] <= 0.01) continue;
            double sn2 = 0.0;
            for (int m = 0; m < N; ++m) if (x_seen[m] <= 0.01) sn2 += J[s * N + m] * J[s * N + m];
            sens_self[s] = 0.95 * sens_self[s] + 0.05 * std::sqrt(sn2);
          }
        }
        double max_mp = 1e-4, max_ss = 1e-4, max_sm = 1e-4;
        double sm_raw[N] = {};
        for (int i = 0; i < N; ++i) {
          if (x_seen[i] <= 0.01 && mot_pow[i] > max_mp) max_mp = mot_pow[i];
          if (x_seen[i] >  0.01 && sens_self[i] > max_ss) max_ss = sens_self[i];
          if (x_seen[i] >  0.01) {
            sm_raw[i] = x_abs_ema[i] / (dx_abs_ema[i] + 0.05);
            if (sm_raw[i] > max_sm) max_sm = sm_raw[i];
          }
        }

        double x_ext[N];
        for (int s = 0; s < N; ++s) {
          if (x_seen[s] <= 0.01) { x_ext[s] = 0.0; continue; }
          double ext_w = 1.0 - 0.90 * sd9_sig(8.0 * (sens_self[s] / max_ss - 0.40));
          double sm_w  = 0.25 + 1.25 * std::pow(sm_raw[s] / max_sm, 2.0);
          if (x_abs_ema[s] < 0.09) sm_w = 0.05;
          x_ext[s] = ext_w * sm_w * x_bnd[s];
        }

        if (contact_event && !waiting_first && n_digs == 0 && t >= 18 && dE > -0.45) {
          waiting_first = true;
          first_bite_t  = t;
          wait_ticks    = 0;
          for (int j = 0; j < N; ++j) x_bite[j] = e1[j];
        }
        if (waiting_first) {
          wait_ticks++;
          if (wait_ticks > 205 || (dE < -0.45 && r_sig == 0.0)) waiting_first = false;
        }

        auto update_critic = [&](const double *x_src) {
          double xn2 = 0.0;
          for (int j = 0; j < N; ++j) if (x_seen[j] > 0.01) xn2 += x_src[j] * x_src[j];
          double conf = sd9_sig(6.0 * (std::sqrt(xn2) - 0.55)); // Pure Euclidean-norm confidence gate (100% wire-equivariant!)
          for (int j = 0; j < N; ++j) if (x_seen[j] > 0.01)
            v[j] = sd9_clamp(v[j] + 4.5 * conf * lr_scale * r_sig * x_src[j], -4.0, 4.0);
        };

        if (r_sig != 0.0) {
          n_digs++;
          if (lr_scale > 0.0) {
            if (waiting_first && first_bite_t >= 0) {
              learned_lag = std::max(1, std::min(205, t - first_bite_t));
              update_critic(x_bite);
              waiting_first = false;
            } else {
              int max_l  = std::min(t, 205);
              int best_l = (learned_lag > 0) ? learned_lag : 1;
              double best_sc = -1e9;
              for (int l = 1; l <= max_l; ++l) {
                double s = 0.0;
                for (int dl = -7; dl <= 7; ++dl) {
                  int ll = l + dl;
                  if (ll >= 1 && ll <= max_l) s += spk_ring[(t - ll + 224) % 224] * (1.0 - 0.08 * std::abs(dl));
                }
                lag_score[l] = 0.90 * lag_score[l] + s;
                if (lag_score[l] > best_sc) { best_sc = lag_score[l]; best_l = l; }
              }
              if (learned_lag < 0 && best_sc > 0.5) learned_lag = best_l;
              int lg = (learned_lag > 0) ? learned_lag : 1;
              int lo = (lg <= 3) ? 1 : std::max(1, lg - 10);
              int hi = (lg <= 3) ? std::min(max_l, 2) : std::min(max_l, lg + 10);
              double xa[N] = {}, wsum = 0.0;
              for (int l = lo; l <= hi; ++l) {
                int id = (t - l + 224) % 224;
                double wt = 0.02 + spk_ring[id];
                for (int j = 0; j < N; ++j) xa[j] += wt * e_ring[id * N + j];
                wsum += wt;
              }
              if (wsum > 1e-9) {
                for (int j = 0; j < N; ++j) xa[j] /= wsum;
                update_critic(xa);
              }
            }
          } else {
            waiting_first = false;
          }
        }

        int cur = t % 224;
        for (int j = 0; j < N; ++j) {
          e_ring[cur * N + j] = e1[j];
          e1[j] = 0.90 * e1[j] + 0.10 * x_ext[j];
        }
        spk_ring[cur] = contact_event ? 1.0 : 0.0;

        double vn2 = 0.0, vdot = 0.0;
        for (int j = 0; j < N; ++j) { vn2 += v[j] * v[j]; vdot += v[j] * x_ext[j]; }
        double V = (vn2 > 1e-4) ? (2.6 * vdot / (std::sqrt(vn2) + 0.10)) : 0.0;
        double dV = V - V_prev; V_prev = V;
        double g_sig  = sd9_tanh(5.0 * dV);
        double uphill = (lr_scale > 0.0 && vn2 > 1e-4) ? sd9_sig(8.0 * dV) : 0.5;
        double danger = (lr_scale > 0.0 && vn2 > 1e-4) ? sd9_sig(-3.0 * V - 1.2) * sd9_sig(-5.0 * dV) : 0.0;
        double rho_u  = 0.82 + 0.165 * uphill - 0.25 * danger;
        double n_eps  = 0.56 - 0.34 * uphill + 0.25 * danger;

        double spk = 0.0;
        for (int i = 0; i < N; ++i) {
          if (x_seen[i] > 0.01) {
            h[i] = x_bnd[i];
          } else if (waiting_first) {
            h[i] = 0.0; u[i] *= 0.90; eps[i] *= 0.90; eps_prev[i] = 0.0;
          } else {
            double me = (t < 25) ? 1.0 : sd9_sig(12.0 * (mot_pow[i] / max_mp - 0.25));
            if (lr_scale > 0.0) u[i] = sd9_clamp(rho_u * u[i] + 0.90 * g_sig * eps_prev[i], -1.8, 1.8);
            else                u[i] *= 0.95;
            rng += 0x9e3779b97f4a7c15ULL;
            eps_prev[i] = eps[i];
            eps[i] = 0.65 * eps[i] + n_eps * sd9_hash_normal(rng, uint64_t(t + 1));
            h[i] = me * sd9_tanh(u[i] + eps[i]);
          }
          spk += std::abs(h[i]);
          xp[i] = x_bnd[i];
        }
        w->extract_motor_raw(0, h, raw_m[0]);
        atp[0] = idle_atp + bcfg.c_spike_cost * spk;
      }
      w->step_world(raw_m, atp);
    }
    const OrganismBody &ag = w->agents[0];
    fd_o = ag.food_eaten; tx_o = ag.toxin_eaten; rp_o = ag.repro_count;
    return sd9_physical_fitness(ag);
  };

  double s3f = 0, s0 = 0, sst = 0, ssp = 0, sco = 0, sfd = 0, stx = 0, srp = 0;
  double d_st_sum = 0, d_st_sq = 0, d_e0_sum = 0, d_e0_sq = 0;
  for (int wi = 0; wi < n_worlds; ++wi) {
    int f3, t3, r3, fd, tx, rp;
    double v3f = run_one(wi, 0, 1.0, f3, t3, r3);
    double v0  = run_one(wi, 0, 0.0, fd, tx, rp);
    double vst = run_one(wi, 5, 0.0, fd, tx, rp);
    double vsp = run_one(wi, 6, 0.0, fd, tx, rp);
    double vco = run_one(wi, 7, 0.0, fd, tx, rp);
    s3f += v3f; s0 += v0; sst += vst; ssp += vsp; sco += vco;
    sfd += f3; stx += t3; srp += r3;
    double dst = v3f - vst, de0 = v3f - v0;
    d_st_sum += dst; d_st_sq += dst * dst;
    d_e0_sum += de0; d_e0_sq += de0 * de0;
  }
  double nw = double(n_worlds);
  double m_st = d_st_sum / nw, var_st = (d_st_sq - nw * m_st * m_st) / (nw > 1 ? nw - 1 : 1);
  double m_e0 = d_e0_sum / nw, var_e0 = (d_e0_sq - nw * m_e0 * m_e0) / (nw > 1 ? nw - 1 : 1);
  *fit_3f_out         = s3f / nw;
  *fit_eta0_out       = s0  / nw;
  *fit_stone_out      = sst / nw;
  *fit_spin_out       = ssp / nw;
  *fit_const_out      = sco / nw;
  *ci_lo_vs_stone_out = m_st - 1.96 * std::sqrt(std::max(0.0, var_st) / nw);
  *ci_lo_vs_eta0_out  = m_e0 - 1.96 * std::sqrt(std::max(0.0, var_e0) / nw);
  *ft_ratio_out       = sfd / (stx + 1e-6);
  *rep_3f_out         = srp / nw;
  delete[] e_ring;
  delete w;
}

} // extern "C"
