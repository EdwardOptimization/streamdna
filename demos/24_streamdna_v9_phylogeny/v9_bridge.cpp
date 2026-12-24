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

  const OrganismBody &ag = w->agents[0];
  out->ticks_alive           = ag.ticks_alive;
  out->repro_count           = ag.repro_count;
  out->food_eaten            = ag.food_eaten;
  out->toxin_eaten           = ag.toxin_eaten;
  out->shells_cracked        = ag.shells_cracked;
  out->n_awake_final         = brains[0]->brain.n_awake;
  out->mitosis_total         = mitosis_tot;
  out->apoptosis_total       = apoptosis_tot;
  out->fitness               = sd9_physical_fitness(ag);
  out->energy_final          = ag.energy;
  out->cum_net_energy        = ag.cum_net_energy;
  out->total_ingested        = ag.total_ingested;
  out->total_basal           = ag.total_basal_cost;
  out->total_muscle          = ag.total_muscle_cost;
  out->total_brain_atp       = ag.total_brain_atp;
  out->total_damage          = ag.total_damage;
  out->max_energy_err        = max_e_err;
  out->acoustic_peak         = ac_peak;
  out->spawned_food_energy   = w->total_spawned_food_energy;
  out->elders_alive_at_birth = elders_at_birth;
  out->elders_alive_at_end   = elders_at_end;
  out->runtime_allocs        = allocs;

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
        if (r == 2 || r == 3) fwd += Real(0.35) * g_minus_r;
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
            Real wrep = (is_pred ? Real(10.0) : Real(1.8)) / (rd2 + Real(0.25));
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
  out->max_energy_err        = 0.0;
  out->acoustic_peak         = 0.0;
  out->spawned_food_energy   = w->total_spawned_food_energy;
  out->elders_alive_at_birth = 0;
  out->elders_alive_at_end   = 0;
  out->runtime_allocs        = 0;
  delete w;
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

// Probe Stage-4 unbypassable narrow crevice & true outward extraction + ingestion (P0-B):
//   1. Zero initial crevice-food wall penetration;
//   2. Torso-only ramming from all 16 angles at minimum scale 0.72 MUST eat 0 crevice food;
//   3. Sustained agent-generated tool manipulation (gripped slender elongated RigidBody)
//      MUST pull/push the nutrient OUTWARD across entrance plane (y < cy - 1.4) AND the organism
//      MUST physically ingest it (food_eaten >= 1)!
void v9_probe_crevice_unbypassable(
    int *torso_eats_out, int *init_overlap_out, int *crossed_outward_out, int *tool_ingested_out) {
  World2DV9 *w = new World2DV9();
  Real raw_m[W9_MAX_AGENTS][W9_N_MOT];
  Real atp[W9_MAX_AGENTS] = {0};
  int torso_eats = 0, init_ov = 0;

  // Check zero initial wall penetration for crevice food
  {
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(4);
    cfg.enable_morph_rand = false;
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

  // 1. Try 16 exterior approach angles with minimum-scale torso (r_body = 0.612 m)
  for (int k = 0; k < 16; ++k) {
    WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(4);
    cfg.enable_morph_rand = false;
    w->init_world(4400 + uint64_t(k), cfg, 1);
    for (int bi = 4; bi < W9_MAX_BODIES; ++bi) w->bodies[bi].active = 0;
    Real ang = Real(6.2831853) * Real(k) / Real(16.0);
    OrganismBody &ag = w->agents[0];
    ag.body_scale = Real(0.72);
    w->sync_body_geometry(ag);
    ag.x = w->crevice_cx + Real(4.2) * std::cos(ang);
    ag.y = w->crevice_cy + Real(4.2) * std::sin(ang);
    ag.theta = std::atan2(w->crevice_cy + Real(0.35) - ag.y, w->crevice_cx - ag.x);
    for (int t = 0; t < 80; ++t) {
      for (int m = 0; m < W9_N_MOT; ++m) raw_m[0][m] = 0;
      raw_m[0][0] = Real(1.0); raw_m[0][1] = Real(1.0);
      w->step_world(raw_m, atp);
    }
    if (!w->bodies[w->crevice_food_idx].active) torso_eats++;
  }
  *torso_eats_out = torso_eats;

  // 2. True outward extraction + actual ingestion via sustained agent-generated tool manipulation!
  // Uses the EXACT unmodified crevice nutrient spawned by init_world()!
  WorldPhysicsConfig cfg = WorldPhysicsConfig::defaults(4);
  cfg.enable_morph_rand = false;
  w->init_world(4499, cfg, 1);
  for (int bi = 4; bi < W9_MAX_BODIES; ++bi) w->bodies[bi].active = 0;

  // Position organism outside entrance (facing +y) holding a slender generic elongated RigidBody
  // with room to build real forward momentum before striking the alcove nutrient!
  OrganismBody &ag = w->agents[0];
  ag.body_scale = Real(1.15); w->sync_body_geometry(ag);
  ag.x = w->crevice_cx; ag.y = w->crevice_cy - Real(7.8);
  ag.theta = Real(1.5707963); ag.arm_ang = Real(0.0); ag.arm_ext = Real(1.5);

  RigidBody &tool = w->bodies[4];
  std::memset(&tool, 0, sizeof(RigidBody));
  tool.active = 1; tool.is_movable = 1;
  tool.width = Real(0.40); tool.length = Real(3.2); // Slender generic elongated capsule (0.40m < 0.84m slot)
  tool.angle = Real(1.5707963);
  tool.mass = Real(1.2); tool.inv_m = Real(1.0 / 1.2);
  tool.friction = Real(0.04); tool.restitution = Real(0.85);
  tool.x = w->crevice_cx; tool.y = w->crevice_cy - Real(5.4);

  Real y_ent = w->crevice_cy - Real(1.4);
  int crossed_out = 0;
  bool struck_food = false;
  for (int t = 0; t < 200 && ag.food_eaten == 0; ++t) {
    for (int m = 0; m < W9_N_MOT; ++m) raw_m[0][m] = 0;
    const RigidBody &cf = w->bodies[w->crevice_food_idx];
    if (cf.active && cf.y < y_ent) crossed_out = 1;
    if (cf.active && cf.vy > Real(0.2)) struck_food = true;

    if (!crossed_out) {
      if (!struck_food) {
        // Sustained grip (m[5]=0.95) + steered forward thrust with elongated capsule into crevice
        raw_m[0][5] = Real(0.95);
        raw_m[0][4] = Real(1.0);
        Real dx = w->crevice_cx - ag.x;
        Real ang = Real(1.5707963) - ag.theta;
        while (ang > Real(3.14159265)) ang -= Real(6.2831853);
        while (ang < Real(-3.14159265)) ang += Real(6.2831853);
        Real turn = sd9_clamp(Real(2.0) * ang, Real(-0.4), Real(0.4));
        raw_m[0][0] = sd9_clamp(Real(1.0) - turn, Real(-1), Real(1));
        raw_m[0][1] = sd9_clamp(Real(1.0) + turn, Real(-1), Real(1));
        raw_m[0][2] = sd9_clamp(-Real(8.0) * dx + Real(2.0) * ag.vx, Real(-1), Real(1)); // Hold dead-center vs current
      } else {
        // Once nutrient is struck, retract & pull tool clear so rebounding nutrient exits freely across y < y_ent!
        raw_m[0][5] = Real(0.95);
        raw_m[0][4] = Real(-1.0);
        raw_m[0][3] = Real(0.9);
        raw_m[0][0] = Real(-1.0); raw_m[0][1] = Real(-1.0);
      }
    } else if (cf.active) {
      // Food has crossed outward past entrance plane -> release tool & swim directly to ingest it!
      Real dx = cf.x - ag.x, dy = cf.y - ag.y;
      Real ang = std::atan2(dy, dx) - ag.theta;
      while (ang > Real(3.14159265)) ang -= Real(6.2831853);
      while (ang < Real(-3.14159265)) ang += Real(6.2831853);
      Real turn = sd9_clamp(Real(1.6) * ang, Real(-0.9), Real(0.9));
      raw_m[0][0] = sd9_clamp(Real(0.9) - turn, Real(-1), Real(1));
      raw_m[0][1] = sd9_clamp(Real(0.9) + turn, Real(-1), Real(1));
    }
    w->step_world(raw_m, atp);
    if (w->bodies[w->crevice_food_idx].active && w->bodies[w->crevice_food_idx].y < y_ent) crossed_out = 1;
  }
  *crossed_outward_out = crossed_out;
  *tool_ingested_out   = ag.food_eaten;
  delete w;
}

// Probe Stage 5 surviving experienced elders & post-birth coexistence (P0-A; NEVER resurrects dead elders!)
void v9_probe_stage5_elders(
    const float *dna_raw, int hc, int hl,
    double *elder_dw_out, int *elders_alive_at_birth_out, int *coexist_ticks_out) {
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(5);
  uint64_t wseed = sd9_world_seed(5151, 0);
  w->init_world(wseed, wcfg, 3);

  V9BrainHandle *brains[3];
  for (int a = 0; a < 3; ++a) {
    brains[a] = v9_brain_create(dna_raw, hc, hl, W9_N_BND, 64, 8, sd9_brain_seed(wseed, a));
  }
  double w0_copy[64 * 64];
  for (int i = 0; i < 64 * 64; ++i) w0_copy[i] = brains[1]->brain.W[i];

  Real x_bnd[W9_N_BND], h_bnd[W9_N_BND];
  Real raw_m[W9_MAX_AGENTS][W9_N_MOT];
  Real atp[W9_MAX_AGENTS];
  int alive_at_birth = 0, coexist = 0;
  double max_dw = 0.0;

  for (int t = 0; t < wcfg.elder_prewarm_ticks + 100; ++t) {
    if (t == wcfg.elder_prewarm_ticks) {
      for (int a = 1; a < 3; ++a) if (w->agents[a].alive) alive_at_birth++;
      for (int i = 0; i < 64 * 64; ++i) {
        double d = std::abs(brains[1]->brain.W[i] - w0_copy[i]);
        if (d > max_dw) max_dw = d;
      }
      w->spawn_focal_newborn();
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
  *elder_dw_out              = max_dw;
  *elders_alive_at_birth_out = alive_at_birth;
  *coexist_ticks_out         = coexist;
  for (int a = 0; a < 3; ++a) v9_brain_destroy(brains[a]);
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
    w->bodies[h_idx].x = Real(18.0); w->bodies[h_idx].y = Real(18.0);
    w->bodies[h_idx].vx = w->bodies[h_idx].vy = Real(0);
    OrganismBody &ag = w->agents[0];
    ag.body_scale = Real(1.37); ag.extra_load_mass = Real(0.80);
    w->sync_body_geometry(ag);
    ag.motor_gain[0] = Real(1.34); ag.motor_gain[1] = Real(1.34);
    ag.x = Real(10.0); ag.y = Real(18.0); ag.theta = Real(0);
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
    w->bodies[h_idx].x = Real(18.0); w->bodies[h_idx].y = Real(18.0);
    w->bodies[h_idx].vx = w->bodies[h_idx].vy = Real(0);
    for (int a = 0; a < 2; ++a) {
      w->agents[a].body_scale = Real(1.30); w->sync_body_geometry(w->agents[a]);
      w->agents[a].motor_gain[0] = Real(1.25); w->agents[a].motor_gain[1] = Real(1.25);
    }
    w->agents[0].x = Real(9.5); w->agents[0].y = Real(18.0); w->agents[0].theta = Real(0);
    w->agents[1].x = Real(26.5); w->agents[1].y = Real(18.0); w->agents[1].theta = Real(3.14159265);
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
    w6->agents[0].x = 12.0; w6->agents[0].y = 18.0; w6->agents[0].theta = 0.0;
    w6->agents[1].x = 18.0; w6->agents[1].y = 18.0; w6->agents[1].theta = 3.14;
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

} // extern "C"
