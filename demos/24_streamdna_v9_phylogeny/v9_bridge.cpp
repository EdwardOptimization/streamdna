// StreamDNA v9.0 — IEEE FP64 CPU Bridge for Unified 2D Phylogeny Universe
// Zero-malloc flat arena execution + immutable physical energy conservation metrics.

#define SD9_USE_DOUBLE 1
#include "core/streamdna_v9.hpp"
#include "core/world2d_v9.hpp"

#include <atomic>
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
  double energy_final;
  double cum_net_energy;
  double total_ingested;
  double total_basal;
  double total_muscle;
  double total_brain_atp;
  double total_damage;
  double max_energy_err;
  double acoustic_peak;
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

// Run one full irreversible life of StreamDNA v9 in World2DV9 (zero runtime malloc!)
void v9_run_life(
    const float *dna_raw, int hc, int hl, int n_max, int n_init_hid,
    int stage, int max_ticks, int num_agents, int enable_wire_perm,
    uint64_t seed, V9EpisodeOut *out) {
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  wcfg.enable_wire_perm = (enable_wire_perm != 0);
  int na = (num_agents < 1) ? 1 : (num_agents > W9_MAX_AGENTS ? W9_MAX_AGENTS : num_agents);

  V9BrainHandle *brains[W9_MAX_AGENTS];
  for (int a = 0; a < na; ++a) {
    brains[a] = v9_brain_create(
        dna_raw, hc, hl, W9_N_BND, n_max, n_init_hid,
        seed ^ (uint64_t(a + 1) * 0x9e3779b97f4a7c15ULL));
  }
  w->init_world(seed, wcfg, na);

  // Arm zero-malloc monitor STRICTLY across the entire runtime life loop
  g_v9_alloc_count.store(0, std::memory_order_relaxed);
  g_v9_alloc_armed.store(true, std::memory_order_relaxed);

  Real x_bnd[W9_N_BND];
  Real h_bnd[W9_N_BND];
  Real raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  Real brain_atp[W9_MAX_AGENTS];
  int mitosis_tot = 0, apoptosis_tot = 0;
  double max_e_err = 0.0, ac_peak = 0.0;

  for (int t = 0; t < max_ticks && w->agents[0].alive; ++t) {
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

    const OrganismBody &ag = w->agents[0];
    if (ag.alive) {
      double expected_e = wcfg.e_init + ag.total_ingested - ag.total_basal_cost
                        - ag.total_muscle_cost - ag.total_brain_atp - ag.total_damage
                        - double(ag.repro_count) * wcfg.repro_cost;
      double err = std::abs(expected_e - ag.energy);
      if (err > max_e_err) max_e_err = err;
    }
    for (int k = 0; k < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++k) {
      double av = std::abs(w->ac_curr[k]);
      if (av > ac_peak) ac_peak = av;
    }
  }

  g_v9_alloc_armed.store(false, std::memory_order_relaxed);
  uint64_t allocs = g_v9_alloc_count.load(std::memory_order_relaxed);

  const OrganismBody &ag = w->agents[0];
  int n_awake = 0;
  for (int i = 0; i < n_max; ++i) if (brains[0]->brain.alive[i]) n_awake++;

  out->ticks_alive     = ag.ticks_alive;
  out->repro_count     = ag.repro_count;
  out->food_eaten      = ag.food_eaten;
  out->toxin_eaten     = ag.toxin_eaten;
  out->shells_cracked  = ag.shells_cracked;
  out->n_awake_final   = n_awake;
  out->mitosis_total   = mitosis_tot;
  out->apoptosis_total = apoptosis_tot;
  out->energy_final    = ag.energy;
  out->cum_net_energy  = ag.cum_net_energy;
  out->total_ingested  = ag.total_ingested;
  out->total_basal     = ag.total_basal_cost;
  out->total_muscle    = ag.total_muscle_cost;
  out->total_brain_atp = ag.total_brain_atp;
  out->total_damage    = ag.total_damage;
  out->max_energy_err  = max_e_err;
  out->acoustic_peak   = ac_peak;
  out->runtime_allocs  = allocs;

  for (int a = 0; a < na; ++a) v9_brain_destroy(brains[a]);
  delete w;
}

// Baseline controller evaluation for Gate-0 checks (mode: 0=random, 1=fixed_wire_reflex, 2=blind_eater, 3=oracle_selective)
void v9_run_baseline(
    int mode, int stage, int max_ticks, int enable_wire_perm,
    uint64_t seed, V9EpisodeOut *out) {
  World2DV9 *w = new World2DV9();
  WorldPhysicsConfig wcfg = WorldPhysicsConfig::defaults(stage);
  wcfg.enable_wire_perm = (enable_wire_perm != 0);
  w->init_world(seed, wcfg, 1);

  Real x_bnd[W9_N_BND];
  Real h_bnd[W9_N_BND];
  Real raw_motors[W9_MAX_AGENTS][W9_N_MOT];
  Real brain_atp[W9_MAX_AGENTS];
  uint64_t prng = seed ^ 0xabcdef123456789ULL;
  bool learned_avoid = false;

  for (int t = 0; t < max_ticks && w->agents[0].alive; ++t) {
    for (int i = 0; i < W9_N_BND; ++i) h_bnd[i] = Real(0);
    for (int m = 0; m < W9_N_MOT; ++m) raw_motors[0][m] = Real(0);
    brain_atp[0] = Real(0);

    w->build_brain_input(0, x_bnd);
    const OrganismBody &ag = w->agents[0];
    if (ag.last_dE < Real(-5.0)) learned_avoid = true;

    if (mode == 0) {
      // Uniform random motor policy (zero wire semantics)
      for (int i = 0; i < W9_N_BND; ++i) {
        prng += 0x9e3779b97f4a7c15ULL;
        h_bnd[i] = Real(2.0) * sd9_u01(prng) - Real(1.0);
      }
      w->extract_motor_raw(0, h_bnd, raw_motors[0]);
    } else if (mode == 1) {
      // Hardcoded fixed-wire reflex assuming unpermuted indices:
      // Reads raw optic rays x_bnd[0..17] (green - red) & raw chem0 x_bnd[18]/x_bnd[20],
      // writes raw thrusters h_bnd[32..33]. Works ONLY when enable_wire_perm == false;
      // shattered to random chance under mandatory birth-time perm_all!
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
    } else if (mode == 2 || mode == 3) {
      // Stage-2 physics diagnostic baselines operating directly in world kinematics:
      // mode 2: Blind eater (gorges greedily on every nearest edible object regardless of toxin)
      // mode 3: Causal-selective learner reference (samples cautiously, avoids poisoned appearance
      //         once delayed consequence arrives, and steers around toxins on path)
      Real best_d2 = Real(1e9);
      int tgt = -1;
      bool waiting_digestion = (mode == 3 && !learned_avoid && (ag.food_eaten + ag.toxin_eaten) >= 1 && ag.food_eaten == 0);
      if (!waiting_digestion) {
        for (int oi = 0; oi < W9_MAX_OBJS; ++oi) {
          if (!w->objs[oi].active || !w->objs[oi].is_edible || w->objs[oi].shell_hp > Real(0)) continue;
          if (mode == 3 && (learned_avoid || ag.food_eaten > 0) && w->objs[oi].food_energy < Real(0)) continue;
          Real dx = w->objs[oi].x - ag.x, dy = w->objs[oi].y - ag.y;
          Real d2 = dx * dx + dy * dy;
          if (d2 < best_d2) { best_d2 = d2; tgt = oi; }
        }
      }
      if (tgt >= 0) {
        Real dx = w->objs[tgt].x - ag.x, dy = w->objs[tgt].y - ag.y;
        Real d = std::sqrt(dx * dx + dy * dy + Real(1e-6));
        Real gx = dx / d, gy = dy / d;
        if (mode == 3 && (learned_avoid || ag.food_eaten > 0)) {
          // Steer around known toxins & rocks along path
          for (int oi = 0; oi < W9_MAX_OBJS; ++oi) {
            if (!w->objs[oi].active) continue;
            bool avoid = (w->objs[oi].inv_m == Real(0)) || (w->objs[oi].is_edible && w->objs[oi].food_energy < Real(0));
            if (!avoid) continue;
            Real rx = ag.x - w->objs[oi].x, ry = ag.y - w->objs[oi].y;
            Real rd2 = rx * rx + ry * ry;
            if (rd2 < Real(12.0)) {
              Real wrep = Real(2.5) / (rd2 + Real(0.25));
              gx += rx * wrep; gy += ry * wrep;
            }
          }
        }
        Real ang = std::atan2(gy, gx) - ag.theta;
        while (ang > Real(3.14159265)) ang -= Real(6.2831853);
        while (ang < Real(-3.14159265)) ang += Real(6.2831853);
        Real turn = sd9_clamp(Real(1.6) * ang, Real(-0.9), Real(0.9));
        Real fwd  = (sd9_abs(ang) > Real(1.0)) ? Real(0.15) : Real(0.80);
        raw_motors[0][0] = sd9_clamp(fwd - turn, Real(-1), Real(1));
        raw_motors[0][1] = sd9_clamp(fwd + turn, Real(-1), Real(1));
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
  out->energy_final    = ag.energy;
  out->cum_net_energy  = ag.cum_net_energy;
  out->total_ingested  = ag.total_ingested;
  out->total_basal     = ag.total_basal_cost;
  out->total_muscle    = ag.total_muscle_cost;
  out->total_brain_atp = ag.total_brain_atp;
  out->total_damage    = ag.total_damage;
  out->max_energy_err  = 0.0;
  out->acoustic_peak   = 0.0;
  out->runtime_allocs  = 0;
  delete w;
}

} // extern "C"
