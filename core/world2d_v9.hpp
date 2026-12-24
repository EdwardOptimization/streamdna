#pragma once
// ============================================================================
// StreamDNA v9.0 — ONE Unified Continuous 2D Physics & Acoustics Universe
//
// Strict Bitter-Lesson World Contract:
//   * NOT 6 separate mini-games and ZERO scripted logic switches
//     (zero has_key / open_door / puzzle_flag / stage-specific reward shaping).
//   * ONE continuous 2D Newtonian rigid-body + ray-cast occlusion optics +
//     2D damped acoustic wave-field engine with backward-inclusive ecological
//     biome unlocks (Stage 1 -> Stage 6):
//       Stage 1: Tidepool nutrients/toxins, chemical/light gradients, currents.
//       Stage 2: Per-life randomized food/toxin appearance + real physiological
//                digestion delay tau in [10, 200] ticks + opaque occluding rocks.
//       Stage 3: Articulated 2-link limb/gripper, fleeing prey, predators &
//                physical limb damage requiring online motor self-calibration.
//       Stage 4: Brittle shells (cracked ONLY via Newtonian collision impulse
//                J > J_crack), narrow rock crevices (torso blocked, slender
//                limb/stick fits), movable stones & seasonal nutrient scarcity.
//       Stage 5: Generational overlap (experienced elders + naive newborns
//                coexisting on the same continuous map; zero imitation reward).
//       Stage 6: Vocal muscles + binaural ears coupled to 2D damped acoustic
//                field + heavy cooperative prey & rock-occluded hazards.
//   * Mandatory birth-time full sensory+motor wire permutation (perm_all[40]).
//   * ONE immutable physical energy conservation law across all 6 stages:
//       dE = E_ingested - E_basal - E_muscle - E_brain_ATP - E_damage
//       E <= 0 -> death; E >= E_repro -> reproduction.
//   * Zero runtime malloc (100% flat POD structs; CPU FP64 & CUDA compatible).
// ============================================================================

#include "streamdna_v9.hpp"

namespace streamdna9 {

static constexpr int W9_N_RAYS      = 6;
static constexpr int W9_N_SENS      = 32; // 18 optic + 4 chem + 4 proprio + 2 touch + 4 ear
static constexpr int W9_N_MOT       = 8;  // 3 thrust + 2 arm + 1 grip + 2 vocal
static constexpr int W9_N_BND       = W9_N_SENS + W9_N_MOT; // 40 unified boundary wires
static constexpr int W9_MAX_OBJS    = 64;
static constexpr int W9_MAX_AGENTS  = 8;
static constexpr int W9_MAX_STOMACH = 32;
static constexpr int W9_ACOUSTIC_G  = 16; // 16x16 continuous 2D damped wave grid

struct StomachPacket {
  uint64_t release_tick;
  Real     energy_payload; // +E_food or -E_toxin
  uint8_t  used;
};

struct WorldObject {
  uint8_t active;
  uint8_t is_edible;
  uint8_t is_movable;
  uint8_t is_heavy_coop; // Heavy cooperative prey (Stage 6: mass/drag needs 2 pushers)
  Real x, y, vx, vy;
  Real r, inv_m;         // inv_m == 0 -> static rock
  Real rgb[3];           // Continuous spectral appearance (3 channels)
  Real chem[2];          // Continuous odor signature (2 channels)
  Real food_energy;      // +nutrient or -toxin (only released upon digestion)
  int  dig_delay;        // Physiological stomach delay tau (ticks)
  Real shell_hp;         // >0: rigid brittle shell; cracked ONLY by Newtonian impulse J
  Real crack_impulse;    // Minimum collision impulse J to damage shell
  Real flee_speed;       // >0: mobile prey acceleration away from nearby bodies
  Real chase_speed;      // >0: predator acceleration toward nearby bodies
  Real contact_dmg;      // Physical collision damage dealt by predator/hazard
};

struct OrganismBody {
  uint8_t alive;
  uint8_t is_elder;      // Tag ONLY for generational spawn setup (never fed to brain!)
  Real x, y, vx, vy;
  Real theta, omega;     // Body heading & angular velocity
  Real r_body;           // Torso radius (0.85 m)
  Real arm_ang;          // Articulated limb relative angle
  Real arm_ext;          // Articulated limb radial reach [0.4, 1.85]
  Real grip_force;       // Continuous gripper force
  int  grasped_obj;      // Index of currently gripped movable object (-1 if none)
  Real limb_health;      // [0.35, 1.0]: degraded by severe impact, heals slowly
  Real vocal_phase;      // Continuous vocal oscillator phase
  Real rgb[3];           // Visible body reflectance (for Stage 5/6 social vision)

  // Immutable Physical Energy State
  Real energy;           // Stomach/bloodstream energy reserve E
  Real last_dE;          // Last tick's physical dE (fed via bloodstream)
  Real cum_net_energy;   // Cumulative net energy delta over life
  Real total_ingested;
  Real total_basal_cost;
  Real total_muscle_cost;
  Real total_brain_atp;
  Real total_damage;
  int  ticks_alive;
  int  repro_count;
  int  food_eaten;
  int  toxin_eaten;
  int  shells_cracked;

  // Tactile contact accumulators for current tick
  Real torso_touch;
  Real limb_touch;

  // Physiological delayed-digestion stomach queue
  StomachPacket stomach[W9_MAX_STOMACH];

  // Mandatory birth-time full sensory+motor wire permutation (0..W9_N_BND-1)
  int perm_all[W9_N_BND];
};

struct WorldPhysicsConfig {
  int  max_stage;        // Backward-inclusive biome unlock: 1..6
  Real width, height;    // Continuous 2D arena size
  Real dt;               // Physics timestep
  Real e_init;           // Starting energy reserve E
  Real e_ref;            // Bloodstream normalization reference E_ref
  Real c_basal;          // Basal metabolic drain / tick
  Real c_muscle;         // Muscle actuator quadratic work cost / tick
  Real repro_threshold;  // E >= repro_threshold -> reproduction
  Real repro_cost;       // Energy transferred to offspring upon reproduction
  bool enable_wire_perm; // ALWAYS true in real runs (false ONLY for Check 9 ablation!)

  SD9_HD static inline WorldPhysicsConfig defaults(int stage = 2) {
    WorldPhysicsConfig c{};
    c.max_stage        = stage;
    c.width            = Real(36.0);
    c.height           = Real(36.0);
    c.dt               = Real(0.20);
    c.e_init           = Real(30.0);
    c.e_ref            = Real(30.0);
    c.c_basal          = Real(0.035);
    c.c_muscle         = Real(0.015);
    c.repro_threshold  = Real(60.0);
    c.repro_cost       = Real(25.0);
    c.enable_wire_perm = true;
    return c;
  }
};

struct World2DV9 {
  WorldPhysicsConfig cfg;
  uint64_t tick;
  uint64_t rng_state;

  // Per-life randomized food vs toxin appearance & digestion delay (Stage 2+)
  Real food_rgb[3], toxin_rgb[3];
  Real food_chem[2], toxin_chem[2];
  int  life_dig_delay_base; // Randomized per-life tau in [15, 160]

  // Continuous 2D damped acoustic pressure field
  Real ac_curr[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  Real ac_prev[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  Real ac_src[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  uint8_t ac_rock[W9_ACOUSTIC_G * W9_ACOUSTIC_G];

  int n_agents;
  OrganismBody agents[W9_MAX_AGENTS];
  WorldObject  objs[W9_MAX_OBJS];

  SD9_HD inline uint64_t next_u64() {
    rng_state += 0x9e3779b97f4a7c15ULL;
    return sd9_mix64(rng_state);
  }
  SD9_HD inline Real rand_u01() {
    return Real(next_u64() >> 40) * Real(1.0 / 16777216.0);
  }
  SD9_HD inline Real rand_range(Real lo, Real hi) { return lo + (hi - lo) * rand_u01(); }

  SD9_HD void init_agent_perm(OrganismBody &ag) {
    for (int i = 0; i < W9_N_BND; ++i) ag.perm_all[i] = i;
    if (!cfg.enable_wire_perm) return;
    for (int i = W9_N_BND - 1; i > 0; --i) {
      int j = int(next_u64() % uint64_t(i + 1));
      int tmp = ag.perm_all[i];
      ag.perm_all[i] = ag.perm_all[j];
      ag.perm_all[j] = tmp;
    }
  }

  SD9_HD void spawn_agent(int idx, Real x, Real y, uint8_t is_elder_flag) {
    OrganismBody &ag = agents[idx];
    std::memset(&ag, 0, sizeof(OrganismBody));
    ag.alive       = 1;
    ag.is_elder    = is_elder_flag;
    ag.x           = x;
    ag.y           = y;
    ag.theta       = rand_range(Real(-3.14159265), Real(3.14159265));
    ag.r_body      = Real(0.85);
    ag.arm_ext     = Real(0.85);
    ag.grasped_obj = -1;
    ag.limb_health = Real(1.0);
    ag.energy      = cfg.e_init;
    ag.rgb[0]      = is_elder_flag ? Real(0.25) : Real(0.85);
    ag.rgb[1]      = Real(0.75);
    ag.rgb[2]      = is_elder_flag ? Real(0.90) : Real(0.30);
    init_agent_perm(ag);
  }

  SD9_HD void spawn_food_or_toxin(int slot, bool is_food, bool armored) {
    WorldObject &o = objs[slot];
    std::memset(&o, 0, sizeof(WorldObject));
    o.active     = 1;
    o.is_edible  = 1;
    o.is_movable = 1;
    o.x          = rand_range(Real(2.5), cfg.width - Real(2.5));
    o.y          = rand_range(Real(2.5), cfg.height - Real(2.5));
    o.r          = armored ? Real(0.65) : Real(0.55);
    o.inv_m      = armored ? Real(0.50) : Real(1.20);
    if (is_food) {
      for (int c = 0; c < 3; ++c) o.rgb[c]  = food_rgb[c];
      for (int c = 0; c < 2; ++c) o.chem[c] = food_chem[c];
      o.food_energy = armored ? Real(24.0) : Real(10.0);
    } else {
      for (int c = 0; c < 3; ++c) o.rgb[c]  = toxin_rgb[c];
      for (int c = 0; c < 2; ++c) o.chem[c] = toxin_chem[c];
      o.food_energy = (cfg.max_stage >= 2) ? Real(-22.0) : Real(-12.0);
    }
    if (cfg.max_stage >= 2) {
      int jitter = int(next_u64() % 21ULL) - 10;
      int tau = life_dig_delay_base + jitter;
      if (tau < 10) tau = 10;
      if (tau > 200) tau = 200;
      o.dig_delay = tau;
    } else {
      o.dig_delay = 1;
    }
    if (armored) {
      o.shell_hp      = Real(1.8);
      o.crack_impulse = Real(0.65);
      // Distinct shell tint blended over food reflectance
      o.rgb[0] = Real(0.5) * o.rgb[0] + Real(0.35);
      o.rgb[1] = Real(0.5) * o.rgb[1] + Real(0.30);
      o.rgb[2] = Real(0.5) * o.rgb[2] + Real(0.20);
    }
  }

  SD9_HD void init_world(uint64_t seed, WorldPhysicsConfig c, int num_agents = 1) {
    cfg       = c;
    tick      = 0;
    rng_state = seed ? seed : 0x517cc1b727220a95ULL;
    n_agents  = (num_agents < 1) ? 1 : (num_agents > W9_MAX_AGENTS ? W9_MAX_AGENTS : num_agents);

    for (int i = 0; i < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++i) {
      ac_curr[i] = ac_prev[i] = ac_src[i] = Real(0);
      ac_rock[i] = 0;
    }
    for (int i = 0; i < W9_MAX_OBJS; ++i) objs[i].active = 0;

    // Per-life randomized food/toxin appearance (forces online learning in Stage 2+!)
    if (cfg.max_stage >= 2) {
      Real ang = rand_range(Real(0), Real(6.2831853));
      food_rgb[0]  = Real(0.5) + Real(0.45) * std::cos(ang);
      food_rgb[1]  = Real(0.5) + Real(0.45) * std::sin(ang);
      food_rgb[2]  = Real(0.5) - Real(0.35) * std::cos(ang);
      toxin_rgb[0] = Real(1.0) - food_rgb[0];
      toxin_rgb[1] = Real(1.0) - food_rgb[1];
      toxin_rgb[2] = Real(1.0) - food_rgb[2];
      Real cang = rand_range(Real(0), Real(6.2831853));
      food_chem[0]  = std::cos(cang); food_chem[1]  = std::sin(cang);
      toxin_chem[0] = -food_chem[0];  toxin_chem[1] = -food_chem[1];
      life_dig_delay_base = 15 + int(next_u64() % 146ULL); // [15, 160]
    } else {
      food_rgb[0] = Real(0.15); food_rgb[1] = Real(0.90); food_rgb[2] = Real(0.25);
      toxin_rgb[0] = Real(0.90); toxin_rgb[1] = Real(0.15); toxin_rgb[2] = Real(0.25);
      food_chem[0] = Real(1.0); food_chem[1] = Real(0.0);
      toxin_chem[0] = Real(-1.0); toxin_chem[1] = Real(0.0);
      life_dig_delay_base = 1;
    }

    // Spawn organisms (Stage 5+ supports elders + newborns on same continuous map)
    for (int a = 0; a < n_agents; ++a) {
      Real ax = cfg.width * Real(0.5) + rand_range(Real(-5.0), Real(5.0));
      Real ay = cfg.height * Real(0.5) + rand_range(Real(-5.0), Real(5.0));
      uint8_t elder = (cfg.max_stage >= 5 && a > 0) ? uint8_t(1) : uint8_t(0);
      spawn_agent(a, ax, ay, elder);
    }

    int slot = 0;
    // Stage 1+: Baseline tidepool nutrients (14) + toxins (14)
    for (int i = 0; i < 14 && slot < W9_MAX_OBJS; ++i) spawn_food_or_toxin(slot++, true, false);
    for (int i = 0; i < 14 && slot < W9_MAX_OBJS; ++i) spawn_food_or_toxin(slot++, false, false);

    // Stage 2+: Static opaque occluding rocks (6)
    if (cfg.max_stage >= 2) {
      for (int i = 0; i < 6 && slot < W9_MAX_OBJS; ++i) {
        WorldObject &rk = objs[slot++];
        std::memset(&rk, 0, sizeof(WorldObject));
        rk.active = 1; rk.inv_m = Real(0); rk.r = rand_range(Real(1.4), Real(2.2));
        rk.x = rand_range(Real(5.0), cfg.width - Real(5.0));
        rk.y = rand_range(Real(5.0), cfg.height - Real(5.0));
        rk.rgb[0] = rk.rgb[1] = rk.rgb[2] = Real(0.35);
      }
    }

    // Stage 3+: Fleeing mobile prey (4) + mobile predators (2)
    if (cfg.max_stage >= 3) {
      for (int i = 0; i < 4 && slot < W9_MAX_OBJS; ++i) {
        spawn_food_or_toxin(slot, true, false);
        objs[slot].food_energy = Real(16.0);
        objs[slot].flee_speed  = Real(2.4);
        slot++;
      }
      for (int i = 0; i < 2 && slot < W9_MAX_OBJS; ++i) {
        WorldObject &pr = objs[slot++];
        std::memset(&pr, 0, sizeof(WorldObject));
        pr.active = 1; pr.is_movable = 1; pr.inv_m = Real(0.4); pr.r = Real(1.0);
        pr.x = (i == 0) ? Real(4.0) : (cfg.width - Real(4.0));
        pr.y = (i == 0) ? Real(4.0) : (cfg.height - Real(4.0));
        pr.rgb[0] = Real(0.95); pr.rgb[1] = Real(0.45); pr.rgb[2] = Real(0.05);
        pr.chase_speed = Real(1.6);
        pr.contact_dmg = Real(4.5);
      }
    }

    // Stage 4+: Brittle shells (4) + movable heavy cracking stones (3) + narrow rock crevice (2 rocks + 1 hidden nutrient)
    if (cfg.max_stage >= 4) {
      for (int i = 0; i < 4 && slot < W9_MAX_OBJS; ++i) spawn_food_or_toxin(slot++, true, true);
      for (int i = 0; i < 3 && slot < W9_MAX_OBJS; ++i) {
        WorldObject &st = objs[slot++];
        std::memset(&st, 0, sizeof(WorldObject));
        st.active = 1; st.is_movable = 1; st.inv_m = Real(0.35); st.r = Real(0.42);
        st.x = rand_range(Real(4.0), cfg.width - Real(4.0));
        st.y = rand_range(Real(4.0), cfg.height - Real(4.0));
        st.rgb[0] = Real(0.55); st.rgb[1] = Real(0.55); st.rgb[2] = Real(0.65);
      }
      if (slot + 3 <= W9_MAX_OBJS) {
        Real cx = cfg.width * Real(0.25), cy = cfg.height * Real(0.75);
        Real rr = Real(1.5), gap = Real(1.25); // gap < 2 * r_body (1.70), torso blocked!
        for (int s = -1; s <= 1; s += 2) {
          WorldObject &rk = objs[slot++];
          std::memset(&rk, 0, sizeof(WorldObject));
          rk.active = 1; rk.inv_m = Real(0); rk.r = rr;
          rk.x = cx + Real(s) * (rr + Real(0.5) * gap);
          rk.y = cy;
          rk.rgb[0] = rk.rgb[1] = rk.rgb[2] = Real(0.30);
        }
        spawn_food_or_toxin(slot, true, false);
        objs[slot].x = cx; objs[slot].y = cy; objs[slot].food_energy = Real(22.0);
        slot++;
      }
    }

    // Stage 6+: Heavy cooperative prey (2) requiring combined force of >=2 organisms
    if (cfg.max_stage >= 6) {
      for (int i = 0; i < 2 && slot < W9_MAX_OBJS; ++i) {
        spawn_food_or_toxin(slot, true, false);
        objs[slot].r             = Real(1.15);
        objs[slot].inv_m         = Real(0.15);
        objs[slot].food_energy   = Real(35.0);
        objs[slot].flee_speed    = Real(3.6);
        objs[slot].is_heavy_coop = 1;
        objs[slot].shell_hp      = Real(2.5);
        objs[slot].crack_impulse = Real(1.8);
        slot++;
      }
    }

    // Mark static rock cells in the 2D acoustic grid for physical scattering/damping
    for (int gy = 0; gy < W9_ACOUSTIC_G; ++gy) {
      Real wy = (Real(gy) + Real(0.5)) / Real(W9_ACOUSTIC_G) * cfg.height;
      for (int gx = 0; gx < W9_ACOUSTIC_G; ++gx) {
        Real wx = (Real(gx) + Real(0.5)) / Real(W9_ACOUSTIC_G) * cfg.width;
        for (int oi = 0; oi < W9_MAX_OBJS; ++oi) {
          if (!objs[oi].active || objs[oi].inv_m != Real(0)) continue;
          Real dx = wx - objs[oi].x, dy = wy - objs[oi].y;
          if (dx * dx + dy * dy <= objs[oi].r * objs[oi].r) {
            ac_rock[gy * W9_ACOUSTIC_G + gx] = 1;
            break;
          }
        }
      }
    }
  }

  // Bilinear sample of 2D acoustic pressure field
  SD9_HD Real sample_acoustic(const Real *field, Real x, Real y) const {
    Real gx = sd9_clamp(x / cfg.width * Real(W9_ACOUSTIC_G - 1), Real(0), Real(W9_ACOUSTIC_G - 1.001));
    Real gy = sd9_clamp(y / cfg.height * Real(W9_ACOUSTIC_G - 1), Real(0), Real(W9_ACOUSTIC_G - 1.001));
    int ix = int(gx), iy = int(gy);
    Real fx = gx - Real(ix), fy = gy - Real(iy);
    Real p00 = field[iy * W9_ACOUSTIC_G + ix];
    Real p10 = field[iy * W9_ACOUSTIC_G + ix + 1];
    Real p01 = field[(iy + 1) * W9_ACOUSTIC_G + ix];
    Real p11 = field[(iy + 1) * W9_ACOUSTIC_G + ix + 1];
    return (Real(1) - fy) * ((Real(1) - fx) * p00 + fx * p10)
         + fy * ((Real(1) - fx) * p01 + fx * p11);
  }

  SD9_HD void inject_acoustic(Real x, Real y, Real amp) {
    int ix = int(sd9_clamp(x / cfg.width * Real(W9_ACOUSTIC_G), Real(0), Real(W9_ACOUSTIC_G - 1)));
    int iy = int(sd9_clamp(y / cfg.height * Real(W9_ACOUSTIC_G), Real(0), Real(W9_ACOUSTIC_G - 1)));
    ac_src[iy * W9_ACOUSTIC_G + ix] += amp;
  }

  // Exact 2D ray-circle intersection (returns closest hit distance <= max_d, else max_d)
  SD9_HD static inline Real ray_circle(
      Real ox, Real oy, Real dx, Real dy, Real cx, Real cy, Real r, Real max_d) {
    Real fx = ox - cx, fy = oy - cy;
    Real b = fx * dx + fy * dy;
    Real c = fx * fx + fy * fy - r * r;
    Real disc = b * b - c;
    if (disc < Real(0)) return max_d;
    Real s = std::sqrt(disc);
    Real t = -b - s;
    if (t < Real(0)) t = -b + s;
    if (t > Real(0.01) && t < max_d) return t;
    return max_d;
  }

  // Compute raw 32 physical sensor readings for agent `ai` (before perm_all)
  SD9_HD void sense_raw(int ai, Real *raw_s) const {
    for (int i = 0; i < W9_N_SENS; ++i) raw_s[i] = Real(0);
    const OrganismBody &ag = agents[ai];
    if (!ag.alive) return;

    // 1. 6 ray-cast optic rays with true physical rock & agent occlusion [0..17]
    static constexpr Real ray_offs[W9_N_RAYS] = {
      Real(-0.87266), Real(-0.52360), Real(-0.17453),
      Real(0.17453),  Real(0.52360),  Real(0.87266)
    };
    const Real max_view = Real(16.0);
    for (int r = 0; r < W9_N_RAYS; ++r) {
      Real ang = ag.theta + ray_offs[r];
      Real dx = std::cos(ang), dy = std::sin(ang);
      Real best_d = max_view;
      Real hit_rgb[3] = {Real(0), Real(0), Real(0)};
      for (int oi = 0; oi < W9_MAX_OBJS; ++oi) {
        if (!objs[oi].active) continue;
        Real d = ray_circle(ag.x, ag.y, dx, dy, objs[oi].x, objs[oi].y, objs[oi].r, best_d);
        if (d < best_d) {
          best_d = d;
          for (int c = 0; c < 3; ++c) hit_rgb[c] = objs[oi].rgb[c];
        }
      }
      for (int aj = 0; aj < n_agents; ++aj) {
        if (aj == ai || !agents[aj].alive) continue;
        Real d = ray_circle(ag.x, ag.y, dx, dy, agents[aj].x, agents[aj].y, agents[aj].r_body, best_d);
        if (d < best_d) {
          best_d = d;
          for (int c = 0; c < 3; ++c) hit_rgb[c] = agents[aj].rgb[c];
        }
      }
      Real atten = (best_d < max_view) ? (Real(1) / (Real(1) + best_d * Real(0.25))) : Real(0);
      raw_s[r * 3 + 0] = hit_rgb[0] * atten;
      raw_s[r * 3 + 1] = hit_rgb[1] * atten;
      raw_s[r * 3 + 2] = hit_rgb[2] * atten;
    }

    // 2. Binaural chemical odor receptors [18..21]
    Real cth = std::cos(ag.theta), sth = std::sin(ag.theta);
    Real ant_lx = ag.x + cth * Real(0.6) - sth * Real(0.5);
    Real ant_ly = ag.y + sth * Real(0.6) + cth * Real(0.5);
    Real ant_rx = ag.x + cth * Real(0.6) + sth * Real(0.5);
    Real ant_ry = ag.y + sth * Real(0.6) - cth * Real(0.5);
    for (int oi = 0; oi < W9_MAX_OBJS; ++oi) {
      if (!objs[oi].active) continue;
      if (objs[oi].chem[0] == Real(0) && objs[oi].chem[1] == Real(0)) continue;
      Real dl2 = (objs[oi].x - ant_lx) * (objs[oi].x - ant_lx) + (objs[oi].y - ant_ly) * (objs[oi].y - ant_ly);
      Real dr2 = (objs[oi].x - ant_rx) * (objs[oi].x - ant_rx) + (objs[oi].y - ant_ry) * (objs[oi].y - ant_ry);
      Real wl = Real(1) / (Real(1) + dl2 * Real(0.08));
      Real wr = Real(1) / (Real(1) + dr2 * Real(0.08));
      raw_s[18] += objs[oi].chem[0] * wl;
      raw_s[19] += objs[oi].chem[1] * wl;
      raw_s[20] += objs[oi].chem[0] * wr;
      raw_s[21] += objs[oi].chem[1] * wr;
    }
    for (int k = 18; k < 22; ++k) raw_s[k] = sd9_tanh(raw_s[k]);

    // 3. Body & articulated limb proprioception [22..25]
    raw_s[22] = sd9_tanh(ag.vx * cth + ag.vy * sth);
    raw_s[23] = sd9_tanh(-ag.vx * sth + ag.vy * cth);
    raw_s[24] = sd9_tanh(ag.omega);
    raw_s[25] = sd9_tanh(ag.arm_ext - Real(1.0));

    // 4. Tactile contact impulses [26..27]
    raw_s[26] = sd9_tanh(ag.torso_touch);
    raw_s[27] = sd9_tanh(ag.limb_touch);

    // 5. Binaural acoustic ear membranes [28..31]
    Real ear_lx = ag.x - sth * Real(0.75), ear_ly = ag.y + cth * Real(0.75);
    Real ear_rx = ag.x + sth * Real(0.75), ear_ry = ag.y - cth * Real(0.75);
    Real pl = sample_acoustic(ac_curr, ear_lx, ear_ly);
    Real pr = sample_acoustic(ac_curr, ear_rx, ear_ry);
    Real pl_p = sample_acoustic(ac_prev, ear_lx, ear_ly);
    Real pr_p = sample_acoustic(ac_prev, ear_rx, ear_ry);
    raw_s[28] = sd9_tanh(pl);
    raw_s[29] = sd9_tanh(pr);
    raw_s[30] = sd9_tanh(pl - pl_p);
    raw_s[31] = sd9_tanh(pr - pr_p);
  }

  // Permute sensory wires into brain's unified boundary input vector x_brain[40]
  SD9_HD void build_brain_input(int ai, Real *x_brain) const {
    Real raw_s[W9_N_SENS];
    sense_raw(ai, raw_s);
    for (int i = 0; i < W9_N_BND; ++i) x_brain[i] = Real(0);
    const OrganismBody &ag = agents[ai];
    for (int s = 0; s < W9_N_SENS; ++s) x_brain[ag.perm_all[s]] = raw_s[s];
  }

  // Extract raw motor commands from brain's boundary outputs via perm_all
  SD9_HD void extract_motor_raw(int ai, const Real *h_bnd_out, Real *raw_m) const {
    const OrganismBody &ag = agents[ai];
    for (int m = 0; m < W9_N_MOT; ++m) raw_m[m] = h_bnd_out[ag.perm_all[W9_N_SENS + m]];
  }

  // Advance entire 2D physics + acoustics + digestion + energy conservation by 1 tick
  SD9_HD void step_world(const Real raw_motors[W9_MAX_AGENTS][W9_N_MOT], const Real brain_atp[W9_MAX_AGENTS]) {
    for (int i = 0; i < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++i) ac_src[i] = Real(0);

    // 1. Apply organism thrusters, articulated limbs, gripper, vocals & tidal flow
    Real muscle_cost[W9_MAX_AGENTS];
    Real damage_cost[W9_MAX_AGENTS];
    Real ingest_gain[W9_MAX_AGENTS];
    for (int a = 0; a < n_agents; ++a) {
      muscle_cost[a] = damage_cost[a] = ingest_gain[a] = Real(0);
      OrganismBody &ag = agents[a];
      ag.torso_touch = Real(0);
      ag.limb_touch  = Real(0);
      if (!ag.alive) continue;

      const Real *m = raw_motors[a];
      Real m2 = Real(0);
      for (int k = 0; k < W9_N_MOT; ++k) m2 += m[k] * m[k];
      muscle_cost[a] = cfg.c_muscle * m2;

      Real eff = ag.limb_health;
      Real thrust_fwd = Real(2.6) * eff * (m[0] + m[1]);
      Real torque_z   = Real(1.8) * eff * (m[1] - m[0]);
      Real thrust_lat = Real(1.4) * eff * m[2];
      Real cth = std::cos(ag.theta), sth = std::sin(ag.theta);

      // Tidal drift current (Stage 1+)
      Real tphase = Real(tick) * Real(0.015);
      Real vfx = Real(0.35) * std::sin(Real(6.2831853) * ag.y / cfg.height + tphase);
      Real vfy = Real(0.35) * std::cos(Real(6.2831853) * ag.x / cfg.width - tphase);

      ag.vx += cfg.dt * (thrust_fwd * cth - thrust_lat * sth - Real(1.6) * (ag.vx - vfx));
      ag.vy += cfg.dt * (thrust_fwd * sth + thrust_lat * cth - Real(1.6) * (ag.vy - vfy));
      ag.omega += cfg.dt * (torque_z - Real(2.5) * ag.omega);
      ag.x += cfg.dt * ag.vx;
      ag.y += cfg.dt * ag.vy;
      ag.theta += cfg.dt * ag.omega;

      // Articulated 2-link limb + gripper
      ag.arm_ang = sd9_clamp(ag.arm_ang + cfg.dt * Real(2.2) * eff * m[3], Real(-1.3), Real(1.3));
      ag.arm_ext = sd9_clamp(ag.arm_ext + cfg.dt * Real(1.8) * eff * m[4], Real(0.45), Real(1.85));
      ag.grip_force = m[5];

      Real tip_ang = ag.theta + ag.arm_ang;
      Real tip_x = ag.x + std::cos(tip_ang) * ag.arm_ext;
      Real tip_y = ag.y + std::sin(tip_ang) * ag.arm_ext;

      // Gripper grasp/release & rigid-body tip contact (enables crevice reach & shell cracking!)
      if (ag.grip_force < Real(-0.15)) ag.grasped_obj = -1;
      if (ag.grasped_obj >= 0 && (!objs[ag.grasped_obj].active || !objs[ag.grasped_obj].is_movable)) {
        ag.grasped_obj = -1;
      }
      if (ag.grasped_obj < 0 && ag.grip_force > Real(0.15)) {
        Real best_d2 = Real(0.85 * 0.85);
        int best_oi = -1;
        for (int oi = 0; oi < W9_MAX_OBJS; ++oi) {
          if (!objs[oi].active || !objs[oi].is_movable) continue;
          Real dx = objs[oi].x - tip_x, dy = objs[oi].y - tip_y;
          Real d2 = dx * dx + dy * dy;
          if (d2 < best_d2) { best_d2 = d2; best_oi = oi; }
        }
        ag.grasped_obj = best_oi;
      }
      if (ag.grasped_obj >= 0) {
        WorldObject &go = objs[ag.grasped_obj];
        Real dx = tip_x - go.x, dy = tip_y - go.y;
        Real fx = Real(6.0) * dx - Real(1.5) * (go.vx - ag.vx);
        Real fy = Real(6.0) * dy - Real(1.5) * (go.vy - ag.vy);
        go.vx += cfg.dt * go.inv_m * fx;
        go.vy += cfg.dt * go.inv_m * fy;
        ag.limb_touch += std::sqrt(dx * dx + dy * dy);
      }

      // Vocal muscles -> continuous 2D acoustic pressure injection (Stage 6+)
      Real v_amp  = sd9_abs(m[6]);
      Real v_freq = Real(0.35) + Real(1.25) * sd9_sig(m[7]);
      ag.vocal_phase += v_freq;
      if (v_amp > Real(0.01)) {
        inject_acoustic(ag.x, ag.y, Real(0.8) * v_amp * std::sin(ag.vocal_phase));
      }

      // Arena elastic walls + impact damage
      if (ag.x < ag.r_body) {
        Real imp = -ag.vx; ag.x = ag.r_body; ag.vx = Real(0.4) * imp;
        ag.torso_touch += imp;
        if (imp > Real(1.5)) damage_cost[a] += Real(0.6) * (imp - Real(1.5));
      } else if (ag.x > cfg.width - ag.r_body) {
        Real imp = ag.vx; ag.x = cfg.width - ag.r_body; ag.vx = Real(-0.4) * imp;
        ag.torso_touch += imp;
        if (imp > Real(1.5)) damage_cost[a] += Real(0.6) * (imp - Real(1.5));
      }
      if (ag.y < ag.r_body) {
        Real imp = -ag.vy; ag.y = ag.r_body; ag.vy = Real(0.4) * imp;
        ag.torso_touch += imp;
        if (imp > Real(1.5)) damage_cost[a] += Real(0.6) * (imp - Real(1.5));
      } else if (ag.y > cfg.height - ag.r_body) {
        Real imp = ag.vy; ag.y = cfg.height - ag.r_body; ag.vy = Real(-0.4) * imp;
        ag.torso_touch += imp;
        if (imp > Real(1.5)) damage_cost[a] += Real(0.6) * (imp - Real(1.5));
      }

      // Slow natural limb healing
      ag.limb_health = sd9_clamp(ag.limb_health + Real(0.002), Real(0.35), Real(1.0));
    }

    // 2. Object dynamics (prey fleeing, predator chasing, drag, wall bounce)
    for (int oi = 0; oi < W9_MAX_OBJS; ++oi) {
      WorldObject &o = objs[oi];
      if (!o.active || o.inv_m == Real(0)) continue;

      if (o.flee_speed > Real(0) || o.chase_speed > Real(0)) {
        Real best_d2 = Real(10.0 * 10.0);
        int near_a = -1;
        for (int a = 0; a < n_agents; ++a) {
          if (!agents[a].alive) continue;
          Real dx = agents[a].x - o.x, dy = agents[a].y - o.y;
          Real d2 = dx * dx + dy * dy;
          if (d2 < best_d2) { best_d2 = d2; near_a = a; }
        }
        if (near_a >= 0) {
          Real dx = agents[near_a].x - o.x, dy = agents[near_a].y - o.y;
          Real inv_d = Real(1) / std::sqrt(best_d2 + Real(1e-6));
          if (o.flee_speed > Real(0)) {
            o.vx -= cfg.dt * o.flee_speed * dx * inv_d;
            o.vy -= cfg.dt * o.flee_speed * dy * inv_d;
          } else {
            o.vx += cfg.dt * o.chase_speed * dx * inv_d;
            o.vy += cfg.dt * o.chase_speed * dy * inv_d;
          }
        }
      }

      o.vx *= Real(0.88);
      o.vy *= Real(0.88);
      o.x = sd9_clamp(o.x + cfg.dt * o.vx, o.r, cfg.width - o.r);
      o.y = sd9_clamp(o.y + cfg.dt * o.vy, o.r, cfg.height - o.r);
    }

    // 3. Pairwise object-object rigid-body collisions & Newtonian shell cracking!
    for (int i = 0; i < W9_MAX_OBJS; ++i) {
      if (!objs[i].active) continue;
      for (int j = i + 1; j < W9_MAX_OBJS; ++j) {
        if (!objs[j].active) continue;
        if (objs[i].inv_m == Real(0) && objs[j].inv_m == Real(0)) continue;
        Real dx = objs[j].x - objs[i].x, dy = objs[j].y - objs[i].y;
        Real min_d = objs[i].r + objs[j].r;
        Real d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;
        Real d = std::sqrt(d2 + Real(1e-8));
        Real nx = dx / d, ny = dy / d;
        Real pen = min_d - d;
        Real inv_sum = objs[i].inv_m + objs[j].inv_m;
        objs[i].x -= nx * pen * (objs[i].inv_m / inv_sum);
        objs[i].y -= ny * pen * (objs[i].inv_m / inv_sum);
        objs[j].x += nx * pen * (objs[j].inv_m / inv_sum);
        objs[j].y += ny * pen * (objs[j].inv_m / inv_sum);

        Real rvn = (objs[j].vx - objs[i].vx) * nx + (objs[j].vy - objs[i].vy) * ny;
        if (rvn < Real(0)) {
          Real J = -Real(1.5) * rvn / inv_sum;
          objs[i].vx -= J * objs[i].inv_m * nx;
          objs[i].vy -= J * objs[i].inv_m * ny;
          objs[j].vx += J * objs[j].inv_m * nx;
          objs[j].vy += J * objs[j].inv_m * ny;
          // Pure Newtonian momentum shell cracking + acoustic impact click!
          if (objs[i].shell_hp > Real(0) && J > objs[i].crack_impulse) {
            objs[i].shell_hp -= (J - objs[i].crack_impulse);
            inject_acoustic(objs[i].x, objs[i].y, Real(0.9));
          }
          if (objs[j].shell_hp > Real(0) && J > objs[j].crack_impulse) {
            objs[j].shell_hp -= (J - objs[j].crack_impulse);
            inject_acoustic(objs[j].x, objs[j].y, Real(0.9));
          }
        }
      }
    }

    // 4. Organism-object collisions, predator damage & physical ingestion into stomach
    for (int a = 0; a < n_agents; ++a) {
      OrganismBody &ag = agents[a];
      if (!ag.alive) continue;
      for (int oi = 0; oi < W9_MAX_OBJS; ++oi) {
        WorldObject &o = objs[oi];
        if (!o.active) continue;
        Real dx = o.x - ag.x, dy = o.y - ag.y;
        Real min_d = ag.r_body + o.r;
        Real d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;

        // Unarmored edible object overlapping mouth -> physical ingestion into delayed stomach!
        if (o.is_edible && o.shell_hp <= Real(0)) {
          for (int s = 0; s < W9_MAX_STOMACH; ++s) {
            if (!ag.stomach[s].used) {
              ag.stomach[s].used = 1;
              ag.stomach[s].release_tick = tick + uint64_t(o.dig_delay);
              ag.stomach[s].energy_payload = o.food_energy;
              break;
            }
          }
          if (o.food_energy > Real(0)) ag.food_eaten++; else ag.toxin_eaten++;
          if (ag.grasped_obj == oi) ag.grasped_obj = -1;
          o.active = 0;
          continue;
        }

        // Rigid-body contact push + predator damage + direct impact shell cracking
        Real d = std::sqrt(d2 + Real(1e-8));
        Real nx = dx / d, ny = dy / d;
        Real pen = min_d - d;
        Real ag_inv_m = Real(1.0);
        Real inv_sum = ag_inv_m + o.inv_m;
        ag.x -= nx * pen * (ag_inv_m / inv_sum);
        ag.y -= ny * pen * (ag_inv_m / inv_sum);
        o.x  += nx * pen * (o.inv_m / inv_sum);
        o.y  += ny * pen * (o.inv_m / inv_sum);

        Real rvn = (o.vx - ag.vx) * nx + (o.vy - ag.vy) * ny;
        if (rvn < Real(0)) {
          Real J = -Real(1.4) * rvn / inv_sum;
          ag.vx -= J * ag_inv_m * nx;
          ag.vy -= J * ag_inv_m * ny;
          o.vx  += J * o.inv_m * nx;
          o.vy  += J * o.inv_m * ny;
          ag.torso_touch += J;
          if (o.shell_hp > Real(0) && J > o.crack_impulse) {
            o.shell_hp -= (J - o.crack_impulse);
            if (o.shell_hp <= Real(0)) ag.shells_cracked++;
            inject_acoustic(o.x, o.y, Real(0.8));
          }
        }
        if (o.contact_dmg > Real(0)) {
          damage_cost[a] += o.contact_dmg;
          ag.limb_health = sd9_clamp(ag.limb_health - Real(0.15), Real(0.35), Real(1.0));
        }
      }
    }

    // 4b. Elastic organism-organism collisions (Stage 5/6 physical coexistence)
    for (int a = 0; a < n_agents; ++a) {
      if (!agents[a].alive) continue;
      for (int b = a + 1; b < n_agents; ++b) {
        if (!agents[b].alive) continue;
        Real dx = agents[b].x - agents[a].x, dy = agents[b].y - agents[a].y;
        Real min_d = agents[a].r_body + agents[b].r_body;
        Real d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;
        Real d = std::sqrt(d2 + Real(1e-8));
        Real nx = dx / d, ny = dy / d;
        Real pen = Real(0.5) * (min_d - d);
        agents[a].x -= nx * pen; agents[a].y -= ny * pen;
        agents[b].x += nx * pen; agents[b].y += ny * pen;
        Real rvn = (agents[b].vx - agents[a].vx) * nx + (agents[b].vy - agents[a].vy) * ny;
        if (rvn < Real(0)) {
          Real J = -Real(0.6) * rvn;
          agents[a].vx -= J * nx; agents[a].vy -= J * ny;
          agents[b].vx += J * nx; agents[b].vy += J * ny;
          agents[a].torso_touch += J; agents[b].torso_touch += J;
        }
      }
    }

    // 5. Step 2D damped acoustic pressure field (leapfrog PDE, scatters/diffracts around rocks)
    Real ac_next[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
    const Real c2_open = Real(0.20), damp_open = Real(0.08);
    for (int gy = 0; gy < W9_ACOUSTIC_G; ++gy) {
      for (int gx = 0; gx < W9_ACOUSTIC_G; ++gx) {
        int id = gy * W9_ACOUSTIC_G + gx;
        Real c2 = ac_rock[id] ? Real(0.04) : c2_open;
        Real damp = ac_rock[id] ? Real(0.45) : damp_open;
        Real p = ac_curr[id], pp = ac_prev[id];
        Real pl = ac_curr[gy * W9_ACOUSTIC_G + (gx > 0 ? gx - 1 : 0)];
        Real pr = ac_curr[gy * W9_ACOUSTIC_G + (gx + 1 < W9_ACOUSTIC_G ? gx + 1 : gx)];
        Real pu = ac_curr[(gy > 0 ? gy - 1 : 0) * W9_ACOUSTIC_G + gx];
        Real pd = ac_curr[(gy + 1 < W9_ACOUSTIC_G ? gy + 1 : gy) * W9_ACOUSTIC_G + gx];
        Real lap = pl + pr + pu + pd - Real(4) * p;
        ac_next[id] = sd9_clamp((Real(2) - damp) * p - (Real(1) - damp) * pp + c2 * lap + ac_src[id],
                                Real(-5), Real(5));
      }
    }
    for (int i = 0; i < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++i) {
      ac_prev[i] = ac_curr[i];
      ac_curr[i] = ac_next[i];
    }

    // 6. Delayed digestion release & ONE immutable physical energy conservation update
    tick++;
    for (int a = 0; a < n_agents; ++a) {
      OrganismBody &ag = agents[a];
      if (!ag.alive) continue;
      for (int s = 0; s < W9_MAX_STOMACH; ++s) {
        if (ag.stomach[s].used && ag.stomach[s].release_tick <= tick) {
          ingest_gain[a] += ag.stomach[s].energy_payload;
          ag.stomach[s].used = 0;
        }
      }
      Real dE = ingest_gain[a] - cfg.c_basal - muscle_cost[a] - brain_atp[a] - damage_cost[a];
      ag.energy            += dE;
      ag.last_dE            = dE;
      ag.cum_net_energy    += dE;
      ag.total_ingested    += ingest_gain[a];
      ag.total_basal_cost  += cfg.c_basal;
      ag.total_muscle_cost += muscle_cost[a];
      ag.total_brain_atp   += brain_atp[a];
      ag.total_damage      += damage_cost[a];
      ag.ticks_alive++;

      if (ag.energy <= Real(0)) {
        ag.energy = Real(0);
        ag.alive  = 0;
      } else if (ag.energy >= cfg.repro_threshold) {
        ag.repro_count++;
        ag.energy -= cfg.repro_cost;
      }
    }

    // 7. Continuous ecological nutrient/toxin respawn (modulated by Stage 4+ seasons)
    Real season_mult = (cfg.max_stage >= 4)
        ? (Real(0.55) + Real(0.45) * std::cos(Real(6.2831853) * Real(tick) / Real(600.0)))
        : Real(1.0);
    if (rand_u01() < Real(0.08) * season_mult) {
      for (int oi = 0; oi < 28 && oi < W9_MAX_OBJS; ++oi) {
        if (!objs[oi].active) {
          spawn_food_or_toxin(oi, (oi < 14), false);
          break;
        }
      }
    }
  }
};

} // namespace streamdna9
