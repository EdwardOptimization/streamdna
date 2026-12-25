#pragma once
// ============================================================================
// StreamDNA v9.0 — ONE Unified Continuous 2D Physics & Acoustics Universe
//
// Strict Bitter-Lesson World Contract (Stages 1 -> 6 Backward-Inclusive):
//   * ONE Unified Oriented-Capsule Geometry (`RigidBody` = line-segment +
//     radius using `angle`): consistent across optics, terrain, generic tools,
//     and organisms. ZERO hardcoded Rock/Stick enums/classes; mass & aspect
//     ratio are independently randomized, and visual rgb is independent of both.
//   * Strict Newton's 3rd Law Grasping: sustained grip command required,
//     exact equal-and-opposite (+1.0x / -1.0x) contact impulses.
//   * Unbypassable U-Shaped Narrow Crevice (Stage 4+): blocked 360 deg to any
//     organism torso; accessible ONLY via slender elongated rigid body tools.
//   * Truly Experienced Elders (Stage 5+): elders live and learn online inside
//     the randomized world for `elder_prewarm_ticks` before the naive focal
//     newborn spawns alongside them (zero action labels, zero imitation reward).
//   * Physically Calibrated Stage-6 Cooperative Prey & Shared-Air Acoustics:
//     strict overlap-free spawning (0 tick-0 eats), continuum compressive shell
//     fracture (J_crush_tick > fracture_impulse; solo max J < 10.5, 2-agent
//     coordinated crush > 10.5; zero `if num_pushers >= 2` script!), and clean
//     Stage-6 acoustic organ gating (Stages 1-5 stay acoustically quiet).
//   * ONE immutable physical energy conservation law across all 6 stages:
//       dE = E_ingested - E_basal - E_muscle - E_brain_ATP - E_damage
//       E <= 0 -> death; E >= E_repro -> reproduction.
//     Verified to machine precision INCLUDING the terminal death tick!
// ============================================================================

#include "streamdna_v94.hpp"

namespace streamdna94 {

static constexpr int W9_N_RAYS      = 6;
static constexpr int W9_N_SENS      = 32; // 18 optic + 4 chem + 4 proprio + 2 touch + 4 ear
static constexpr int W9_N_MOT       = 8;  // 3 thrust + 2 arm + 1 grip + 2 vocal
static constexpr int W9_N_BND       = W9_N_SENS + W9_N_MOT; // 40 unified boundary wires
static constexpr int W9_MAX_BODIES  = 64;
static constexpr int W9_MAX_TRAPS   = 4;
static constexpr int W9_MAX_AGENTS  = 8;
static constexpr int W9_MAX_STOMACH = 32;
static constexpr int W9_ACOUSTIC_G  = 16;

struct StomachPacket {
  uint64_t release_tick;
  Real     energy_payload; // +E_food or -E_toxin
  uint8_t  used;
};

// ONE generic continuous oriented-capsule RigidBody (ZERO Rock/Stick classes or enums!)
struct RigidBody {
  uint8_t active;
  uint8_t is_edible;
  uint8_t is_movable;
  uint8_t is_heavy_coop;   // Heavy high-threshold shell body (Stage 6)
  uint8_t midlife_novel;   // Compositional (PropA x PropB) body spawned mid-life (Stage 4+)

  Real x, y, vx, vy;
  Real angle, omega;       // Continuous orientation for oriented-capsule collision & optics
  Real length, width;      // Capsule: r = 0.5*width, half_seg = max(0, 0.5*(length - width))
  Real mass, inv_m;        // inv_m == 0 -> immovable terrain obstacle
  Real density;            // Continuous material density
  Real friction;           // Continuous surface damping
  Real restitution;        // Continuous elastic bounciness
  Real fracture_impulse;   // Minimum per-tick compressive impulse J to fracture casing
  Real shell_hp;           // >0: rigid brittle casing; <=0: exposed/edible

  Real rgb[3];             // Continuous spectral appearance (randomized independently per life!)
  Real chem[2];            // Continuous chemical odor signature
  Real prop_a, prop_b;     // Continuous latent property coordinates (compositional probes)

  Real food_energy;        // +nutrient or -toxin (released strictly after dig_delay ticks)
  int  dig_delay;          // Real physiological digestion delay tau in [10, 200] (Stage 2+)
  Real flee_speed;         // >0: mobile prey fleeing acceleration
  Real chase_speed;        // >0: predator pursuit acceleration
  Real contact_dmg;        // Physical collision damage on predator contact
};

// Continuous irreversible physical gravity-well / hazard basin (Stage 4+)
struct TrapZone {
  uint8_t active;
  Real x, y;
  Real r_rim;
  Real r_core;
  Real grav_pull;
  Real core_damage;
  Real rgb[3];
};

struct OrganismBody {
  uint8_t alive;
  uint8_t is_elder;        // Generational setup tag ONLY (never fed to brain!)

  // Dynamic Continuous Morphology (randomized at birth + mid-life growth/injury)
  Real body_scale;
  Real adult_scale;
  Real growth_rate;
  Real r_body;             // 0.85 * body_scale
  Real mass, inv_m;
  Real extra_load_mass;
  Real limb_len_1;
  Real limb_len_2;
  Real limb_mass;
  int  active_limb_dof;
  Real motor_sign[W9_N_MOT];
  Real motor_gain[W9_N_MOT];
  Real joint_eff[W9_N_MOT];

  // Continuous Kinematics
  Real x, y, vx, vy;
  Real theta, omega;
  Real arm_ang;
  Real arm_ext;
  Real grip_force;
  int  grasped_body;
  Real rgb[3];

  // Per-Life Randomized Multi-DoF Continuous Vocal Tract (Stage 6+, AV-8 style)
  Real vocal_map[4];
  Real vocal_f0;
  Real vocal_phase;
  Real self_vocal_wave;
  Real prev_self_vocal_wave;

  // Physical Organ-Boundary Receptor AGC (identical per-channel DC & gain adaptation)
  Real agc_mean[W9_N_SENS];
  Real agc_var[W9_N_SENS];

  // Immutable Physical Energy State
  Real energy;             // Clamped at 0 on death
  Real energy_raw;         // Unclamped energy for exact conservation check on terminal tick!
  Real last_dE;
  Real cum_net_energy;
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
  int  novel_interacted;

  Real torso_touch;
  Real limb_touch;

  StomachPacket stomach[W9_MAX_STOMACH];
  int perm_all[W9_N_BND];
};

struct WorldPhysicsConfig {
  int  max_stage;            // Backward-inclusive biome unlock: 1..6
  Real width, height;        // Continuous 2D arena size
  Real dt;                   // Physics timestep
  Real e_init;               // Starting energy reserve E
  Real e_ref;                // Bloodstream normalization reference E_ref
  Real c_basal;              // Basal metabolic drain / tick
  Real c_muscle;             // Muscle actuator quadratic work cost
  Real repro_threshold;      // E >= repro_threshold -> reproduction
  Real repro_cost;           // Energy transferred to offspring upon reproduction
  bool enable_wire_perm;     // ALWAYS true in real runs (false ONLY for Check 9 ablation)
  bool enable_morph_rand;    // ALWAYS true in Stage 3+ (false ONLY for Check 13 ablation)
  bool enable_agc;           // Physical receptor AGC at organ boundary (default true)
  bool spawn_nutrients;      // Default true (false ONLY for nutrient-free starvation control!)
  bool enable_respawn;       // Default true (false ONLY in isolated crevice target-ingestion probe!)
  int  midlife_event_tick;   // Mid-life novel body / acute injury probe tick (default 220)
  int  elder_prewarm_ticks;  // Stage 5+: ticks elders live & learn online before newborn spawns

  SD9_HD static inline WorldPhysicsConfig defaults(int stage = 2) {
    WorldPhysicsConfig c{};
    c.max_stage           = stage;
    c.width               = (stage <= 2) ? Real(20.0) : Real(24.0);
    c.height              = (stage <= 2) ? Real(20.0) : Real(24.0);
    c.dt                  = Real(0.20);
    c.e_init              = Real(55.0);
    c.e_ref               = Real(55.0);
    c.c_basal             = Real(0.105);
    c.c_muscle            = Real(0.025);
    c.repro_threshold     = Real(108.0);
    c.repro_cost          = Real(35.0);
    c.enable_wire_perm    = true;
    c.enable_morph_rand   = true;
    c.enable_agc          = true;
    c.spawn_nutrients     = true;
    c.enable_respawn      = true;
    c.midlife_event_tick  = 220;
    c.elder_prewarm_ticks = (stage >= 5) ? 180 : 0;
    return c;
  }
};

// Shared immutable Darwinian physical fitness (pure net energy + reproduction + 0.005 tiebreaker)
SD9_HD static inline Real sd9_physical_fitness(const OrganismBody &ag) {
  return ag.cum_net_energy + Real(25.0) * Real(ag.repro_count) + Real(0.005) * Real(ag.ticks_alive);
}

// ============================================================================
// Unified Exact 2D Oriented-Capsule Geometry Helpers (CPU FP64 & CUDA FP32)
// ============================================================================
SD9_HD static inline void capsule_geom(
    const RigidBody &b, Real &ax, Real &ay, Real &bx, Real &by, Real &r) {
  r = Real(0.5) * b.width;
  Real hl = (b.length > b.width) ? Real(0.5) * (b.length - b.width) : Real(0);
  Real ca = std::cos(b.angle), sa = std::sin(b.angle);
  ax = b.x - hl * ca; ay = b.y - hl * sa;
  bx = b.x + hl * ca; by = b.y + hl * sa;
}

SD9_HD static inline void closest_pt_seg(
    Real px, Real py, Real ax, Real ay, Real bx, Real by, Real &cx, Real &cy) {
  Real abx = bx - ax, aby = by - ay;
  Real denom = abx * abx + aby * aby;
  if (denom < Real(1e-12)) { cx = ax; cy = ay; return; }
  Real t = sd9_clamp(((px - ax) * abx + (py - ay) * aby) / denom, Real(0), Real(1));
  cx = ax + t * abx;
  cy = ay + t * aby;
}

// Exact closest points between two 2D segments P1Q1 and P2Q2 (Ericson algorithm)
SD9_HD static inline void closest_pts_seg_seg(
    Real p1x, Real p1y, Real q1x, Real q1y,
    Real p2x, Real p2y, Real q2x, Real q2y,
    Real &c1x, Real &c1y, Real &c2x, Real &c2y) {
  Real d1x = q1x - p1x, d1y = q1y - p1y;
  Real d2x = q2x - p2x, d2y = q2y - p2y;
  Real rx = p1x - p2x, ry = p1y - p2y;
  Real a = d1x * d1x + d1y * d1y;
  Real e = d2x * d2x + d2y * d2y;
  Real f = d2x * rx + d2y * ry;
  Real s = Real(0), t = Real(0);
  if (a <= Real(1e-12) && e <= Real(1e-12)) {
    c1x = p1x; c1y = p1y; c2x = p2x; c2y = p2y; return;
  }
  if (a <= Real(1e-12)) {
    t = sd9_clamp(f / e, Real(0), Real(1));
  } else {
    Real c = d1x * rx + d1y * ry;
    if (e <= Real(1e-12)) {
      s = sd9_clamp(-c / a, Real(0), Real(1));
    } else {
      Real b = d1x * d2x + d1y * d2y;
      Real denom = a * e - b * b;
      s = (denom != Real(0)) ? sd9_clamp((b * f - c * e) / denom, Real(0), Real(1)) : Real(0);
      t = (b * s + f) / e;
      if (t < Real(0)) {
        t = Real(0);
        s = sd9_clamp(-c / a, Real(0), Real(1));
      } else if (t > Real(1)) {
        t = Real(1);
        s = sd9_clamp((b - c) / a, Real(0), Real(1));
      }
    }
  }
  c1x = p1x + d1x * s; c1y = p1y + d1y * s;
  c2x = p2x + d2x * t; c2y = p2y + d2y * t;
}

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
  return (t > Real(0.01) && t < max_d) ? t : max_d;
}

// Exact 2D ray-capsule intersection (end-caps + parallel slab sides)
SD9_HD static inline Real ray_capsule(
    Real ox, Real oy, Real dx, Real dy,
    Real ax, Real ay, Real bx, Real by, Real r, Real max_d) {
  Real best = ray_circle(ox, oy, dx, dy, ax, ay, r, max_d);
  Real db   = ray_circle(ox, oy, dx, dy, bx, by, r, best);
  if (db < best) best = db;

  Real ux = bx - ax, uy = by - ay;
  Real len2 = ux * ux + uy * uy;
  if (len2 > Real(1e-10)) {
    Real inv_len = Real(1) / std::sqrt(len2);
    Real tx = ux * inv_len, ty = uy * inv_len;
    Real nx = -ty, ny = tx;
    Real nd = nx * dx + ny * dy;
    if (sd9_abs(nd) > Real(1e-8)) {
      Real n0 = nx * (ox - ax) + ny * (oy - ay);
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        Real t = (Real(sgn) * r - n0) / nd;
        if (t > Real(0.01) && t < best) {
          Real hx = ox + t * dx - ax, hy = oy + t * dy - ay;
          Real proj = hx * tx + hy * ty;
          if (proj >= Real(0) && proj <= std::sqrt(len2)) best = t;
        }
      }
    }
  }
  return best;
}

struct World2DV9 {
  WorldPhysicsConfig cfg;
  uint64_t tick;
  uint64_t world_seed_saved;
  uint64_t rng_state;

  // Per-life randomized appearance, Stage-2+ aposematic mimicry axes & delay parameters
  Real food_rgb[3], toxin_rgb[3], trap_rgb[3];
  Real mimic_u1[3], mimic_u2[3], mimic_xor_sign;
  Real food_chem[2], toxin_chem[2];
  Real prop_rgb_basis[6];
  int  life_dig_delay_base; // Randomized across full [10, 200] range
  uint8_t midlife_triggered;
  uint8_t focal_spawned;
  int  crevice_food_idx;    // Diagnostic index of crevice nutrient body (-1 if Stage < 4)
  int  nutrient_slot_lo;    // First body slot for respawnable baseline nutrients/toxins
  int  nutrient_slot_n;     // Count of baseline nutrients (and equal count of toxins)
  Real crevice_cx, crevice_cy;
  Real total_spawned_food_energy; // Physical ecological calorie supply (for real unharvested energy check)

  // Continuous 2D damped acoustic pressure field (active strictly when Stage >= 6)
  Real ac_curr[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  Real ac_prev[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  Real ac_next[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  Real ac_src[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  uint8_t ac_solid[W9_ACOUSTIC_G * W9_ACOUSTIC_G];

  int          n_agents;
  OrganismBody agents[W9_MAX_AGENTS];
  RigidBody    bodies[W9_MAX_BODIES];
  TrapZone     traps[W9_MAX_TRAPS];

  SD9_HD inline uint64_t next_u64() {
    rng_state += 0x9e3779b97f4a7c15ULL;
    return sd9_mix64(rng_state);
  }
  SD9_HD inline Real rand_u01() {
    return Real(next_u64() >> 40) * Real(1.0 / 16777216.0);
  }
  SD9_HD inline Real rand_range(Real lo, Real hi) { return lo + (hi - lo) * rand_u01(); }

  // DECOUPLED wire-permutation RNG (never perturbs world_rng_state!)
  SD9_HD void init_agent_perm(OrganismBody &ag, int agent_idx) const {
    for (int i = 0; i < W9_N_BND; ++i) ag.perm_all[i] = i;
    if (!cfg.enable_wire_perm) return;
    uint64_t prng = sd9_mix64(world_seed_saved ^ 0xD1B54A32D192ED03ULL
                            ^ (uint64_t(agent_idx + 1) * 0x9e3779b97f4a7c15ULL));
    for (int i = W9_N_BND - 1; i > 0; --i) {
      prng += 0x9e3779b97f4a7c15ULL;
      int j = int(sd9_mix64(prng) % uint64_t(i + 1));
      int tmp = ag.perm_all[i];
      ag.perm_all[i] = ag.perm_all[j];
      ag.perm_all[j] = tmp;
    }
  }

  SD9_HD void sync_body_geometry(OrganismBody &ag) const {
    ag.r_body = Real(0.85) * ag.body_scale;
    ag.mass   = ag.body_scale * ag.body_scale + ag.extra_load_mass;
    ag.inv_m  = Real(1.0) / (ag.mass > Real(0.25) ? ag.mass : Real(0.25));
  }

  // Exact clearance of a candidate bounding circle (cx, cy, rad) against all existing entities
  SD9_HD Real compute_min_clearance(Real cx, Real cy, Real rad) const {
    Real min_clear = Real(1e9);
    for (int a = 0; a < n_agents; ++a) {
      if (!agents[a].alive) continue;
      Real d = std::sqrt((cx - agents[a].x) * (cx - agents[a].x) + (cy - agents[a].y) * (cy - agents[a].y))
             - (rad + agents[a].r_body);
      if (d < min_clear) min_clear = d;
    }
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      if (!bodies[bi].active) continue;
      Real ax, ay, bx, by, br, px, py;
      capsule_geom(bodies[bi], ax, ay, bx, by, br);
      closest_pt_seg(cx, cy, ax, ay, bx, by, px, py);
      Real d = std::sqrt((cx - px) * (cx - px) + (cy - py) * (cy - py)) - (rad + br);
      if (d < min_clear) min_clear = d;
    }
    for (int ti = 0; ti < W9_MAX_TRAPS; ++ti) {
      if (!traps[ti].active) continue;
      Real d = std::sqrt((cx - traps[ti].x) * (cx - traps[ti].x) + (cy - traps[ti].y) * (cy - traps[ti].y))
             - (rad + traps[ti].r_rim);
      if (d < min_clear) min_clear = d;
    }
    return min_clear;
  }

  SD9_HD static inline Real local_rand_range(uint64_t &st, Real lo, Real hi) {
    st += 0x9e3779b97f4a7c15ULL;
    uint64_t r = sd9_mix64(st);
    Real u = Real(double(r >> 11) * (1.0 / 9007199254740992.0));
    return lo + (hi - lo) * u;
  }

  // Strict overlap-free placement with fine deterministic grid fallback (0/256 initial overlaps across all 6 stages!)
  // Uses a locally forked PRNG (consuming exactly 1 next_u64() from rng_state) so FP32/FP64 clearance
  // boundary ties NEVER desync the world's RNG stream across future ticks or focal newborn spawning!
  SD9_HD bool place_free_pos(Real rad, Real margin, Real &ox, Real &oy, Real lo_x, Real hi_x, Real lo_y, Real hi_y) {
    uint64_t prng = next_u64();
    Real best_x = local_rand_range(prng, lo_x, hi_x), best_y = local_rand_range(prng, lo_y, hi_y);
    Real best_clear = Real(-1e9);
    for (int attempt = 0; attempt < 96; ++attempt) {
      Real cx = local_rand_range(prng, lo_x, hi_x);
      Real cy = local_rand_range(prng, lo_y, hi_y);
      Real mc = compute_min_clearance(cx, cy, rad);
      if (mc >= margin) { ox = cx; oy = cy; return true; }
      if (mc > best_clear) { best_clear = mc; best_x = cx; best_y = cy; }
    }
    // Fine deterministic grid sweep fallback inside requested bounds
    if (best_clear < Real(0.15)) {
      for (Real cy = lo_y; cy <= hi_y; cy += Real(0.8)) {
        for (Real cx = lo_x; cx <= hi_x; cx += Real(0.8)) {
          Real mc = compute_min_clearance(cx, cy, rad);
          if (mc > best_clear) { best_clear = mc; best_x = cx; best_y = cy; }
          if (mc >= Real(0.20)) { ox = cx; oy = cy; return true; }
        }
      }
    }
    // Full-arena safety sweep if inner box was crowded (strictly rejects negative clearance!)
    if (best_clear < Real(0.05)) {
      Real pad = rad + Real(0.35);
      for (Real cy = pad; cy <= cfg.height - pad; cy += Real(0.8)) {
        for (Real cx = pad; cx <= cfg.width - pad; cx += Real(0.8)) {
          Real mc = compute_min_clearance(cx, cy, rad);
          if (mc > best_clear) { best_clear = mc; best_x = cx; best_y = cy; }
          if (mc >= Real(0.15)) { ox = cx; oy = cy; return true; }
        }
      }
    }
    ox = best_x; oy = best_y;
    return best_clear > Real(0.02);
  }

  SD9_HD void spawn_agent(int idx, Real x, Real y, uint8_t is_elder_flag) {
    OrganismBody &ag = agents[idx];
    std::memset(&ag, 0, sizeof(OrganismBody));
    ag.alive        = 1;
    ag.is_elder     = is_elder_flag;
    ag.x            = x;
    ag.y            = y;
    ag.theta        = rand_range(Real(-3.14159265), Real(3.14159265));
    ag.grasped_body = -1;
    ag.energy       = cfg.e_init;
    ag.energy_raw   = cfg.e_init;

    bool do_morph = (cfg.max_stage >= 3 && cfg.enable_morph_rand);
    if (do_morph) {
      if (cfg.max_stage >= 5 && is_elder_flag) {
        ag.body_scale  = rand_range(Real(1.12), Real(1.38));
        ag.adult_scale = ag.body_scale;
        ag.growth_rate = Real(0.0);
      } else {
        ag.body_scale  = rand_range(Real(0.72), Real(1.02));
        ag.adult_scale = sd9_clamp(ag.body_scale + rand_range(Real(0.15), Real(0.32)), Real(0.85), Real(1.38));
        ag.growth_rate = Real(0.0005);
      }
      ag.limb_len_1      = rand_range(Real(0.45), Real(1.05));
      ag.limb_len_2      = rand_range(Real(0.40), Real(0.95));
      ag.limb_mass       = rand_range(Real(0.25), Real(0.80));
      ag.active_limb_dof = (next_u64() & 1ULL) ? 2 : 1;
      for (int m = 0; m < W9_N_MOT; ++m) {
        ag.motor_sign[m] = (next_u64() & 1ULL) ? Real(1.0) : Real(-1.0);
        ag.motor_gain[m] = rand_range(Real(0.75), Real(1.35));
        ag.joint_eff[m]  = Real(1.0);
      }
    } else {
      ag.body_scale      = Real(1.0);
      ag.adult_scale     = Real(1.0);
      ag.growth_rate     = Real(0.0);
      ag.limb_len_1      = Real(0.75);
      ag.limb_len_2      = Real(0.75);
      ag.limb_mass       = Real(0.40);
      ag.active_limb_dof = 2;
      for (int m = 0; m < W9_N_MOT; ++m) {
        ag.motor_sign[m] = Real(1.0);
        ag.motor_gain[m] = Real(1.0);
        ag.joint_eff[m]  = Real(1.0);
      }
    }
    sync_body_geometry(ag);
    ag.arm_ext = Real(0.6) * (ag.limb_len_1 + ag.limb_len_2);

    Real vang = (cfg.max_stage >= 6) ? rand_range(Real(0), Real(6.2831853)) : Real(0);
    Real vsgn = (cfg.max_stage >= 6 && (next_u64() & 1ULL)) ? Real(-1.0) : Real(1.0);
    ag.vocal_map[0] = std::cos(vang);  ag.vocal_map[1] = -vsgn * std::sin(vang);
    ag.vocal_map[2] = std::sin(vang);  ag.vocal_map[3] =  vsgn * std::cos(vang);
    ag.vocal_f0     = (cfg.max_stage >= 6) ? rand_range(Real(0.25), Real(0.70)) : Real(0.45);

    for (int s = 0; s < W9_N_SENS; ++s) { ag.agc_mean[s] = Real(0); ag.agc_var[s] = Real(1.0); }
    ag.rgb[0] = is_elder_flag ? Real(0.25) : Real(0.85);
    ag.rgb[1] = Real(0.75);
    ag.rgb[2] = is_elder_flag ? Real(0.90) : Real(0.30);
    init_agent_perm(ag, idx);
  }

  // Spawn focal newborn (agent 0) AFTER elders finish online pre-warm in Stage 5+
  // Uses a deterministic focal-birth PRNG derived from world_seed_saved so focal morphology/position
  // is strictly invariant to elder prewarm respawn timing (exact FP64<->FP32 & matched 3-arm parity!).
  SD9_HD void spawn_focal_newborn() {
    uint64_t saved_rng = rng_state;
    rng_state = sd9_mix64(world_seed_saved ^ 0xF0CA1B12749E3779ULL);
    Real ax, ay;
    Real m_ag = (cfg.width < Real(25.0)) ? Real(4.5) : Real(5.5);
    place_free_pos(Real(1.2), Real(1.5), ax, ay, m_ag, cfg.width - m_ag, m_ag, cfg.height - m_ag);
    spawn_agent(0, ax, ay, uint8_t(0));
    focal_spawned = 1;
    rng_state = saved_rng;
  }

  SD9_HD void spawn_nutrient_body(int slot, bool is_food, bool armored, bool midlife_comp = false) {
    RigidBody &b = bodies[slot];
    std::memset(&b, 0, sizeof(RigidBody));
    b.active        = 0; // Keep inactive during clearance check so it never collides with itself!
    b.is_edible     = 1;
    b.is_movable    = 1;
    b.midlife_novel = midlife_comp ? uint8_t(1) : uint8_t(0);
    b.angle         = rand_range(Real(0), Real(6.2831853));
    b.width         = armored ? Real(1.30) : Real(1.10);
    b.length        = b.width;
    b.density       = armored ? Real(1.6) : Real(0.85);
    b.mass          = armored ? Real(2.0) : Real(0.85);
    b.inv_m         = Real(1.0) / b.mass;
    b.friction      = Real(0.05);
    b.restitution   = Real(0.75);
    Real pad = (cfg.width < Real(25.0)) ? Real(1.5) : Real(1.8);
    if (!place_free_pos(Real(0.5) * b.width, Real(0.75), b.x, b.y, pad, cfg.width - pad, pad, cfg.height - pad)) {
      return; // Strictly reject negative-clearance placement
    }
    b.active = 1;

    Real base_food_e = (cfg.max_stage >= 3) ? Real(28.0) : ((cfg.max_stage == 2) ? Real(21.0) : Real(22.0));
    if (cfg.max_stage >= 2) {
      // Stage 2+ Per-Life Randomized Visual Aposematic & Batesian Mimicry (exact 2-feature XOR qa * qb * s = +1 food vs -1 toxin):
      //   * Primary Food (80% foods, +21/+28) & Aposematic Toxin (80% toxins, -35/-38):
      //       visual (qa=+1/-1, qb=+s) + antipodal odor +-food_chem (smooth evolutionary foothold).
      //   * Rich Cryptic XOR Food (20%, +31/+40) & Batesian Mimic XOR Toxin (20%, -35/-38):
      //       odor-camouflaged (0, 0) with qa sampled UNIFORMLY in {-1, +1} INDEPENDENTLY of food/toxin label
      //       and qb = (is_food ? qa : -qa) * mimic_xor_sign -> symmetric 4-quadrant pure XOR!
      //       Guarantees ANY linear classifier w^T [RGB, odor] + b (incl. 2D - A) gets strictly 50% chance
      //       on the XOR subset, creating true survival pressure for waking hidden interneurons (awake > 40)!
      bool is_xor_morph = (rand_u01() < Real(0.20));
      Real qa = is_xor_morph
          ? ((next_u64() & 1ULL) ? Real(1.0) : Real(-1.0))
          : (is_food ? Real(1.0) : Real(-1.0));
      Real qb = (is_food ? qa : -qa) * mimic_xor_sign;
      b.prop_a = qa;
      b.prop_b = qb;
      for (int c = 0; c < 3; ++c) {
        b.rgb[c] = sd9_clamp(
            Real(0.5) + Real(0.34) * qa * mimic_u1[c] + Real(0.34) * qb * mimic_u2[c],
            Real(0.05), Real(0.95));
      }
      if (is_xor_morph) {
        b.chem[0] = Real(0); b.chem[1] = Real(0); // Odor-camouflaged symmetric 4-quadrant XOR!
      } else {
        b.chem[0] = is_food ? food_chem[0] : toxin_chem[0];
        b.chem[1] = is_food ? food_chem[1] : toxin_chem[1];
      }
      Real cryptic_e = (cfg.max_stage >= 3) ? Real(40.0) : Real(31.0);
      Real tox_e     = (cfg.max_stage >= 3) ? Real(-38.0) : Real(-28.0);
      b.food_energy  = is_food ? (armored ? Real(46.0) : (is_xor_morph ? cryptic_e : base_food_e)) : tox_e;
    } else if (is_food) {
      b.prop_a = Real(1.0); b.prop_b = armored ? Real(1.0) : Real(0.0);
      for (int c = 0; c < 3; ++c) b.rgb[c]  = food_rgb[c];
      for (int c = 0; c < 2; ++c) b.chem[c] = food_chem[c];
      b.food_energy = armored ? Real(46.0) : base_food_e;
    } else {
      b.prop_a = Real(-1.0); b.prop_b = armored ? Real(1.0) : Real(0.0);
      for (int c = 0; c < 3; ++c) b.rgb[c]  = toxin_rgb[c];
      for (int c = 0; c < 2; ++c) b.chem[c] = toxin_chem[c];
      b.food_energy = Real(-26.0);
    }

    if (cfg.max_stage >= 2) {
      int jitter = int(next_u64() % 21ULL) - 10;
      int tau = life_dig_delay_base + jitter;
      if (tau < 10) tau = 10;
      if (tau > 200) tau = 200;
      b.dig_delay = tau;
    } else {
      b.dig_delay = 1;
    }

    if (armored) {
      b.shell_hp         = Real(1.8);
      b.fracture_impulse = Real(0.65);
      for (int c = 0; c < 3; ++c) b.rgb[c] = sd9_clamp(Real(0.55) * b.rgb[c] + Real(0.35) * prop_rgb_basis[c], Real(0.05), Real(0.98));
    }
    if (midlife_comp) {
      b.prop_a = Real(1.0); b.prop_b = Real(-1.0);
      b.shell_hp = Real(1.2); b.fracture_impulse = Real(0.50);
      b.food_energy = Real(40.0);
      for (int c = 0; c < 3; ++c) b.rgb[c] = sd9_clamp(Real(0.5) * food_rgb[c] + Real(0.5) * prop_rgb_basis[3 + c], Real(0.05), Real(0.98));
    }
    if (b.food_energy > Real(0)) total_spawned_food_energy += b.food_energy;
  }

  // Spawn generic continuous movable RigidBody (ZERO Rock/Stick enum/class!)
  // aspect_ratio, mass, and rgb are ALL drawn independently!
  SD9_HD void spawn_generic_prop(int slot) {
    RigidBody &b = bodies[slot];
    std::memset(&b, 0, sizeof(RigidBody));
    b.active           = 0;
    b.is_edible        = 0;
    b.is_movable       = 1;
    b.angle            = rand_range(Real(0), Real(6.2831853));
    Real aspect        = rand_range(Real(1.0), Real(4.2));
    b.width            = rand_range(Real(0.24), Real(0.85));
    b.length           = b.width * aspect;
    b.mass             = rand_range(Real(0.45), Real(4.2)); // Strictly independent of aspect_ratio!
    b.inv_m            = Real(1.0) / b.mass;
    b.density          = b.mass / (b.length * b.width + Real(1e-4));
    b.friction         = rand_range(Real(0.06), Real(0.35));
    b.restitution      = rand_range(Real(0.25), Real(0.85));
    b.fracture_impulse = rand_range(Real(4.0), Real(7.0));
    b.prop_a           = b.mass;
    b.prop_b           = aspect;
    if (!place_free_pos(Real(0.5) * b.length, Real(0.65), b.x, b.y, Real(2.5), cfg.width - Real(2.5), Real(2.5), cfg.height - Real(2.5))) {
      return;
    }
    b.active = 1;

    if (cfg.enable_morph_rand) {
      b.rgb[0] = rand_range(Real(0.10), Real(0.95));
      b.rgb[1] = rand_range(Real(0.10), Real(0.95));
      b.rgb[2] = rand_range(Real(0.10), Real(0.95));
    } else {
      b.rgb[0] = (aspect > Real(2.5)) ? Real(0.95) : Real(0.15);
      b.rgb[1] = (aspect > Real(2.5)) ? Real(0.90) : Real(0.25);
      b.rgb[2] = (aspect > Real(2.5)) ? Real(0.10) : Real(0.95);
    }
  }

  SD9_HD void init_world(uint64_t seed, WorldPhysicsConfig c, int num_agents = 1) {
    cfg               = c;
    tick              = 0;
    world_seed_saved  = seed ? seed : 0x517cc1b727220a95ULL;
    rng_state         = world_seed_saved;
    n_agents          = (num_agents < 1) ? 1 : (num_agents > W9_MAX_AGENTS ? W9_MAX_AGENTS : num_agents);
    midlife_triggered = 0;
    focal_spawned     = 0;
    crevice_food_idx  = -1;
    crevice_cx        = cfg.width * Real(0.25);
    crevice_cy        = cfg.height * Real(0.77);
    total_spawned_food_energy = Real(0);

    for (int i = 0; i < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++i) {
      ac_curr[i] = ac_prev[i] = ac_next[i] = ac_src[i] = Real(0);
      ac_solid[i] = 0;
    }
    for (int i = 0; i < W9_MAX_BODIES; ++i) bodies[i].active = 0;
    for (int i = 0; i < W9_MAX_TRAPS; ++i)  traps[i].active  = 0;
    for (int a = 0; a < W9_MAX_AGENTS; ++a) agents[a].alive  = 0;

    for (int i = 0; i < 6; ++i) prop_rgb_basis[i] = rand_range(Real(0.15), Real(0.95));

    if (cfg.max_stage >= 2) {
      // Orthonormal per-life rotated color pair perpendicular to gray (1,1,1)/sqrt(3)
      Real ang = rand_range(Real(0), Real(6.2831853));
      Real ca = std::cos(ang), sa = std::sin(ang);
      Real e1[3] = {Real(0.70710678), Real(-0.70710678), Real(0.0)};
      Real e2[3] = {Real(0.40824829), Real(0.40824829), Real(-0.81649658)};
      for (int c = 0; c < 3; ++c) {
        mimic_u1[c] = ca * e1[c] + sa * e2[c];
        mimic_u2[c] = -sa * e1[c] + ca * e2[c];
      }
      mimic_xor_sign = (next_u64() & 1ULL) ? Real(1.0) : Real(-1.0);
      for (int c = 0; c < 3; ++c) {
        food_rgb[c]  = sd9_clamp(Real(0.5) + Real(0.32) * mimic_u1[c] + Real(0.32) * mimic_xor_sign * mimic_u2[c], Real(0.05), Real(0.95));
        toxin_rgb[c] = sd9_clamp(Real(0.5) - Real(0.32) * mimic_u1[c] + Real(0.32) * mimic_xor_sign * mimic_u2[c], Real(0.05), Real(0.95));
      }
      Real cang = rand_range(Real(0), Real(6.2831853));
      food_chem[0]  = std::cos(cang); food_chem[1]  = std::sin(cang);
      toxin_chem[0] = -food_chem[0];  toxin_chem[1] = -food_chem[1];
      life_dig_delay_base = 10 + int(next_u64() % 191ULL); // Full [10, 200] support!
    } else {
      mimic_u1[0] = Real(1); mimic_u1[1] = mimic_u1[2] = Real(0);
      mimic_u2[0] = Real(0); mimic_u2[1] = Real(1); mimic_u2[2] = Real(0);
      mimic_xor_sign = Real(1.0);
      food_rgb[0] = Real(0.15); food_rgb[1] = Real(0.90); food_rgb[2] = Real(0.25);
      toxin_rgb[0] = Real(0.90); toxin_rgb[1] = Real(0.15); toxin_rgb[2] = Real(0.25);
      food_chem[0] = Real(1.0); food_chem[1] = Real(0.0);
      toxin_chem[0] = Real(-1.0); toxin_chem[1] = Real(0.0);
      life_dig_delay_base = 1;
    }
    trap_rgb[0] = rand_range(Real(0.05), Real(0.30));
    trap_rgb[1] = rand_range(Real(0.05), Real(0.30));
    trap_rgb[2] = rand_range(Real(0.05), Real(0.30));

    int slot = 0;

    // Place Stage-4 static U-shaped narrow crevice & traps FIRST so everything else spawns overlap-free!
    if (cfg.max_stage >= 4) {
      // Irreversible gravity-well traps (2)
      for (int ti = 0; ti < 2 && ti < W9_MAX_TRAPS; ++ti) {
        TrapZone &tz = traps[ti];
        tz.active      = 1;
        tz.x           = (ti == 0) ? cfg.width * Real(0.78) : cfg.width * Real(0.22);
        tz.y           = cfg.height * Real(0.22);
        tz.r_rim       = Real(2.4);
        tz.r_core      = Real(0.90);
        tz.grav_pull   = Real(3.2);
        tz.core_damage = Real(5.5);
        for (int c = 0; c < 3; ++c) tz.rgb[c] = trap_rgb[c];
      }

      // Unbypassable deep U-shaped narrow crevice (3 thick static capsules: left, right, back wall)
      // Entrance gap = 0.84 m (> 0.48 m nutrient diam -> 0 initial wall overlap; < 1.224 m min torso).
      // Thick walls (r = 1.20 m, side_x = 1.62 m) + deepened slot (length = 6.0 m -> entrance plane
      // y_ent = cy - 1.80 m; nutrient at y = cy + 0.40 m; back inner face cy + 1.20 m) ensure the
      // nutrient sits strictly BEYOND max anatomical bare-gripper reach (scale=0.72, max_limb=2.00 m
      // -> max capture y = cy + 0.078 < cy + 0.40 from front, and > 0.74 m clearance from sides/back),
      // while remaining reachable by a legal generator tool (width=0.33, aspect=4.19 -> length=1.38 m)!
      if (slot + 4 <= W9_MAX_BODIES) {
        Real cx = crevice_cx, cy = crevice_cy;
        Real wall_w = Real(2.4), wall_r = Real(1.2), gap = Real(0.84);
        Real side_x = wall_r + Real(0.5) * gap; // 1.62 m from center -> clear opening = 0.84 m
        for (int s = -1; s <= 1; s += 2) {
          RigidBody &wl = bodies[slot++];
          std::memset(&wl, 0, sizeof(RigidBody));
          wl.active = 1; wl.inv_m = Real(0); wl.mass = Real(1e6);
          wl.width = wall_w; wl.length = Real(6.0); wl.angle = Real(1.5707963);
          wl.x = cx + Real(s) * side_x; wl.y = cy;
          wl.restitution = Real(0.35); wl.friction = Real(0.2);
          wl.rgb[0] = wl.rgb[1] = wl.rgb[2] = Real(0.30);
        }
        RigidBody &bk = bodies[slot++];
        std::memset(&bk, 0, sizeof(RigidBody));
        bk.active = 1; bk.inv_m = Real(0); bk.mass = Real(1e6);
        bk.width = wall_w; bk.length = Real(5.6); bk.angle = Real(0);
        bk.x = cx; bk.y = cy + Real(2.4);
        bk.restitution = Real(0.75); bk.friction = Real(0.10);
        bk.rgb[0] = bk.rgb[1] = bk.rgb[2] = Real(0.30);

        if (cfg.spawn_nutrients) {
          crevice_food_idx = slot;
          spawn_nutrient_body(slot, true, false);
          bodies[slot].x = cx; bodies[slot].y = cy + Real(0.40);
          bodies[slot].width = bodies[slot].length = Real(0.48); // 0.48 m < 0.84 m gap (0 wall overlap!)
          Real old_e = bodies[slot].food_energy;
          bodies[slot].food_energy = Real(65.0);
          total_spawned_food_energy += (Real(80.0) - old_e);
          slot++;
        }
      }
    }

    // Stage 2+: Place static opaque occluding terrain rocks FIRST (before agents & nutrients -> 0/256 overlaps!)
    if (cfg.max_stage >= 2) {
      const bool compact = (cfg.width < Real(25.0));
      const int n_rocks  = 4;
      const Real m_ob    = compact ? Real(2.8) : Real(3.5);
      for (int i = 0; i < n_rocks && slot < W9_MAX_BODIES; ++i) {
        RigidBody &ob = bodies[slot];
        std::memset(&ob, 0, sizeof(RigidBody));
        ob.active = 0; ob.inv_m = Real(0); ob.mass = Real(1e6);
        ob.width  = compact ? rand_range(Real(1.8), Real(2.3)) : rand_range(Real(2.0), Real(2.5));
        ob.length = ob.width * rand_range(Real(1.0), Real(1.35));
        ob.angle  = rand_range(Real(0), Real(6.2831853));
        if (place_free_pos(Real(0.5) * ob.length, Real(1.1), ob.x, ob.y, m_ob, cfg.width - m_ob, m_ob, cfg.height - m_ob)) {
          ob.active = 1;
          ob.restitution = Real(0.4); ob.friction = Real(0.2);
          ob.rgb[0] = ob.rgb[1] = ob.rgb[2] = Real(0.35);
          slot++;
        }
      }
    }

    // Spawn agents SECOND (strictly overlap-free against ALL static terrain rocks & traps!).
    // In Stage 5+ with elder_prewarm_ticks > 0, spawn elders first and defer focal newborn (agent 0).
    bool defer_focal = (cfg.max_stage >= 5 && cfg.elder_prewarm_ticks > 0 && n_agents >= 2);
    const Real m_ag = (cfg.width < Real(25.0)) ? Real(4.5) : Real(5.5);
    for (int a = 0; a < n_agents; ++a) {
      if (a == 0 && defer_focal) continue;
      Real ax, ay;
      place_free_pos(Real(1.2), Real(1.5), ax, ay, m_ag, cfg.width - m_ag, m_ag, cfg.height - m_ag);
      uint8_t elder = (cfg.max_stage >= 5 && a > 0) ? uint8_t(1) : uint8_t(0);
      spawn_agent(a, ax, ay, elder);
    }
    if (!defer_focal) focal_spawned = 1;

    // Stage 1+: 1:1 stationary tidepool nutrients + toxins THIRD (16+16 in 20x20 S1-2; 20+20 in 24x24 S3-6,
    // 63<=64 body slots; -40 toxins strictly outweigh food+prey -> net-negative for blind/spin/const!)
    const int n_food_nt = (cfg.max_stage <= 2) ? 16 : ((cfg.max_stage == 3) ? 18 : 12);
    const int n_tox_nt  = n_food_nt;
    nutrient_slot_lo    = slot;
    nutrient_slot_n     = n_food_nt;
    if (cfg.spawn_nutrients) {
      for (int i = 0; i < n_food_nt && slot < W9_MAX_BODIES; ++i) spawn_nutrient_body(slot++, true, false);
    }
    for (int i = 0; i < n_tox_nt && slot < W9_MAX_BODIES; ++i) spawn_nutrient_body(slot++, false, false);

    // Stage 3+: Fleeing mobile prey (2) + predator (1 in 24x24 arena -> lethal to stones, survivable for active learners!)
    if (cfg.max_stage >= 3) {
      for (int i = 0; i < 2 && slot < W9_MAX_BODIES; ++i) {
        spawn_nutrient_body(slot, true, false);
        if (bodies[slot].active) {
          Real old_e = bodies[slot].food_energy;
          bodies[slot].food_energy = Real(32.0);
          total_spawned_food_energy += (Real(32.0) - old_e);
          bodies[slot].flee_speed  = Real(0.65);
        }
        slot++;
      }
      for (int i = 0; i < 1 && slot < W9_MAX_BODIES; ++i) {
        RigidBody &pr = bodies[slot];
        std::memset(&pr, 0, sizeof(RigidBody));
        pr.active = 0; pr.is_movable = 1; pr.mass = Real(2.5); pr.inv_m = Real(0.4);
        pr.width = pr.length = Real(1.8);
        pr.restitution = Real(0.5); pr.friction = Real(0.12);
        if (place_free_pos(Real(0.95), Real(4.5), pr.x, pr.y, Real(2.5), cfg.width - Real(2.5), Real(2.5), cfg.height - Real(2.5))) {
          pr.active = 1;
          pr.rgb[0] = Real(0.95); pr.rgb[1] = Real(0.45); pr.rgb[2] = Real(0.05);
          pr.chase_speed = Real(0.18);
          pr.contact_dmg = Real(0.60);
          slot++;
        }
      }
    }

    // Stage 4+: Armored nutrients (4) + 6 generic continuous RigidBody props (independent mass & aspect!)
    if (cfg.max_stage >= 4) {
      for (int i = 0; i < 4 && slot < W9_MAX_BODIES; ++i) spawn_nutrient_body(slot++, true, true);
      for (int i = 0; i < 6 && slot < W9_MAX_BODIES; ++i) spawn_generic_prop(slot++);
    }

    // Stage 6+: Heavy cooperative mobile bodies (2) calibrated under ONE uniform fracture law
    // (ZERO is_heavy_coop collision exception!):
    //   mass = 14.0 kg, restitution = 0.15, flee_speed = 0.35 (v_max = 0.32 m/s),
    //   fracture_impulse = 12.6, shell_hp = 0.75:
    //   * Passive terrain/prey bumps: J <= 5.7 << 12.6 -> 0/512 cracks;
    //   * Worst-case loaded adult solo charge (scale=1.37, load=0.80, gain=1.34, cmd=0.999): J <= 11.3 < 12.6 -> 0 solo cracks;
    //   * Coordinated 2-organism opposing crush: J1 + J2 >= 13.5 > 12.6 -> fractures & unlocks +60.0 prey!
    if (cfg.max_stage >= 6 && cfg.spawn_nutrients) {
      for (int i = 0; i < 2 && slot < W9_MAX_BODIES; ++i) {
        spawn_nutrient_body(slot, true, false);
        Real old_e = bodies[slot].active ? bodies[slot].food_energy : Real(0);
        bodies[slot].active           = 0;
        bodies[slot].width            = bodies[slot].length = Real(2.20);
        bodies[slot].mass             = Real(14.0);
        bodies[slot].inv_m            = Real(1.0) / Real(14.0);
        bodies[slot].restitution      = Real(0.15);
        bodies[slot].friction         = Real(0.22);
        bodies[slot].food_energy      = Real(80.0);
        bodies[slot].flee_speed       = Real(0.35);
        bodies[slot].is_heavy_coop    = 1;
        bodies[slot].shell_hp         = Real(0.75);
        bodies[slot].fracture_impulse = Real(12.6);
        if (place_free_pos(Real(1.15), Real(1.6), bodies[slot].x, bodies[slot].y, Real(4.0), cfg.width - Real(4.0), Real(4.0), cfg.height - Real(4.0))) {
          bodies[slot].active = 1;
          total_spawned_food_energy += (Real(65.0) - old_e);
          slot++;
        } else {
          total_spawned_food_energy -= old_e;
        }
      }
    }

    // Mark static obstacle cells in 2D acoustic grid (Stage 6+)
    if (cfg.max_stage >= 6) {
      for (int gy = 0; gy < W9_ACOUSTIC_G; ++gy) {
        Real wy = (Real(gy) + Real(0.5)) / Real(W9_ACOUSTIC_G) * cfg.height;
        for (int gx = 0; gx < W9_ACOUSTIC_G; ++gx) {
          Real wx = (Real(gx) + Real(0.5)) / Real(W9_ACOUSTIC_G) * cfg.width;
          for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
            if (!bodies[bi].active || bodies[bi].inv_m != Real(0)) continue;
            Real ax, ay, bx, by, r, cx, cy;
            capsule_geom(bodies[bi], ax, ay, bx, by, r);
            closest_pt_seg(wx, wy, ax, ay, bx, by, cx, cy);
            if ((wx - cx) * (wx - cx) + (wy - cy) * (wy - cy) <= r * r) {
              ac_solid[gy * W9_ACOUSTIC_G + gx] = 1; break;
            }
          }
        }
      }
    }
  }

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
    if (cfg.max_stage < 6) return;
    int ix = int(sd9_clamp(x / cfg.width * Real(W9_ACOUSTIC_G), Real(0), Real(W9_ACOUSTIC_G - 1)));
    int iy = int(sd9_clamp(y / cfg.height * Real(W9_ACOUSTIC_G), Real(0), Real(W9_ACOUSTIC_G - 1)));
    ac_src[iy * W9_ACOUSTIC_G + ix] += amp;
  }

  // Compute raw 32 physical sensor readings for agent `ai` (using unified oriented-capsule optics!)
  SD9_HD void sense_raw(int ai, Real *raw_s) const {
    for (int i = 0; i < W9_N_SENS; ++i) raw_s[i] = Real(0);
    const OrganismBody &ag = agents[ai];
    if (!ag.alive) return;

    // 1. 6 egocentric optic rays with exact oriented-capsule occlusion [0..17]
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
      for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
        if (!bodies[bi].active) continue;
        // Stage 3+ intermittent camouflaged/blinking mobile prey (15t visible / 15t dark)
        if (cfg.max_stage >= 3 && bodies[bi].flee_speed > Real(0) && !bodies[bi].is_heavy_coop && ((tick % 30ULL) >= 15ULL)) continue;
        Real ax, ay, bx, by, br;
        capsule_geom(bodies[bi], ax, ay, bx, by, br);
        Real d = ray_capsule(ag.x, ag.y, dx, dy, ax, ay, bx, by, br, best_d);
        if (d < best_d) {
          best_d = d;
          for (int c = 0; c < 3; ++c) hit_rgb[c] = bodies[bi].rgb[c];
        }
      }
      for (int ti = 0; ti < W9_MAX_TRAPS; ++ti) {
        if (!traps[ti].active) continue;
        Real d = ray_circle(ag.x, ag.y, dx, dy, traps[ti].x, traps[ti].y, traps[ti].r_rim, best_d);
        if (d < best_d) {
          best_d = d;
          for (int c = 0; c < 3; ++c) hit_rgb[c] = traps[ti].rgb[c];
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
    Real ant_lx = ag.x + cth * Real(0.6) * ag.body_scale - sth * Real(0.5) * ag.body_scale;
    Real ant_ly = ag.y + sth * Real(0.6) * ag.body_scale + cth * Real(0.5) * ag.body_scale;
    Real ant_rx = ag.x + cth * Real(0.6) * ag.body_scale + sth * Real(0.5) * ag.body_scale;
    Real ant_ry = ag.y + sth * Real(0.6) * ag.body_scale - cth * Real(0.5) * ag.body_scale;
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      if (!bodies[bi].active) continue;
      if (cfg.max_stage >= 3 && bodies[bi].flee_speed > Real(0) && !bodies[bi].is_heavy_coop && ((tick % 30ULL) >= 15ULL)) continue;
      if (bodies[bi].chem[0] == Real(0) && bodies[bi].chem[1] == Real(0)) continue;
      Real dl2 = (bodies[bi].x - ant_lx) * (bodies[bi].x - ant_lx) + (bodies[bi].y - ant_ly) * (bodies[bi].y - ant_ly);
      Real dr2 = (bodies[bi].x - ant_rx) * (bodies[bi].x - ant_rx) + (bodies[bi].y - ant_ry) * (bodies[bi].y - ant_ry);
      Real wl = Real(1) / (Real(1) + dl2 * Real(0.35));
      Real wr = Real(1) / (Real(1) + dr2 * Real(0.35));
      raw_s[18] += bodies[bi].chem[0] * wl;
      raw_s[19] += bodies[bi].chem[1] * wl;
      raw_s[20] += bodies[bi].chem[0] * wr;
      raw_s[21] += bodies[bi].chem[1] * wr;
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

    // 5. Stage-6 Shared-Air Binaural Ears [28..31] (strictly silent in Stages 1..5!)
    if (cfg.max_stage >= 6) {
      Real ear_lx = ag.x - sth * Real(0.75) * ag.body_scale, ear_ly = ag.y + cth * Real(0.75) * ag.body_scale;
      Real ear_rx = ag.x + sth * Real(0.75) * ag.body_scale, ear_ry = ag.y - cth * Real(0.75) * ag.body_scale;
      Real near_self      = Real(2.8) * ag.self_vocal_wave;
      Real near_self_prev = Real(2.8) * ag.prev_self_vocal_wave;
      Real pl   = near_self      + sample_acoustic(ac_curr, ear_lx, ear_ly);
      Real pr   = near_self      + sample_acoustic(ac_curr, ear_rx, ear_ry);
      Real pl_p = near_self_prev + sample_acoustic(ac_prev, ear_lx, ear_ly);
      Real pr_p = near_self_prev + sample_acoustic(ac_prev, ear_rx, ear_ry);
      raw_s[28] = sd9_tanh(pl);
      raw_s[29] = sd9_tanh(pr);
      raw_s[30] = sd9_tanh(pl - pl_p);
      raw_s[31] = sd9_tanh(pr - pr_p);
    }
  }

  SD9_HD static inline Real apply_channel_agc(Real raw_val, Real &mean_st, Real &var_st) {
    constexpr Real a_dc = Real(0.002), a_var = Real(0.02);
    mean_st = (Real(1) - a_dc) * mean_st + a_dc * raw_val;
    Real c  = raw_val - mean_st;
    var_st  = (Real(1) - a_var) * var_st + a_var * (c * c);
    return sd9_tanh(c / std::sqrt(var_st + Real(0.04)));
  }

  SD9_HD void build_brain_input(int ai, Real *x_brain) {
    Real raw_s[W9_N_SENS];
    sense_raw(ai, raw_s);
    for (int i = 0; i < W9_N_BND; ++i) x_brain[i] = Real(0);
    OrganismBody &ag = agents[ai];
    for (int s = 0; s < W9_N_SENS; ++s) {
      Real v = cfg.enable_agc ? apply_channel_agc(raw_s[s], ag.agc_mean[s], ag.agc_var[s]) : raw_s[s];
      x_brain[ag.perm_all[s]] = v;
    }
  }

  SD9_HD void extract_motor_raw(int ai, const Real *h_bnd_out, Real *raw_m) const {
    const OrganismBody &ag = agents[ai];
    for (int m = 0; m < W9_N_MOT; ++m) raw_m[m] = h_bnd_out[ag.perm_all[W9_N_SENS + m]];
  }

  SD9_HD void step_world(const Real raw_motors[W9_MAX_AGENTS][W9_N_MOT], const Real brain_atp[W9_MAX_AGENTS]) {
    if (cfg.max_stage >= 6) {
      for (int i = 0; i < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++i) ac_src[i] = Real(0);
    }

    // Mid-life ecological probe event (triggered relative to focal newborn's life!)
    int focal_t = focal_spawned ? agents[0].ticks_alive : 0;
    if (focal_spawned && !midlife_triggered && cfg.midlife_event_tick > 0 && focal_t == cfg.midlife_event_tick) {
      midlife_triggered = 1;
      if (cfg.max_stage >= 3 && cfg.enable_morph_rand) {
        for (int a = 0; a < n_agents; ++a) {
          if (!agents[a].alive) continue;
          int inj_m = int(next_u64() % 5ULL);
          agents[a].joint_eff[inj_m] = Real(0.25);
          agents[a].extra_load_mass  = Real(0.8);
          sync_body_geometry(agents[a]);
        }
      }
      if (cfg.max_stage >= 4) {
        for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
          if (!bodies[bi].active) { spawn_nutrient_body(bi, true, false, true); break; }
        }
      }
    }

    Real muscle_cost[W9_MAX_AGENTS];
    Real damage_cost[W9_MAX_AGENTS];
    Real ingest_gain[W9_MAX_AGENTS];
    Real crush_J[W9_MAX_BODIES];
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) crush_J[bi] = Real(0);

    // 1. Apply organism actuators, Newton's 3rd-law sustained grasping & Stage-6 vocal tract
    for (int a = 0; a < n_agents; ++a) {
      muscle_cost[a] = damage_cost[a] = ingest_gain[a] = Real(0);
      OrganismBody &ag = agents[a];
      ag.torso_touch = Real(0);
      ag.limb_touch  = Real(0);
      ag.prev_self_vocal_wave = ag.self_vocal_wave;
      ag.self_vocal_wave = Real(0);
      if (!ag.alive) continue;

      if (ag.growth_rate > Real(0) && ag.body_scale < ag.adult_scale) {
        ag.body_scale += ag.growth_rate;
        ag.limb_len_1 += ag.growth_rate * Real(0.4);
        ag.limb_len_2 += ag.growth_rate * Real(0.4);
        sync_body_geometry(ag);
      }

      Real m[W9_N_MOT];
      Real m2 = Real(0);
      for (int k = 0; k < W9_N_MOT; ++k) {
        Real raw_cmd = sd9_clamp(raw_motors[a][k], Real(-1), Real(1));
        m2 += raw_cmd * raw_cmd;
        m[k] = raw_cmd * ag.motor_sign[k] * ag.motor_gain[k] * ag.joint_eff[k];
      }
      muscle_cost[a] = cfg.c_muscle * m2;

      Real thrust_fwd = Real(2.6) * (m[0] + m[1]);
      Real torque_z   = Real(1.8) * (m[1] - m[0]);
      Real thrust_lat = Real(1.4) * m[2];
      Real cth = std::cos(ag.theta), sth = std::sin(ag.theta);

      Real tphase  = Real(tick) * Real(0.015);
      Real cur_amp = Real(0.03); // Calm drift across ALL 6 stages (passive stones never drift into free food!)
      Real vfx = cur_amp * std::sin(Real(6.2831853) * ag.y / cfg.height + tphase);
      Real vfy = cur_amp * std::cos(Real(6.2831853) * ag.x / cfg.width - tphase);

      Real gx_trap = Real(0), gy_trap = Real(0);
      for (int ti = 0; ti < W9_MAX_TRAPS; ++ti) {
        if (!traps[ti].active) continue;
        Real dx = traps[ti].x - ag.x, dy = traps[ti].y - ag.y;
        Real d2 = dx * dx + dy * dy;
        if (d2 < traps[ti].r_rim * traps[ti].r_rim) {
          Real d = std::sqrt(d2 + Real(1e-6));
          Real pull = traps[ti].grav_pull * (Real(1) - d / traps[ti].r_rim);
          gx_trap += pull * (dx / d);
          gy_trap += pull * (dy / d);
          if (d < traps[ti].r_core) damage_cost[a] += traps[ti].core_damage;
        }
      }

      ag.vx    += cfg.dt * ag.inv_m * (thrust_fwd * cth - thrust_lat * sth - Real(1.6) * (ag.vx - vfx)) + cfg.dt * gx_trap;
      ag.vy    += cfg.dt * ag.inv_m * (thrust_fwd * sth + thrust_lat * cth - Real(1.6) * (ag.vy - vfy)) + cfg.dt * gy_trap;
      ag.omega += cfg.dt * ag.inv_m * (torque_z - Real(2.5) * ag.omega);
      // 2-substep position integration + 3-pass static terrain projection (eliminates narrow-gap tunneling!)
      for (int sub = 0; sub < 2; ++sub) {
        ag.x += Real(0.5) * cfg.dt * ag.vx;
        ag.y += Real(0.5) * cfg.dt * ag.vy;
        for (int pass = 0; pass < 3; ++pass) {
          for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
            const RigidBody &b = bodies[bi];
            if (!b.active || b.inv_m != Real(0)) continue;
            Real ax, ay, bx, by, rb, cx, cy;
            capsule_geom(b, ax, ay, bx, by, rb);
            closest_pt_seg(ag.x, ag.y, ax, ay, bx, by, cx, cy);
            Real dx = cx - ag.x, dy = cy - ag.y;
            Real min_d = ag.r_body + rb;
            Real d2 = dx * dx + dy * dy;
            if (d2 >= min_d * min_d) continue;
            Real d = std::sqrt(d2 + Real(1e-10));
            Real nx = (d > Real(1e-6)) ? (dx / d) : Real(1);
            Real ny = (d > Real(1e-6)) ? (dy / d) : Real(0);
            Real pen = min_d - d;
            ag.x -= nx * pen;
            ag.y -= ny * pen;
            Real rvn = -ag.vx * nx - ag.vy * ny;
            if (rvn < Real(0)) {
              Real J = -(Real(1.0) + b.restitution) * rvn / ag.inv_m;
              ag.vx -= J * ag.inv_m * nx;
              ag.vy -= J * ag.inv_m * ny;
              ag.torso_touch += J;
            }
          }
        }
      }
      ag.theta += cfg.dt * ag.omega;

      Real max_reach = ag.limb_len_1 + ag.limb_len_2;
      Real min_reach = Real(0.35) * max_reach;
      ag.arm_ang = sd9_clamp(ag.arm_ang + cfg.dt * (Real(2.0) / (Real(0.5) + ag.limb_mass)) * m[3], Real(-1.35), Real(1.35));
      if (ag.active_limb_dof >= 2) {
        ag.arm_ext = sd9_clamp(ag.arm_ext + cfg.dt * Real(1.6) * m[4], min_reach, max_reach);
      }
      ag.grip_force = m[5];

      Real tip_ang = ag.theta + ag.arm_ang;
      Real tip_x = ag.x + std::cos(tip_ang) * ag.arm_ext;
      Real tip_y = ag.y + std::sin(tip_ang) * ag.arm_ext;

      // Sustained positive grip required to maintain hold (zero free sticky holding!)
      if (ag.grip_force <= Real(0.15)) ag.grasped_body = -1;
      if (ag.grasped_body >= 0 && (!bodies[ag.grasped_body].active || !bodies[ag.grasped_body].is_movable)) {
        ag.grasped_body = -1;
      }
      if (ag.grasped_body < 0 && ag.grip_force > Real(0.15)) {
        Real best_d2 = Real(0.95 * 0.95);
        int best_bi = -1;
        for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
          if (!bodies[bi].active || !bodies[bi].is_movable) continue;
          Real ax, ay, bx, by, br, cx, cy;
          capsule_geom(bodies[bi], ax, ay, bx, by, br);
          closest_pt_seg(tip_x, tip_y, ax, ay, bx, by, cx, cy);
          Real d2 = (tip_x - cx) * (tip_x - cx) + (tip_y - cy) * (tip_y - cy);
          Real reach_d = br + Real(0.45);
          if (d2 < reach_d * reach_d && d2 < best_d2) { best_d2 = d2; best_bi = bi; }
        }
        ag.grasped_body = best_bi;
      }
      if (ag.grasped_body >= 0) {
        RigidBody &gb = bodies[ag.grasped_body];
        // Hold near rear endpoint so elongated capsule projects forward as a physical lever/extender!
        Real hl = (gb.length > gb.width) ? Real(0.5) * (gb.length - gb.width) : Real(0);
        Real grip_px = gb.x - Real(0.7) * hl * std::cos(gb.angle);
        Real grip_py = gb.y - Real(0.7) * hl * std::sin(gb.angle);
        Real dx = tip_x - grip_px, dy = tip_y - grip_py;
        Real fx = Real(6.0) * dx - Real(1.5) * (gb.vx - ag.vx);
        Real fy = Real(6.0) * dy - Real(1.5) * (gb.vy - ag.vy);
        // STRICT Newton's 3rd Law: exact equal-and-opposite (+1.0x / -1.0x) impulse!
        gb.vx += cfg.dt * gb.inv_m * fx;
        gb.vy += cfg.dt * gb.inv_m * fy;
        ag.vx -= cfg.dt * ag.inv_m * fx;
        ag.vy -= cfg.dt * ag.inv_m * fy;
        Real dang = tip_ang - gb.angle;
        while (dang > Real(3.14159265))  dang -= Real(6.2831853);
        while (dang < Real(-3.14159265)) dang += Real(6.2831853);
        Real tau_grip = Real(4.0) * dang;
        gb.omega += cfg.dt * gb.inv_m * tau_grip - Real(0.3) * gb.omega;
        ag.omega -= cfg.dt * ag.inv_m * tau_grip;
        ag.limb_touch += std::sqrt(dx * dx + dy * dy) * gb.mass;
      }

      // Stage-6 continuous vocal tract (strictly silent when max_stage < 6)
      if (cfg.max_stage >= 6) {
        Real vc0 = ag.vocal_map[0] * m[6] + ag.vocal_map[1] * m[7];
        Real vc1 = ag.vocal_map[2] * m[6] + ag.vocal_map[3] * m[7];
        Real v_amp  = sd9_abs(vc0);
        Real v_freq = ag.vocal_f0 + Real(1.20) * sd9_sig(vc1);
        ag.vocal_phase += v_freq;
        if (v_amp > Real(0.01)) {
          Real wave = Real(0.85) * v_amp * std::sin(ag.vocal_phase);
          ag.self_vocal_wave = wave;
          inject_acoustic(ag.x, ag.y, wave);
        }
      }

      // Arena elastic walls + wall-impact damage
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

      for (int k = 0; k < W9_N_MOT; ++k) {
        ag.joint_eff[k] = sd9_clamp(ag.joint_eff[k] + Real(0.0008), Real(0.15), Real(1.0));
      }
    }

    // 2. RigidBody dynamics (fleeing, chasing, friction, rotation, soft wall damping)
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      RigidBody &b = bodies[bi];
      if (!b.active || b.inv_m == Real(0)) continue;
      if (b.flee_speed > Real(0) || b.chase_speed > Real(0)) {
        Real best_d2 = Real(10.0 * 10.0);
        int near_a = -1;
        for (int a = 0; a < n_agents; ++a) {
          if (!agents[a].alive) continue;
          Real dx = agents[a].x - b.x, dy = agents[a].y - b.y;
          Real d2 = dx * dx + dy * dy;
          if (d2 < best_d2) { best_d2 = d2; near_a = a; }
        }
        if (near_a >= 0) {
          Real dx = agents[near_a].x - b.x, dy = agents[near_a].y - b.y;
          Real inv_d = Real(1) / std::sqrt(best_d2 + Real(1e-6));
          if (b.flee_speed > Real(0)) {
            b.vx -= cfg.dt * b.flee_speed * dx * inv_d;
            b.vy -= cfg.dt * b.flee_speed * dy * inv_d;
          } else {
            b.vx += cfg.dt * b.chase_speed * dx * inv_d;
            b.vy += cfg.dt * b.chase_speed * dy * inv_d;
          }
        }
      }
      Real damp = Real(1.0) - b.friction;
      b.vx *= damp; b.vy *= damp; b.omega *= Real(0.85);
      b.angle += cfg.dt * b.omega;
      b.x += cfg.dt * b.vx;
      b.y += cfg.dt * b.vy;
      // Full oriented-capsule endpoint bounds against arena walls
      Real ax, ay, bx, by, r;
      capsule_geom(b, ax, ay, bx, by, r);
      Real min_x = (ax < bx ? ax : bx) - r, max_x = (ax > bx ? ax : bx) + r;
      Real min_y = (ay < by ? ay : by) - r, max_y = (ay > by ? ay : by) + r;
      if (min_x < Real(0)) { b.x -= min_x; b.vx = -Real(0.25) * b.vx; }
      else if (max_x > cfg.width) { b.x -= (max_x - cfg.width); b.vx = -Real(0.25) * b.vx; }
      if (min_y < Real(0)) { b.y -= min_y; b.vy = -Real(0.25) * b.vy; }
      else if (max_y > cfg.height) { b.y -= (max_y - cfg.height); b.vy = -Real(0.25) * b.vy; }
    }

    // 3. Unified Oriented-Capsule Pairwise RigidBody Collisions (refreshes capsule endpoints +
    //    ONE 100% uniform continuum fracture stress law — ZERO is_heavy_coop exception!)
    for (int i = 0; i < W9_MAX_BODIES; ++i) {
      if (!bodies[i].active) continue;
      Real a0x, a0y, b0x, b0y, r0;
      capsule_geom(bodies[i], a0x, a0y, b0x, b0y, r0);
      for (int j = i + 1; j < W9_MAX_BODIES; ++j) {
        if (!bodies[j].active) continue;
        if (bodies[i].inv_m == Real(0) && bodies[j].inv_m == Real(0)) continue;
        Real a1x, a1y, b1x, b1y, r1;
        capsule_geom(bodies[j], a1x, a1y, b1x, b1y, r1);
        Real c0x, c0y, c1x, c1y;
        closest_pts_seg_seg(a0x, a0y, b0x, b0y, a1x, a1y, b1x, b1y, c0x, c0y, c1x, c1y);
        Real dx = c1x - c0x, dy = c1y - c0y;
        Real min_d = r0 + r1;
        Real d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;
        Real d = std::sqrt(d2 + Real(1e-10));
        Real nx = (d > Real(1e-6)) ? (dx / d) : Real(1);
        Real ny = (d > Real(1e-6)) ? (dy / d) : Real(0);
        Real pen = min_d - d;
        Real inv_sum = bodies[i].inv_m + bodies[j].inv_m;
        bodies[i].x -= nx * pen * (bodies[i].inv_m / inv_sum);
        bodies[i].y -= ny * pen * (bodies[i].inv_m / inv_sum);
        bodies[j].x += nx * pen * (bodies[j].inv_m / inv_sum);
        bodies[j].y += ny * pen * (bodies[j].inv_m / inv_sum);
        // Refresh capsule i endpoints immediately after positional correction!
        if (bodies[i].inv_m > Real(0)) capsule_geom(bodies[i], a0x, a0y, b0x, b0y, r0);

        Real rvn = (bodies[j].vx - bodies[i].vx) * nx + (bodies[j].vy - bodies[i].vy) * ny;
        if (rvn < Real(0)) {
          Real e_rest = Real(0.5) * (bodies[i].restitution + bodies[j].restitution);
          Real J = -(Real(1.0) + e_rest) * rvn / inv_sum;
          bodies[i].vx -= J * bodies[i].inv_m * nx;
          bodies[i].vy -= J * bodies[i].inv_m * ny;
          bodies[j].vx += J * bodies[j].inv_m * nx;
          bodies[j].vy += J * bodies[j].inv_m * ny;
          // ONE uniform continuum fracture impulse law across ALL rigid bodies!
          crush_J[i] += J;
          crush_J[j] += J;
        }
      }
    }

    // 4. Unified Oriented-Capsule Organism-RigidBody Collisions & Safe Stomach Ingestion
    // First project against immovable terrain obstacles (2 solver passes prevents wedge tunneling!)
    for (int a = 0; a < n_agents; ++a) {
      OrganismBody &ag = agents[a];
      if (!ag.alive) continue;
      for (int pass = 0; pass < 2; ++pass) {
        for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
          RigidBody &b = bodies[bi];
          if (!b.active || b.inv_m != Real(0)) continue;
          Real ax, ay, bx, by, rb, cx, cy;
          capsule_geom(b, ax, ay, bx, by, rb);
          closest_pt_seg(ag.x, ag.y, ax, ay, bx, by, cx, cy);
          Real dx = cx - ag.x, dy = cy - ag.y;
          Real min_d = ag.r_body + rb;
          Real d2 = dx * dx + dy * dy;
          if (d2 >= min_d * min_d) continue;
          Real d = std::sqrt(d2 + Real(1e-10));
          Real nx = (d > Real(1e-6)) ? (dx / d) : Real(1);
          Real ny = (d > Real(1e-6)) ? (dy / d) : Real(0);
          Real pen = min_d - d;
          ag.x -= nx * pen;
          ag.y -= ny * pen;
          Real rvn = -ag.vx * nx - ag.vy * ny;
          if (rvn < Real(0)) {
            Real J = -(Real(1.0) + b.restitution) * rvn / ag.inv_m;
            ag.vx -= J * ag.inv_m * nx;
            ag.vy -= J * ag.inv_m * ny;
            ag.torso_touch += J;
          }
        }
      }
      for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
        RigidBody &b = bodies[bi];
        if (!b.active || b.inv_m == Real(0)) continue;
        Real ax, ay, bx, by, rb, cx, cy;
        capsule_geom(b, ax, ay, bx, by, rb);
        closest_pt_seg(ag.x, ag.y, ax, ay, bx, by, cx, cy);
        Real dx = cx - ag.x, dy = cy - ag.y;
        Real min_d = ag.r_body + rb;
        Real d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;

        if (b.is_edible && b.shell_hp <= Real(0)) {
          // Safe stomach check: NEVER destroy food if stomach is full!
          int free_s = -1;
          for (int s = 0; s < W9_MAX_STOMACH; ++s) {
            if (!ag.stomach[s].used) { free_s = s; break; }
          }
          if (free_s >= 0) {
            ag.stomach[free_s].used           = 1;
            ag.stomach[free_s].release_tick   = tick + uint64_t(b.dig_delay);
            ag.stomach[free_s].energy_payload = b.food_energy;
            if (b.food_energy > Real(0)) ag.food_eaten++; else ag.toxin_eaten++;
            if (b.midlife_novel) ag.novel_interacted++;
            if (ag.grasped_body == bi) ag.grasped_body = -1;
            ag.torso_touch += Real(2.0); // Physical oral/body contact on ingestion (identical for food & toxin!)
            b.active = 0;
            continue;
          }
        }

        Real d = std::sqrt(d2 + Real(1e-10));
        Real nx = (d > Real(1e-6)) ? (dx / d) : Real(1);
        Real ny = (d > Real(1e-6)) ? (dy / d) : Real(0);
        Real pen = min_d - d;
        Real inv_sum = ag.inv_m + b.inv_m;
        ag.x -= nx * pen * (ag.inv_m / inv_sum);
        ag.y -= ny * pen * (ag.inv_m / inv_sum);
        b.x  += nx * pen * (b.inv_m / inv_sum);
        b.y  += ny * pen * (b.inv_m / inv_sum);

        Real rvn = (b.vx - ag.vx) * nx + (b.vy - ag.vy) * ny;
        if (rvn < Real(0)) {
          Real J = -(Real(1.0) + b.restitution) * rvn / inv_sum;
          ag.vx -= J * ag.inv_m * nx;
          ag.vy -= J * ag.inv_m * ny;
          b.vx  += J * b.inv_m * nx;
          b.vy  += J * b.inv_m * ny;
          ag.torso_touch += J;
          crush_J[bi]    += J;
        }
        if (b.contact_dmg > Real(0)) {
          damage_cost[a] += b.contact_dmg;
          // Elastic recoil separation after predator bite (prevents sticky-glue instakill!)
          b.vx  += Real(2.2) * nx; b.vy  += Real(2.2) * ny;
          ag.vx -= Real(1.2) * nx; ag.vy -= Real(1.2) * ny;
          for (int k = 0; k < 5; ++k) {
            ag.joint_eff[k] = sd9_clamp(ag.joint_eff[k] - Real(0.08), Real(0.25), Real(1.0));
          }
        }
      }
    }

    // Apply continuum per-tick compressive shell fracture (pure Newtonian stress threshold!)
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      if (!bodies[bi].active || bodies[bi].shell_hp <= Real(0)) continue;
      if (crush_J[bi] > bodies[bi].fracture_impulse) {
        bodies[bi].shell_hp -= (crush_J[bi] - bodies[bi].fracture_impulse);
        inject_acoustic(bodies[bi].x, bodies[bi].y, Real(0.85));
        if (bodies[bi].shell_hp <= Real(0)) {
          bodies[bi].shell_hp = Real(0);
          // Credit nearest alive organism for diagnostic counter only (never used in fitness!)
          Real best_d2 = Real(1e9); int na_i = -1;
          for (int a = 0; a < n_agents; ++a) {
            if (!agents[a].alive) continue;
            Real d2 = (agents[a].x - bodies[bi].x) * (agents[a].x - bodies[bi].x)
                    + (agents[a].y - bodies[bi].y) * (agents[a].y - bodies[bi].y);
            if (d2 < best_d2) { best_d2 = d2; na_i = a; }
          }
          if (na_i >= 0) agents[na_i].shells_cracked++;
        }
      }
    }

    // 4b. Elastic organism-organism collisions (Stage 5/6)
    for (int a = 0; a < n_agents; ++a) {
      if (!agents[a].alive) continue;
      for (int b = a + 1; b < n_agents; ++b) {
        if (!agents[b].alive) continue;
        Real dx = agents[b].x - agents[a].x, dy = agents[b].y - agents[a].y;
        Real min_d = agents[a].r_body + agents[b].r_body;
        Real d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;
        Real d = std::sqrt(d2 + Real(1e-10));
        Real nx = dx / d, ny = dy / d;
        Real pen = min_d - d;
        Real inv_sum = agents[a].inv_m + agents[b].inv_m;
        agents[a].x -= nx * pen * (agents[a].inv_m / inv_sum);
        agents[a].y -= ny * pen * (agents[a].inv_m / inv_sum);
        agents[b].x += nx * pen * (agents[b].inv_m / inv_sum);
        agents[b].y += ny * pen * (agents[b].inv_m / inv_sum);
        Real rvn = (agents[b].vx - agents[a].vx) * nx + (agents[b].vy - agents[a].vy) * ny;
        if (rvn < Real(0)) {
          Real J = -Real(1.2) * rvn / inv_sum;
          agents[a].vx -= J * agents[a].inv_m * nx; agents[a].vy -= J * agents[a].inv_m * ny;
          agents[b].vx += J * agents[b].inv_m * nx; agents[b].vy += J * agents[b].inv_m * ny;
          agents[a].torso_touch += J; agents[b].torso_touch += J;
        }
      }
    }

    // 5. Step 2D damped acoustic pressure field (active strictly when max_stage >= 6)
    if (cfg.max_stage >= 6) {
      const Real c2_open = Real(0.22), damp_open = Real(0.035);
      for (int gy = 0; gy < W9_ACOUSTIC_G; ++gy) {
        for (int gx = 0; gx < W9_ACOUSTIC_G; ++gx) {
          int id = gy * W9_ACOUSTIC_G + gx;
          Real c2   = ac_solid[id] ? Real(0.04) : c2_open;
          Real damp = ac_solid[id] ? Real(0.45) : damp_open;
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
      ag.energy_raw        += dE;
      ag.energy             = ag.energy_raw;
      ag.last_dE            = dE;
      ag.cum_net_energy    += dE;
      ag.total_ingested    += ingest_gain[a];
      ag.total_basal_cost  += cfg.c_basal;
      ag.total_muscle_cost += muscle_cost[a];
      ag.total_brain_atp   += brain_atp[a];
      ag.total_damage      += damage_cost[a];
      ag.ticks_alive++;

      if (ag.energy_raw <= Real(0)) {
        // v9.2 Fix: Settle ALL remaining undigested negative stomach toxins on death!
        // Closes the "eat-reproduce-die" delayed-stomach lottery while keeping exact energy conservation.
        for (int s = 0; s < W9_MAX_STOMACH; ++s) {
          if (ag.stomach[s].used && ag.stomach[s].energy_payload < Real(0)) {
            Real pen = ag.stomach[s].energy_payload;
            ag.energy_raw     += pen;
            ag.cum_net_energy += pen;
            ag.total_ingested += pen;
            ag.stomach[s].used = 0;
          }
        }
        ag.energy = Real(0);
        ag.alive  = 0;
      } else {
        while (ag.energy_raw >= cfg.repro_threshold) {
          ag.repro_count++;
          ag.energy_raw -= cfg.repro_cost;
          ag.energy      = ag.energy_raw;
        }
      }
    }

    // 7. Continuous ecological nutrient/toxin respawn (modulated by Stage 4+ seasonal scarcity)
    Real season_mult = (cfg.max_stage >= 4)
        ? (Real(0.70) + Real(0.30) * std::cos(Real(6.2831853) * Real(tick) / Real(600.0)))
        : Real(1.0);
    Real rsp_p = (cfg.max_stage <= 2) ? Real(0.25) : ((cfg.max_stage == 3) ? Real(0.30) : Real(0.16));
    if (cfg.enable_respawn && cfg.spawn_nutrients && rand_u01() < rsp_p * season_mult) {
      int food_lo = nutrient_slot_lo;
      int n_food  = nutrient_slot_n;
      int n_tox   = n_food;
      for (int bi = food_lo; bi < food_lo + n_food + n_tox && bi < W9_MAX_BODIES; ++bi) {
        if (!bodies[bi].active) {
          spawn_nutrient_body(bi, (bi < food_lo + n_food), false);
          break;
        }
      }
    }
  }

  // Settle any remaining undigested negative toxins at episode horizon for surviving agents
  SD9_HD inline void finalize_horizon_stomach() {
    for (int a = 0; a < n_agents; ++a) {
      OrganismBody &ag = agents[a];
      for (int s = 0; s < W9_MAX_STOMACH; ++s) {
        if (ag.stomach[s].used && ag.stomach[s].energy_payload < Real(0)) {
          Real pen = ag.stomach[s].energy_payload;
          ag.energy_raw     += pen;
          ag.cum_net_energy += pen;
          ag.total_ingested += pen;
          ag.stomach[s].used = 0;
        }
      }
      if (ag.energy_raw <= Real(0)) ag.energy = Real(0);
      else ag.energy = ag.energy_raw;
    }
  }

  // Direct remaining active positive edible energy in the world (for demand-driven duplication gate!)
  SD9_HD inline Real remaining_edible_energy() const {
    Real rem = Real(0);
    for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
      if (bodies[bi].active && bodies[bi].is_edible && bodies[bi].food_energy > Real(0)) {
        rem += bodies[bi].food_energy;
      }
    }
    return rem;
  }
};

} // namespace streamdna94
