#pragma once
// ============================================================================
// StreamDNA v9.0 — ONE Unified Continuous 2D Physics & Acoustics Universe
//
// Strict Bitter-Lesson World Contract (Stages 1 -> 6 Backward-Inclusive):
//   * ZERO hardcoded Rock/Stick tool enums/classes: ALL environment props are
//     ONE generic continuous RigidBody(length, width, mass, density, friction,
//     restitution, fracture_impulse) whose visual appearance is randomized
//     independently of physical properties every life.
//   * ZERO fixed body templates: Stage 3+ randomizes every organism's body
//     scale, limb segment lengths/masses, active DoF, and muscle torque
//     polarity (+1/-1) at birth (on top of mandatory full wire perm_all[40]),
//     plus continuous mid-life ontogenetic growth, acute injury torque
//     attenuation/locking, and heavy load shifts.
//   * Physical Receptor AGC at sensor organ boundary: identical per-channel
//     continuous DC-removal & adaptive gain control (preserves exact perm_all
//     equivariance, prevents 144x DC hijacking & preserves 4x scale invariance).
//   * Stage 4+: Compositional (Property A x Property B) mid-life novel rigid
//     bodies + brittle food casings + narrow crevices + seasonal scarcity +
//     high-cost irreversible gravity-well traps (expensive muscle/injury vs.
//     cheap brain ATP -> natural System-2 silent simulation & OOD restraint).
//   * Stage 5+: Cross-morphology / cross-scale elders + newborns coexisting on
//     the same continuous arena (macroscopic sensory observation ONLY; zero
//     action/torque labels).
//   * Stage 6+: Per-life randomized multi-DoF continuous vocal tract + real
//     shared-air 2D acoustic superposition (ear = nearfield_self + others),
//     physically forcing spontaneous babbling calibration & turn-taking.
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

// ONE generic continuous rigid-body prop/entity struct (ZERO Rock/Stick classes or enums!)
struct RigidBody {
  uint8_t active;
  uint8_t is_edible;
  uint8_t is_movable;
  uint8_t is_heavy_coop;   // High mass/drag mobile body needing >=2 pushers (Stage 6)
  uint8_t midlife_novel;   // Compositional (PropA x PropB) body spawned mid-life (Stage 4+)

  Real x, y, vx, vy;
  Real angle, omega;       // Continuous orientation for elongated bodies (leverage/crevices)
  Real length, width;      // Continuous aspect_ratio = length / width (collision r = 0.5*width)
  Real mass, inv_m;        // inv_m == 0 -> immovable terrain obstacle
  Real density;            // Continuous material density
  Real friction;           // Continuous viscous/surface damping in [0.05, 0.45]
  Real restitution;        // Continuous bounciness in [0.15, 0.90]
  Real fracture_impulse;   // Minimum Newtonian impulse J to fracture brittle casing
  Real shell_hp;           // >0: rigid brittle casing; 0: exposed/edible

  Real rgb[3];             // Continuous spectral appearance (randomized per life!)
  Real chem[2];            // Continuous chemical odor signature (randomized per life!)
  Real prop_a, prop_b;     // Continuous latent physical property coordinates (compositional test)

  Real food_energy;        // +nutrient or -toxin (released strictly after dig_delay ticks)
  int  dig_delay;          // Real physiological digestion delay tau in [10, 200] (Stage 2+)
  Real flee_speed;         // >0: mobile prey fleeing acceleration
  Real chase_speed;        // >0: predator pursuit acceleration
  Real contact_dmg;        // Physical collision damage on high-impulse/predator contact
};

// Continuous irreversible physical gravity-well / hazard basin (Stage 4+)
// High inward slope near rim + crushing core damage -> impulsive rushing is fatal;
// holding muscles quiet while simulating avoids irreversible trap entry.
struct TrapZone {
  uint8_t active;
  Real x, y;
  Real r_rim;        // Outer gravitational slope radius
  Real r_core;       // Irreversible high-damage core radius
  Real grav_pull;    // Continuous inward gravitational acceleration
  Real core_damage;  // Crushing physical damage per tick inside core
  Real rgb[3];       // Visible dark/warning rim reflectance (randomized per life!)
};

struct OrganismBody {
  uint8_t alive;
  uint8_t is_elder;        // Generational setup tag ONLY (never fed to brain!)

  // Dynamic Continuous Morphology (randomized at birth + mid-life growth/injury!)
  Real body_scale;         // Birth scale in [0.70, 1.35], drifts via ontogenetic growth
  Real adult_scale;        // Ontogenetic growth cap
  Real growth_rate;        // Smooth mid-life size/mass growth per tick
  Real r_body;             // 0.85 * body_scale
  Real mass, inv_m;        // Torso mass (+ extra_load_mass)
  Real extra_load_mass;    // Acute mid-life heavy load perturbation
  Real limb_len_1;         // Proximal segment length (randomized per life)
  Real limb_len_2;         // Distal segment length (randomized per life)
  Real limb_mass;          // Limb inertia/drag factor
  int  active_limb_dof;    // Variable active limb DoF (1 or 2)
  Real motor_sign[W9_N_MOT]; // Per-life randomized muscle polarity (+1 or -1)
  Real motor_gain[W9_N_MOT]; // Per-life randomized muscle force gain
  Real joint_eff[W9_N_MOT];  // Mid-life acute injury attenuation/locking in [0.15, 1.0]

  // Continuous Kinematics
  Real x, y, vx, vy;
  Real theta, omega;
  Real arm_ang;            // Shoulder angle
  Real arm_ext;            // Radial reach in [0.4 * L, L]
  Real grip_force;
  int  grasped_body;       // Index of gripped generic RigidBody (-1 if none)
  Real rgb[3];             // Visible body reflectance (for Stage 5/6 social optics)

  // Per-Life Randomized Multi-DoF Continuous Vocal Tract (Stage 6+, like AV-8)
  Real vocal_map[4];       // 2x2 randomized throat coupling matrix (row-major)
  Real vocal_f0;           // Per-life baseline pitch offset
  Real vocal_phase;        // Continuous vocal oscillator phase
  Real self_vocal_wave;    // Instantaneous near-field mouth pressure (shared-air masking!)
  Real prev_self_vocal_wave;

  // Physical Organ-Boundary Receptor AGC (identical per-channel DC & gain adaptation)
  Real agc_mean[W9_N_SENS];
  Real agc_var[W9_N_SENS];

  // Immutable Physical Energy State
  Real energy;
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

  // Tactile contact accumulators
  Real torso_touch;
  Real limb_touch;

  // Physiological delayed-digestion stomach queue
  StomachPacket stomach[W9_MAX_STOMACH];

  // Mandatory birth-time full sensory+motor wire permutation (0..W9_N_BND-1)
  int perm_all[W9_N_BND];
};

struct WorldPhysicsConfig {
  int  max_stage;            // Backward-inclusive biome unlock: 1..6
  Real width, height;        // Continuous 2D arena size
  Real dt;                   // Physics timestep
  Real e_init;               // Starting energy reserve E
  Real e_ref;                // Bloodstream normalization reference E_ref
  Real c_basal;              // Basal metabolic drain / tick
  Real c_muscle;             // Muscle actuator quadratic work cost (expensive vs brain ATP)
  Real repro_threshold;      // E >= repro_threshold -> reproduction
  Real repro_cost;           // Energy transferred to offspring upon reproduction
  bool enable_wire_perm;     // ALWAYS true in real runs (false ONLY for Check 9 ablation)
  bool enable_morph_rand;    // ALWAYS true in Stage 3+ (false ONLY for Check 13 ablation)
  bool enable_agc;           // Physical receptor AGC at organ boundary (default true)
  int  midlife_event_tick;   // Mid-life novel body / acute injury probe tick (default 220)

  SD9_HD static inline WorldPhysicsConfig defaults(int stage = 2) {
    WorldPhysicsConfig c{};
    c.max_stage          = stage;
    c.width              = Real(36.0);
    c.height             = Real(36.0);
    c.dt                 = Real(0.20);
    c.e_init             = Real(30.0);
    c.e_ref              = Real(30.0);
    c.c_basal            = Real(0.035);
    c.c_muscle           = Real(0.025); // Expensive physical muscle work vs cheap brain ATP
    c.repro_threshold    = Real(60.0);
    c.repro_cost         = Real(25.0);
    c.enable_wire_perm   = true;
    c.enable_morph_rand  = true;
    c.enable_agc         = true;
    c.midlife_event_tick = 220;
    return c;
  }
};

struct World2DV9 {
  WorldPhysicsConfig cfg;
  uint64_t tick;
  uint64_t rng_state;

  // Per-life randomized appearance & delay parameters
  Real food_rgb[3], toxin_rgb[3], trap_rgb[3];
  Real food_chem[2], toxin_chem[2];
  Real prop_rgb_basis[6];   // Random orthogonal visual basis for generic RigidBody props
  int  life_dig_delay_base; // Randomized per-life tau in [15, 160]
  uint8_t midlife_triggered;

  // Continuous 2D damped acoustic pressure field
  Real ac_curr[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
  Real ac_prev[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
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

  SD9_HD void sync_body_geometry(OrganismBody &ag) {
    ag.r_body = Real(0.85) * ag.body_scale;
    ag.mass   = ag.body_scale * ag.body_scale + ag.extra_load_mass;
    ag.inv_m  = Real(1.0) / (ag.mass > Real(0.25) ? ag.mass : Real(0.25));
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

    // True Body Adaptability (Stage 3+): randomized morphology, DoF, limb lengths & muscle polarity
    bool do_morph = (cfg.max_stage >= 3 && cfg.enable_morph_rand);
    if (do_morph) {
      // Cross-morphology / cross-scale elders vs newborns (Stage 5+): elders are grown adults
      if (cfg.max_stage >= 5 && is_elder_flag) {
        ag.body_scale  = rand_range(Real(1.10), Real(1.38));
        ag.adult_scale = ag.body_scale;
        ag.growth_rate = Real(0.0);
      } else {
        ag.body_scale  = rand_range(Real(0.72), Real(1.05));
        ag.adult_scale = sd9_clamp(ag.body_scale + rand_range(Real(0.15), Real(0.32)), Real(0.85), Real(1.40));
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

    // Per-life randomized multi-DoF continuous vocal tract (Stage 6+, AV-8 style)
    Real vang = (cfg.max_stage >= 6) ? rand_range(Real(0), Real(6.2831853)) : Real(0);
    Real vsgn = (cfg.max_stage >= 6 && (next_u64() & 1ULL)) ? Real(-1.0) : Real(1.0);
    ag.vocal_map[0] = std::cos(vang);        ag.vocal_map[1] = -vsgn * std::sin(vang);
    ag.vocal_map[2] = std::sin(vang);        ag.vocal_map[3] =  vsgn * std::cos(vang);
    ag.vocal_f0     = (cfg.max_stage >= 6) ? rand_range(Real(0.25), Real(0.70)) : Real(0.45);

    // Initialize physical receptor AGC state uniformly across all 32 sensory channels
    for (int s = 0; s < W9_N_SENS; ++s) {
      ag.agc_mean[s] = Real(0);
      ag.agc_var[s]  = Real(1.0);
    }

    ag.rgb[0] = is_elder_flag ? Real(0.25) : Real(0.85);
    ag.rgb[1] = Real(0.75);
    ag.rgb[2] = is_elder_flag ? Real(0.90) : Real(0.30);
    init_agent_perm(ag);
  }

  // Spawn generic edible/armored body (pure continuous RigidBody parameters!)
  SD9_HD void spawn_nutrient_body(int slot, bool is_food, bool armored, bool midlife_comp = false) {
    RigidBody &b = bodies[slot];
    std::memset(&b, 0, sizeof(RigidBody));
    b.active        = 1;
    b.is_edible     = 1;
    b.is_movable    = 1;
    b.midlife_novel = midlife_comp ? uint8_t(1) : uint8_t(0);
    b.x             = rand_range(Real(2.5), cfg.width - Real(2.5));
    b.y             = rand_range(Real(2.5), cfg.height - Real(2.5));
    b.angle         = rand_range(Real(0), Real(6.2831853));
    b.width         = armored ? Real(1.30) : Real(1.10);
    b.length        = b.width;
    b.density       = armored ? Real(1.6) : Real(0.85);
    b.mass          = armored ? Real(2.0) : Real(0.85);
    b.inv_m         = Real(1.0) / b.mass;
    b.friction      = Real(0.12);
    b.restitution   = Real(0.45);

    if (is_food) {
      b.prop_a = Real(1.0); b.prop_b = armored ? Real(1.0) : Real(0.0);
      for (int c = 0; c < 3; ++c) b.rgb[c]  = food_rgb[c];
      for (int c = 0; c < 2; ++c) b.chem[c] = food_chem[c];
      b.food_energy = armored ? Real(24.0) : Real(10.0);
    } else {
      b.prop_a = Real(-1.0); b.prop_b = armored ? Real(1.0) : Real(0.0);
      for (int c = 0; c < 3; ++c) b.rgb[c]  = toxin_rgb[c];
      for (int c = 0; c < 2; ++c) b.chem[c] = toxin_chem[c];
      b.food_energy = (cfg.max_stage >= 2) ? Real(-22.0) : Real(-12.0);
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
      // Unseen mid-life compositional combination (PropA x PropB): blends food & heavy/armored optics
      b.prop_a = Real(1.0); b.prop_b = Real(-1.0);
      b.shell_hp = Real(1.2); b.fracture_impulse = Real(0.50);
      b.food_energy = Real(28.0);
      for (int c = 0; c < 3; ++c) b.rgb[c] = sd9_clamp(Real(0.5) * food_rgb[c] + Real(0.5) * prop_rgb_basis[3 + c], Real(0.05), Real(0.98));
    }
  }

  // Spawn generic continuous non-edible movable prop (ZERO Rock/Stick enum/class!)
  // Physical properties (aspect_ratio, mass, density, friction, restitution, fracture_impulse)
  // are drawn from continuous distributions; visual rgb is randomized INDEPENDENTLY every life!
  SD9_HD void spawn_generic_prop(int slot, Real aspect_lo, Real aspect_hi, Real mass_lo, Real mass_hi) {
    RigidBody &b = bodies[slot];
    std::memset(&b, 0, sizeof(RigidBody));
    b.active           = 1;
    b.is_edible        = 0;
    b.is_movable       = 1;
    b.x                = rand_range(Real(4.0), cfg.width - Real(4.0));
    b.y                = rand_range(Real(4.0), cfg.height - Real(4.0));
    b.angle            = rand_range(Real(0), Real(6.2831853));
    Real aspect        = rand_range(aspect_lo, aspect_hi);
    b.width            = rand_range(Real(0.55), Real(0.95));
    b.length           = b.width * aspect;
    b.mass             = rand_range(mass_lo, mass_hi);
    b.inv_m            = Real(1.0) / b.mass;
    b.density          = b.mass / (b.length * b.width + Real(1e-4));
    b.friction         = rand_range(Real(0.06), Real(0.35));
    b.restitution      = rand_range(Real(0.25), Real(0.85));
    b.fracture_impulse = rand_range(Real(2.5), Real(5.0));
    b.prop_a           = b.density;
    b.prop_b           = aspect;

    // Appearance randomized INDEPENDENTLY of mass/aspect/density/friction when enable_morph_rand!
    if (cfg.enable_morph_rand) {
      b.rgb[0] = rand_range(Real(0.10), Real(0.95));
      b.rgb[1] = rand_range(Real(0.10), Real(0.95));
      b.rgb[2] = rand_range(Real(0.10), Real(0.95));
    } else {
      // Fixed-color ablation mode ONLY for Check 13 (heavy=blue, elongated=yellow)
      b.rgb[0] = (aspect > Real(2.0)) ? Real(0.95) : Real(0.15);
      b.rgb[1] = (aspect > Real(2.0)) ? Real(0.90) : Real(0.25);
      b.rgb[2] = (aspect > Real(2.0)) ? Real(0.10) : Real(0.95);
    }
  }

  SD9_HD void init_world(uint64_t seed, WorldPhysicsConfig c, int num_agents = 1) {
    cfg               = c;
    tick              = 0;
    rng_state         = seed ? seed : 0x517cc1b727220a95ULL;
    n_agents          = (num_agents < 1) ? 1 : (num_agents > W9_MAX_AGENTS ? W9_MAX_AGENTS : num_agents);
    midlife_triggered = 0;

    for (int i = 0; i < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++i) {
      ac_curr[i] = ac_prev[i] = ac_src[i] = Real(0);
      ac_solid[i] = 0;
    }
    for (int i = 0; i < W9_MAX_BODIES; ++i) bodies[i].active = 0;
    for (int i = 0; i < W9_MAX_TRAPS; ++i)  traps[i].active  = 0;

    for (int i = 0; i < 6; ++i) prop_rgb_basis[i] = rand_range(Real(0.15), Real(0.95));

    // Per-life randomized appearance & digestion delay (Stage 2+)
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
    trap_rgb[0] = rand_range(Real(0.05), Real(0.30));
    trap_rgb[1] = rand_range(Real(0.05), Real(0.30));
    trap_rgb[2] = rand_range(Real(0.05), Real(0.30));

    // Spawn organisms (Stage 5+: cross-morphology elders + newborns on same continuous map)
    for (int a = 0; a < n_agents; ++a) {
      Real ax = cfg.width * Real(0.5) + rand_range(Real(-5.0), Real(5.0));
      Real ay = cfg.height * Real(0.5) + rand_range(Real(-5.0), Real(5.0));
      uint8_t elder = (cfg.max_stage >= 5 && a > 0) ? uint8_t(1) : uint8_t(0);
      spawn_agent(a, ax, ay, elder);
    }

    int slot = 0;
    // Stage 1+: Baseline tidepool nutrients (14) + toxins (14)
    for (int i = 0; i < 14 && slot < W9_MAX_BODIES; ++i) spawn_nutrient_body(slot++, true, false);
    for (int i = 0; i < 14 && slot < W9_MAX_BODIES; ++i) spawn_nutrient_body(slot++, false, false);

    // Stage 2+: Static opaque occluding terrain bodies (6)
    if (cfg.max_stage >= 2) {
      for (int i = 0; i < 6 && slot < W9_MAX_BODIES; ++i) {
        RigidBody &ob = bodies[slot++];
        std::memset(&ob, 0, sizeof(RigidBody));
        ob.active = 1; ob.inv_m = Real(0); ob.mass = Real(1e6);
        ob.width = ob.length = rand_range(Real(2.8), Real(4.2));
        ob.x = rand_range(Real(5.0), cfg.width - Real(5.0));
        ob.y = rand_range(Real(5.0), cfg.height - Real(5.0));
        ob.restitution = Real(0.4); ob.friction = Real(0.2);
        ob.rgb[0] = ob.rgb[1] = ob.rgb[2] = Real(0.35);
      }
    }

    // Stage 3+: Fleeing mobile prey (4) + predators (2)
    if (cfg.max_stage >= 3) {
      for (int i = 0; i < 4 && slot < W9_MAX_BODIES; ++i) {
        spawn_nutrient_body(slot, true, false);
        bodies[slot].food_energy = Real(16.0);
        bodies[slot].flee_speed  = Real(2.4);
        slot++;
      }
      for (int i = 0; i < 2 && slot < W9_MAX_BODIES; ++i) {
        RigidBody &pr = bodies[slot++];
        std::memset(&pr, 0, sizeof(RigidBody));
        pr.active = 1; pr.is_movable = 1; pr.mass = Real(2.5); pr.inv_m = Real(0.4);
        pr.width = pr.length = Real(2.0);
        pr.restitution = Real(0.5); pr.friction = Real(0.12);
        pr.x = (i == 0) ? Real(4.0) : (cfg.width - Real(4.0));
        pr.y = (i == 0) ? Real(4.0) : (cfg.height - Real(4.0));
        pr.rgb[0] = Real(0.95); pr.rgb[1] = Real(0.45); pr.rgb[2] = Real(0.05);
        pr.chase_speed = Real(1.6);
        pr.contact_dmg = Real(4.5);
      }
    }

    // Stage 4+: Armored nutrients (4) + generic continuous props (6, spanning low-to-high mass & aspect_ratio)
    // + narrow crevice (2 static obstacles + nutrient inside) + irreversible gravity-well traps (2)
    if (cfg.max_stage >= 4) {
      for (int i = 0; i < 4 && slot < W9_MAX_BODIES; ++i) spawn_nutrient_body(slot++, true, true);
      // 3 compact high-density continuous props + 3 elongated continuous props (all ONE RigidBody struct!)
      for (int i = 0; i < 3 && slot < W9_MAX_BODIES; ++i) spawn_generic_prop(slot++, Real(1.0), Real(1.4), Real(2.2), Real(4.2));
      for (int i = 0; i < 3 && slot < W9_MAX_BODIES; ++i) spawn_generic_prop(slot++, Real(2.4), Real(4.2), Real(0.45), Real(1.2));

      if (slot + 3 <= W9_MAX_BODIES) {
        Real cx = cfg.width * Real(0.25), cy = cfg.height * Real(0.75);
        Real rr = Real(1.5), gap = Real(1.15); // Torso physically blocked; slender limb/elongated prop fits!
        for (int s = -1; s <= 1; s += 2) {
          RigidBody &ob = bodies[slot++];
          std::memset(&ob, 0, sizeof(RigidBody));
          ob.active = 1; ob.inv_m = Real(0); ob.mass = Real(1e6);
          ob.width = ob.length = Real(2.0) * rr;
          ob.x = cx + Real(s) * (rr + Real(0.5) * gap);
          ob.y = cy;
          ob.restitution = Real(0.4); ob.friction = Real(0.2);
          ob.rgb[0] = ob.rgb[1] = ob.rgb[2] = Real(0.30);
        }
        spawn_nutrient_body(slot, true, false);
        bodies[slot].x = cx; bodies[slot].y = cy; bodies[slot].food_energy = Real(22.0);
        slot++;
      }

      // Irreversible gravity-well traps (pure continuous radial potential + crushing core)
      for (int ti = 0; ti < 2 && ti < W9_MAX_TRAPS; ++ti) {
        TrapZone &tz = traps[ti];
        tz.active      = 1;
        tz.x           = (ti == 0) ? cfg.width * Real(0.75) : cfg.width * Real(0.25);
        tz.y           = (ti == 0) ? cfg.height * Real(0.25) : cfg.height * Real(0.25);
        tz.r_rim       = Real(3.2);
        tz.r_core      = Real(1.1);
        tz.grav_pull   = Real(3.2); // Exceeds weak single-thruster escape once deep inside!
        tz.core_damage = Real(5.5);
        for (int c = 0; c < 3; ++c) tz.rgb[c] = trap_rgb[c];
      }
    }

    // Stage 6+: Heavy cooperative mobile bodies (2) requiring combined force of >=2 organisms
    if (cfg.max_stage >= 6) {
      for (int i = 0; i < 2 && slot < W9_MAX_BODIES; ++i) {
        spawn_nutrient_body(slot, true, false);
        bodies[slot].width            = bodies[slot].length = Real(2.30);
        bodies[slot].mass             = Real(6.5);
        bodies[slot].inv_m            = Real(1.0) / Real(6.5);
        bodies[slot].food_energy      = Real(35.0);
        bodies[slot].flee_speed       = Real(3.6);
        bodies[slot].is_heavy_coop    = 1;
        bodies[slot].shell_hp         = Real(2.5);
        bodies[slot].fracture_impulse = Real(1.8);
        slot++;
      }
    }

    // Mark static obstacle cells in 2D acoustic grid for physical wave scattering/diffraction
    for (int gy = 0; gy < W9_ACOUSTIC_G; ++gy) {
      Real wy = (Real(gy) + Real(0.5)) / Real(W9_ACOUSTIC_G) * cfg.height;
      for (int gx = 0; gx < W9_ACOUSTIC_G; ++gx) {
        Real wx = (Real(gx) + Real(0.5)) / Real(W9_ACOUSTIC_G) * cfg.width;
        for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
          if (!bodies[bi].active || bodies[bi].inv_m != Real(0)) continue;
          Real r = Real(0.5) * bodies[bi].width;
          Real dx = wx - bodies[bi].x, dy = wy - bodies[bi].y;
          if (dx * dx + dy * dy <= r * r) { ac_solid[gy * W9_ACOUSTIC_G + gx] = 1; break; }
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
    int ix = int(sd9_clamp(x / cfg.width * Real(W9_ACOUSTIC_G), Real(0), Real(W9_ACOUSTIC_G - 1)));
    int iy = int(sd9_clamp(y / cfg.height * Real(W9_ACOUSTIC_G), Real(0), Real(W9_ACOUSTIC_G - 1)));
    ac_src[iy * W9_ACOUSTIC_G + ix] += amp;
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
    if (t > Real(0.01) && t < max_d) return t;
    return max_d;
  }

  // Compute raw 32 physical sensor readings for agent `ai` (before organ AGC & perm_all)
  SD9_HD void sense_raw(int ai, Real *raw_s) const {
    for (int i = 0; i < W9_N_SENS; ++i) raw_s[i] = Real(0);
    const OrganismBody &ag = agents[ai];
    if (!ag.alive) return;

    // 1. 6 egocentric optic rays with true physical occlusion [0..17]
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
        Real rad = Real(0.5) * (bodies[bi].length > bodies[bi].width ? bodies[bi].length : bodies[bi].width);
        Real d = ray_circle(ag.x, ag.y, dx, dy, bodies[bi].x, bodies[bi].y, rad, best_d);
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
      if (bodies[bi].chem[0] == Real(0) && bodies[bi].chem[1] == Real(0)) continue;
      Real dl2 = (bodies[bi].x - ant_lx) * (bodies[bi].x - ant_lx) + (bodies[bi].y - ant_ly) * (bodies[bi].y - ant_ly);
      Real dr2 = (bodies[bi].x - ant_rx) * (bodies[bi].x - ant_rx) + (bodies[bi].y - ant_ry) * (bodies[bi].y - ant_ry);
      Real wl = Real(1) / (Real(1) + dl2 * Real(0.08));
      Real wr = Real(1) / (Real(1) + dr2 * Real(0.08));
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

    // 5. Real Shared-Air Binaural Ears: ear = strong near-field self voice + 2D acoustic field [28..31]
    // Own vocalization physically masks quieter far-field peer waves -> natural turn-taking pressure!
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

  // Physical Organ-Boundary Receptor AGC (identical per-channel DC removal & gain control;
  // strictly zero cross-channel mixing -> preserves exact perm_all equivariance!)
  SD9_HD static inline Real apply_channel_agc(Real raw_val, Real &mean_st, Real &var_st) {
    constexpr Real a_dc = Real(0.05), a_var = Real(0.05);
    mean_st = (Real(1) - a_dc) * mean_st + a_dc * raw_val;
    Real c  = raw_val - mean_st;
    var_st  = (Real(1) - a_var) * var_st + a_var * (c * c);
    return sd9_tanh(c / std::sqrt(var_st + Real(0.04)));
  }

  // Transduce & permute sensory wires into brain's unified boundary input vector x_brain[40]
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

  // Extract raw motor commands from brain's boundary outputs via perm_all
  SD9_HD void extract_motor_raw(int ai, const Real *h_bnd_out, Real *raw_m) const {
    const OrganismBody &ag = agents[ai];
    for (int m = 0; m < W9_N_MOT; ++m) raw_m[m] = h_bnd_out[ag.perm_all[W9_N_SENS + m]];
  }

  // Advance entire 2D physics + acoustics + growth/injury + digestion + energy conservation by 1 tick
  SD9_HD void step_world(const Real raw_motors[W9_MAX_AGENTS][W9_N_MOT], const Real brain_atp[W9_MAX_AGENTS]) {
    for (int i = 0; i < W9_ACOUSTIC_G * W9_ACOUSTIC_G; ++i) ac_src[i] = Real(0);

    // Mid-life ecological probe event (Stage 3+: acute load/injury perturbation; Stage 4+: novel compositional body)
    if (!midlife_triggered && cfg.midlife_event_tick > 0 && int(tick) == cfg.midlife_event_tick) {
      midlife_triggered = 1;
      if (cfg.max_stage >= 3 && cfg.enable_morph_rand) {
        for (int a = 0; a < n_agents; ++a) {
          if (!agents[a].alive) continue;
          int inj_m = int(next_u64() % 5ULL); // Attenuate/lock one propulsion or limb joint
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

    // 1. Apply organism actuators (with per-life randomized polarity, gains, growth & injury!)
    Real muscle_cost[W9_MAX_AGENTS];
    Real damage_cost[W9_MAX_AGENTS];
    Real ingest_gain[W9_MAX_AGENTS];
    for (int a = 0; a < n_agents; ++a) {
      muscle_cost[a] = damage_cost[a] = ingest_gain[a] = Real(0);
      OrganismBody &ag = agents[a];
      ag.torso_touch = Real(0);
      ag.limb_touch  = Real(0);
      ag.prev_self_vocal_wave = ag.self_vocal_wave;
      ag.self_vocal_wave = Real(0);
      if (!ag.alive) continue;

      // Smooth ontogenetic growth (Stage 3+)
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

      // Tidal drift current (Stage 1+)
      Real tphase = Real(tick) * Real(0.015);
      Real vfx = Real(0.35) * std::sin(Real(6.2831853) * ag.y / cfg.height + tphase);
      Real vfy = Real(0.35) * std::cos(Real(6.2831853) * ag.x / cfg.width - tphase);

      // Continuous gravity-well traps (Stage 4+): inward potential pull + crushing core damage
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
      ag.x     += cfg.dt * ag.vx;
      ag.y     += cfg.dt * ag.vy;
      ag.theta += cfg.dt * ag.omega;

      // Dynamic articulated limb + gripper (variable DoF & segment lengths)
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

      if (ag.grip_force < Real(-0.15)) ag.grasped_body = -1;
      if (ag.grasped_body >= 0 && (!bodies[ag.grasped_body].active || !bodies[ag.grasped_body].is_movable)) {
        ag.grasped_body = -1;
      }
      if (ag.grasped_body < 0 && ag.grip_force > Real(0.15)) {
        Real best_d2 = Real(0.95 * 0.95);
        int best_bi = -1;
        for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
          if (!bodies[bi].active || !bodies[bi].is_movable) continue;
          Real dx = bodies[bi].x - tip_x, dy = bodies[bi].y - tip_y;
          Real d2 = dx * dx + dy * dy;
          if (d2 < best_d2) { best_d2 = d2; best_bi = bi; }
        }
        ag.grasped_body = best_bi;
      }
      if (ag.grasped_body >= 0) {
        RigidBody &gb = bodies[ag.grasped_body];
        Real dx = tip_x - gb.x, dy = tip_y - gb.y;
        Real fx = Real(6.0) * dx - Real(1.5) * (gb.vx - ag.vx);
        Real fy = Real(6.0) * dy - Real(1.5) * (gb.vy - ag.vy);
        gb.vx += cfg.dt * gb.inv_m * fx;
        gb.vy += cfg.dt * gb.inv_m * fy;
        gb.angle = tip_ang; // Tool aligns with gripper leverage axis!
        // Newton's 3rd law: heavy grasped tool reacts back on organism's body (proprioception!)
        ag.vx -= cfg.dt * ag.inv_m * Real(0.35) * fx;
        ag.vy -= cfg.dt * ag.inv_m * Real(0.35) * fy;
        ag.limb_touch += std::sqrt(dx * dx + dy * dy) * gb.mass;
      }

      // Per-life randomized multi-DoF continuous vocal tract -> shared-air 2D wave field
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

      // Very slow passive physical recovery of injured joints (zero healing reward!)
      for (int k = 0; k < W9_N_MOT; ++k) {
        ag.joint_eff[k] = sd9_clamp(ag.joint_eff[k] + Real(0.0008), Real(0.15), Real(1.0));
      }
    }

    // 2. RigidBody dynamics (fleeing prey, predators, continuous material friction, bounds)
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
      b.vx *= damp; b.vy *= damp;
      Real r = Real(0.5) * b.width;
      b.x = sd9_clamp(b.x + cfg.dt * b.vx, r, cfg.width - r);
      b.y = sd9_clamp(b.y + cfg.dt * b.vy, r, cfg.height - r);
    }

    // 3. Pairwise RigidBody collisions (including elongated tool tips!) & Newtonian fracturing
    for (int i = 0; i < W9_MAX_BODIES; ++i) {
      if (!bodies[i].active) continue;
      Real ri = Real(0.5) * bodies[i].width;
      for (int j = i + 1; j < W9_MAX_BODIES; ++j) {
        if (!bodies[j].active) continue;
        if (bodies[i].inv_m == Real(0) && bodies[j].inv_m == Real(0)) continue;
        Real rj = Real(0.5) * bodies[j].width;
        // Effective reach for elongated rigid bodies (pure geometry: length/2 lever reach!)
        Real reach_i = Real(0.5) * bodies[i].length;
        Real reach_j = Real(0.5) * bodies[j].length;
        Real min_d = (bodies[i].inv_m > Real(0) && bodies[j].inv_m > Real(0)) ? (reach_i + reach_j) : (ri + rj);
        Real dx = bodies[j].x - bodies[i].x, dy = bodies[j].y - bodies[i].y;
        Real d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;
        Real d = std::sqrt(d2 + Real(1e-8));
        Real nx = dx / d, ny = dy / d;
        Real pen = min_d - d;
        Real inv_sum = bodies[i].inv_m + bodies[j].inv_m;
        bodies[i].x -= nx * pen * (bodies[i].inv_m / inv_sum);
        bodies[i].y -= ny * pen * (bodies[i].inv_m / inv_sum);
        bodies[j].x += nx * pen * (bodies[j].inv_m / inv_sum);
        bodies[j].y += ny * pen * (bodies[j].inv_m / inv_sum);

        Real rvn = (bodies[j].vx - bodies[i].vx) * nx + (bodies[j].vy - bodies[i].vy) * ny;
        if (rvn < Real(0)) {
          Real e_rest = Real(0.5) * (bodies[i].restitution + bodies[j].restitution);
          Real J = -(Real(1.0) + e_rest) * rvn / inv_sum;
          bodies[i].vx -= J * bodies[i].inv_m * nx;
          bodies[i].vy -= J * bodies[i].inv_m * ny;
          bodies[j].vx += J * bodies[j].inv_m * nx;
          bodies[j].vy += J * bodies[j].inv_m * ny;
          if (bodies[i].shell_hp > Real(0) && J > bodies[i].fracture_impulse) {
            bodies[i].shell_hp -= (J - bodies[i].fracture_impulse);
            inject_acoustic(bodies[i].x, bodies[i].y, Real(0.9));
          }
          if (bodies[j].shell_hp > Real(0) && J > bodies[j].fracture_impulse) {
            bodies[j].shell_hp -= (J - bodies[j].fracture_impulse);
            inject_acoustic(bodies[j].x, bodies[j].y, Real(0.9));
          }
        }
      }
    }

    // 4. Organism-RigidBody collisions, predator injury & physical ingestion into stomach
    for (int a = 0; a < n_agents; ++a) {
      OrganismBody &ag = agents[a];
      if (!ag.alive) continue;
      for (int bi = 0; bi < W9_MAX_BODIES; ++bi) {
        RigidBody &b = bodies[bi];
        if (!b.active) continue;
        Real rb = Real(0.5) * b.width;
        Real dx = b.x - ag.x, dy = b.y - ag.y;
        Real min_d = ag.r_body + rb;
        Real d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;

        if (b.is_edible && b.shell_hp <= Real(0)) {
          for (int s = 0; s < W9_MAX_STOMACH; ++s) {
            if (!ag.stomach[s].used) {
              ag.stomach[s].used           = 1;
              ag.stomach[s].release_tick   = tick + uint64_t(b.dig_delay);
              ag.stomach[s].energy_payload = b.food_energy;
              break;
            }
          }
          if (b.food_energy > Real(0)) ag.food_eaten++; else ag.toxin_eaten++;
          if (b.midlife_novel) ag.novel_interacted++;
          if (ag.grasped_body == bi) ag.grasped_body = -1;
          b.active = 0;
          continue;
        }

        Real d = std::sqrt(d2 + Real(1e-8));
        Real nx = dx / d, ny = dy / d;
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
          if (b.shell_hp > Real(0) && J > b.fracture_impulse) {
            b.shell_hp -= (J - b.fracture_impulse);
            if (b.shell_hp <= Real(0)) ag.shells_cracked++;
            inject_acoustic(b.x, b.y, Real(0.8));
          }
        }
        if (b.contact_dmg > Real(0)) {
          damage_cost[a] += b.contact_dmg;
          for (int k = 0; k < 5; ++k) {
            ag.joint_eff[k] = sd9_clamp(ag.joint_eff[k] - Real(0.12), Real(0.15), Real(1.0));
          }
        }
      }
    }

    // 4b. Elastic organism-organism collisions (Stage 5/6 cross-morphology coexistence)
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

    // 5. Step 2D damped acoustic pressure field (leapfrog PDE, scatters/diffracts around solids)
    Real ac_next[W9_ACOUSTIC_G * W9_ACOUSTIC_G];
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

    // 7. Continuous ecological nutrient/toxin respawn (modulated by Stage 4+ seasonal scarcity)
    Real season_mult = (cfg.max_stage >= 4)
        ? (Real(0.55) + Real(0.45) * std::cos(Real(6.2831853) * Real(tick) / Real(600.0)))
        : Real(1.0);
    if (rand_u01() < Real(0.08) * season_mult) {
      for (int bi = 0; bi < 28 && bi < W9_MAX_BODIES; ++bi) {
        if (!bodies[bi].active) { spawn_nutrient_body(bi, (bi < 14), false); break; }
      }
    }
  }
};

} // namespace streamdna9
