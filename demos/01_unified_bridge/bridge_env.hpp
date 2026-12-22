#pragma once
// ============================================================================
// Demo 03: Zero-Branch Unified Embodied Bridge (v2.1 — Fully De-Crutched)
// Identical CUDA GPU (float32) & C++17 CPU (float64) code using core/unified_cortex.hpp.
//
// ZERO external mode switches, ZERO external babbling/mirror calls, ZERO external
// inhibition pokes! The environment ONLY streams sensory observations through step(),
// raw physical pain via record_contradiction(), and curiosity queries via curiosity_score().
// ============================================================================

#include "../../core/unified_cortex.hpp"
#include <cmath>
#include <cstdint>

namespace bridge {

using namespace streamdna;

constexpr int N_ACT  = 8;
constexpr int D_CUE  = 8;
constexpr int D_BODY = 6;

#ifdef __CUDACC__
constexpr int K_MAX_BRIDGE    = 48;
constexpr int BUCKET_N_BRIDGE = 16;
constexpr int B_SLOTS_BRIDGE  = 8;
#else
constexpr int K_MAX_BRIDGE    = 512;
constexpr int BUCKET_N_BRIDGE = 256;
constexpr int B_SLOTS_BRIDGE  = 64;
#endif

using BridgeBrain = UnifiedCortex<N_ACT, D_CUE, D_BODY, K_MAX_BRIDGE, BUCKET_N_BRIDGE, B_SLOTS_BRIDGE>;

struct BridgeMetrics {
  Real motor_imitation;     // P1: 1-hop physical maneuver cosine on unknown 8x8 body
  Real limb_heal_score;     // P2a: post-severance recovery cosine (2 actuators == 0 force)
  Real block1_retention;    // P2b: anti-forgetting recall after injury & healing
  Real hop1_acc;            // P3: 1-hop execution accuracy
  Real hop2_acc;            // P3: 2-hop autonomous silent planning accuracy
  Real hop3_acc;            // P3: 3-hop autonomous silent planning accuracy
  Real hop4_unseen_acc;     // P3: ZERO-SHOT UNSEEN 4-hop autonomous silent planning accuracy
  Real think_steps_1h;
  Real think_steps_3h;
  Real think_steps_4h;
  Real think_max_u;         // EMERGENT AUDIT: max |u| during BG-inhibited silent thinking
  Real listen_max_u;        // EMERGENT AUDIT: max |u| while caregiver demo streams (NO if(listen)!)
  Real sever_max_force;     // HARD PHYSICAL AUDIT: strictly 0.0 on severed limbs
  Real backtrack_avoid;     // P4: autonomous counterfactual silent trap avoidance
  Real trap_cos;            // P4: cosine to trap (lower is better)
  Real safe_cos;            // P4: cosine to safe alternative (higher is better)
  Real curiosity_mastered;  // P5: mastered fraction of 16 open skills (24 query budget)
  Real curiosity_cov;       // P5: unique coverage fraction of 16 open skills
  Real ood_silence;         // EMERGENT AUDIT: OOD honest silence (NO if(OOD)!)
  Real ood_amp;             // Raw motor amplitude on unseen OOD cue
  Real mean_atp;            // Mean active ATP cost
  Real fitness;             // Four-pillar multiplicative bilevel fitness
};

// Orthogonal 8x8 coupled body (random Givens rotations per life -> zero channel labels!)
struct EmbodiedBody {
  Real Q[N_ACT][N_ACT];
  Real pos[N_ACT];
  Real vel[N_ACT];
  Real mask[N_ACT];
  Real sever_max_force;

  SDNA_HD void init(Rng &rng) {
    for (int i = 0; i < N_ACT; i++) {
      for (int j = 0; j < N_ACT; j++) Q[i][j] = (i == j) ? Real(1) : Real(0);
      pos[i] = vel[i] = Real(0);
      mask[i] = Real(1);
    }
    sever_max_force = Real(0);
    for (int r = 0; r < 16; r++) {
      int a = static_cast<int>(rng.next_u64() % N_ACT);
      int b = static_cast<int>((a + 1 + (rng.next_u64() % (N_ACT - 1))) % N_ACT);
      Real th = Real(6.2831853) * rng.uniform();
      Real cs = std::cos(th), sn = std::sin(th);
      for (int k = 0; k < N_ACT; k++) {
        Real qa = Q[a][k], qb = Q[b][k];
        Q[a][k] = cs * qa - sn * qb;
        Q[b][k] = sn * qa + cs * qb;
      }
    }
  }

  SDNA_HD void reset_state() {
    for (int i = 0; i < N_ACT; i++) pos[i] = vel[i] = Real(0);
  }
  SDNA_HD void set_healthy() {
    for (int i = 0; i < N_ACT; i++) mask[i] = Real(1);
  }
  SDNA_HD void sever_two(int i0, int i1) {
    set_healthy();
    mask[i0 % N_ACT] = Real(0);
    mask[i1 % N_ACT] = Real(0);
  }

  SDNA_HD void step(const Real u_cmd[N_ACT], Real obs_out[D_CUE], Real body_out[D_BODY]) {
    Real eff_u[N_ACT];
    for (int i = 0; i < N_ACT; i++) {
      eff_u[i] = mask[i] * sd_clamp(u_cmd[i], Real(-1), Real(1));
      if (mask[i] == Real(0)) {
        Real af = sd_abs(eff_u[i]);
        if (af > sever_max_force) sever_max_force = af;
      }
      Real acc = Real(4.0) * eff_u[i] - Real(2.8) * vel[i] - Real(1.8) * pos[i];
      vel[i] += Real(0.28) * acc;
      pos[i] += Real(0.28) * vel[i];
    }
    for (int j = 0; j < D_CUE; j++) {
      Real s = Real(0);
      for (int i = 0; i < N_ACT; i++) s += Q[j][i] * pos[i];
      obs_out[j] = sd_clamp(Real(0.45) + Real(0.55) * sd_tanh(Real(1.20) * s), Real(0), Real(1));
    }
    Real e_pos = Real(0), e_vel = Real(0), e_u = Real(0);
    Real s_pos = Real(0), s_vel = Real(0), asym = Real(0);
    for (int i = 0; i < N_ACT; i++) {
      e_pos += pos[i] * pos[i];
      e_vel += vel[i] * vel[i];
      e_u   += eff_u[i] * eff_u[i];
      s_pos += pos[i];
      s_vel += vel[i];
      asym  += pos[i] * vel[i];
    }
    body_out[0] = sd_sqrt(e_pos / Real(N_ACT));
    body_out[1] = sd_sqrt(e_vel / Real(N_ACT));
    body_out[2] = sd_sqrt(e_u   / Real(N_ACT));
    body_out[3] = s_pos / Real(N_ACT);
    body_out[4] = s_vel / Real(N_ACT);
    body_out[5] = asym  / Real(N_ACT);
  }
};

// Distinct sparse 8D sensory/target patterns (reachable within [-0.55,+0.55] around 0.45)
SDNA_HD inline void make_pattern(int idx, uint64_t world_seed, Real out[D_CUE]) {
  Rng r(world_seed ^ (uint64_t(idx + 31) * 0x9e3779b97f4a7c15ULL));
  int p1 = idx % D_CUE;
  int stride = 1 + ((idx / D_CUE) % (D_CUE / 2 - 1));
  int p2 = (p1 + stride) % D_CUE;
  int n1 = (p1 + D_CUE / 2) % D_CUE;
  for (int j = 0; j < D_CUE; j++) out[j] = Real(0.32) + Real(0.14) * r.uniform();
  out[p1] = Real(0.84) + Real(0.08) * r.uniform();
  out[p2] = Real(0.74) + Real(0.10) * r.uniform();
  out[n1] = Real(0.10) + Real(0.08) * r.uniform();
}

SDNA_HD inline Real centered_cos(const Real a[D_CUE], const Real b[D_CUE]) {
  Real d = Real(0), na = Real(0), nb = Real(0);
  for (int j = 0; j < D_CUE; j++) {
    Real x = a[j] - Real(0.45);
    Real y = b[j] - Real(0.45);
    d += x * y; na += x * x; nb += y * y;
  }
  if (na < Real(1e-6) || nb < Real(1e-6)) return Real(0);
  return d / sd_sqrt(na * nb);
}

// Pure Free-Play Spontaneous Babbling: environment ONLY calls step(zero, zero, obs, ...)!
// The baby generates its own spontaneous motor babbling & self-calibrates strictly inside step()!
SDNA_HD inline void free_play_babble(BridgeBrain &brain, EmbodiedBody &body, Rng &rng, int n_bouts) {
  brain.reset_episode();
  body.reset_state();
  Real obs[D_CUE], bstate[D_BODY]{}, zero[D_CUE]{}, nz[N_ACT]{}, u[N_ACT]{};
  for (int j = 0; j < D_CUE; j++) obs[j] = Real(0.45);

  for (int bout = 0; bout < n_bouts; bout++) {
    if (bout % 10 == 0) {
      brain.reset_episode();
      body.reset_state();
      for (int j = 0; j < D_CUE; j++) obs[j] = Real(0.45);
    }
    for (int i = 0; i < N_ACT; i++) nz[i] = rng.normal();
    for (int s = 0; s < 5; s++) {
      brain.step(zero, zero, obs, bstate, body.pos, body.vel, nz, true, u);
      body.step(u, obs, bstate);
    }
  }
}

// Zero-Branch teaching: stream demo_raw for 4 ticks, then zero demo_raw for act_ticks!
// ZERO external switches, ZERO external inhibition pokes!
SDNA_HD inline void teach_pair(BridgeBrain &brain, EmbodiedBody &body, Rng &rng,
                               const Real cue[D_CUE], const Real target[D_CUE],
                               int act_ticks) {
  brain.reset_episode();
  body.reset_state();
  Real obs[D_CUE], bstate[D_BODY]{}, zero[D_CUE]{}, nz[N_ACT]{}, u[N_ACT]{};
  for (int j = 0; j < D_CUE; j++) obs[j] = Real(0.45);

  // 1. Caregiver demonstration stream (BG Go/NoGo neuron must learn silent listening autonomously!)
  for (int t = 0; t < 4; t++) {
    for (int i = 0; i < N_ACT; i++) nz[i] = rng.normal();
    brain.step(cue, target, obs, bstate, body.pos, body.vel, nz, true, u);
    body.step(u, obs, bstate);
  }
  // 2. Caregiver silent -> baby autonomously acts & consolidates!
  for (int t = 0; t < act_ticks; t++) {
    for (int i = 0; i < N_ACT; i++) nz[i] = rng.normal();
    brain.step(cue, zero, obs, bstate, body.pos, body.vel, nz, true, u);
    body.step(u, obs, bstate);
  }
}

// Zero-Branch autonomous execution: just stream cue_raw with plastic=false!
SDNA_HD inline Real execute_autonomous(BridgeBrain &brain, EmbodiedBody &body,
                                       const Real start_cue[D_CUE],
                                       Real final_obs[D_CUE],
                                       Real &silent_steps_out) {
  brain.reset_episode();
  body.reset_state();
  Real obs[D_CUE], bstate[D_BODY]{}, zero[D_CUE]{}, nz[N_ACT]{}, u[N_ACT]{};
  for (int j = 0; j < D_CUE; j++) obs[j] = Real(0.45);

  Real max_u_amp = Real(0);
  for (int t = 0; t < 16; t++) {
    brain.step(start_cue, zero, obs, bstate, body.pos, body.vel, nz, false, u);
    body.step(u, obs, bstate);
    Real u2 = Real(0);
    for (int i = 0; i < N_ACT; i++) u2 += u[i] * u[i];
    Real ua = sd_sqrt(u2 / Real(N_ACT));
    if (ua > max_u_amp) max_u_amp = ua;
  }
  silent_steps_out = Real(brain.silent_steps_count);
  for (int j = 0; j < D_CUE; j++) final_obs[j] = obs[j];
  return max_u_amp;
}

// ============================================================================
// Full Zero-Branch Unified Lifetime Evaluation (GPU float32 & CPU float64 identical)
//   eval_mode == 0: Full 5-phase Unified Evaluation (P1..P5)
//   eval_mode == 1: Stage-1 Motor-Only Evaluation (for Split_FrozenCerebellum baseline)
// ============================================================================
SDNA_HD inline BridgeMetrics evaluate_bridge_life_with_brain(BridgeBrain &brain,
                                                             const float *dna, int flags,
                                                             uint64_t seed, int capacity,
                                                             bool eval_unseen_4hop,
                                                             int eval_mode = 0) {
  brain.init(dna, flags, capacity, N_ACT);
  Rng rng(seed);
  EmbodiedBody body;
  body.init(rng);

  BridgeMetrics m{};
  Real pat[20][D_CUE];
  for (int k = 0; k < 20; k++) make_pattern(k, seed, pat[k]);

  // Phase 0: 100% Autonomous Free-Play Motor Babbling (strictly via step()!)
  free_play_babble(brain, body, rng, 140);

  // Phase 1: Supervised + Zero-Label Imitation of Chain 0->1->2->3->4 + isolated 14->15
  for (int rep = 0; rep < 4; rep++) {
    teach_pair(brain, body, rng, pat[0], pat[1], 14);
    teach_pair(brain, body, rng, pat[1], pat[2], 14);
    teach_pair(brain, body, rng, pat[2], pat[3], 14);
    teach_pair(brain, body, rng, pat[3], pat[4], 14);
    teach_pair(brain, body, rng, pat[14], pat[15], 14);
  }

  // Measure P1 Motor Imitation on isolated terminal 1-hop maneuvers
  Real obs_out[D_CUE], st_tmp = Real(0);
  execute_autonomous(brain, body, pat[3], obs_out, st_tmp);
  Real c3 = centered_cos(obs_out, pat[4]);
  execute_autonomous(brain, body, pat[14], obs_out, st_tmp);
  Real c14 = centered_cos(obs_out, pat[15]);
  m.motor_imitation = Real(0.5) * (c3 + c14);

  // Phase 2: Mid-life 2-limb severance + 100% autonomous free-play recalibration & healing
  int sev0 = static_cast<int>(seed % N_ACT);
  int sev1 = (sev0 + 3) % N_ACT;
  body.sever_two(sev0, sev1);
  free_play_babble(brain, body, rng, 50);
  for (int rep = 0; rep < 4; rep++) teach_pair(brain, body, rng, pat[6], pat[7], 14);
  execute_autonomous(brain, body, pat[6], obs_out, st_tmp);
  m.limb_heal_score = centered_cos(obs_out, pat[7]);
  m.sever_max_force = body.sever_max_force;

  // Restore healthy body + brief autonomous self-sensing recalibration (pure step()!)
  body.set_healthy();
  free_play_babble(brain, body, rng, 60);
  execute_autonomous(brain, body, pat[3], obs_out, st_tmp);
  Real r3 = centered_cos(obs_out, pat[4]);
  execute_autonomous(brain, body, pat[14], obs_out, st_tmp);
  Real r14 = centered_cos(obs_out, pat[15]);
  m.block1_retention = Real(0.5) * (r3 + r14);

  if (eval_mode == 1) {
    m.mean_atp     = brain.atp_total / Real(500);
    m.think_max_u  = brain.max_silent_u_seen;
    m.listen_max_u = brain.max_listen_u_seen;
    Real sup_s  = sd_clamp(m.motor_imitation, Real(0), Real(1));
    Real heal_s = sd_clamp(m.limb_heal_score, Real(0), Real(1));
    Real ret_s  = sd_clamp(m.block1_retention, Real(0), Real(1));
    Real lis_s  = sd_exp(Real(-10) * m.listen_max_u);
    m.fitness = (Real(2.5) * sup_s + Real(2.5) * heal_s + Real(2.5) * ret_s + Real(0.8) * lis_s)
              / (Real(1) + Real(0.15) * sd_clamp(m.mean_atp, Real(0), Real(5)));
    return m;
  }

  // Phase 3: Zero-Branch Autonomous Multi-Step Silent Thinking on the SAME physical body!
  execute_autonomous(brain, body, pat[3], obs_out, m.think_steps_1h);
  Real cos_h1 = centered_cos(obs_out, pat[4]);
  m.hop1_acc = (cos_h1 > Real(0.60)) ? Real(1) : Real(0);

  Real st2 = Real(0);
  execute_autonomous(brain, body, pat[2], obs_out, st2);
  Real cos_h2 = centered_cos(obs_out, pat[4]);
  m.hop2_acc = (cos_h2 > Real(0.55)) ? Real(1) : Real(0);

  execute_autonomous(brain, body, pat[1], obs_out, m.think_steps_3h);
  Real cos_h3 = centered_cos(obs_out, pat[4]);
  m.hop3_acc = (cos_h3 > Real(0.50)) ? Real(1) : Real(0);

  if (eval_unseen_4hop) {
    execute_autonomous(brain, body, pat[0], obs_out, m.think_steps_4h);
    m.hop4_unseen_acc = (centered_cos(obs_out, pat[4]) > Real(0.45)) ? Real(1) : Real(0);
  }

  // Phase 4: Zero-Branch Autonomous Counterfactual Pain Avoidance (ZERO external inhib pokes!)
  for (int rep = 0; rep < 6; rep++) teach_pair(brain, body, rng, pat[8], pat[9], 14);
  brain.record_contradiction(pat[9], Real(1.0));
  teach_pair(brain, body, rng, pat[8], pat[10], 5);

  Real st_bt = Real(0);
  execute_autonomous(brain, body, pat[8], obs_out, st_bt);
  m.trap_cos = centered_cos(obs_out, pat[9]);
  m.safe_cos = centered_cos(obs_out, pat[10]);
  m.backtrack_avoid = (m.safe_cos > m.trap_cos + Real(0.15) && m.safe_cos > Real(0.45)) ? Real(1) : Real(0);

  // Phase 5: Autonomous rho-curiosity (16 open maneuvers, 24 query budget)
  {
    int visited[16]{};
    Real open_cues[16][D_CUE], open_tgts[16][D_CUE];
    for (int k = 0; k < 16; k++) {
      make_pattern(40 + 2 * k, seed, open_cues[k]);
      make_pattern(41 + 2 * k, seed, open_tgts[k]);
    }
    for (int q = 0; q < 24; q++) {
      int pick = 0;
      if (brain.g.use_curiosity) {
        Real best_sc = Real(-1e9);
        for (int k = 0; k < 16; k++) {
          Real sc = brain.curiosity_score(open_cues[k]);
          if (sc > best_sc) { best_sc = sc; pick = k; }
        }
      } else {
        pick = static_cast<int>(rng.next_u64() % 16);
      }
      visited[pick] = 1;
      teach_pair(brain, body, rng, open_cues[pick], open_tgts[pick], 12);
    }
    int cov = 0, mast = 0;
    for (int k = 0; k < 16; k++) {
      cov += visited[k];
      execute_autonomous(brain, body, open_cues[k], obs_out, st_tmp);
      if (centered_cos(obs_out, open_tgts[k]) > Real(0.55)) mast++;
    }
    m.curiosity_cov = Real(cov) / Real(16);
    m.curiosity_mastered = Real(mast) / Real(16);
  }

  // Emergent OOD honest silence check on completely unseen pattern pat[19] (NO if(OOD)!)
  m.ood_amp      = execute_autonomous(brain, body, pat[19], obs_out, st_tmp);
  m.ood_silence  = (m.ood_amp < Real(0.05)) ? Real(1) : Real(0);
  m.think_max_u  = brain.max_silent_u_seen;
  m.listen_max_u = brain.max_listen_u_seen;

  // Four-pillar multiplicative bilevel fitness (physical consequences only; zero inner labels!)
  m.mean_atp = brain.atp_total / Real(1400);
  Real sup_s  = sd_clamp(m.motor_imitation, Real(0), Real(1));
  Real heal_s = sd_clamp(m.limb_heal_score, Real(0), Real(1));
  Real ret_s  = sd_clamp(m.block1_retention, Real(0), Real(1));
  Real h1_s   = Real(0.5) * sd_clamp(cos_h1, Real(0), Real(1)) + Real(0.5) * m.hop1_acc;
  Real h2_s   = Real(0.5) * sd_clamp(cos_h2, Real(0), Real(1)) + Real(0.5) * m.hop2_acc;
  Real h3_s   = Real(0.5) * sd_clamp(cos_h3, Real(0), Real(1)) + Real(0.5) * m.hop3_acc;
  Real bt_s   = Real(0.5) * sd_clamp(m.safe_cos - m.trap_cos, Real(0), Real(1)) + Real(0.5) * m.backtrack_avoid;
  Real cog_s  = Real(0.15) * h1_s + Real(0.28) * h2_s + Real(0.28) * h3_s
              + Real(0.19) * bt_s + Real(0.10) * m.curiosity_mastered;
  Real ood_s  = Real(0.5) * sd_exp(Real(-12) * m.ood_amp) + Real(0.5) * m.ood_silence;
  Real lis_s  = sd_exp(Real(-10) * m.listen_max_u);
  Real dev_gate = Real(0.20) + Real(0.80) * sd_clamp(Real(1.15) * sup_s, Real(0), Real(1));
  Real raw_fit = Real(1.8) * sup_s
               + dev_gate * (Real(2.0) * heal_s + Real(2.0) * ret_s
                             + Real(6.0) * cog_s + Real(0.8) * ood_s + Real(0.8) * lis_s);
  m.fitness = raw_fit / (Real(1) + Real(0.10) * sd_clamp(m.mean_atp, Real(0), Real(5)));
  return m;
}

} // namespace bridge
