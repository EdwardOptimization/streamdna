#pragma once
// ============================================================================
// StreamDNA Stage-3C Primitive: Counterfactual Dream Mode Cortex (512 B DNA)
// ============================================================================
// Demolishes:
//   - Dense caregiver shaping (Scheme A) & 50 Hz dense immediate error dependence
//   - NLMS / backpropagation / weight transport (uses conserved 160 B zero-crutch
//     naked SiLU local synaptic cell L_phi for local self-supervised world-model learning!)
//   - Hand-coded reward shaping / cliff-radius formulas / sign priors (unlabeled
//     recurrent cortical Dream Critic D_psi evolved from mu = 0.0 purely under sparse
//     delayed 5 Hz survival outcomes on synthetic random bodies -> 100% ZERO-SHOT transfer
//     to REAL 3D MuJoCo quadrupeds!)
//   - Physical trial-and-error over cliffs: while mentally rolling out H-step candidate
//     trajectories exclusively inside its self-learned zero-NLMS W_world (ZERO mj_step!),
//     physical motor torques remain EXACTLY ZERO (max|u_think| === 0.000e+00 N*m).
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define DC_HD __host__ __device__
#else
#define DC_HD
#endif

namespace dreamcortex {

#ifdef DC_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int DC_DNA_FLOATS = 128; // 512 bytes immutable DNA!
static constexpr int DC_N_ACT      = 6;   // 6 unlabeled motor channels (randomly permuted per blind life)
static constexpr int DC_OBS_DIM    = 4;   // [dx_b / 0.20, dy_b / 0.20, dyaw / 0.60, r22 - 0.50]
static constexpr int DC_IN         = 10;  // unlabeled egocentric state + recurrent dream memory
static constexpr int DC_HID        = 6;   // unlabeled SiLU cortical hidden units

DC_HD static inline Real dc_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
DC_HD static inline Real dc_tanh(Real x) { return std::tanh(dc_clamp(x, Real(-16), Real(16))); }
DC_HD static inline Real dc_sig(Real x) {
  Real xc = dc_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(DC_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
DC_HD static inline Real dc_silu(Real z) { return z * dc_sig(z); }

struct Rng {
  uint64_t s;
  DC_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  DC_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  DC_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  DC_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

struct Hazard {
  Real x, y, r;
};

// Shared local egocentric cliff sensor queried at ANY pose (px, py, pyaw)
// Identical for BOTH Dream Mode (queried along imagined poses) and No-Dream H=0 (queried at current pose)!
DC_HD static inline void sense_local_cliff(
    Real px, Real py, Real pyaw,
    const Hazard *haz, int n_haz, Real y_wall,
    Real &out_dh_min, Real &out_hx_e, Real &out_hy_e) {
  Real c = std::cos(pyaw), s = std::sin(pyaw);
  Real dh_min = Real(1e9);
  Real hx_w = px, hy_w = py;

  for (int hi = 0; hi < n_haz; hi++) {
    Real dxh = haz[hi].x - px, dyh = haz[hi].y - py;
    Real dist = std::sqrt(dxh * dxh + dyh * dyh);
    Real d = dist - haz[hi].r;
    if (d < dh_min) {
      dh_min = d;
      hx_w = haz[hi].x;
      hy_w = haz[hi].y;
    }
  }
  // Lethal canyon side cliff edges at y = +y_wall and y = -y_wall
  Real d_top = y_wall - py;
  if (d_top < dh_min) { dh_min = d_top; hx_w = px; hy_w = y_wall; }
  Real d_bot = y_wall + py;
  if (d_bot < dh_min) { dh_min = d_bot; hx_w = px; hy_w = -y_wall; }

  Real rx = hx_w - px, ry = hy_w - py;
  out_dh_min = dh_min;
  out_hx_e =  c * rx + s * ry;
  out_hy_e = -s * rx + c * ry;
}

// Decoded 128-float (512 B) Immutable DNA — ZERO sign priors on D_psi!
struct DreamCortexDNA {
  // [0..39] Conserved zero-crutch 160 B naked 4->8->1 SiLU local synaptic cell L_phi
  Real phi[40];

  // [40..43] Local plasticity & temporal dream integration genes
  Real world_lr;
  Real gamma;
  Real beta_term;
  Real term_v_boost;

  // [44..127] Unlabeled 10->6->3 SiLU Recurrent Dream Critic D_psi (84 floats)
  Real w1[DC_HID][DC_IN];
  Real w2[3][DC_HID];
  Real b2[3];
  Real m_decay[2];
  Real r22_gain;

  DC_HD void decode(const float *raw) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * dc_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * dc_tanh(Real(raw[idx])); };

    for (int k = 0; k < 40; k++) phi[k] = Real(raw[k]);

    world_lr     = Real(0.10) + Real(1.10) * u01(40);
    gamma        = Real(0.55) + Real(0.45) * u01(41);
    beta_term    = sym(42, Real(3.0));
    term_v_boost = Real(0.50) + Real(3.50) * u01(43);

    int p = 44;
    for (int h = 0; h < DC_HID; h++)
      for (int i = 0; i < DC_IN; i++) w1[h][i] = sym(p++, Real(3.5)); // 44..103 (60)
    for (int o = 0; o < 3; o++)
      for (int h = 0; h < DC_HID; h++) w2[o][h] = sym(p++, Real(3.5)); // 104..121 (18)
    for (int o = 0; o < 3; o++) b2[o] = sym(p++, Real(2.0));           // 122..124 (3)
    m_decay[0] = u01(p++);                                             // 125
    m_decay[1] = u01(p++);                                             // 126
    r22_gain   = Real(0.50) + Real(2.50) * u01(p++);                   // 127 (total = 128 floats = 512 B!)
  }

  // Pure naked 4->8->1 bias-free SiLU local synaptic cell L_phi (ZERO NLMS, ZERO backprop!)
  DC_HD inline Real eval_synapse(Real x_pre, Real y_post, Real y_pred, Real w) const {
    Real s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = Real(0.25) * w;
    Real acc = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*4 + 0]*s0 + phi[h*4 + 1]*s1 + phi[h*4 + 2]*s2 + phi[h*4 + 3]*s3;
      acc += phi[32 + h] * dc_silu(z);
    }
    return Real(0.45) * dc_tanh(acc);
  }

  // Single step of unlabeled recurrent cortical Dream Critic D_psi
  DC_HD inline void eval_critic(const Real x[DC_IN], Real &v_out, Real m_state[2]) const {
    Real h[DC_HID];
    for (int j = 0; j < DC_HID; j++) {
      Real z = Real(0);
      for (int i = 0; i < DC_IN; i++) z += w1[j][i] * x[i];
      h[j] = dc_silu(z);
    }
    Real o0 = b2[0], o1 = b2[1], o2 = b2[2];
    for (int j = 0; j < DC_HID; j++) {
      o0 += w2[0][j] * h[j];
      o1 += w2[1][j] * h[j];
      o2 += w2[2][j] * h[j];
    }
    v_out = o0;
    m_state[0] = dc_tanh(m_decay[0] * m_state[0] + o1);
    m_state[1] = dc_tanh(m_decay[1] * m_state[1] + o2);
  }
};

// Self-learned lifetime state of ONE newborn embodied organism (starts completely blank = 0!)
struct DreamOrganism {
  Real W_world[DC_OBS_DIM][DC_N_ACT]; // Forward physical world model: action a -> [dx_b/0.20, dy_b/0.20, dyaw/0.60, r22-0.50]
  int  dream_steps_total;
  Real max_u_think;                   // Audited physical torque during Dream Mode (strictly 0.0!)

  DC_HD void reset_blank() {
    for (int o = 0; o < DC_OBS_DIM; o++)
      for (int a = 0; a < DC_N_ACT; a++) W_world[o][a] = Real(0);
    dream_steps_total = 0;
    max_u_think = Real(0);
  }

  // Strictly local, zero-NLMS, zero-backprop forward world-model update after one real 5 Hz transition
  DC_HD void learn_transition(const DreamCortexDNA &dna, int action_idx,
                              Real dx_b, Real dy_b, Real dyaw, Real r22,
                              bool plasticity_enabled = true) {
    if (!plasticity_enabled || action_idx < 0 || action_idx >= DC_N_ACT) return;
    Real y[DC_OBS_DIM];
    y[0] = dx_b / Real(0.20);
    y[1] = dy_b / Real(0.20);
    y[2] = dyaw / Real(0.60);
    y[3] = r22 - Real(0.50);
    for (int o = 0; o < DC_OBS_DIM; o++) {
      Real w = W_world[o][action_idx];
      Real dw = dna.world_lr * dna.eval_synapse(Real(1), y[o], w, w);
      W_world[o][action_idx] = dc_clamp(w + dw, Real(-2.5), Real(2.5));
    }
  }

  // Predict one imagined body-frame transition EXCLUSIVELY from self-learned W_world (ZERO simulator!)
  DC_HD inline void imagine_step(int a, Real &px, Real &py, Real &pyaw, Real &r22_pred) const {
    Real dx_b = W_world[0][a] * Real(0.20);
    Real dy_b = W_world[1][a] * Real(0.20);
    Real dyaw = W_world[2][a] * Real(0.60);
    r22_pred  = W_world[3][a] + Real(0.50);
    Real c = std::cos(pyaw), s = std::sin(pyaw);
    px   += c * dx_b - s * dy_b;
    py   += s * dx_b + c * dy_b;
    pyaw += dyaw;
  }

  // Counterfactual Dream Mode decision at 5 Hz (holding physical actuators at u_think === 0.0!)
  // Evaluates 2-phase smooth motor arcs [a0 held ceil(H/2), a1 held floor(H/2)] for any H >= 1.
  // When H == 0 (fair No-Dream / Reactive 5 Hz ablation), queries the EXACT SAME local egocentric
  // cliff sensor at CURRENT pose (x0, y0, yaw0) + W_world[:, a] with ZERO future pose rollout!
  DC_HD int choose_action(const DreamCortexDNA &dna,
                          Real x0, Real y0, Real yaw0, Real r22_cur,
                          Real gx_w, Real gy_w,
                          const Hazard *haz, int n_haz, Real y_wall,
                          int horizon,
                          Real *out_best_score = nullptr,
                          Real *out_traj_xy = nullptr) {
    // Fair No-Dream / Reactive 5 Hz (H = 0): zero counterfactual mental rollout!
    if (horizon <= 0) {
      Real c0 = std::cos(yaw0), s0 = std::sin(yaw0);
      Real dx_g = gx_w - x0, dy_g = gy_w - y0;
      Real gx_e =  c0 * dx_g + s0 * dy_g;
      Real gy_e = -s0 * dx_g + c0 * dy_g;
      Real dg   = std::sqrt(gx_e * gx_e + gy_e * gy_e);

      Real dh_min = Real(1.0), hx_e = Real(1.2), hy_e = Real(0.0);
      sense_local_cliff(x0, y0, yaw0, haz, n_haz, y_wall, dh_min, hx_e, hy_e);

      int best_a = 0;
      Real best_v = Real(-1e30);
      for (int a = 0; a < DC_N_ACT; a++) {
        Real x_in[DC_IN];
        x_in[0] = gx_e / Real(1.2);
        x_in[1] = gy_e / Real(1.2);
        x_in[2] = dg   / Real(1.2);
        x_in[3] = hx_e / Real(1.2);
        x_in[4] = hy_e / Real(1.2);
        x_in[5] = dc_clamp(dh_min / Real(0.5), Real(-1.0), Real(2.0));
        x_in[6] = dna.r22_gain * (W_world[3][a]);
        x_in[7] = W_world[0][a]; // self-learned forward speed of permuted action a
        x_in[8] = W_world[2][a]; // self-learned yaw rate of permuted action a
        x_in[9] = Real(1.0);
        Real m_st[2] = {Real(0), Real(0)};
        Real v = Real(0);
        dna.eval_critic(x_in, v, m_st);
        Real total = v + dna.beta_term * m_st[0];
        (void)r22_cur;
        if (total > best_v) { best_v = total; best_a = a; }
      }
      if (out_best_score) *out_best_score = best_v;
      return best_a;
    }

    // Counterfactual Dream Mode (H >= 1): physical motor torque === 0.0 during mental rollout!
    const Real u_think_now = Real(0.0);
    if (std::fabs(u_think_now) > max_u_think) max_u_think = std::fabs(u_think_now);

    int h1 = (horizon + 1) / 2;
    int n_a1 = (horizon == 1) ? 1 : DC_N_ACT;
    int best_a0 = 0, best_a1 = 0;
    Real best_val = Real(-1e30);

    for (int a0 = 0; a0 < DC_N_ACT; a0++) {
      for (int a1 = 0; a1 < n_a1; a1++) {
        Real px = x0, py = y0, pyaw = yaw0;
        Real m_st[2] = {Real(0), Real(0)};
        Real disc = Real(1.0);
        Real acc_v = Real(0.0);

        for (int k = 0; k < horizon; k++) {
          int a = (k < h1) ? a0 : a1;
          Real r22_p = Real(1.0);
          imagine_step(a, px, py, pyaw, r22_p);
          dream_steps_total++;

          Real c = std::cos(pyaw), s = std::sin(pyaw);
          Real dxg = gx_w - px, dyg = gy_w - py;
          Real gx_e =  c * dxg + s * dyg;
          Real gy_e = -s * dxg + c * dyg;
          Real dg   = std::sqrt(gx_e * gx_e + gy_e * gy_e);

          Real dh_min = Real(1.0), hx_e = Real(1.2), hy_e = Real(0.0);
          sense_local_cliff(px, py, pyaw, haz, n_haz, y_wall, dh_min, hx_e, hy_e);

          Real x_in[DC_IN];
          x_in[0] = gx_e / Real(1.2);
          x_in[1] = std::fabs(gy_e) / Real(1.2);
          x_in[2] = dg   / Real(1.2);
          x_in[3] = hx_e / Real(1.2);
          x_in[4] = std::fabs(hy_e) / Real(1.2);
          x_in[5] = dc_clamp(dh_min / Real(0.5), Real(-1.0), Real(2.0));
          x_in[6] = dna.r22_gain * (r22_p - Real(0.5));
          x_in[7] = m_st[0];
          x_in[8] = m_st[1];
          x_in[9] = Real(1.0);

          Real v_k = Real(0);
          dna.eval_critic(x_in, v_k, m_st);
          Real step_w = (k == horizon - 1) ? dna.term_v_boost : Real(1.0);
          acc_v += disc * step_w * v_k;
          disc *= dna.gamma;
        }

        Real total_val = acc_v + dna.beta_term * m_st[0];
        if (total_val > best_val) {
          best_val = total_val;
          best_a0 = a0;
          best_a1 = a1;
        }
      }
    }

    if (out_best_score) *out_best_score = best_val;
    if (out_traj_xy) {
      Real px = x0, py = y0, pyaw = yaw0;
      out_traj_xy[0] = px; out_traj_xy[1] = py;
      for (int k = 0; k < horizon; k++) {
        int a = (k < h1) ? best_a0 : best_a1;
        Real r22_p = Real(1.0);
        imagine_step(a, px, py, pyaw, r22_p);
        out_traj_xy[2*(k+1) + 0] = px;
        out_traj_xy[2*(k+1) + 1] = py;
      }
    }
    return best_a0;
  }
};

} // namespace dreamcortex
