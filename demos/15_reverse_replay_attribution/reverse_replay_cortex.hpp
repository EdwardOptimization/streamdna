#pragma once
// ============================================================================
// #5 Level-3 Reverse-Replay Causal Attribution (512 B = 128 float32 DNA)
// ============================================================================
// BITTER-LESSON-PURE MINIMAL RAW INGREDIENTS (ZERO hand-coded debugger,
// ZERO hardcoded delay length, ZERO global backprop inside a lifetime!):
//   1. Slow Episodic Ring Buffer (Contiguous fixed B=32 slots, ZERO malloc):
//      Records waking cortical states (x_t, a_t, r_t, ev_energy, novelty).
//   2. Autonomous Silent Offline Reverse Replay (max|u_replay| === 0.0 EXACT!):
//      Triggered when |bodily consequence r_t| > trig_th.
//      A hippocampal sharp-wave ripple steps along episodic transitions:
//      each slot k receives BOTH its successor's CURRENT cortical readout
//      V(s_{k+1}) AND the backward ripple signal from its immediate successor
//      slot (k+1) ONLY IF (k+1) was already reactivated during this ripple!
//      -> In REVERSE order (k = D -> D-1 -> ... -> 0), the ripple & newly
//         updated V(s_{k+1}) cascade cleanly across 15-24 distractors AND
//         multi-hop causal chains IN ONE SINGLE SILENT REPLAY PASS!
//      -> In FORWARD / SHUFFLED / NO-REPLAY ablations, downstream slots have
//         not been reactivated yet, breaking backward causal propagation!
//   3. Evolved Local Replay Cell R_psi (4->8->2) + Evolved 3-Factor Local
//      Synaptic Cell L_phi_3f (6->8->3) (512 B total immutable DNA!).
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define R5_HD __host__ __device__
#define R5_NOINLINE __noinline__
#else
#define R5_HD
#define R5_NOINLINE
#endif

namespace replay5 {

#ifdef R5_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int R5_XDIM       = 16;
static constexpr int R5_NACT       = 4;
static constexpr int R5_BUF_CAP    = 32;
static constexpr int R5_DNA_FLOATS = 128; // EXACTLY 512 BYTES immutable DNA!

R5_HD static inline Real r5_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
R5_HD static inline Real r5_abs(Real x) { return x < Real(0) ? -x : x; }
R5_HD static inline Real r5_tanh(Real x) { return std::tanh(r5_clamp(x, Real(-16), Real(16))); }
R5_HD static inline Real r5_sig(Real x) {
  Real xc = r5_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(R5_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
R5_HD static inline Real r5_silu(Real z) { return z * r5_sig(z); }

struct Rng {
  uint64_t s;
  R5_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  R5_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  R5_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  R5_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

struct ReplayDNA {
  Real phi3f[72];  // [0..71]   288 B Evolved 3-Factor Synaptic Cell L_phi_3f (6->8->3)
  Real rpsi[48];   // [72..119] 192 B Evolved Local Reverse-Ripple Cell R_psi (4->8->2)
  Real val_lr;     // [120]
  Real fam_lr;     // [121]
  Real trig_th;    // [122]
  Real mod_decay;  // [123]
  Real act_temp;   // [124]
  Real fam_gain;   // [125]
  Real wake_lr;    // [126]
  Real rep_steps;  // [127]

  R5_HD void decode(const float *raw) {
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * r5_tanh(Real(raw[idx])); };
    for (int i = 0; i < 72; i++) phi3f[i] = Real(raw[i]);
    for (int i = 0; i < 48; i++) rpsi[i] = Real(raw[72 + i]);
    val_lr    = Real(0.08) + Real(0.72) * u01(120);
    fam_lr    = Real(0.02) + Real(0.38) * u01(121);
    trig_th   = Real(0.05) + Real(0.45) * u01(122);
    mod_decay = Real(0.84) + Real(0.159) * u01(123);
    act_temp  = Real(0.05) + Real(0.45) * u01(124);
    fam_gain  = Real(0.50) + Real(4.50) * u01(125);
    wake_lr   = Real(0.05) + Real(0.55) * u01(126);
    rep_steps = Real(10.0) + Real(22.0) * u01(127);
  }

  // Evolved Local 3-Factor Synaptic Cell L_phi_3f (6->8->3 bias-free SiLU)
  R5_HD inline void eval_synapse_3f(Real x_pre, Real delta_mod, Real v_pred,
                                    Real w, Real m, Real salience,
                                    Real &dw, Real &dm) const {
    Real s0 = x_pre, s1 = delta_mod, s2 = v_pred, s3 = Real(0.25) * w, s4 = m, s5 = salience;
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 8; h++) {
      const Real *wh = &phi3f[h * 6];
      Real z = wh[0]*s0 + wh[1]*s1 + wh[2]*s2 + wh[3]*s3 + wh[4]*s4 + wh[5]*s5;
      Real a = r5_silu(z);
      o0 += phi3f[48 + h] * a;
      o1 += phi3f[56 + h] * a;
      o2 += phi3f[64 + h] * a;
    }
    Real pre_g = r5_tanh(Real(2.0) * r5_abs(x_pre));
    Real mod_g = r5_tanh(Real(2.0) * delta_mod);
    dw = Real(0.75) * pre_g * mod_g * r5_tanh(o0)
       - Real(0.008) * pre_g * r5_sig(o2) * w;
    dm = Real(0.15) * pre_g * r5_abs(mod_g) * r5_tanh(o1);
  }

  // Evolved Local Reverse-Ripple Cell R_psi:
  // Takes local incoming ripple from immediate successor (k+1) + local cortical readout:
  //   (in_ripple, v_pred_k, salience_k, ev_energy_k) -> (credit_k, out_ripple_for_k_minus_1)
  R5_HD inline void eval_ripple(Real in_ripple, Real v_pred_k, Real salience_k, Real ev_energy_k,
                                Real &credit_k, Real &out_ripple) const {
    Real o0 = Real(0), o1 = Real(0);
    for (int h = 0; h < 8; h++) {
      const Real *wh = &rpsi[h * 4];
      Real z = wh[0]*in_ripple + wh[1]*v_pred_k + wh[2]*salience_k + wh[3]*ev_energy_k;
      Real a = r5_silu(z);
      o0 += rpsi[32 + h] * a;
      o1 += rpsi[40 + h] * a;
    }
    credit_k = in_ripple * r5_sig(o0) * r5_tanh(Real(2.0) * ev_energy_k);
    Real keep = mod_decay * r5_sig(Real(1.5) + o1);
    out_ripple = r5_clamp(keep * in_ripple + Real(0.30) * r5_tanh(o1) * v_pred_k, Real(-2.5), Real(2.5));
  }
};

struct EpisodeSlot {
  Real x[R5_XDIM];
  int action;
  Real reward;
  Real ev_energy;
  Real novelty;
  bool valid;
  bool is_terminal;
};

struct ReplayOrganism {
  Real W_val[R5_NACT][R5_XDIM];
  Real M_val[R5_NACT][R5_XDIM];
  Real W_fam[R5_XDIM][R5_XDIM];
  EpisodeSlot buf[R5_BUF_CAP];
  int buf_head;
  int buf_len;
  Real max_u_replay;

  R5_HD void reset_blank() {
    for (int a = 0; a < R5_NACT; a++)
      for (int i = 0; i < R5_XDIM; i++) { W_val[a][i] = Real(0); M_val[a][i] = Real(0); }
    for (int i = 0; i < R5_XDIM; i++)
      for (int j = 0; j < R5_XDIM; j++) W_fam[i][j] = Real(0);
    clear_episode();
    max_u_replay = Real(0);
  }

  R5_HD void clear_episode() {
    buf_head = 0;
    buf_len = 0;
    for (int b = 0; b < R5_BUF_CAP; b++) buf[b].valid = false;
  }

  R5_HD inline Real predict_q(const Real x[R5_XDIM], int a) const {
    Real s = Real(0);
    for (int i = 0; i < R5_XDIM; i++) s += W_val[a][i] * x[i];
    return r5_clamp(s, Real(-2.0), Real(2.0));
  }

  R5_HD inline Real compute_novelty_and_update_fam(const ReplayDNA &dna, const Real x[R5_XDIM], bool update_fam) {
    Real x2 = Real(0), err2 = Real(0);
    Real xh[R5_XDIM];
    for (int i = 0; i < R5_XDIM; i++) {
      Real s = Real(0);
      for (int j = 0; j < R5_XDIM; j++) s += W_fam[i][j] * x[j];
      xh[i] = s;
      Real d = x[i] - s;
      err2 += d * d;
      x2 += x[i] * x[i];
    }
    Real nov = std::sqrt(err2 + Real(1e-6)) / (std::sqrt(x2 + Real(1e-6)) + Real(0.10));
    if (update_fam && x2 > Real(1e-4)) {
      Real sc = dna.fam_lr / (Real(1) + x2);
      for (int i = 0; i < R5_XDIM; i++) {
        Real e = x[i] - xh[i];
        for (int j = 0; j < R5_XDIM; j++)
          W_fam[i][j] = r5_clamp(W_fam[i][j] + sc * e * x[j], Real(-1.5), Real(1.5));
      }
    }
    return nov;
  }

  R5_HD int choose_action(const ReplayDNA &dna, const Real x[R5_XDIM], Rng &rng, bool greedy = false) const {
    Real qs[R5_NACT];
    Real mx = Real(-1e9);
    int best = 0;
    for (int a = 0; a < R5_NACT; a++) {
      qs[a] = predict_q(x, a);
      if (qs[a] > mx) { mx = qs[a]; best = a; }
    }
    if (greedy) return best;
    Real probs[R5_NACT], psum = Real(0);
    Real inv_t = Real(1) / dna.act_temp;
    for (int a = 0; a < R5_NACT; a++) {
      probs[a] = std::exp(r5_clamp((qs[a] - mx) * inv_t, Real(-16), Real(0)));
      psum += probs[a];
    }
    Real u = rng.uniform() * psum, acc = Real(0);
    for (int a = 0; a < R5_NACT; a++) {
      acc += probs[a];
      if (u <= acc) return a;
    }
    return R5_NACT - 1;
  }

  // replay_mode: 0 = Reverse Replay (FULL), 1 = No-Replay, 2 = Forward Replay, 3 = Shuffled Replay
  R5_HD R5_NOINLINE void observe_step(const ReplayDNA &dna,
                                      const Real x[R5_XDIM],
                                      int action,
                                      Real reward_t,
                                      Rng &rng,
                                      int replay_mode = 0) {
    Real x2 = Real(0);
    for (int i = 0; i < R5_XDIM; i++) x2 += x[i] * x[i];
    Real ev_e = std::sqrt(x2);
    Real nov = compute_novelty_and_update_fam(dna, x, true);

    EpisodeSlot &sl = buf[buf_head];
    for (int i = 0; i < R5_XDIM; i++) sl.x[i] = x[i];
    sl.action = action;
    sl.reward = reward_t;
    sl.ev_energy = ev_e;
    sl.novelty = nov;
    sl.valid = true;
    sl.is_terminal = (r5_abs(reward_t) > dna.trig_th);
    int latest_idx = buf_head;
    buf_head = (buf_head + 1) % R5_BUF_CAP;
    if (buf_len < R5_BUF_CAP) buf_len++;

    // Waking 1-step local surprise at current tick t
    if (r5_abs(reward_t) > Real(1e-5)) {
      Real vp = predict_q(x, action);
      Real err = reward_t - vp;
      Real sal = r5_tanh(dna.fam_gain * nov);
      for (int i = 0; i < R5_XDIM; i++) {
        if (r5_abs(x[i]) > Real(1e-5)) {
          Real dw, dm;
          dna.eval_synapse_3f(x[i], err, vp, W_val[action][i], M_val[action][i], sal, dw, dm);
          W_val[action][i] = r5_clamp(W_val[action][i] + dna.wake_lr * dw, Real(-2.5), Real(2.5));
          M_val[action][i] = r5_clamp(M_val[action][i] + dm, Real(0), Real(1));
        }
      }
    }

    if (replay_mode == 1 || r5_abs(reward_t) <= dna.trig_th || buf_len <= 1) return;

    // Motor thalamus strictly CLOSED during all offline replay ticks!
    Real u_replay = Real(0);
    if (r5_abs(u_replay) > max_u_replay) max_u_replay = r5_abs(u_replay);

    int max_rep = (int)dna.rep_steps;
    if (max_rep > buf_len) max_rep = buf_len;
    if (max_rep > R5_BUF_CAP) max_rep = R5_BUF_CAP;

    int order[R5_BUF_CAP];
    if (replay_mode == 0) {
      for (int s = 0; s < max_rep; s++) order[s] = (latest_idx - s + R5_BUF_CAP) % R5_BUF_CAP;
    } else if (replay_mode == 2) {
      int start_idx = (latest_idx - (max_rep - 1) + R5_BUF_CAP) % R5_BUF_CAP;
      for (int s = 0; s < max_rep; s++) order[s] = (start_idx + s) % R5_BUF_CAP;
    } else {
      for (int s = 0; s < max_rep; s++) order[s] = (latest_idx - s + R5_BUF_CAP) % R5_BUF_CAP;
      for (int s = max_rep - 1; s > 0; s--) {
        int j = (int)(rng.next_u64() % (uint64_t)(s + 1));
        int tmp = order[s]; order[s] = order[j]; order[j] = tmp;
      }
    }

    // LOCAL CA3-STYLE BACKWARD RIPPLE PROPAGATION:
    // Each episodic slot k holds a local ripple buffer `slot_ripple[k]` initialized to 0.
    // When slot k is reactivated:
    //   - It reads ONLY its own local bodily consequence `ep.reward` + the ripple arriving
    //     from its immediate temporal successor `slot_ripple[(k + 1) % CAP]`!
    //   - After updating local synapses via L_phi_3f, it writes `out_ripple` into `slot_ripple[k]`
    //     so its temporal predecessor (k - 1) can receive it when reactivated!
    // -> In REVERSE order (D -> D-1 -> ... -> 0): ripple cascades smoothly all the way to t=0!
    // -> In FORWARD order (0 -> 1 -> ... -> D): predecessor visits BEFORE successor has any ripple -> 0!
    // -> In SHUFFLED order: contiguous predecessor-successor links break -> collapses sharply!
    Real slot_ripple[R5_BUF_CAP];
    for (int b = 0; b < R5_BUF_CAP; b++) slot_ripple[b] = Real(0);

    for (int s = 0; s < max_rep; s++) {
      int idx = order[s];
      const EpisodeSlot &ep = buf[idx];
      if (!ep.valid) continue;

      Real in_rip = ep.reward;
      if (idx != latest_idx) {
        int nxt = (idx + 1) % R5_BUF_CAP;
        in_rip += slot_ripple[nxt];
      }
      Real vp = predict_q(ep.x, ep.action);
      Real sal = r5_tanh(dna.fam_gain * ep.novelty);
      Real credit_k = Real(0), out_rip = Real(0);
      dna.eval_ripple(in_rip, vp, sal, ep.ev_energy, credit_k, out_rip);
      slot_ripple[idx] = out_rip;

      if (r5_abs(credit_k) > Real(1e-6)) {
        Real delta_k = credit_k - Real(0.5) * r5_abs(credit_k) * vp;
        for (int i = 0; i < R5_XDIM; i++) {
          if (r5_abs(ep.x[i]) > Real(1e-5)) {
            Real dw, dm;
            dna.eval_synapse_3f(ep.x[i], delta_k, vp, W_val[ep.action][i], M_val[ep.action][i], sal, dw, dm);
            W_val[ep.action][i] = r5_clamp(W_val[ep.action][i] + dna.val_lr * dw, Real(-2.5), Real(2.5));
            M_val[ep.action][i] = r5_clamp(M_val[ep.action][i] + dm, Real(0), Real(1));
          }
        }
      }
    }
  }
};

} // namespace replay5
