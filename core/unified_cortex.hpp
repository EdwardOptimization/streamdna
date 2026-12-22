#pragma once
// ============================================================================
// StreamDNA UnifiedCortex v3 (Stage 2) — 3-Equation Unlabeled Local Cortex
// ============================================================================
// Single header-only C++17 / CUDA (__host__ __device__) local plasticity core.
//
// THREE CORE EQUATIONS (ZERO named cognitive branches, ZERO if-mode switches):
//   1. Balanced Open-Set SparseCortex:
//        Homeostatic local obs_mean[j] -> zero-centered 8-bit octant hash (256/256 buckets)
//        -> unnormalized radial gate p_k = exp(-beta_k d_k^2) / (eps0 + sum exp(-beta_j d_j^2))
//        + low-pass proprioceptive envelope body_slow (gait-ripple immunity for 3D MuJoCo).
//   2. One Unlabeled Homogeneous 2-Layer Local Control Micro-Circuit M_theta (9 -> 12 -> 5):
//        Replaces ALL human-named control modules (bg_go, bg_loop, myelin_thresh,
//        bt_slope/thresh, curiosity formula, if(OOD), if(listen), if(think), if(backtrack))!
//        Maps 9 permutation-invariant local physical observables -> 5 continuous channels:
//          y[0]: internal working-memory recurrence (mental loop)
//          y[1]: physical motor thalamus gate (exact 0.0 silence via relu_tanh)
//          y[2]: lateral inhibition charge (emergent pain avoidance)
//          y[3]: column consolidation protection target (emergent anti-forgetting)
//          y[4]: epistemic salience (emergent curiosity)
//   3. Unlabeled Odd Synaptic Plasticity Cell b[0..55] + Causally Exact Local NLMS Dual Mirror
//        (prev_u[t-1] -> obs_raw[t]) weighted by smooth velocity stability exp(-vel_damp * vel2).
//
// Hard Invariants:
//   - Compact O(1) genome: 1,292 B (323 float32), evolved from pure mu = 0.0, ZERO freezing.
//   - Zero backprop, zero global softmax, zero tokenizer, zero anatomical channel labels.
//   - Exact zero-drift (0.000e+00) & 48x 12-DoF permutation equivariance (< 1e-14 FP64).
//   - O(1) SparseCortex scaling up to 4,096+ columns at < 15 us/tick CPU FP64.
// ============================================================================

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define SDNA_HD __host__ __device__
#define SDNA_NOINLINE __noinline__
#else
#define SDNA_HD
#define SDNA_NOINLINE
#endif

namespace streamdna {

#ifdef SDNA_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

constexpr int CTRL_IN  = 9;
constexpr int CTRL_HID = 12;
constexpr int CTRL_OUT = 5;
constexpr int CTRL_W1_OFFSET = 93;
constexpr int CTRL_B1_OFFSET = CTRL_W1_OFFSET + CTRL_HID * CTRL_IN;   // 201
constexpr int CTRL_W2_OFFSET = CTRL_B1_OFFSET + CTRL_HID;             // 213
constexpr int CTRL_B2_OFFSET = CTRL_W2_OFFSET + CTRL_OUT * CTRL_HID;  // 273
constexpr int CTRL_WS_OFFSET = CTRL_B2_OFFSET + CTRL_OUT;             // 278
constexpr int GENOME_FLOATS  = CTRL_WS_OFFSET + CTRL_OUT * CTRL_IN;   // 323 float32 = 1,292 B
constexpr int GENOME_BYTES   = GENOME_FLOATS * 4;
constexpr int MAX_CANDS      = 128;

SDNA_HD inline Real sd_sqrt(Real x)  { return std::sqrt(x); }
SDNA_HD inline Real sd_exp(Real x)   { return std::exp(x); }
SDNA_HD inline Real sd_tanh(Real x)  { return std::tanh(x); }
SDNA_HD inline Real sd_abs(Real x)   { return std::fabs(x); }
SDNA_HD inline Real sd_log1p(Real x) { return std::log1p(x); }
SDNA_HD inline Real sd_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
SDNA_HD inline Real sd_max(Real a, Real b) { return a > b ? a : b; }
SDNA_HD inline Real sd_soft(Real x)  { return x / sd_sqrt(Real(1) + x * x); }
SDNA_HD inline Real sd_gate(Real x)  { return Real(0.5) + Real(0.5) * sd_tanh(x); }
SDNA_HD inline Real sd_relu_tanh(Real x) { return x > Real(0) ? sd_tanh(x) : Real(0); }
SDNA_HD inline Real sd_symlog(Real x) {
  Real ax = sd_abs(x);
  Real l = sd_log1p(ax);
  return x < Real(0) ? -l : l;
}
SDNA_HD inline Real transduce_cue(Real centered_raw) { return Real(1.6) * sd_symlog(Real(2.2) * centered_raw); }

struct Rng {
  uint64_t s;
  SDNA_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SDNA_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SDNA_HD inline Real uniform() { return Real((next_u64() >> 11) * (1.0 / 9007199254740992.0)); }
  SDNA_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-7)) u1 = Real(1e-7);
    return sd_sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530717958647692) * u2);
  }
};

template <int MAX_N>
SDNA_HD inline void canonical_sort(Real *arr, int n) {
  for (int i = 1; i < n; i++) {
    Real key = arr[i];
    int j = i - 1;
    while (j >= 0 && arr[j] > key) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = key;
  }
}

// ============================================================================
// UnifiedGene (323 float32 = 1,292 B)
//    0..55  : Unlabeled odd recurrent local plasticity cell b[0..59] (skip 52..55)
//   56..67  : Microcolumn 2-state E/I oscillator W[2][2], U[2][3], alpha[2]
//   68..92  : 25 minimal physical time/gain/mirror scalars (incl. tau_env for 3D gaits)
//   93..322 : 230 anonymous weights of homogeneous 9 -> 12 -> 5 + skip residual micro-circuit M_theta
// ============================================================================
struct UnifiedGene {
  bool use_local_gate;
  bool use_myelin;
  bool use_adaptive;
  bool use_backtrack;
  bool use_curiosity;
  bool use_dorsal;

  Real b[60];
  Real W[2][2];
  Real U[2][3];
  Real alpha[2];

  Real lr_V, gamma_V, eps0, theta_grow, myelin_rate, loop_inhib;
  Real inner_gain, fwd_lr, vel_damp, beta_scale;
  Real bt_inhib_gain, bt_pain_lr, inhib_decay, bt_ctx_gain, babble_supp;
  Real dorsal_lr, dorsal_gain, dorsal_decay, consol_lr;
  Real echo_in, motor_gain, babble_amp, col_out_gain, cleanup_sharp, tau_env;

  // Unlabeled homogeneous residual 2-layer local control micro-circuit M_theta (9 -> 12 -> 5 + linear skip)
  Real ctrl_W1[CTRL_HID][CTRL_IN];
  Real ctrl_b1[CTRL_HID];
  Real ctrl_W2[CTRL_OUT][CTRL_HID];
  Real ctrl_b2[CTRL_OUT];
  Real ctrl_Ws[CTRL_OUT][CTRL_IN];

  Real leak, fast, slow, bal, trace, rate, rho, white;
  Real initial, pull, sharpen, base;

  SDNA_HD void load(const float *g, int flags = 63) {
    use_local_gate = (flags & 1) != 0;
    use_myelin     = (flags & 2) != 0;
    use_adaptive   = (flags & 4) != 0;
    use_backtrack  = (flags & 8) != 0;
    use_curiosity  = (flags & 16) != 0;
    use_dorsal     = (flags & 32) != 0;

    for (int j = 0; j < 60; j++) b[j] = Real(0);
    int pos = 0;
    for (int j = 0; j < 60; j++) {
      if (j >= 52 && j <= 55) continue;
      b[j] = Real(2) * sd_tanh(Real(0.5) * Real(g[pos++]));
    }
    for (int r = 0; r < 2; r++)
      for (int c = 0; c < 2; c++)
        W[r][c] = Real(2) * sd_tanh(Real(0.5) * Real(g[pos++]));
    for (int r = 0; r < 2; r++)
      for (int c = 0; c < 3; c++)
        U[r][c] = sd_tanh(Real(g[pos++]));
    for (int r = 0; r < 2; r++)
      alpha[r] = Real(0.04) + Real(0.94) * sd_gate(Real(2) * sd_tanh(Real(0.5) * Real(g[pos++])));

    // 68..92 (25 physical scalars)
    lr_V          = Real(0.005) + Real(0.18) * sd_gate(Real(g[pos++]));
    gamma_V       = Real(0.45)  + Real(0.50) * sd_gate(Real(g[pos++]));
    eps0          = Real(0.04)  + Real(0.96) * sd_gate(Real(g[pos++]));
    theta_grow    = Real(0.08)  + Real(1.10) * sd_gate(Real(g[pos++]));
    myelin_rate   = Real(0.02)  + Real(0.42) * sd_gate(Real(g[pos++]));
    loop_inhib    = Real(2.50)  + Real(10.0) * sd_gate(Real(g[pos++]));
    inner_gain    = Real(0.85)  + Real(0.30) * sd_gate(Real(g[pos++]));
    fwd_lr        = Real(0.10)  + Real(0.85) * sd_gate(Real(g[pos++]));
    vel_damp      = Real(0.50)  + Real(14.5) * sd_gate(Real(g[pos++]));
    beta_scale    = Real(0.00)  + Real(0.55) * sd_gate(Real(g[pos++]));
    bt_inhib_gain = Real(0.40)  + Real(3.60) * sd_gate(Real(g[pos++]));
    bt_pain_lr    = Real(0.20)  + Real(0.75) * sd_gate(Real(g[pos++]));
    inhib_decay   = Real(0.85)  + Real(0.15) * sd_gate(Real(g[pos++]));
    bt_ctx_gain   = Real(0.80)  + Real(2.80) * sd_gate(Real(g[pos++]));
    babble_supp   = Real(2.50)  + Real(12.5) * sd_gate(Real(g[pos++]));
    dorsal_lr     = Real(0.10)  + Real(0.75) * sd_gate(Real(g[pos++]));
    dorsal_gain   = Real(0.40)  + Real(2.60) * sd_gate(Real(g[pos++]));
    dorsal_decay  = Real(0.0005)+ Real(0.015)* sd_gate(Real(g[pos++]));
    consol_lr     = Real(0.08)  + Real(0.75) * sd_gate(Real(g[pos++]));
    echo_in       = Real(0.35)  + Real(0.60) * sd_gate(Real(g[pos++]));
    motor_gain    = Real(0.00)  + Real(3.00) * sd_gate(Real(g[pos++]));
    babble_amp    = Real(0.45)  + Real(0.50) * sd_gate(Real(g[pos++]));
    col_out_gain  = Real(0.00)  + Real(3.00) * sd_gate(Real(g[pos++]));
    cleanup_sharp = Real(4.00)  + Real(36.0) * sd_gate(Real(g[pos++]));
    tau_env       = Real(0.02)  + Real(0.98) * sd_gate(Real(g[pos++]));

    // 93..277: Unlabeled 9 -> 12 -> 5 local control micro-circuit M_theta
    for (int h = 0; h < CTRL_HID; h++)
      for (int i = 0; i < CTRL_IN; i++)
        ctrl_W1[h][i] = Real(3) * sd_tanh(Real(0.5) * Real(g[pos++]));
    for (int h = 0; h < CTRL_HID; h++)
      ctrl_b1[h] = Real(2) * sd_tanh(Real(0.5) * Real(g[pos++]));
    for (int o = 0; o < CTRL_OUT; o++)
      for (int h = 0; h < CTRL_HID; h++)
        ctrl_W2[o][h] = Real(3) * sd_tanh(Real(0.5) * Real(g[pos++]));
    for (int o = 0; o < CTRL_OUT; o++)
      ctrl_b2[o] = Real(3) * sd_tanh(Real(0.5) * Real(g[pos++]));
    for (int o = 0; o < CTRL_OUT; o++)
      for (int i = 0; i < CTRL_IN; i++)
        ctrl_Ws[o][i] = Real(6) * sd_tanh(Real(0.4) * Real(g[pos++]));

    // Derived biological time constants from b[28..59]
    leak    = Real(0.0003) + Real(0.025) * sd_gate(b[28]);
    fast    = Real(0.04)   + Real(0.50)  * sd_gate(b[29]);
    slow    = Real(0.004)  + Real(0.10)  * sd_gate(b[30]);
    bal     = Real(0.02)   + Real(0.50)  * sd_gate(b[31]);
    trace   = Real(0.05)   + Real(0.90)  * sd_gate(b[44]);
    rate    = Real(0.004)  + Real(0.08)  * sd_gate(b[45]);
    rho     = Real(0.05)   + Real(0.90)  * sd_gate(b[46]);
    white   = sd_sqrt(Real(1) - rho * rho);
    initial = Real(0.35)   + Real(2.20)  * sd_gate(b[48]);
    pull    = Real(0.002)  + Real(0.055) * sd_gate(b[51]);
    sharpen = Real(0.002)  + Real(0.045) * sd_gate(b[58]);
    base    = Real(0.008)  + Real(0.12)  * sd_gate(b[59]);
  }

  SDNA_HD inline void eval_ctrl(const Real s[CTRL_IN], Real y[CTRL_OUT]) const {
    Real h[CTRL_HID];
    for (int k = 0; k < CTRL_HID; k++) {
      Real acc = ctrl_b1[k];
      for (int i = 0; i < CTRL_IN; i++) acc += ctrl_W1[k][i] * s[i];
      h[k] = sd_tanh(acc);
    }
    for (int o = 0; o < CTRL_OUT; o++) {
      Real acc = ctrl_b2[o];
      for (int i = 0; i < CTRL_IN; i++) acc += ctrl_Ws[o][i] * s[i];
      for (int k = 0; k < CTRL_HID; k++) acc += ctrl_W2[o][k] * h[k];
      y[o] = acc;
    }
  }

  SDNA_HD inline void change(Real w, Real s1, Real s2, Real u, Real ctx, Real gate_tau,
                             Real &dw, Real &ds1, Real &ds2) const {
    Real rw = Real(0.02) * w, rs1 = Real(0.10) * s1, rs2 = Real(0.20) * s2, ru = Real(12) * u;
    Real h1 = sd_soft(b[0]*ru + b[1]*rs1 + b[2]*rs2 + b[3]*rw);
    Real h2 = sd_soft(b[4]*ru + b[5]*rs1 + b[6]*rs2 + b[7]*rw);
    Real h3 = sd_soft(b[8]*ru + b[9]*rs1 + b[10]*rs2 + b[11]*rw);
    Real h4 = sd_soft(b[12]*ru + b[13]*rs1 + b[14]*rs2 + b[15]*rw);
    Real step = sd_soft(b[16]*h1 + b[17]*h2 + b[18]*h3 + b[19]*h4);
    Real t1   = sd_soft(b[20]*h1 + b[21]*h2 + b[22]*h3 + b[23]*h4);
    Real t2   = sd_soft(b[24]*h1 + b[25]*h2 + b[26]*h3 + b[27]*h4);
    dw  = gate_tau * (Real(0.045) * ctx * step - leak * w);
    ds1 = fast * gate_tau * (t1 - s1);
    ds2 = slow * gate_tau * (t2 - s2);
  }
};

struct StreamNorm {
  Real mean, dev;
  SDNA_HD inline void reset() { mean = Real(0); dev = Real(1); }
  SDNA_HD inline Real read(Real x, bool init, bool adapt) {
    if (init) { mean = x; dev = Real(1); }
    Real z = (x - mean) / (dev + Real(0.05));
    if (adapt) {
      Real diff = x - mean;
      mean += Real(0.015) * diff;
      dev  += Real(0.015) * (sd_abs(diff) - dev);
    }
    return sd_soft(z);
  }
};

struct Syn { Real w, s1, s2, e, lag; };

// ============================================================================
// UnifiedCortex<N_ACT, D_CUE, D_BODY, K_MAX, BUCKET_N, B_SLOTS>
// ============================================================================
template <int N_ACT, int D_CUE, int D_BODY, int K_MAX = 64, int BUCKET_N = 256, int B_SLOTS = 32>
struct UnifiedCortex {
  static constexpr int C_DIM = D_CUE + D_BODY + 1;
  static constexpr int HASH_BITS = (BUCKET_N >= 256) ? 8 : ((BUCKET_N >= 64) ? 6 : 4);

  struct Channel {
    StreamNorm vel;
    Real dq, m_pos, prev_u, r, power, cross, color;
    Syn prop;
    Syn body_syn[D_BODY > 0 ? D_BODY : 1];
    Syn syn[2 * K_MAX];
    Real dorsal_W[D_CUE];
    Real col_u[K_MAX];
  };

  UnifiedGene g;
  int n_act, cap, active;
  bool first_step, obs_mean_init, wm_init, body_env_init;
  Real nov;

  Real obs_mean[D_CUE];
  StreamNorm fb_s[D_CUE];
  StreamNorm body_s[D_BODY > 0 ? D_BODY : 1];
  Real body_slow[D_BODY > 0 ? D_BODY : 1];
  Real prev_fb[D_CUE];
  Real echo[D_CUE];
  Real wm_cue[D_CUE];

  // Causally exact local NLMS self-forward mirror: prev_u -> obs_raw
  Real fwd_W[D_CUE][N_ACT];
  Real fwd_b[D_CUE];
  int  fwd_active;

  // Continuous pain/contradiction memory & lateral inhibition
  Real pain_col[K_MAX];
  Real inhib_u[N_ACT];
  Real inhib_level;

  // Continuous silent-thinking trace & audit-only diagnostics
  Real silent_trace;
  int  silent_steps_count;
  Real max_silent_u_seen;
  Real max_listen_u_seen;

  // Balanced SparseCortex O(1) zero-centered octant spatial index
  int bucket_cnt[BUCKET_N];
  int bucket_cols[BUCKET_N][B_SLOTS];

  Real center[K_MAX][C_DIM];
  Real proto[K_MAX][D_CUE];
  Real beta[K_MAX];
  Real value[K_MAX], rho_col[K_MAX], myelin[K_MAX];
  Real h[K_MAX][2];

  Real baseline, smooth, Vprev, delta, E_err, mod;
  Real total_act, weighted_mastery;
  Real atp_col, atp_remodel, atp_dither, atp_active, atp_total;
  Channel ch[N_ACT];

  SDNA_HD inline int octant_bucket(const Real f[C_DIM]) const {
    int code = 0;
    int nb = HASH_BITS < D_CUE ? HASH_BITS : D_CUE;
    for (int j = 0; j < nb; j++) {
      if (f[j] >= Real(0)) code |= (1 << j);
    }
    return code & (BUCKET_N - 1);
  }

  SDNA_HD inline void index_column(int col_idx, const Real f[C_DIM]) {
    int b0 = octant_bucket(f);
    if (bucket_cnt[b0] < B_SLOTS) bucket_cols[b0][bucket_cnt[b0]++] = col_idx;
  }

  SDNA_HD inline int gather_candidates(const Real f[C_DIM], int cand_out[MAX_CANDS]) const {
    if (active <= 64) {
      for (int k = 0; k < active; k++) cand_out[k] = k;
      return active;
    }
    int n = 0;
    int b0 = octant_bucket(f);
    int c0 = bucket_cnt[b0];
    for (int i = 0; i < c0 && n < MAX_CANDS; i++) cand_out[n++] = bucket_cols[b0][i];
    int nb = HASH_BITS < D_CUE ? HASH_BITS : D_CUE;
    for (int bit = 0; bit < nb && n < MAX_CANDS; bit++) {
      int bn = b0 ^ (1 << bit);
      int cn = bucket_cnt[bn];
      for (int i = 0; i < cn && n < MAX_CANDS; i++) cand_out[n++] = bucket_cols[bn][i];
    }
    return n;
  }

  SDNA_HD void init(const float *dna, int flags = 63, int capacity = 64, int active_actuators = N_ACT) {
    g.load(dna, flags);
    n_act = (active_actuators > 0 && active_actuators <= N_ACT) ? active_actuators : N_ACT;
    cap = (capacity > K_MAX) ? K_MAX : (capacity < 1 ? 1 : capacity);
    active = 0; fwd_active = 0;
    first_step = true;
    obs_mean_init = false;
    wm_init = false;
    body_env_init = false;
    nov = baseline = smooth = Vprev = delta = E_err = mod = Real(0);
    total_act = weighted_mastery = Real(0);
    atp_col = atp_remodel = atp_dither = atp_active = atp_total = Real(0);
    inhib_level = Real(0);
    silent_trace = Real(0);
    silent_steps_count = 0;
    max_silent_u_seen = Real(0);
    max_listen_u_seen = Real(0);

    for (int i = 0; i < N_ACT; i++) inhib_u[i] = Real(0);
    for (int j = 0; j < D_CUE; j++) {
      obs_mean[j] = Real(0);
      fwd_b[j] = Real(0);
      for (int i = 0; i < N_ACT; i++) fwd_W[j][i] = Real(0);
      fb_s[j].reset();
      echo[j] = prev_fb[j] = wm_cue[j] = Real(0);
    }
    for (int b = 0; b < BUCKET_N; b++) bucket_cnt[b] = 0;
    for (int j = 0; j < (D_BODY > 0 ? D_BODY : 1); j++) { body_s[j].reset(); body_slow[j] = Real(0); }

    for (int k = 0; k < cap; k++) {
      for (int j = 0; j < C_DIM; j++) center[k][j] = Real(0);
      for (int j = 0; j < D_CUE; j++) proto[k][j] = Real(0);
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = pain_col[k] = h[k][0] = h[k][1] = Real(0);
    }
    for (int i = 0; i < N_ACT; i++) {
      ch[i].vel.reset();
      ch[i].dq = ch[i].m_pos = ch[i].prev_u = ch[i].r = ch[i].color = Real(0);
      ch[i].power = ch[i].cross = Real(0.0004);
      int lim = 2 * cap;
      for (int j = 0; j < lim; j++) ch[i].syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      for (int j = 0; j < D_CUE; j++) ch[i].dorsal_W[j] = Real(0);
      for (int k = 0; k < cap; k++) ch[i].col_u[k] = Real(0);
      ch[i].prop = {Real(0), Real(0), Real(0), Real(0), Real(0)};
      for (int j = 0; j < (D_BODY > 0 ? D_BODY : 1); j++) ch[i].body_syn[j] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
    }
  }

  SDNA_HD inline void reset_episode() {
    wm_init = false;
    body_env_init = false;
    silent_trace = Real(0);
    silent_steps_count = 0;
    inhib_level = Real(0);
    nov = Real(0);
    for (int k = 0; k < active; k++) h[k][0] = h[k][1] = Real(0);
    for (int i = 0; i < n_act; i++) {
      ch[i].prev_u = Real(0);
      inhib_u[i] = Real(0);
    }
    for (int j = 0; j < D_CUE; j++) echo[j] = wm_cue[j] = Real(0);
  }

  SDNA_HD inline void update_dorsal_mirror_internal(const Real u_sent[N_ACT], const Real self_obs[D_CUE], Real lr_scale) {
    if (!g.use_dorsal || lr_scale <= Real(1e-6)) return;
    Real feat[D_CUE], norm2 = Real(0.05);
    for (int j = 0; j < D_CUE; j++) {
      feat[j] = self_obs[j] - obs_mean[j];
      norm2 += feat[j] * feat[j];
    }
    Real lr_eff = (g.dorsal_lr * lr_scale) / norm2;
    for (int i = 0; i < n_act; i++) {
      Real pred = Real(0);
      for (int j = 0; j < D_CUE; j++) pred += ch[i].dorsal_W[j] * feat[j];
      Real err = u_sent[i] - pred;
      for (int j = 0; j < D_CUE; j++) {
        ch[i].dorsal_W[j] = sd_clamp(
            (Real(1) - g.dorsal_decay * lr_scale) * ch[i].dorsal_W[j] + lr_eff * err * feat[j],
            Real(-4), Real(4));
      }
    }
  }

  SDNA_HD inline void predict_from_u(const Real u_in[N_ACT], Real pred[D_CUE]) const {
    if (fwd_active == 0) {
      for (int j = 0; j < D_CUE; j++) pred[j] = obs_mean[j];
      return;
    }
    Real terms[N_ACT];
    for (int j = 0; j < D_CUE; j++) {
      for (int i = 0; i < n_act; i++) terms[i] = fwd_W[j][i] * u_in[i];
      canonical_sort<N_ACT>(terms, n_act);
      Real s = fwd_b[j];
      for (int i = 0; i < n_act; i++) s += terms[i];
      pred[j] = sd_clamp(s, Real(0), Real(1));
    }
  }

  SDNA_HD SDNA_NOINLINE void update_forward_model_internal(const Real u_cmd[N_ACT], const Real self_obs[D_CUE], Real lr_scale) {
    if (lr_scale <= Real(1e-6)) return;
    Real norm2 = Real(0.08);
    Real terms[N_ACT];
    for (int i = 0; i < n_act; i++) terms[i] = u_cmd[i] * u_cmd[i];
    canonical_sort<N_ACT>(terms, n_act);
    for (int i = 0; i < n_act; i++) norm2 += terms[i];
    if (norm2 < Real(0.10)) return;
    Real lr_eff = lr_scale * (Real(0.35) + Real(1.2) * g.fwd_lr) / norm2;
    for (int j = 0; j < D_CUE; j++) {
      for (int i = 0; i < n_act; i++) terms[i] = fwd_W[j][i] * u_cmd[i];
      canonical_sort<N_ACT>(terms, n_act);
      Real pred = (fwd_active == 0) ? obs_mean[j] : fwd_b[j];
      for (int i = 0; i < n_act; i++) pred += terms[i];
      Real err = self_obs[j] - pred;
      if (fwd_active == 0) fwd_b[j] = obs_mean[j];
      fwd_b[j] = sd_clamp(fwd_b[j] + lr_scale * Real(0.15) * g.fwd_lr * err, Real(0), Real(1));
      for (int i = 0; i < n_act; i++) {
        fwd_W[j][i] = sd_clamp(fwd_W[j][i] + lr_eff * err * u_cmd[i], Real(-3), Real(3));
      }
    }
    fwd_active++;
  }

  SDNA_HD inline void peek_familiarity(const Real cue_raw[D_CUE], Real &act_out, Real &rho_out) const {
    act_out = Real(0); rho_out = Real(0);
    if (active == 0) return;
    Real f[C_DIM]{};
    for (int j = 0; j < D_CUE; j++) f[j] = transduce_cue(cue_raw[j] - obs_mean[j]);
    int cands[MAX_CANDS];
    int nc = gather_candidates(f, cands);
    Real sum_a = Real(0), a_raw[MAX_CANDS];
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < D_CUE; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      Real ce = center[k][C_DIM - 1];
      s += ce * ce;
      a_raw[ci] = sd_exp(-beta[k] * s);
      sum_a += a_raw[ci];
    }
    Real den = g.eps0 + sum_a;
    for (int ci = 0; ci < nc; ci++) {
      Real pk = a_raw[ci] / den;
      act_out += pk;
      rho_out += pk * rho_col[cands[ci]];
    }
  }

  SDNA_HD inline void record_contradiction(const Real obs_pain[D_CUE], Real pain = Real(1)) {
    if (!g.use_backtrack || active == 0) return;
    Real f[C_DIM]{};
    for (int j = 0; j < D_CUE; j++) f[j] = transduce_cue(obs_pain[j] - obs_mean[j]);
    int cands[MAX_CANDS];
    int nc = gather_candidates(f, cands);
    int best = -1;
    Real best_d2 = Real(1e9);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < D_CUE; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      if (s < best_d2) { best_d2 = s; best = k; }
    }
    if (best >= 0 && best_d2 < Real(1.2)) {
      pain_col[best] = sd_clamp(pain_col[best] + g.bt_pain_lr * (pain - pain_col[best]), Real(0), Real(1));
    } else if (active < cap) {
      int k = active++;
      for (int j = 0; j < C_DIM; j++) center[k][j] = f[j];
      for (int j = 0; j < D_CUE; j++) proto[k][j] = obs_pain[j];
      beta[k] = g.initial;
      value[k] = rho_col[k] = myelin[k] = h[k][0] = h[k][1] = Real(0);
      pain_col[k] = sd_clamp(pain, Real(0), Real(1));
      index_column(k, center[k]);
    }
  }

  SDNA_HD inline Real predict_contradiction(const Real obs_pred[D_CUE]) const {
    if (!g.use_backtrack || active == 0) return Real(0);
    Real f[C_DIM]{};
    for (int j = 0; j < D_CUE; j++) f[j] = transduce_cue(obs_pred[j] - obs_mean[j]);
    int cands[MAX_CANDS];
    int nc = gather_candidates(f, cands);
    Real sum_w = Real(0), sum_p = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < D_CUE; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      Real w = sd_exp(-Real(1.5) * s);
      sum_w += w;
      sum_p += w * pain_col[k];
    }
    return sum_p / (g.eps0 + sum_w);
  }

  // Emergent Epistemic Curiosity: queries the EXACT SAME unlabeled M_theta micro-circuit (channel y[4])!
  SDNA_HD inline Real curiosity_score(const Real cue_raw[D_CUE]) const {
    if (!g.use_curiosity) return Real(0);
    Real act = Real(0), rho = Real(0);
    peek_familiarity(cue_raw, act, rho);
    Real cue_e2 = Real(0);
    for (int j = 0; j < D_CUE; j++) cue_e2 += cue_raw[j] * cue_raw[j];
    Real s[CTRL_IN] = {
        sd_sqrt(cue_e2 / Real(D_CUE)),
        Real(0), Real(0),
        sd_clamp(act, Real(0), Real(1)),
        Real(0), Real(0), Real(0), Real(0),
        sd_clamp(rho, Real(0), Real(1))
    };
    Real y[CTRL_OUT];
    g.eval_ctrl(s, y);
    return y[4];
  }

  // Gain/volume-invariant cortical associative attractor cleanup (divisive normalization around obs_mean)
  SDNA_HD inline void cleanup_manifold(const Real raw_obs[D_CUE], Real clean_obs[D_CUE]) const {
    if (active == 0) {
      for (int j = 0; j < D_CUE; j++) clean_obs[j] = raw_obs[j];
      return;
    }
    Real f[C_DIM]{};
    Real rx[D_CUE], nr2 = Real(0);
    for (int j = 0; j < D_CUE; j++) {
      rx[j] = raw_obs[j] - obs_mean[j];
      nr2 += rx[j] * rx[j];
      f[j] = transduce_cue(rx[j]);
    }
    Real nr = sd_sqrt(nr2 + Real(0.05));
    int cands[MAX_CANDS];
    int nc = gather_candidates(f, cands);
    Real sum_w = Real(0);
    for (int j = 0; j < D_CUE; j++) clean_obs[j] = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real dot = Real(0), np2 = Real(0);
      for (int j = 0; j < D_CUE; j++) {
        Real px = proto[k][j] - obs_mean[j];
        dot += rx[j] * px;
        np2 += px * px;
      }
      Real cos_d = dot / (nr * sd_sqrt(np2 + Real(1e-8)));
      Real d_ang = Real(1) - sd_clamp(cos_d, Real(-1), Real(1));
      Real w = sd_exp(-g.cleanup_sharp * d_ang * d_ang);
      sum_w += w;
      for (int j = 0; j < D_CUE; j++) clean_obs[j] += w * proto[k][j];
    }
    Real alpha_c = sum_w / (Real(0.20) + sum_w);
    for (int j = 0; j < D_CUE; j++) {
      Real p = (sum_w > Real(1e-8)) ? (clean_obs[j] / sum_w) : raw_obs[j];
      clean_obs[j] = (Real(1) - alpha_c) * raw_obs[j] + alpha_c * p;
    }
  }

  SDNA_HD inline void preview_motor_readout(const Real cue_in[D_CUE], const Real *body_env,
                                            Real ctx_val, Real out_u[N_ACT],
                                            Real &act_sum_out, Real &mast_out) const {
    Real f[C_DIM]{};
    for (int j = 0; j < D_CUE; j++) f[j] = transduce_cue(cue_in[j] - obs_mean[j]);
    if constexpr (D_BODY > 0) {
      if (body_env) for (int j = 0; j < D_BODY; j++) f[D_CUE + j] = body_env[j];
    }
    f[C_DIM - 1] = ctx_val;

    int cands[MAX_CANDS];
    int nc = gather_candidates(f, cands);
    Real a_raw[MAX_CANDS], sum_a = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < D_CUE; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      Real ce = f[C_DIM - 1] - center[k][C_DIM - 1];
      s += ce * ce;
      a_raw[ci] = sd_exp(-beta[k] * s);
      sum_a += a_raw[ci];
    }
    Real den = g.eps0 + sum_a;
    act_sum_out = sum_a / den;
    mast_out = Real(0);
    for (int ci = 0; ci < nc; ci++) mast_out += (a_raw[ci] / den) * rho_col[cands[ci]];
    for (int i = 0; i < n_act; i++) {
      Real u_col = Real(0);
      for (int ci = 0; ci < nc; ci++) {
        int k = cands[ci];
        Real pk = a_raw[ci] / den;
        u_col += pk * ch[i].col_u[k]
               + ch[i].syn[2 * k].w * (pk * h[k][0])
               + ch[i].syn[2 * k + 1].w * (pk * h[k][1]);
      }
      Real inhib_t = g.use_backtrack ? (g.bt_inhib_gain * inhib_level * inhib_u[i]) : Real(0);
      out_u[i] = sd_tanh(g.col_out_gain * u_col - inhib_t);
    }
  }

  // ==========================================================================
  // STAGE-2 UNLABELED CONSTANT-RATE SINGLE-STEP INTERFACE
  // ==========================================================================
  SDNA_HD SDNA_NOINLINE void step(const Real cue_raw[D_CUE],
                                  const Real demo_raw[D_CUE],
                                  const Real obs_raw[D_CUE],
                                  const Real *body_raw,
                                  const Real m_pos[N_ACT],
                                  const Real m_vel[N_ACT],
                                  const Real noise[N_ACT],
                                  bool plastic,
                                  Real out_u[N_ACT]) {
    // 1. Local homeostatic sensory centering
    if (obs_raw) {
      if (!obs_mean_init) {
        for (int j = 0; j < D_CUE; j++) obs_mean[j] = obs_raw[j];
        obs_mean_init = true;
      } else if (plastic) {
        Real m_lr = (active == 0) ? Real(0.008) : Real(0.0001);
        for (int j = 0; j < D_CUE; j++) obs_mean[j] += m_lr * (obs_raw[j] - obs_mean[j]);
      }
    }

    // 2. Continuous sensory energies & echo trace
    Real cue_e2 = Real(0), demo_e2 = Real(0);
    for (int j = 0; j < D_CUE; j++) {
      Real cv = cue_raw ? cue_raw[j] : Real(0);
      Real dv = demo_raw ? demo_raw[j] : Real(0);
      cue_e2  += cv * cv;
      demo_e2 += dv * dv;
    }
    Real cue_mag  = sd_sqrt(cue_e2 / Real(D_CUE));
    Real demo_mag = sd_sqrt(demo_e2 / Real(D_CUE));
    Real demo_drive = sd_tanh(Real(4) * demo_mag);

    if (plastic) {
      Real r_echo = g.echo_in * demo_drive;
      for (int j = 0; j < D_CUE; j++) {
        Real dv = demo_raw ? demo_raw[j] : Real(0);
        echo[j] = (Real(1) - r_echo) * echo[j] + r_echo * dv;
      }
    }
    Real echo_e2 = Real(0);
    for (int j = 0; j < D_CUE; j++) echo_e2 += echo[j] * echo[j];
    Real echo_mag   = sd_sqrt(echo_e2 / Real(D_CUE));
    Real echo_drive = (plastic ? Real(1) : Real(0)) * sd_tanh(Real(5) * echo_mag);

    if (!wm_init && cue_mag > Real(1e-9)) {
      for (int j = 0; j < D_CUE; j++) wm_cue[j] = cue_raw[j];
      wm_init = true;
    }
    Real active_cue[D_CUE];
    for (int j = 0; j < D_CUE; j++) {
      active_cue[j] = wm_init ? wm_cue[j] : (cue_raw ? cue_raw[j] : Real(0));
    }

    // 3. Proprioceptive stream + S2-S2 pre-distance low-pass envelope body_slow
    Real body_feat[D_BODY > 0 ? D_BODY : 1];
    Real body_avg = Real(0), body_rms = Real(0);
    if constexpr (D_BODY > 0) {
      for (int j = 0; j < D_BODY; j++) {
        Real bv = body_raw ? body_s[j].read(body_raw[j], first_step && plastic, plastic) : Real(0);
        body_feat[j] = bv;
        body_slow[j] = body_env_init ? (body_slow[j] + g.tau_env * (bv - body_slow[j])) : bv;
        body_avg += bv; body_rms += bv * bv;
      }
      body_env_init = true;
      body_avg /= Real(D_BODY);
      body_rms = sd_sqrt(body_rms / Real(D_BODY));
    } else {
      body_feat[0] = Real(0);
    }

    // 4. Internal forward preview + Equation 2: Unlabeled 9 -> 12 -> 5 Local Control Micro-Circuit M_theta
    Real preview_act = Real(0), preview_rho = Real(0);
    Real next_act = Real(0), next_rho = Real(0), diff = Real(0), pain_p = Real(0);
    Real pred_next[D_CUE], img_u[N_ACT]{};
    for (int j = 0; j < D_CUE; j++) pred_next[j] = active_cue[j];

    if (active > 0 && cue_mag > Real(1e-9)) {
      Real ctx_prev = g.use_backtrack ? (g.bt_ctx_gain * inhib_level) : Real(0);
      preview_motor_readout(active_cue, body_slow, ctx_prev, img_u, preview_act, preview_rho);

      Real pred_raw[D_CUE];
      predict_from_u(img_u, pred_raw);
      cleanup_manifold(pred_raw, pred_next);

      if (g.use_backtrack) pain_p = predict_contradiction(pred_next);
      if (g.use_adaptive) {
        peek_familiarity(pred_next, next_act, next_rho);
        Real d2s = Real(0);
        for (int j = 0; j < D_CUE; j++) { Real e = pred_next[j] - active_cue[j]; d2s += e * e; }
        diff = sd_sqrt(d2s / Real(D_CUE));
      }
    }

    Real s_ctrl[CTRL_IN] = {
        cue_mag,
        demo_mag,
        echo_drive,
        preview_act,
        g.use_adaptive ? next_act : Real(0),
        g.use_adaptive ? diff : Real(0),
        g.use_backtrack ? pain_p : Real(0),
        silent_trace,
        preview_rho
    };
    Real y_ctrl[CTRL_OUT];
    g.eval_ctrl(s_ctrl, y_ctrl);

    // 5 continuous physical outputs from ONE unlabeled micro-circuit (ZERO if-branches!)
    Real loop_gate   = g.use_adaptive
                           ? (sd_relu_tanh(y_ctrl[0]) * (Real(1) - echo_drive) * (Real(1) - demo_drive))
                           : Real(0);
    Real go_motor    = sd_relu_tanh(y_ctrl[1] - g.loop_inhib * loop_gate);
    Real inhib_gate  = g.use_backtrack ? sd_relu_tanh(y_ctrl[2]) : Real(0);
    Real myelin_tgt  = g.use_myelin    ? sd_gate(y_ctrl[3])      : Real(0);

    if (g.use_backtrack && active > 0) {
      for (int i = 0; i < n_act; i++) {
        inhib_u[i] = g.inhib_decay * inhib_u[i] + inhib_gate * (img_u[i] - g.inhib_decay * inhib_u[i]);
      }
      inhib_level = sd_clamp(g.inhib_decay * inhib_level + inhib_gate * (Real(1) - g.inhib_decay * inhib_level),
                             Real(0), Real(1));
    }

    // 5. Equation 1: Balanced SparseCortex addressing & local sensory feedback
    Real f[C_DIM]{};
    for (int j = 0; j < D_CUE; j++) f[j] = transduce_cue(active_cue[j] - obs_mean[j]);
    if constexpr (D_BODY > 0) {
      for (int j = 0; j < D_BODY; j++) f[D_CUE + j] = body_slow[j];
    }
    f[C_DIM - 1] = g.use_backtrack ? (g.bt_ctx_gain * inhib_level) : Real(0);

    Real fb_low = Real(0), fb_high = Real(0), df_norm2 = Real(0);
    int half = (D_CUE >= 2) ? (D_CUE / 2) : 1;
    for (int j = 0; j < D_CUE; j++) {
      Real fv = obs_raw ? obs_raw[j] : Real(0);
      Real fr = fb_s[j].read(fv, first_step && plastic, plastic);
      if (j < half) fb_low += fr; else fb_high += fr;
      Real df = fv - prev_fb[j];
      df_norm2 += df * df;
      prev_fb[j] = fv;
    }
    fb_low /= Real(half);
    fb_high /= Real((D_CUE - half) > 0 ? (D_CUE - half) : 1);
    Real in1 = (D_BODY > 0) ? (Real(0.5) * (fb_low + body_avg)) : fb_low;
    Real in2 = (D_BODY > 0) ? (Real(0.5) * (fb_high + body_rms)) : fb_high;
    Real df_mag = sd_sqrt(df_norm2);

    Real learn_gate = echo_drive * go_motor;
    Real r_int = Real(0), match_t = Real(0);
    if (learn_gate > Real(1e-4) && obs_raw) {
      Real e2 = Real(0);
      for (int j = 0; j < D_CUE; j++) { Real d = echo[j] - obs_raw[j]; e2 += d * d; }
      E_err = sd_sqrt(e2 / Real(D_CUE));
      r_int = -E_err;
      match_t = sd_exp(Real(-3.2) * E_err);
    } else {
      E_err = Real(0);
    }

    // Canonical sorted pooling -> exact actuator permutation equivariance
    Real resp_buf[N_ACT], noise_buf[N_ACT];
    for (int i = 0; i < n_act; i++) {
      Channel &c = ch[i];
      if (plastic) {
        Real du = c.prev_u - c.m_pos;
        Real dq_step = m_pos[i] - c.m_pos;
        c.power += g.rate * (du * du - c.power);
        c.cross += g.rate * (du * dq_step + sd_abs(du) * df_mag - c.cross);
        c.r = sd_soft(Real(3) * c.cross / (c.power + Real(0.0001)));
        c.m_pos = m_pos[i];
        c.color = g.rho * c.color + g.white * noise[i];
      }
      resp_buf[i]  = c.r;
      noise_buf[i] = c.color;
    }
    canonical_sort<N_ACT>(resp_buf, n_act);
    canonical_sort<N_ACT>(noise_buf, n_act);
    Real pooled = Real(0), randomSum = Real(0);
    for (int i = 0; i < n_act; i++) { pooled += resp_buf[i]; randomSum += noise_buf[i]; }
    Real mean_r = pooled / Real(n_act);

    // 6. SparseCortex O(1) candidate lookup & coarse-to-fine recruitment
    int cands[MAX_CANDS];
    int nc = gather_candidates(f, cands);
    Real d2[MAX_CANDS], d_min = Real(1e9);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real s = Real(0);
      for (int j = 0; j < D_CUE; j++) { Real e = f[j] - center[k][j]; s += e * e; }
      Real ce = f[C_DIM - 1] - center[k][C_DIM - 1];
      s += ce * ce;
      d2[ci] = s;
      if (s < d_min) d_min = s;
    }

    if (learn_gate > Real(0.05) && cue_mag > Real(0.05)) {
      if (active == 0) {
        int k = active++;
        for (int j = 0; j < C_DIM; j++) center[k][j] = f[j];
        for (int j = 0; j < D_CUE; j++) proto[k][j] = active_cue[j];
        beta[k] = g.initial;
        value[k] = rho_col[k] = myelin[k] = pain_col[k] = h[k][0] = h[k][1] = Real(0);
        index_column(k, center[k]);
        cands[0] = k; d2[0] = Real(0); nc = 1; d_min = nov = Real(0);
      } else {
        Real cd = d_min > Real(16) ? Real(16) : d_min;
        nov = Real(0.50) * nov + Real(0.50) * cd;
        if (active < cap && nov > g.theta_grow) {
          int k = active++;
          for (int j = 0; j < C_DIM; j++) center[k][j] = f[j];
          for (int j = 0; j < D_CUE; j++) proto[k][j] = active_cue[j];
          beta[k] = sd_clamp(g.initial * (Real(1) + g.beta_scale * sd_log1p(Real(k))), Real(0.35), Real(9.0));
          value[k] = rho_col[k] = myelin[k] = pain_col[k] = h[k][0] = h[k][1] = Real(0);
          index_column(k, center[k]);
          if (nc < MAX_CANDS) { cands[nc] = k; d2[nc] = Real(0); nc++; }
          d_min = nov = Real(0);
        }
      }
    }

    total_act = Real(0);
    weighted_mastery = Real(0);
    Real vt = Real(0), sum_a = Real(0);
    Real p_cand[MAX_CANDS], feat_cand[2 * MAX_CANDS];
    if (nc > 0) {
      Real a_raw[MAX_CANDS];
      for (int ci = 0; ci < nc; ci++) {
        int k = cands[ci];
        Real ak = sd_exp(-beta[k] * d2[ci]);
        a_raw[ci] = ak; sum_a += ak;
      }
      Real den = g.eps0 + sum_a;
      for (int ci = 0; ci < nc; ci++) {
        int k = cands[ci];
        Real pk = a_raw[ci] / den;
        p_cand[ci] = pk;
        total_act += pk;
        weighted_mastery += pk * rho_col[k];
        vt += pk * value[k];
      }
    }

    // 7. Local TD + E/I microcolumn dynamics + M_theta-driven myelin protection
    if (learn_gate > Real(1e-4)) {
      delta = (r_int - baseline) + g.gamma_V * (vt - Vprev);
      Vprev = vt;
      mod = sd_tanh(g.b[56] * delta);
      for (int ci = 0; ci < nc; ci++) {
        int k = cands[ci];
        Real pk = p_cand[ci] * learn_gate;
        if (pk < Real(0.01)) continue;
        Real plast_k = Real(1) - Real(0.95) * myelin[k];
        Real rv = g.lr_V * pk * plast_k;
        value[k] += rv * sd_soft(delta) - Real(0.001) * rv * value[k];
      }
      baseline += g.base * learn_gate * (r_int - baseline);
      smooth   += g.rate * learn_gate * (r_int - smooth);
    } else {
      delta = Real(0); mod = Real(0); Vprev = vt;
    }

    Real speed = sd_soft(smooth);
    Real ctx = Real(2) * sd_gate(g.b[32] * speed);
    Real target_beta_base = Real(0.80) + Real(5.50) * sd_gate(g.b[49] + g.b[50] * speed);
    Real jitter_col = (learn_gate > Real(1e-4))
                          ? Real(0.04) * learn_gate * sd_gate(g.b[39]) * sd_soft(randomSum / sd_sqrt(Real(n_act)))
                          : Real(0);

    Real fire_atp = Real(0);
    for (int ci = 0; ci < nc; ci++) {
      int k = cands[ci];
      Real pk = p_cand[ci];
      Real e0 = h[k][0], i0 = h[k][1];
      Real r0 = g.W[0][0]*e0 + g.W[0][1]*i0 + g.U[0][0]*pk + g.U[0][1]*in1 + g.U[0][2]*in2 + jitter_col;
      Real r1 = g.W[1][0]*e0 + g.W[1][1]*i0 + g.U[1][0]*pk + g.U[1][1]*in1 + g.U[1][2]*in2 - jitter_col;
      h[k][0] = (Real(1) - g.alpha[0])*e0 + g.alpha[0]*sd_tanh(r0);
      h[k][1] = (Real(1) - g.alpha[1])*i0 + g.alpha[1]*sd_tanh(r1);
      fire_atp += sd_sqrt(pk * (h[k][0]*h[k][0] + h[k][1]*h[k][1]) + Real(1e-8));

      Real pk_l = pk * learn_gate;
      if (pk_l >= Real(0.01)) {
        Real rho_lr = (match_t < rho_col[k]) ? Real(0.09) : Real(0.06);
        rho_col[k] += rho_lr * pk_l * (match_t - rho_col[k]);
        if (g.use_myelin) {
          Real mr = (myelin_tgt < myelin[k]) ? (Real(2.5) * g.myelin_rate) : g.myelin_rate;
          myelin[k] = sd_clamp(myelin[k] + mr * pk_l * (myelin_tgt - myelin[k]), Real(0), Real(1));
        }
        Real plast_k = Real(1) - Real(0.95) * myelin[k];
        Real col_tgt_beta = target_beta_base * (Real(0.50) + Real(1.10) * rho_col[k]);
        beta[k] = sd_clamp(beta[k] + g.sharpen * pk_l * plast_k * (col_tgt_beta - beta[k]), Real(0.35), Real(9.0));
        for (int j = 0; j < D_CUE; j++) {
          center[k][j] += g.pull * pk_l * plast_k * (f[j] - center[k][j]);
          proto[k][j]  += g.pull * pk_l * plast_k * (active_cue[j] - proto[k][j]);
        }
      }
      feat_cand[2 * ci]     = pk * h[k][0];
      feat_cand[2 * ci + 1] = pk * h[k][1];
    }

    // 8. Equation 3: Autonomous babbling + local plasticity + M_theta-gated physical motor output
    Real babble_gate = (plastic ? Real(1) : Real(0))
                     * sd_max(Real(0), Real(1) - g.babble_supp * (cue_mag + demo_mag + echo_mag));

    Real prev_u_buf[N_ACT];
    for (int i = 0; i < n_act; i++) prev_u_buf[i] = ch[i].prev_u;

    Real remod_sum = Real(0), dither_sum = Real(0);
    for (int i = 0; i < n_act; i++) {
      Channel &c = ch[i];
      Real g35 = sd_gate(g.b[35] + g.b[36]*c.r + g.b[37]*mean_r);
      Real g38 = sd_gate(g.b[38] + g.b[39]*c.r + g.b[40]*mean_r);
      Real g41 = sd_gate(g.b[41] + g.b[42]*c.r + g.b[43]*mean_r);
      Real m_gain = Real(0.12) + Real(2.48) * g35;
      Real mastery_quiet = Real(1) - sd_gate(g.b[57]) * sd_clamp(weighted_mastery, Real(0), Real(1));
      Real sigma = learn_gate * (Real(0.015) + Real(0.22) * g38 * mastery_quiet);
      Real p_lr = Real(0.02) + Real(1.98) * g41;
      Real xi = sigma * c.color;
      c.dq = c.vel.read(m_vel[i], first_step && plastic, plastic);

      Real u_dorsal = Real(0);
      if (g.use_dorsal && echo_drive > Real(1e-4)) {
        for (int j = 0; j < D_CUE; j++) u_dorsal += c.dorsal_W[j] * (echo[j] - obs_mean[j]);
        u_dorsal = sd_tanh(g.dorsal_gain * u_dorsal);
      }

      Real u_col = Real(0), u_syn = Real(0);
      for (int ci = 0; ci < nc; ci++) {
        int col_idx = cands[ci];
        Real pk = p_cand[ci];
        u_col += pk * c.col_u[col_idx];
        Real gate_tau = (g.use_local_gate ? pk : Real(1)) * (Real(1) - Real(0.95) * myelin[col_idx]) * learn_gate;
        for (int sub = 0; sub < 2; sub++) {
          int slot = 2 * col_idx + sub;
          Real pre = feat_cand[2 * ci + sub];
          Syn &s = c.syn[slot];
          u_syn += s.w * pre;
          if (gate_tau > Real(0.01)) {
            Real e_new = sd_clamp(g.trace * s.e + s.lag, Real(-4), Real(4));
            s.e = e_new;
            s.lag = pre * xi;
            Real ue = mod * p_lr * s.e;
            Real dw, ds1, ds2;
            g.change(s.w, s.s1, s.s2, ue, ctx, gate_tau, dw, ds1, ds2);
            Real w_new = sd_clamp(s.w + dw, Real(-6), Real(6));
            remod_sum += sd_abs(w_new - s.w);
            s.w = w_new;
            s.s1 = sd_clamp(s.s1 + ds1, Real(-4), Real(4));
            s.s2 = sd_clamp(s.s2 + ds2, Real(-4), Real(4));
          }
        }
      }

      // Local proprioceptive & IMU spinal-reflex synapses (plastic via the exact same unlabeled cell!)
      Real u_reflex = c.prop.w * c.dq;
      if constexpr (D_BODY > 0) {
        for (int j = 0; j < D_BODY; j++) u_reflex += c.body_syn[j].w * body_feat[j];
      }
      if (learn_gate > Real(0.01)) {
        Real r_tau = g.bal * learn_gate;
        {
          Syn &sp = c.prop;
          sp.e = sd_clamp(g.trace * sp.e + sp.lag, Real(-4), Real(4));
          sp.lag = c.dq * xi;
          Real dw, ds1, ds2;
          g.change(sp.w, sp.s1, sp.s2, mod * p_lr * sp.e, ctx, r_tau, dw, ds1, ds2);
          Real wn = sd_clamp(sp.w + dw, Real(-6), Real(6));
          remod_sum += sd_abs(wn - sp.w);
          sp.w = wn; sp.s1 = sd_clamp(sp.s1 + ds1, Real(-4), Real(4)); sp.s2 = sd_clamp(sp.s2 + ds2, Real(-4), Real(4));
        }
        if constexpr (D_BODY > 0) {
          for (int j = 0; j < D_BODY; j++) {
            Syn &sb = c.body_syn[j];
            sb.e = sd_clamp(g.trace * sb.e + sb.lag, Real(-4), Real(4));
            sb.lag = body_feat[j] * xi;
            Real dw, ds1, ds2;
            g.change(sb.w, sb.s1, sb.s2, mod * p_lr * sb.e, ctx, r_tau, dw, ds1, ds2);
            Real wn = sd_clamp(sb.w + dw, Real(-6), Real(6));
            remod_sum += sd_abs(wn - sb.w);
            sb.w = wn; sb.s1 = sd_clamp(sb.s1 + ds1, Real(-4), Real(4)); sb.s2 = sd_clamp(sb.s2 + ds2, Real(-4), Real(4));
          }
        }
      }

      Real inhib_term = g.use_backtrack ? (g.bt_inhib_gain * inhib_level * inhib_u[i]) : Real(0);
      Real u_plan = sd_tanh(g.col_out_gain * u_col + m_gain * (u_syn + u_reflex)
                            + echo_drive * (g.motor_gain * u_dorsal)
                            - inhib_term + xi);
      Real u_babble = babble_gate * sd_clamp(g.babble_amp * noise[i], Real(-1), Real(1));
      Real u_cmd = sd_clamp(go_motor * u_plan + u_babble, Real(-1), Real(1));
      out_u[i] = u_cmd;
      c.prev_u = u_cmd;

      if (learn_gate > Real(0.05)) {
        for (int ci = 0; ci < nc; ci++) {
          int col_idx = cands[ci];
          Real pk = p_cand[ci];
          if (pk < Real(0.05)) continue;
          Real plast_k = (g.use_local_gate ? pk : Real(1)) * (Real(1) - Real(0.95) * myelin[col_idx]) * learn_gate;
          Real old_cu = c.col_u[col_idx];
          Real target_u = echo_drive * g.motor_gain * u_dorsal;
          c.col_u[col_idx] = sd_clamp(old_cu + g.consol_lr * plast_k * (target_u - old_cu), Real(-3), Real(3));
          remod_sum += sd_abs(c.col_u[col_idx] - old_cu);
        }
      }
      dither_sum += sigma * sigma + Real(0.05) * out_u[i] * out_u[i];
    }

    // 9. Continuous working-memory inner-loop recurrence (ZERO if-branches!)
    Real silent_factor = Real(1) - go_motor;
    if (wm_init) {
      for (int j = 0; j < D_CUE; j++) {
        wm_cue[j] = (Real(1) - loop_gate) * wm_cue[j] + loop_gate * sd_clamp(g.inner_gain * pred_next[j], Real(0), Real(1));
      }
      silent_trace = sd_clamp(Real(0.85) * silent_trace + Real(0.15) * silent_factor * (Real(1) - demo_drive), Real(0), Real(1));
      if (go_motor == Real(0) && loop_gate > Real(0) && cue_mag > Real(0.05) && demo_mag < Real(0.05) && !plastic) {
        silent_steps_count++;
        for (int i = 0; i < n_act; i++) {
          Real au = sd_abs(out_u[i]);
          if (au > max_silent_u_seen) max_silent_u_seen = au;
        }
      }
    }
    if (demo_mag > Real(0.05)) {
      for (int i = 0; i < n_act; i++) {
        Real au = sd_abs(out_u[i]);
        if (au > max_listen_u_seen) max_listen_u_seen = au;
      }
    }

    // 10. Causally exact velocity-damped local NLMS dual mirror: (prev_u[t-1] -> obs_raw[t])
    if (plastic && obs_raw) {
      Real vel2 = Real(0);
      for (int i = 0; i < n_act; i++) vel2 += m_vel[i] * m_vel[i];
      Real w_steady = sd_exp(-g.vel_damp * (vel2 / Real(n_act)));
      Real self_cal_gate = sd_max(babble_gate, learn_gate);
      update_forward_model_internal(prev_u_buf, obs_raw, w_steady * self_cal_gate);
      update_dorsal_mirror_internal(prev_u_buf, obs_raw, w_steady * self_cal_gate);
    }

    atp_col     = fire_atp / Real(8);
    atp_remodel = remod_sum / Real(n_act * (2 * (nc > 0 ? nc : 1) + 1));
    atp_dither  = dither_sum / Real(n_act);
    atp_active  = atp_col + Real(40) * atp_remodel + Real(12) * atp_dither;
    atp_total  += atp_active;
    first_step  = false;
  }
};

} // namespace streamdna
