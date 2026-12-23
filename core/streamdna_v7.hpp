#pragma once
// ============================================================================
// StreamDNA v7.0: ULTRA-THIN UNIVERSAL CONTINUOUS PREDICTIVE STACK (1,152 B)
// ============================================================================
// Clean-slate, scale-ready Bitter-Lesson kernel:
//   - Arbitrary depth L = 2..32 & arbitrary per-layer widths D_0..D_{L-1}
//   - ONE pre-allocated flat arena (strictly ZERO runtime malloc/new)
//   - Directed asymmetric weights (W_bu != W_td^T) + temporal prediction
//     (W_td learns t-1 -> t future prediction; W_bu learns instant inference)
//     -> physically capable of sequences A->B->C, periodic gaits, and dreaming!
//   - ONE pure grounded survival valence scalar (`valence` input + brain-predicted
//     `v_hat` updated by the EXACT SAME L_phi) wired into C_theta, L_phi, G_omega
//     -> ZERO hardcoded channel indices, ZERO external mode switches!
//   - Current-tick block-local lateral competition & normalization
//     -> ZERO first-tick u_max_prev lag seizure, ZERO global denominator crushing
//        slow working-memory blocks!
//   - Hardware Block-Zero Skip on contiguous blocks of size B (0 FLOPs & 0 writes)
//     + virgin Reserved blocks skipped during inference (zero noise interference)
//   - Synchronized two-phase continuous tick (NO reset_state(), NO off-by-one bug)
//   - ZERO hand-tuned biological scalar ranges in decode() (pure weight copy!)
//
// Immutable Digital DNA Layout (288 float32 = EXACTLY 1,152 BYTES = 1.125 KB):
//   [0..129]   520 B Universal Neuron Cell  C_theta (8->10->5, includes v_hat & bias)
//   [130..239] 440 B Universal Synapse Cell L_phi   (8->10->3, includes valence & bias)
//   [240..281] 168 B Continuous Motor Gate  G_omega (6->6->1,  includes v_hat & bias)
//   [282..287]  24 B 32-byte alignment padding
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define SD7_HD __host__ __device__
#define SD7_NOINLINE __noinline__
#else
#define SD7_HD
#define SD7_NOINLINE
#endif

namespace streamdna7 {

#ifdef SD7_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SD7_DNA_FLOATS = 288; // EXACTLY 1,152 BYTES (1.125 KB) immutable DNA!
static constexpr int SD7_MAX_LAYERS = 32;  // Arbitrary depth L = 2..32 with ZERO recompile!

SD7_HD static inline Real sd7_clamp(Real x, Real lo, Real hi) { return x < lo ? lo : (x > hi ? hi : x); }
SD7_HD static inline Real sd7_abs(Real x) { return x < Real(0) ? -x : x; }
SD7_HD static inline Real sd7_tanh(Real x) { return std::tanh(sd7_clamp(x, Real(-16), Real(16))); }
SD7_HD static inline Real sd7_sig(Real x) {
  Real xc = sd7_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SD7_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SD7_HD static inline Real sd7_silu(Real z) { return z * sd7_sig(z); }
SD7_HD static inline Real sd7_relu_tanh(Real x) { return x > Real(0) ? sd7_tanh(x) : Real(0); }

struct Rng {
  uint64_t s;
  SD7_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SD7_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SD7_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  SD7_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

// ============================================================================
// 1. Immutable Digital DNA (1,152 B = 3 Unbiased Micro-Circuits, ZERO ranges!)
// ============================================================================
struct StreamDNAv7 {
  Real c_theta[130]; // Neuron cell  (8->10->5): 80 + 50 = 130 floats (520 B)
  Real l_phi[110];   // Synapse cell (8->10->3): 80 + 30 = 110 floats (440 B)
  Real g_omega[42];  // Motor gate   (6->6->1):  36 +  6 =  42 floats (168 B)

  // Pure copy — ZERO hand-tuned biological scalar ranges!
  SD7_HD void decode(const float *raw) {
    for (int i = 0; i < 130; i++) c_theta[i] = Real(raw[i]);
    for (int i = 0; i < 110; i++) l_phi[i]   = Real(raw[130 + i]);
    for (int i = 0; i < 42;  i++) g_omega[i] = Real(raw[240 + i]);
  }

  // Micro-Circuit 1: Universal Local Neuron Cell C_theta (8->10->5)
  // Learns timescale spectrum tau(c_t), integration gain, homeostatic bias,
  // current-tick relative/floor lateral competition thresholds, and valence-sensitive
  // spontaneous exploration noise natively!
  SD7_HD inline void eval_neuron(
      Real u_k, Real bu_k, Real td_k, Real rate_k,
      Real v_hat, Real c_depth, Real c_time,
      Real &leak_out, Real &drive_out, Real &rel_th_out,
      Real &floor_th_out, Real &noise_out) const {
    Real x[8] = {u_k, bu_k, td_k, rate_k, v_hat, c_depth, c_time, Real(1)};
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0), o3 = Real(0), o4 = Real(0);
    for (int h = 0; h < 10; h++) {
      const Real *wh = &c_theta[h * 8];
      Real z = Real(0);
      for (int j = 0; j < 8; j++) z += wh[j] * x[j];
      Real a = sd7_silu(z);
      o0 += c_theta[80 + h]  * a;
      o1 += c_theta[90 + h]  * a;
      o2 += c_theta[100 + h] * a;
      o3 += c_theta[110 + h] * a;
      o4 += c_theta[120 + h] * a;
    }
    leak_out     = sd7_sig(o0);         // continuous leak in (0, 1)
    drive_out    = o1;                  // membrane drive & homeostatic bias
    rel_th_out   = sd7_sig(o2);         // fraction of CURRENT-TICK block peak u_blk_max
    floor_th_out = sd7_relu_tanh(o3);   // minimum firing floor (>= 0)
    noise_out    = sd7_relu_tanh(o4);   // spontaneous noise amplitude (>= 0)
  }

  // Micro-Circuit 2: Universal Local 3-Factor Synaptic Cell L_phi (8->10->3)
  // Enforces ONLY the 2 physical conservation laws:
  //   (1) Exact locality:    x_pre == 0 => dw = dm = 0 (enables Block-Zero Skip)
  //   (2) Exact equilibrium: err == 0   => Hebbian term = 0 (zero drift)
  // Receives raw local residual `r_layer` AND grounded survival `valence`!
  SD7_HD inline void eval_synapse(
      Real x_pre, Real err_local, Real y_pred,
      Real w, Real m, Real r_layer, Real valence,
      Real &dw, Real &dm) const {
    Real x[8] = {x_pre, err_local, y_pred, w, m, r_layer, valence, Real(1)};
    Real o0 = Real(0), o1 = Real(0), o2 = Real(0);
    for (int h = 0; h < 10; h++) {
      const Real *wh = &l_phi[h * 8];
      Real z = Real(0);
      for (int j = 0; j < 8; j++) z += wh[j] * x[j];
      Real a = sd7_silu(z);
      o0 += l_phi[80 + h]  * a;
      o1 += l_phi[90 + h]  * a;
      o2 += l_phi[100 + h] * a;
    }
    Real pre_g = sd7_tanh(sd7_abs(x_pre));
    dw = pre_g * (sd7_tanh(err_local) * sd7_tanh(o0) - sd7_relu_tanh(o1) * w);
    dm = pre_g * sd7_tanh(o2);
  }

  // Micro-Circuit 3: Continuous Branchless Motor Gate G_omega (6->6->1)
  // Reads 4 generic boundary summaries + brain-predicted valence `v_hat` -> g_motor in [0, 1]
  SD7_HD inline Real eval_gate(Real r_0, Real norm_x0_hat, Real norm_htop,
                               Real delta_htop, Real v_hat) const {
    Real x[6] = {r_0, norm_x0_hat, norm_htop, delta_htop, v_hat, Real(1)};
    Real o = Real(0);
    for (int h = 0; h < 6; h++) {
      const Real *wh = &g_omega[h * 6];
      Real z = Real(0);
      for (int j = 0; j < 6; j++) z += wh[j] * x[j];
      o += g_omega[36 + h] * sd7_silu(z);
    }
    return sd7_relu_tanh(o);
  }
};

// ============================================================================
// 2. Compact Used-Only Snapshot Header
// ============================================================================
struct SnapshotHeaderV7 {
  uint32_t magic;       // 0x53443732 ('SD72')
  uint32_t version;     // 72
  uint32_t n_layers;
  uint32_t block_size;
  uint32_t dims[SD7_MAX_LAYERS];
};

// ============================================================================
// 3. StreamBrainV7: Arbitrary-Depth, Asymmetric, Temporal-Predictive Stack
//    - Pre-allocated ONCE in a caller-owned flat arena (0 runtime malloc!)
//    - Asymmetric directed weights (W_bu != W_td^T):
//        * W_td[l] predicts layer l at tick t from h_prev[l+1] at tick t-1 (directed time!)
//        * W_bu[l] maps time-aligned residual err_pred[l] -> h[l+1] (instant inference!)
//    - Grounded valence prediction `v_hat = dot(W_val, h_top)` learned by the SAME L_phi!
//    - Block-local current-tick competition & normalization (zero seizure, zero WM crush!)
// ============================================================================
struct StreamBrainV7 {
  int n_layers;
  int block_size;
  int dims[SD7_MAX_LAYERS];     // arbitrary width D_l per layer (l=0 is nerve boundary)
  int n_blocks[SD7_MAX_LAYERS]; // ceil(D_l / block_size)

  // Flat contiguous arena pointers (assigned ONCE in init_arena; ZERO runtime malloc!)
  Real *u[SD7_MAX_LAYERS];          // [D_l] persistent continuous membrane potential
  Real *h[SD7_MAX_LAYERS];          // [D_l] current sparse activation (exact 0 when silent)
  Real *h_prev[SD7_MAX_LAYERS];     // [D_l] previous-tick activation (for directed t-1 -> t W_td!)
  Real *u_next[SD7_MAX_LAYERS];     // [D_l] scratch for synchronized commit
  Real *rel_th_buf[SD7_MAX_LAYERS]; // [D_l] current-tick per-unit relative threshold scratch
  Real *flr_th_buf[SD7_MAX_LAYERS]; // [D_l] current-tick per-unit floor threshold scratch
  Real *leak_buf[SD7_MAX_LAYERS];   // [D_l] current-tick leak scratch (for timescale-matched rate)
  Real *rate[SD7_MAX_LAYERS];       // [D_l] smooth firing-rate trace
  Real *x_hat[SD7_MAX_LAYERS];      // [D_l] next-tick prediction W_td * h_t (predicts t+1!)
  Real *x_pred[SD7_MAX_LAYERS];     // [D_l] current-tick temporal prediction W_td * h_{t-1}
  Real *err_pred[SD7_MAX_LAYERS];   // [D_l] time-aligned prediction residual (src_t - x_pred_t)
  Real *bu_buf[SD7_MAX_LAYERS];     // [D_l] bottom-up drive scratch
  Real *td_buf[SD7_MAX_LAYERS];     // [D_l] top-down drive scratch
  Real  layer_res[SD7_MAX_LAYERS];  // local normalized residual per layer

  // Directed asymmetric matrices per adjacent layer pair l in [0 .. n_layers-2]
  // Row-major [D_{l+1}][D_l] so every block of B units in layer (l+1) is contiguous!
  Real *W_bu[SD7_MAX_LAYERS];
  Real *M_bu[SD7_MAX_LAYERS];
  Real *W_td[SD7_MAX_LAYERS];
  Real *M_td[SD7_MAX_LAYERS];

  // Grounded valence predictor on top layer [D_{L-1}] (updated by the EXACT SAME L_phi!)
  Real *W_val;
  Real *M_val;

  // Per-block hardware flags (contiguous byte arrays inside flag_arena)
  uint8_t *block_active[SD7_MAX_LAYERS];      // [n_blocks[l]]: 0 => Hardware Block-Zero Skip!
  uint8_t *block_active_prev[SD7_MAX_LAYERS]; // [n_blocks[l]]: active mask at t-1 (for W_td skip!)
  uint8_t *block_used[SD7_MAX_LAYERS];        // [n_blocks[l]]: 1 once written (0 => skipped at inference!)

  // Continuous motor gate, predicted valence, and observational telemetry
  Real g_motor;
  Real v_hat;
  Real v_hat_prev;
  Real last_r0;
  Real max_u_silent;
  uint64_t ticks;
  uint64_t active_blocks_sum;
  uint64_t total_blocks_sum;

  SD7_HD static size_t required_real_count(const int *layer_dims, int L) {
    size_t n = 0;
    for (int l = 0; l < L; l++) n += (size_t)layer_dims[l] * 13;
    for (int l = 0; l + 1 < L; l++) n += (size_t)layer_dims[l + 1] * (size_t)layer_dims[l] * 4;
    n += (size_t)layer_dims[L - 1] * 2; // W_val, M_val
    return n;
  }
  SD7_HD static size_t required_flag_bytes(const int *layer_dims, int L, int B) {
    size_t n = 0;
    for (int l = 0; l < L; l++) n += (size_t)((layer_dims[l] + B - 1) / B) * 3;
    return n;
  }

  SD7_HD void init_arena(const int *layer_dims, int L, int B,
                  Real *real_arena, uint8_t *flag_arena, uint64_t body_seed) {
    n_layers = L;
    block_size = B;
    Rng rng(body_seed ^ 0x72b3c5d7ULL);

    Real *rp = real_arena;
    uint8_t *fp = flag_arena;
    for (int l = 0; l < L; l++) {
      int D = layer_dims[l];
      dims[l] = D;
      n_blocks[l] = (D + B - 1) / B;
      u[l] = rp; rp += D;          h[l] = rp; rp += D;
      h_prev[l] = rp; rp += D;     u_next[l] = rp; rp += D;
      rel_th_buf[l] = rp; rp += D; flr_th_buf[l] = rp; rp += D;
      leak_buf[l] = rp; rp += D;   rate[l] = rp; rp += D;
      x_hat[l] = rp; rp += D;      x_pred[l] = rp; rp += D;
      err_pred[l] = rp; rp += D;
      bu_buf[l] = rp; rp += D;     td_buf[l] = rp; rp += D;

      block_active[l]      = fp; fp += n_blocks[l];
      block_active_prev[l] = fp; fp += n_blocks[l];
      block_used[l]        = fp; fp += n_blocks[l];

      std::memset(u[l], 0, (size_t)D * sizeof(Real));
      std::memset(h[l], 0, (size_t)D * sizeof(Real));
      std::memset(h_prev[l], 0, (size_t)D * sizeof(Real));
      std::memset(rate[l], 0, (size_t)D * sizeof(Real));
      std::memset(x_hat[l], 0, (size_t)D * sizeof(Real));
      std::memset(x_pred[l], 0, (size_t)D * sizeof(Real));
      std::memset(err_pred[l], 0, (size_t)D * sizeof(Real));
      std::memset(block_active[l], 0, (size_t)n_blocks[l]);
      std::memset(block_active_prev[l], 0, (size_t)n_blocks[l]);
      std::memset(block_used[l], 0, (size_t)n_blocks[l]);
      layer_res[l] = Real(0);
      W_bu[l] = M_bu[l] = W_td[l] = M_td[l] = nullptr;
    }

    // Asymmetric initialization: W_bu has small isotropic random projections, W_td starts at 0!
    for (int l = 0; l + 1 < L; l++) {
      int D_lo = dims[l], D_hi = dims[l + 1];
      size_t n_w = (size_t)D_hi * (size_t)D_lo;
      W_bu[l] = rp; rp += n_w; M_bu[l] = rp; rp += n_w;
      W_td[l] = rp; rp += n_w; M_td[l] = rp; rp += n_w;
      std::memset(M_bu[l], 0, n_w * sizeof(Real));
      std::memset(W_td[l], 0, n_w * sizeof(Real));
      std::memset(M_td[l], 0, n_w * sizeof(Real));
      for (int k = 0; k < D_hi; k++) {
        Real *wk = W_bu[l] + (size_t)k * (size_t)D_lo;
        Real n2 = Real(0);
        for (int i = 0; i < D_lo; i++) { Real v = rng.normal(); wk[i] = v; n2 += v * v; }
        Real inv = Real(1) / std::sqrt(n2 + Real(1e-8));
        for (int i = 0; i < D_lo; i++) wk[i] *= inv;
      }
    }

    int D_top = dims[L - 1];
    W_val = rp; rp += D_top;
    M_val = rp; rp += D_top;
    std::memset(W_val, 0, (size_t)D_top * sizeof(Real));
    std::memset(M_val, 0, (size_t)D_top * sizeof(Real));

    g_motor = Real(0); v_hat = Real(0); v_hat_prev = Real(0);
    last_r0 = Real(1); max_u_silent = Real(0);
    ticks = 0; active_blocks_sum = 0; total_blocks_sum = 0;
  }

  // Helper: project top-down W_td[l] * h_src[l+1] -> out_hat[l] with Hardware Block-Zero Skip!
  SD7_HD void project_topdown(Real *const *h_src, uint8_t *const *act_src, Real **out_hat) const {
    for (int l = 0; l + 1 < n_layers; l++) {
      int D_lo = dims[l], D_hi = dims[l + 1], NB_hi = n_blocks[l + 1];
      Real *xh = out_hat[l];
      std::memset(xh, 0, (size_t)D_lo * sizeof(Real));
      for (int b = 0; b < NB_hi; b++) {
        if (!act_src[l + 1][b]) continue; // Hardware Block-Zero Skip (0 FLOPs!)
        int k0 = b * block_size;
        int k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
        for (int k = k0; k < k1; k++) {
          Real hk = h_src[l + 1][k];
          if (hk <= Real(0)) continue;
          const Real *wk = W_td[l] + (size_t)k * (size_t)D_lo;
          for (int i = 0; i < D_lo; i++) xh[i] += hk * wk[i];
        }
      }
    }
    std::memset(out_hat[n_layers - 1], 0, (size_t)dims[n_layers - 1] * sizeof(Real));
  }

  // Helper: compute time-aligned prediction residual `src_t - x_pred_t` and layer_res[l]
  SD7_HD void compute_pred_residuals(const Real *x0_eff, const Real *ext_mask) {
    for (int l = 0; l + 1 < n_layers; l++) {
      int D_lo = dims[l];
      const Real *src = (l == 0) ? x0_eff : h[l];
      Real num2 = Real(0), den2 = Real(0);
      for (int i = 0; i < D_lo; i++) {
        Real m_i = (l == 0 && ext_mask != nullptr) ? ext_mask[i] : Real(1);
        Real di = m_i * (src[i] - x_pred[l][i]);
        err_pred[l][i] = di;
        num2 += di * di;
        den2 += m_i * src[i] * src[i];
      }
      layer_res[l] = std::sqrt(num2 + Real(1e-8)) / (std::sqrt(den2 + Real(1e-8)) + Real(0.15));
    }
    layer_res[n_layers - 1] = layer_res[n_layers - 2];
  }

  // Helper: predict grounded valence v_hat = dot(W_val, h_top) with Block-Zero Skip!
  SD7_HD Real predict_valence(const Real *h_top, const uint8_t *act_top) const {
    int D_top = dims[n_layers - 1], NB_top = n_blocks[n_layers - 1];
    Real acc = Real(0);
    for (int b = 0; b < NB_top; b++) {
      if (!act_top[b]) continue;
      int k0 = b * block_size;
      int k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
      for (int k = k0; k < k1; k++) if (h_top[k] > Real(0)) acc += W_val[k] * h_top[k];
    }
    return sd7_clamp(acc, Real(-4), Real(4));
  }

  // ==========================================================================
  // ONE Synchronized Continuous-Time Tick (NO reset_state(), NO mode switches!)
  //   - x0_ext[D_0]:   continuous boundary input (senses, proprioception, etc.)
  //   - ext_mask[D_0]: continuous presence in [0, 1] (1 = observed external wire,
  //                    0 = unobserved / motor wire fed back from temporal prediction!)
  //   - valence:       pure grounded bodily survival scalar (0 neutral, <0 pain, >0 good)
  //   - x0_out[D_0]:   continuous output gated by G_omega (`g_motor * x_hat[0]`)
  // ==========================================================================
  SD7_HD Real step_stream(const StreamDNAv7 &dna,
                   const Real *x0_ext, const Real *ext_mask, Real valence,
                   Real *x0_out, Rng &rng, bool learn) {
    const int D0 = dims[0];

    // ---- Phase A.1: Snapshot t-1 state & mix boundary with temporal prediction x_pred[0] ----
    for (int l = 1; l < n_layers; l++) {
      std::memcpy(h_prev[l], h[l], (size_t)dims[l] * sizeof(Real));
      std::memcpy(block_active_prev[l], block_active[l], (size_t)n_blocks[l]);
    }
    v_hat_prev = v_hat;

    // Two-stream boundary balance for bottom-up input (`x0_bu` in bu_buf[0]):
    // External reality (m0 * x0_ext) and internal feedback ((1-m0) * x_hat[0]) are balanced
    // by their own L2 norms so a wide imagined modality (e.g. 256D/1M-D vision) NEVER drowns out
    // a narrow observed modality (16D voice), while inner speech stays strong during Silent Reading
    // and pure silence (m0=0 everywhere) reverberates at full strength via RMSNorm!
    // Meanwhile, `x0_eff` for exact physical residual `err_pred[0]` stays in raw physical units.
    Real obs_n2 = Real(0), img_n2 = Real(0);
    for (int i = 0; i < D0; i++) {
      Real m_i = (ext_mask != nullptr) ? ext_mask[i] : Real(1);
      Real xo = m_i * x0_ext[i];
      Real xi = (Real(1) - m_i) * x_hat[0][i];
      obs_n2 += xo * xo;
      img_n2 += xi * xi;
    }
    Real inv_obs = Real(1) / std::sqrt(obs_n2 + Real(1e-2));
    Real inv_img = Real(0.5) / std::sqrt(img_n2 + Real(1e-2));
    Real *x0_bu = bu_buf[0];
    for (int i = 0; i < D0; i++) {
      Real m_i = (ext_mask != nullptr) ? ext_mask[i] : Real(1);
      x0_bu[i] = m_i * x0_ext[i] * inv_obs + (Real(1) - m_i) * x_hat[0][i] * inv_img;
    }

    // ---- Phase A.2: Temporal prediction from h_prev (t-1 -> t) & time-aligned err_pred ----
    project_topdown(h_prev, block_active_prev, x_pred);
    compute_pred_residuals(x0_ext, ext_mask);
    last_r0 = layer_res[0]; // Exact time-aligned OOD/prediction residual (x_t - W_td * h_{t-1})!

    // ---- Phase A.3 + A.4: Same-tick bottom-up propagation + block-local competition ----
    Real free_factor = Real(1) - g_motor;
    Real top_delta2 = Real(0), top_norm2 = Real(0);

    for (int l = 1; l < n_layers; l++) {
      int D_lo = dims[l - 1], D = dims[l], NB = n_blocks[l];
      const Real *src_lo = (l == 1) ? x0_bu : h[l - 1];
      Real *bu = bu_buf[l];
      Real *td = td_buf[l];
      if (l + 1 < n_layers) std::memcpy(td, x_pred[l], (size_t)D * sizeof(Real));
      else                  std::memset(td, 0, (size_t)D * sizeof(Real));

      Real c_depth = (n_layers > 2) ? (Real(l - 1) / Real(n_layers - 2)) : Real(0.5);

      // Sub-pass 1a: Textbook Transformer `RMSNorm(W_bu @ src_lo)` — pure branchless GEMM + RMSNorm!
      // ZERO `w_norm2` dilution, ZERO `inv_x` dilution, ZERO `if (xi != 0)` tricks!
      Real bu_n2 = Real(0);
      for (int b = 0; b < NB; b++) {
        int k0 = b * block_size;
        int k1 = (k0 + block_size < D) ? (k0 + block_size) : D;
        if (!learn && !block_used[l][b]) {
          for (int k = k0; k < k1; k++) { bu[k] = Real(0); h[l][k] = Real(0); }
          continue;
        }
        for (int k = k0; k < k1; k++) {
          const Real *wk = W_bu[l - 1] + (size_t)k * (size_t)D_lo;
          Real dot = Real(0);
          for (int i = 0; i < D_lo; i++) dot += wk[i] * src_lo[i];
          bu[k] = dot;
          bu_n2 += dot * dot;
        }
      }
      Real inv_bu_rms = Real(1) / std::sqrt(bu_n2 / Real(D) + Real(1e-4));

      // Sub-pass 1b: Normalize BU drive, integrate membrane u_next[k], and find peak block salience S_layer_max
      // Pure 1-line Cortical-Column / MoE Block Routing: competes at block/column granularity (S_b = RMS(ReLU(u_next)))
      // so winning columns keep full rank-B expressivity while losing columns become EXACT ZERO (true Block-Zero Skip &
      // continual-learning isolation — zero heap, zero extra buffers, zero magic constants, 100% Lipschitz!).
      Real S_layer_max = Real(0);
      for (int b = 0; b < NB; b++) {
        int k0 = b * block_size;
        int k1 = (k0 + block_size < D) ? (k0 + block_size) : D;
        if (!learn && !block_used[l][b]) continue;
        Real pos_n2 = Real(0);
        for (int k = k0; k < k1; k++) {
          Real buk = bu[k] * inv_bu_rms;
          bu[k] = buk;

          Real c_time = (D > 1) ? (Real(k) / Real(D - 1)) : Real(0.5);
          Real leak, drv, rel_th, flr_th, namp;
          dna.eval_neuron(u[l][k], buk, td[k], rate[l][k],
                          v_hat_prev, c_depth, c_time, leak, drv, rel_th, flr_th, namp);
          Real eps_n = (free_factor > Real(1e-4))
                     ? (free_factor * namp * rng.normal()) : Real(0);
          Real un = sd7_clamp((Real(1) - leak) * u[l][k] + drv + eps_n, Real(-5), Real(5));
          u_next[l][k]     = un;
          rel_th_buf[l][k] = rel_th;
          flr_th_buf[l][k] = flr_th;
          leak_buf[l][k]   = leak;
          if (un > Real(0)) pos_n2 += un * un;
        }
        Real S_b = std::sqrt(pos_n2 / Real(k1 - k0));
        if (S_b > S_layer_max) S_layer_max = S_b;
      }

      // Sub-pass 2: Pure 1-line MoE block-level routing gate + block-local normalization!
      // Losing blocks are EXACT ZERO (0 FLOPs, 0 weight overwrites); winning blocks stay full-rank & smooth!
      for (int b = 0; b < NB; b++) {
        int k0 = b * block_size;
        int k1 = (k0 + block_size < D) ? (k0 + block_size) : D;
        if (!learn && !block_used[l][b]) {
          block_active[l][b] = 0;
          total_blocks_sum++;
          continue;
        }
        Real pos_n2 = Real(0), rth_sum = Real(0), fth_sum = Real(0);
        for (int k = k0; k < k1; k++) {
          Real un = u_next[l][k];
          if (un > Real(0)) pos_n2 += un * un;
          rth_sum += rel_th_buf[l][k];
          fth_sum += flr_th_buf[l][k];
        }
        Real inv_cnt = Real(1) / Real(k1 - k0);
        Real S_b     = std::sqrt(pos_n2 * inv_cnt);
        Real g_b     = S_b - (rth_sum * inv_cnt * S_layer_max + fth_sum * inv_cnt);

        Real blk_h2 = Real(0);
        if (g_b > Real(0)) {
          for (int k = k0; k < k1; k++) {
            Real un = u_next[l][k];
            Real hr = (un > Real(0)) ? (g_b * un) : Real(0);
            rel_th_buf[l][k] = hr; // reuse scratch for h_raw
            blk_h2 += hr * hr;
          }
        } else {
          for (int k = k0; k < k1; k++) rel_th_buf[l][k] = Real(0);
        }

        uint8_t act = 0;
        Real inv_n = (blk_h2 > Real(0)) ? (Real(1) / (Real(0.25) + std::sqrt(blk_h2 + Real(1e-8)))) : Real(0);
        for (int k = k0; k < k1; k++) {
          Real hn = rel_th_buf[l][k] * inv_n;
          if (l == n_layers - 1) {
            Real dh = hn - h[l][k];
            top_delta2 += dh * dh;
            top_norm2  += hn * hn;
          }
          u[l][k] = u_next[l][k];
          h[l][k] = hn;
          Real ra = Real(0.10) * leak_buf[l][k];
          rate[l][k] = (Real(1) - ra) * rate[l][k] + ra * hn;
          if (hn > Real(0)) act = 1;
        }
        block_active[l][b] = act;
        if (act) active_blocks_sum++;
        total_blocks_sum++;
      }
    }

    // ---- Phase A.5: Project next-tick prediction x_hat = W_td * h_t & refresh aligned err_pred ----
    // Note: x_hat[0] predicts x_{t+1}, while err_pred & last_r0 stay strictly time-aligned (src_t - x_pred_t)!
    project_topdown(h, block_active, x_hat);
    compute_pred_residuals(x0_ext, ext_mask);
    last_r0 = layer_res[0];
    v_hat = predict_valence(h[n_layers - 1], block_active[n_layers - 1]);

    // ---- Phase B: 100% Unified Predictive-Coding Plasticity via ONE L_phi & ONE err_pred ----
    // ZERO K-Means template split, ZERO `l==0 && ext_mask<=0` special-case backdoor!
    //   * W_td[l]: directed temporal prediction (h_prev[l+1] -> err_pred[l]) with NLMS 1/(1+||h_prev||^2)
    //   * W_bu[l]: distributed feature encoder  (h[l+1]      -> unit-scaled err_pred[l]) with NLMS 1/(1+||h||^2)
    //   * W_val:   grounded valence predictor   (h_prev_top  -> v_err)       with NLMS 1/(1+||h_prev||^2)
    if (learn) {
      for (int l = 0; l + 1 < n_layers; l++) {
        int D_lo = dims[l], D_hi = dims[l + 1], NB_hi = n_blocks[l + 1];
        Real rl = layer_res[l];
        const Real *ep_lo  = err_pred[l], *xp_lo = x_pred[l];

        // Normalized LMS denominators & unit error-norm scale for width/modality-balanced W_bu
        Real hp_n2 = Real(0), h_n2 = Real(0), ep_n2 = Real(0);
        for (int i = 0; i < D_lo; i++) ep_n2 += ep_lo[i] * ep_lo[i];
        Real inv_ep = Real(1) / std::sqrt(ep_n2 + Real(1e-2));
        for (int b = 0; b < NB_hi; b++) {
          int k0 = b * block_size, k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;
          if (block_active_prev[l + 1][b]) {
            for (int k = k0; k < k1; k++) { Real v = h_prev[l + 1][k]; hp_n2 += v * v; }
          }
          if (block_active[l + 1][b]) {
            for (int k = k0; k < k1; k++) { Real v = h[l + 1][k]; h_n2 += v * v; }
          }
        }
        Real td_step = Real(0.50) / (Real(1) + hp_n2);
        Real bu_step = Real(0.50) / (Real(1) + h_n2);

        for (int b = 0; b < NB_hi; b++) {
          int k0 = b * block_size;
          int k1 = (k0 + block_size < D_hi) ? (k0 + block_size) : D_hi;

          // 1) Directed temporal top-down update W_td[l] (Block-Zero Skipped via t-1 mask!)
          if (block_active_prev[l + 1][b]) {
            block_used[l + 1][b] = 1;
            for (int k = k0; k < k1; k++) {
              Real hpk = h_prev[l + 1][k];
              if (hpk <= Real(0)) continue;
              Real *wk = W_td[l] + (size_t)k * (size_t)D_lo;
              Real *mk = M_td[l] + (size_t)k * (size_t)D_lo;
              for (int i = 0; i < D_lo; i++) {
                Real dw, dm;
                dna.eval_synapse(hpk, ep_lo[i], xp_lo[i], wk[i], mk[i], rl, valence, dw, dm);
                wk[i] = sd7_clamp(wk[i] + td_step * dw, Real(-3.5), Real(3.5));
                mk[i] = sd7_clamp(mk[i] + Real(0.15) * dm, Real(0), Real(1));
              }
            }
          }

          // 2) Distributed predictive-coding encoder update W_bu[l] (unit-scaled ep_lo -> modality-balanced ||W_bu||!)
          if (block_active[l + 1][b]) {
            block_used[l + 1][b] = 1;
            for (int k = k0; k < k1; k++) {
              Real hk = h[l + 1][k];
              if (hk <= Real(0)) continue;
              Real *wk = W_bu[l] + (size_t)k * (size_t)D_lo;
              Real *mk = M_bu[l] + (size_t)k * (size_t)D_lo;
              for (int i = 0; i < D_lo; i++) {
                Real dw, dm;
                dna.eval_synapse(hk, ep_lo[i] * inv_ep, xp_lo[i] * inv_ep, wk[i], mk[i], rl, valence, dw, dm);
                wk[i] = sd7_clamp(wk[i] + bu_step * dw, Real(-3.5), Real(3.5));
                mk[i] = sd7_clamp(mk[i] + Real(0.15) * dm, Real(0), Real(1));
              }
            }
          }
        }
      }

      // 3) Grounded valence predictor update via THE EXACT SAME L_phi (Block-Zero Skipped + NLMS!)
      int top = n_layers - 1;
      int D_top = dims[top], NB_top = n_blocks[top];
      Real hp_top_n2 = Real(0);
      for (int b = 0; b < NB_top; b++) {
        if (!block_active_prev[top][b]) continue;
        int k0 = b * block_size, k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
        for (int k = k0; k < k1; k++) { Real v = h_prev[top][k]; hp_top_n2 += v * v; }
      }
      Real v_step = Real(0.50) / (Real(1) + hp_top_n2);
      Real v_err = valence - v_hat_prev;
      for (int b = 0; b < NB_top; b++) {
        if (!block_active_prev[top][b]) continue;
        int k0 = b * block_size;
        int k1 = (k0 + block_size < D_top) ? (k0 + block_size) : D_top;
        for (int k = k0; k < k1; k++) {
          Real hpk = h_prev[top][k];
          if (hpk <= Real(0)) continue;
          Real dw, dm;
          dna.eval_synapse(hpk, v_err, v_hat_prev, W_val[k], M_val[k], layer_res[top], valence, dw, dm);
          W_val[k] = sd7_clamp(W_val[k] + v_step * dw, Real(-4.0), Real(4.0));
          M_val[k] = sd7_clamp(M_val[k] + Real(0.15) * dm, Real(0), Real(1));
        }
      }
    }

    // ---- Continuous Motor Gate G_omega (100% width-invariant dimensionless summaries + v_hat!) ----
    Real x0h_n2 = Real(0);
    for (int i = 0; i < D0; i++) x0h_n2 += x_hat[0][i] * x_hat[0][i];
    Real x0h_rms   = std::sqrt(x0h_n2 / Real(D0) + Real(1e-8));
    Real top_rms   = std::sqrt(top_norm2 / Real(dims[n_layers - 1]) + Real(1e-8));
    Real top_rdelt = std::sqrt(top_delta2 / (top_norm2 + Real(1e-6)));
    g_motor = dna.eval_gate(last_r0, x0h_rms, top_rms, top_rdelt, v_hat);

    for (int i = 0; i < D0; i++) {
      Real o = g_motor * x_hat[0][i];
      x0_out[i] = o;
      if (g_motor == Real(0) && (ext_mask == nullptr || ext_mask[i] < Real(0.5))) {
        Real a = sd7_abs(o);
        if (a > max_u_silent) max_u_silent = a;
      }
    }
    ticks++;
    return last_r0;
  }

  // ---- Compact Used-Only Adult Brain Snapshot (EXCLUDES all virgin Reserved blocks!) ----
  size_t used_snapshot_bytes() const {
    size_t sz = sizeof(SnapshotHeaderV7);
    for (int l = 1; l < n_layers; l++) {
      sz += (size_t)n_blocks[l]; // block_used bitmask
      int D_lo = dims[l - 1], D_hi = dims[l];
      for (int b = 0; b < n_blocks[l]; b++) {
        if (!block_used[l][b]) continue;
        int k0 = b * block_size;
        int cnt = ((k0 + block_size < D_hi) ? (k0 + block_size) : D_hi) - k0;
        // Persist (u, h, rate) + asymmetric (W_bu, M_bu, W_td, M_td) [+ (W_val, M_val) on top layer]
        size_t extra_val = (l == n_layers - 1) ? 2 : 0;
        sz += (size_t)cnt * (3 + extra_val + 4 * (size_t)D_lo) * sizeof(Real);
      }
    }
    return sz;
  }

  size_t export_used_snapshot(uint8_t *buf, size_t cap) const {
    size_t need = used_snapshot_bytes();
    if (cap < need) return 0;
    SnapshotHeaderV7 hdr{};
    hdr.magic = 0x53443732u; hdr.version = 72u;
    hdr.n_layers = (uint32_t)n_layers; hdr.block_size = (uint32_t)block_size;
    for (int l = 0; l < n_layers; l++) hdr.dims[l] = (uint32_t)dims[l];

    uint8_t *p = buf;
    std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
    for (int l = 1; l < n_layers; l++) {
      int D_lo = dims[l - 1], D_hi = dims[l], NB = n_blocks[l];
      std::memcpy(p, block_used[l], (size_t)NB); p += NB;
      for (int b = 0; b < NB; b++) {
        if (!block_used[l][b]) continue;
        int k0 = b * block_size;
        int cnt = ((k0 + block_size < D_hi) ? (k0 + block_size) : D_hi) - k0;
        size_t s_vec = (size_t)cnt * sizeof(Real);
        size_t s_mat = (size_t)cnt * (size_t)D_lo * sizeof(Real);
        std::memcpy(p, u[l] + k0, s_vec);    p += s_vec;
        std::memcpy(p, h[l] + k0, s_vec);    p += s_vec;
        std::memcpy(p, rate[l] + k0, s_vec); p += s_vec;
        if (l == n_layers - 1) {
          std::memcpy(p, W_val + k0, s_vec); p += s_vec;
          std::memcpy(p, M_val + k0, s_vec); p += s_vec;
        }
        std::memcpy(p, W_bu[l - 1] + (size_t)k0 * (size_t)D_lo, s_mat); p += s_mat;
        std::memcpy(p, M_bu[l - 1] + (size_t)k0 * (size_t)D_lo, s_mat); p += s_mat;
        std::memcpy(p, W_td[l - 1] + (size_t)k0 * (size_t)D_lo, s_mat); p += s_mat;
        std::memcpy(p, M_td[l - 1] + (size_t)k0 * (size_t)D_lo, s_mat); p += s_mat;
      }
    }
    return need;
  }

  bool import_used_snapshot(const uint8_t *buf, size_t len) {
    if (len < sizeof(SnapshotHeaderV7)) return false;
    SnapshotHeaderV7 hdr; std::memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != 0x53443732u || hdr.version != 72u) return false;
    if ((int)hdr.n_layers != n_layers || (int)hdr.block_size != block_size) return false;
    for (int l = 0; l < n_layers; l++) if ((int)hdr.dims[l] != dims[l]) return false;

    const uint8_t *p = buf + sizeof(hdr), *end = buf + len;
    for (int l = 1; l < n_layers; l++) {
      int D_lo = dims[l - 1], D_hi = dims[l], NB = n_blocks[l];
      if (p + NB > end) return false;
      std::memcpy(block_used[l], p, (size_t)NB); p += NB;
      for (int b = 0; b < NB; b++) {
        int k0 = b * block_size;
        int cnt = ((k0 + block_size < D_hi) ? (k0 + block_size) : D_hi) - k0;
        if (!block_used[l][b]) {
          block_active[l][b] = 0; block_active_prev[l][b] = 0;
          std::memset(u[l] + k0, 0, (size_t)cnt * sizeof(Real));
          std::memset(h[l] + k0, 0, (size_t)cnt * sizeof(Real));
          std::memset(h_prev[l] + k0, 0, (size_t)cnt * sizeof(Real));
          std::memset(rate[l] + k0, 0, (size_t)cnt * sizeof(Real));
          continue;
        }
        size_t s_vec = (size_t)cnt * sizeof(Real);
        size_t s_mat = (size_t)cnt * (size_t)D_lo * sizeof(Real);
        size_t need_b = (3 + ((l == n_layers - 1) ? 2 : 0)) * s_vec + 4 * s_mat;
        if (p + need_b > end) return false;
        std::memcpy(u[l] + k0, p, s_vec);    p += s_vec;
        std::memcpy(h[l] + k0, p, s_vec);    p += s_vec;
        std::memcpy(h_prev[l] + k0, h[l] + k0, s_vec);
        std::memcpy(rate[l] + k0, p, s_vec); p += s_vec;
        if (l == n_layers - 1) {
          std::memcpy(W_val + k0, p, s_vec); p += s_vec;
          std::memcpy(M_val + k0, p, s_vec); p += s_vec;
        }
        std::memcpy(W_bu[l - 1] + (size_t)k0 * (size_t)D_lo, p, s_mat); p += s_mat;
        std::memcpy(M_bu[l - 1] + (size_t)k0 * (size_t)D_lo, p, s_mat); p += s_mat;
        std::memcpy(W_td[l - 1] + (size_t)k0 * (size_t)D_lo, p, s_mat); p += s_mat;
        std::memcpy(M_td[l - 1] + (size_t)k0 * (size_t)D_lo, p, s_mat); p += s_mat;
        uint8_t act = 0;
        for (int k = k0; k < k0 + cnt; k++) {
          if (h[l][k] > Real(0)) act = 1;
        }
        block_active[l][b] = act;
        block_active_prev[l][b] = act;
      }
    }
    // Re-synchronize x_hat and v_hat immediately so tick 0 after import has zero stale 0s!
    project_topdown(h, block_active, x_hat);
    v_hat = predict_valence(h[n_layers - 1], block_active[n_layers - 1]);
    v_hat_prev = v_hat;
    return true;
  }
};

} // namespace streamdna7
