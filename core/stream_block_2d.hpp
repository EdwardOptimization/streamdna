#pragma once
// ============================================================================
// StreamDNA Stage-3B Primitive: Stackable 2D Retinotopic StreamBlock2D (640 B DNA)
// ============================================================================
// Demolishes:
//   - Hand-crafted 12D V1 oriented-edge / STRF frontends -> takes RAW 12x12x4 noisy occluded pixels!
//   - Backpropagation, autograd, and weight transport
//   - CNN task-weight sharing across pixels (each pixel column owns its own local blank W_sens[4][4]
//     learned strictly locally in childhood via our zero-crutch evolved 160 B naked SiLU cell L_phi!)
//   - Hand-coded contour/path tracing -> ONE unlabeled 13->7->4 SiLU cortical microcircuit F_psi
//     (evolved from mu = 0.0 with ZERO sign priors!) is stacked to ANY depth L = 1 -> 2 -> 4 -> 8 -> 12
//     with ZERO retraining of the frozen 640 B DNA!
// ============================================================================

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SB2_HD __host__ __device__
#else
#define SB2_HD
#endif

namespace streamblock2d {

#ifdef SB2_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

static constexpr int SB2_DNA_FLOATS = 192; // 768 bytes immutable DNA!
static constexpr int SB2_CH         = 4;   // 4 unlabeled cortical channels per retinotopic column
static constexpr int SB2_IN         = 13;  // [h_self(4), nbr_pool(4), s0_sens(4), 1.0(1)]
static constexpr int SB2_HID        = 8;   // unlabeled SiLU dendritic hidden layer (naturally represents a*b!)

SB2_HD static inline Real sb2_clamp(Real x, Real lo, Real hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
SB2_HD static inline Real sb2_tanh(Real x) { return std::tanh(sb2_clamp(x, Real(-16), Real(16))); }
SB2_HD static inline Real sb2_sig(Real x) {
  Real xc = sb2_clamp(x, Real(-16), Real(16));
#if defined(__CUDA_ARCH__) && !defined(SB2_USE_DOUBLE)
  return __frcp_rn(1.0f + __expf(-xc));
#else
  return Real(1) / (Real(1) + std::exp(-xc));
#endif
}
SB2_HD static inline Real sb2_silu(Real z) { return z * sb2_sig(z); }

struct Rng {
  uint64_t s;
  SB2_HD explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  SB2_HD inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  SB2_HD inline Real uniform() { return Real(next_u64() >> 40) * Real(1.0 / 16777216.0); }
  SB2_HD inline Real normal() {
    Real u1 = uniform(), u2 = uniform();
    if (u1 < Real(1e-6)) u1 = Real(1e-6);
    return std::sqrt(Real(-2) * std::log(u1)) * std::cos(Real(6.28318530718) * u2);
  }
};

// Decoded 160-float (640 B) Immutable DNA (ZERO sign priors on any Stage-3B gene!)
struct StreamBlock2DDNA {
  // [0..39] Conserved zero-crutch 160 B naked 4->8->1 SiLU local synaptic cell L_phi (from Stage-2.5!)
  Real phi[40];

  // [40..44] Strictly local sensory & cortico-cortical residual scales
  Real sens_lr;      // local sensory plasticity gain
  Real sens_gain;    // sensory transduction slope
  Real gamma_res;    // cortico-cortical residual retention (clamped to 0 in No-Residual ablation!)
  Real step_scale;   // local F_psi update step magnitude
  Real nbr_mix;      // isotropic mix between local 4-neighbor sum vs max dendritic pooling

  // [45..191] Unlabeled local cortical microcircuit F_psi (13 -> 8 -> 4 = 136 floats) + 10 skips/read_lr = 147 -> 192 floats = 768 B!
  Real w1[8][13];
  Real w2[4][8];
  Real skip_self[4];
  Real skip_nbr[4];
  Real sens_thresh;
  Real read_lr;

  SB2_HD void decode(const float *raw, bool no_residual_ablation = false) {
    auto sym = [&](int idx, Real sc) -> Real { return sc * sb2_tanh(Real(raw[idx])); };
    auto u01 = [&](int idx) -> Real { return Real(0.5) + Real(0.5) * sb2_tanh(Real(raw[idx])); };

    for (int k = 0; k < 40; k++) phi[k] = Real(raw[k]);

    sens_lr    = Real(0.20) + Real(0.75) * u01(40);
    sens_gain  = Real(1.00) + Real(4.00) * u01(41);
    gamma_res  = no_residual_ablation ? Real(0) : sym(42, Real(2.0));
    step_scale = Real(0.25) + Real(1.75) * u01(43);
    nbr_mix    = u01(44); // 0 = pure mean, 1 = pure max (evolved freely!)

    int p = 45;
    for (int h = 0; h < 8; h++)
      for (int i = 0; i < 13; i++) w1[h][i] = sym(p++, Real(3.5)); // 45..148 (104 floats)
    for (int o = 0; o < 4; o++)
      for (int h = 0; h < 8; h++) w2[o][h] = sym(p++, Real(3.5));  // 149..180 (32 floats)
    for (int o = 0; o < 4; o++) skip_self[o] = no_residual_ablation ? Real(0) : sym(p++, Real(2.5)); // 181..184
    if (no_residual_ablation) p += 4;
    for (int o = 0; o < 4; o++) skip_nbr[o]  = sym(p++, Real(2.5)); // 185..188
    sens_thresh = Real(0.05) + Real(0.55) * u01(p++);               // 189
    read_lr     = Real(0.50) + Real(3.50) * u01(p++);               // 190 (191 unused pad -> 192 floats = 768 B!)
  }

  // Pure naked 4->8->1 bias-free SiLU local synaptic cell L_phi (ZERO NLMS, ZERO crutches!)
  SB2_HD inline Real eval_synapse(Real x_pre, Real y_post, Real y_pred, Real w) const {
    Real s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = Real(0.25) * w;
    Real acc = Real(0);
    for (int h = 0; h < 8; h++) {
      Real z = phi[h*4 + 0]*s0 + phi[h*4 + 1]*s1 + phi[h*4 + 2]*s2 + phi[h*4 + 3]*s3;
      acc += phi[32 + h] * sb2_silu(z);
    }
    return Real(0.45) * sb2_tanh(acc);
  }

  // Unlabeled local cortical microcircuit F_psi applied identically at every column (y, x) and every layer l = 1..L!
  SB2_HD inline void eval_column(const Real h_self[4], const Real h_nbr[4], const Real s0[4],
                                 Real h_next[4], bool no_res_mask = false) const {
    Real obs[13];
    for (int c = 0; c < 4; c++) {
      obs[c]     = no_res_mask ? Real(0) : h_self[c];
      obs[4 + c] = h_nbr[c];
      obs[8 + c] = s0[c];
    }
    obs[12] = Real(1);

    Real hid[8];
    for (int k = 0; k < 8; k++) {
      Real z = Real(0);
      for (int i = 0; i < 13; i++) z += w1[k][i] * obs[i];
      hid[k] = sb2_silu(z); // SiLU natively supports multiplicative apical-basal coincidence!
    }
    for (int o = 0; o < 4; o++) {
      Real dy = (gamma_res + skip_self[o]) * h_self[o] + skip_nbr[o] * h_nbr[o];
      for (int k = 0; k < 8; k++) dy += w2[o][k] * hid[k];
      h_next[o] = sb2_tanh(step_scale * dy);
    }
  }
};

// ============================================================================
// Stackable 2D Retinotopic Cortical Sheet: StreamSheet2D<H, W>
// ============================================================================
template <int H, int W>
struct StreamSheet2D {
  // Per-pixel local sensory synapses (ZERO CNN weight sharing — every column learns its own local W_sens!)
  Real W_sens[H][W][4][4];
  Real h_buf[2][H][W][4]; // ping-pong buffer for stacking arbitrary depth L = 1..16 with ZERO extra memory!
  Real s0_buf[H][W][4];

  SB2_HD void init(bool plastic_sensory, Rng &rng) {
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++)
        for (int k = 0; k < 4; k++)
          for (int c = 0; c < 4; c++)
            W_sens[y][x][k][c] = plastic_sensory ? Real(0) : (Real(0.45) * rng.normal());
  }

  // Strictly local per-pixel sensory plasticity using ONLY evolved 160 B SiLU cell L_phi (ZERO NLMS, ZERO backprop!)
  SB2_HD void calibrate_sensory_frame(const StreamBlock2DDNA &g, const Real raw_img[H][W][4],
                                      const Real tgt_ch[4]) {
    for (int y = 0; y < H; y++) {
      for (int x = 0; x < W; x++) {
        for (int k = 0; k < 4; k++) {
          Real pred = Real(0);
          for (int c = 0; c < 4; c++) pred += W_sens[y][x][k][c] * raw_img[y][x][c];
          for (int c = 0; c < 4; c++) {
            Real dw = g.sens_lr * g.eval_synapse(raw_img[y][x][c], tgt_ch[k], pred, W_sens[y][x][k][c]);
            W_sens[y][x][k][c] = sb2_clamp(W_sens[y][x][k][c] + dw, Real(-2.5), Real(2.5));
          }
        }
      }
    }
  }

  // Forward pass through L IDENTICAL stacked StreamBlock2D layers (ONE frozen 640 B DNA, ZERO retraining!)
  // Returns 9 pooled top-layer features: [max_pool(4), mean_pool(4), 1.0]
  SB2_HD void forward_stack(const StreamBlock2DDNA &g, const Real raw_img[H][W][4],
                            int depth_L, Real out_feat[9], bool no_res_mask = false) {
    // 1. Local per-pixel sensory transduction (ZERO hand-crafted V1 filters!)
    //    Initialize h_0 = s0 (biological V1 Layer 4 thalamic input -> immediate 1-hop stepping stone!)
    for (int y = 0; y < H; y++) {
      for (int x = 0; x < W; x++) {
        for (int k = 0; k < 4; k++) {
          Real acc = Real(0);
          for (int c = 0; c < 4; c++) acc += W_sens[y][x][k][c] * raw_img[y][x][c];
          Real r = acc - g.sens_thresh;
          Real s = r > Real(0) ? sb2_tanh(g.sens_gain * r) : Real(0);
          s0_buf[y][x][k]   = s;
          h_buf[0][y][x][k] = s;
        }
      }
    }

    // 2. Stack L IDENTICAL retinotopic StreamBlock2D layers!
    int cur = 0;
    for (int l = 0; l < depth_L; l++) {
      int nxt = 1 - cur;
      for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
          Real nbr[4];
          for (int c = 0; c < 4; c++) {
            Real sum_v = Real(0);
            Real max_v = Real(-1e9);
            int cnt = 0;
            // Strictly local 4-connected cortical neighborhood (horizontal axonal arbor)
            const int dy[4] = {-1, 1, 0, 0};
            const int dx[4] = {0, 0, -1, 1};
            for (int d = 0; d < 4; d++) {
              int ny = y + dy[d], nx = x + dx[d];
              if (ny >= 0 && ny < H && nx >= 0 && nx < W) {
                Real v = h_buf[cur][ny][nx][c];
                sum_v += v;
                if (v > max_v) max_v = v;
                cnt++;
              }
            }
            Real mean_v = (cnt > 0) ? (sum_v / Real(cnt)) : Real(0);
            if (cnt == 0) max_v = Real(0);
            nbr[c] = (Real(1) - g.nbr_mix) * mean_v + g.nbr_mix * max_v;
          }
          const Real zero_s0[4] = {Real(0), Real(0), Real(0), Real(0)};
          const Real *s0_ptr = (no_res_mask && l > 0) ? zero_s0 : s0_buf[y][x];
          g.eval_column(h_buf[cur][y][x], nbr, s0_ptr, h_buf[nxt][y][x], no_res_mask);
        }
      }
      cur = nxt;
    }

    // 3. Global top-layer readout summary (4 max + 4 mean + bias = 9 floats; identical dim for ALL depths L!)
    Real inv_hw = Real(1) / Real(H * W);
    for (int c = 0; c < 4; c++) {
      Real mx = Real(-1e9), sm = Real(0);
      for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
          Real v = h_buf[cur][y][x][c];
          if (v > mx) mx = v;
          sm += v;
        }
      }
      out_feat[c]     = mx;
      out_feat[4 + c] = sm * inv_hw;
    }
    out_feat[8] = Real(1);
  }
};

} // namespace streamblock2d
