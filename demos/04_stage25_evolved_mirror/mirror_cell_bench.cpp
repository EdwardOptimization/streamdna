// Stage-2.5 Blade #1 — FP64 Blind 6-Stress Benchmark:
// Hand-Written NLMS vs Pure Zero-Crutch Evolved 160 B Local Synaptic Cell.
// Compiles cleanly with: g++ -O3 -std=c++17 -shared -fPIC mirror_cell_bench.cpp -o libmirror_bench.so

#include <cmath>
#include <cstdint>
#include <cstdio>

static inline double sd_clamp(double x, double lo, double hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
static inline double sd_silu(double z) {
  double s = 1.0 / (1.0 + std::exp(-sd_clamp(z, -20.0, 20.0)));
  return z * s;
}

struct Rng64 {
  uint64_t s;
  explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  inline double uniform() { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
  inline double normal() {
    double u1 = uniform(), u2 = uniform();
    if (u1 < 1e-12) u1 = 1e-12;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
  }
};

// Pure naked 4->8->1 bias-free SiLU local synaptic cell (40 floats = 160 B). ZERO crutches!
static inline double eval_pure_cell(const float *phi, double x_pre, double y_post, double y_pred, double w) {
  double s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = 0.25 * w;
  double acc = 0.0;
  for (int h = 0; h < 8; h++) {
    double z = (double)phi[h*4 + 0]*s0 + (double)phi[h*4 + 1]*s1
             + (double)phi[h*4 + 2]*s2 + (double)phi[h*4 + 3]*s3;
    acc += (double)phi[32 + h] * sd_silu(z);
  }
  return 0.45 * std::tanh(acc);
}

extern "C" {

double bench_eval_cell_scalar(const float *phi, double x_pre, double y_post, double y_pred, double w) {
  return eval_pure_cell(phi, x_pre, y_post, y_pred, w);
}

// Evaluates ONE blind world in FP64.
// mode == 0: Hand-Written NLMS (exact equation from core/unified_cortex.hpp)
// mode == 1: Pure Zero-Crutch Evolved 160 B Cell
void bench_eval_world_fp64(const float *phi, int mode, uint64_t seed,
                           int dim, int noisy_spikes, int midlife_rewire,
                           int sparse_modal, int hold_ticks, double gain,
                           double *out_fwd, double *out_inv) {
  Rng64 rng(seed);
  double B[20][20]{};
  if (sparse_modal && dim == 20) {
    for (int i = 0; i < 20; i++) B[i][i] = (rng.uniform() < 0.5) ? 1.0 : -1.0;
    for (int rep = 0; rep < 2; rep++) {
      double hv[8], hn2 = 0.0;
      for (int i = 0; i < 8; i++) { hv[i] = rng.normal(); hn2 += hv[i]*hv[i]; }
      double tmp[8][8]{};
      for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++) {
          double dot = 0.0;
          for (int k = 0; k < 8; k++) dot += hv[r] * hv[k] * B[k][c];
          tmp[r][c] = B[r][c] - 2.0 * dot / (hn2 + 1e-12);
        }
      for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) B[r][c] = tmp[r][c];
    }
    for (int rep = 0; rep < 2; rep++) {
      double hv[12], hn2 = 0.0;
      for (int i = 0; i < 12; i++) { hv[i] = rng.normal(); hn2 += hv[i]*hv[i]; }
      double tmp[12][12]{};
      for (int r = 0; r < 12; r++)
        for (int c = 0; c < 12; c++) {
          double dot = 0.0;
          for (int k = 0; k < 12; k++) dot += hv[r] * hv[k] * B[8+k][8+c];
          tmp[r][c] = B[8+r][8+c] - 2.0 * dot / (hn2 + 1e-12);
        }
      for (int r = 0; r < 12; r++) for (int c = 0; c < 12; c++) B[8+r][8+c] = tmp[r][c];
    }
  } else {
    for (int i = 0; i < dim; i++) B[i][i] = (rng.uniform() < 0.5) ? 1.0 : -1.0;
    for (int rep = 0; rep < 3; rep++) {
      double hv[20], hn2 = 0.0;
      for (int i = 0; i < dim; i++) { hv[i] = rng.normal(); hn2 += hv[i]*hv[i]; }
      double tmp[20][20]{};
      for (int r = 0; r < dim; r++)
        for (int c = 0; c < dim; c++) {
          double dot = 0.0;
          for (int k = 0; k < dim; k++) dot += hv[r] * hv[k] * B[k][c];
          tmp[r][c] = B[r][c] - 2.0 * dot / (hn2 + 1e-12);
        }
      for (int r = 0; r < dim; r++) for (int c = 0; c < dim; c++) B[r][c] = tmp[r][c];
    }
  }

  double fwd_W[20][20]{}, dorsal_W[20][20]{};
  double pos[20]{}, u_prev[20]{};

  auto run_phase = [&](int n_ticks, int mask_mode) {
    for (int t = 0; t < n_ticks; t++) {
      double obs_c[20];
      for (int j = 0; j < dim; j++) {
        double s = 0.0;
        for (int i = 0; i < dim; i++) s += B[j][i] * pos[i];
        obs_c[j] = gain * s;
        if (noisy_spikes && rng.uniform() < 0.06) {
          obs_c[j] += (rng.uniform() < 0.5 ? 3.0 : -3.0);
        }
      }
      double vel2 = 0.0;
      for (int i = 0; i < dim; i++) { double d = u_prev[i] - pos[i]; vel2 += d*d; }
      double w_st = std::exp(-1.5 * vel2 / (double)dim);
      if (t > 0) {
        if (mode == 0) {
          // Hand-Written NLMS (exact equation & sealed rates from core/unified_cortex.hpp v3.2)
          double un2 = 0.08, on2 = 0.05;
          for (int i = 0; i < dim; i++) un2 += u_prev[i]*u_prev[i];
          for (int j = 0; j < dim; j++) on2 += obs_c[j]*obs_c[j];
          double flr = 0.401 * w_st / un2;
          double dlr = 0.131 * w_st / on2;
          for (int j = 0; j < dim; j++) {
            double pred = 0.0;
            for (int i = 0; i < dim; i++) pred += fwd_W[j][i] * u_prev[i];
            double err = obs_c[j] - pred;
            for (int i = 0; i < dim; i++)
              fwd_W[j][i] = sd_clamp(fwd_W[j][i] + flr * err * u_prev[i], -3.0, 3.0);
          }
          for (int i = 0; i < dim; i++) {
            double pred = 0.0;
            for (int j = 0; j < dim; j++) pred += dorsal_W[i][j] * obs_c[j];
            double err = u_prev[i] - pred;
            for (int j = 0; j < dim; j++)
              dorsal_W[i][j] = sd_clamp(dorsal_W[i][j] + dlr * err * obs_c[j], -4.0, 4.0);
          }
        } else {
          // Pure Zero-Crutch Evolved 160 B Local Cell
          for (int j = 0; j < dim; j++) {
            double pred = 0.0;
            for (int i = 0; i < dim; i++) pred += fwd_W[j][i] * u_prev[i];
            for (int i = 0; i < dim; i++) {
              double dw = w_st * eval_pure_cell(phi, u_prev[i], obs_c[j], pred, fwd_W[j][i]);
              fwd_W[j][i] = sd_clamp(fwd_W[j][i] + dw, -3.0, 3.0);
            }
          }
          for (int i = 0; i < dim; i++) {
            double pred = 0.0;
            for (int j = 0; j < dim; j++) pred += dorsal_W[i][j] * obs_c[j];
            for (int j = 0; j < dim; j++) {
              double dw = w_st * eval_pure_cell(phi, obs_c[j], u_prev[i], pred, dorsal_W[i][j]);
              dorsal_W[i][j] = sd_clamp(dorsal_W[i][j] + dw, -4.0, 4.0);
            }
          }
        }
      }
      if (t % hold_ticks == 0) {
        for (int i = 0; i < dim; i++) {
          bool active = (mask_mode == 0) || (mask_mode == 1 && i < 8) || (mask_mode == 2 && i >= 8);
          u_prev[i] = active ? sd_clamp(0.55 * rng.normal(), -1.0, 1.0) : 0.0;
        }
      }
      double alpha = (hold_ticks == 1) ? 0.42 : 0.55;
      for (int i = 0; i < dim; i++) pos[i] = pos[i] + alpha * (u_prev[i] - pos[i]);
    }
  };

  run_phase(360, 0);
  if (sparse_modal && dim == 20) {
    // 800 ticks limbs-only while vocal is 100% silent — NO vocal refresh!
    for (int i = 0; i < 20; i++) { pos[i] = 0.0; u_prev[i] = 0.0; }
    run_phase(800, 1);
  }
  if (midlife_rewire) {
    for (int r = 0; r < dim; r++) { double tmp = B[r][0]; B[r][0] = -B[r][1]; B[r][1] = tmp; }
    run_phase(200, 0);
  }

  double fwd_err2 = 0.0, fwd_ref2 = 0.0, inv_err2 = 0.0, inv_ref2 = 0.0;
  for (int k = 0; k < 32; k++) {
    double u_t[20], obs_t[20], pred_u[20];
    for (int i = 0; i < dim; i++) {
      bool on = (!sparse_modal) || (k < 16 ? (i < 8) : (i >= 8));
      u_t[i] = on ? sd_clamp(0.55 * rng.normal(), -0.9, 0.9) : 0.0;
    }
    for (int j = 0; j < dim; j++) {
      double s = 0.0;
      for (int i = 0; i < dim; i++) s += B[j][i] * u_t[i];
      obs_t[j] = gain * s;
    }
    for (int j = 0; j < dim; j++) {
      double p = 0.0;
      for (int i = 0; i < dim; i++) p += fwd_W[j][i] * u_t[i];
      fwd_err2 += (p - obs_t[j])*(p - obs_t[j]);
      fwd_ref2 += obs_t[j]*obs_t[j];
    }
    for (int i = 0; i < dim; i++) {
      double p = 0.0;
      for (int j = 0; j < dim; j++) p += dorsal_W[i][j] * obs_t[j];
      pred_u[i] = sd_clamp(p, -1.0, 1.0);
    }
    for (int j = 0; j < dim; j++) {
      double s = 0.0;
      for (int i = 0; i < dim; i++) s += B[j][i] * pred_u[i];
      double got_o = gain * s;
      inv_err2 += (got_o - obs_t[j])*(got_o - obs_t[j]);
      inv_ref2 += obs_t[j]*obs_t[j];
    }
  }
  *out_fwd = sd_clamp(1.0 - std::sqrt(fwd_err2 / (fwd_ref2 + 1e-12)), -1.0, 1.0);
  *out_inv = sd_clamp(1.0 - std::sqrt(inv_err2 / (inv_ref2 + 1e-12)), -1.0, 1.0);
}

} // extern "C"
