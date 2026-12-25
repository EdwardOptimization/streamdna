// StreamDNA v9.1 — Zero-Retrain Cross-Universe IEEE FP64 Bridge
// Wraps frozen core/streamdna_v9.hpp (ZERO edits to core!) with:
//   * Exact global operator new runtime allocation counter (proving 0 runtime malloc)
//   * Exact physical Receptor AGC matching core/world2d_v9.hpp (a_dc=0.05, a_var=0.05)
//   * Full birth-time wire permutation (perm_all over all N_bnd wires)
//   * Step API for real 3D MuJoCo environments (Quadruped + 16-DoF Dexterous Hand)
//   * Native FP64 continuous Audio-Visual multimodal stream runner (Exam B)

#define SD9_USE_DOUBLE 1
#include "core/streamdna_v9.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

using namespace streamdna9;

static std::atomic<uint64_t> g_cu_alloc_count{0};
static std::atomic<bool>     g_cu_alloc_armed{false};

void *operator new(std::size_t n) {
  if (g_cu_alloc_armed.load(std::memory_order_relaxed)) {
    g_cu_alloc_count.fetch_add(1, std::memory_order_relaxed);
  }
  void *p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

static constexpr int CU_MAX_BND = 64;

static inline double cu_apply_agc(double raw_val, double &mean_st, double &var_st) {
  constexpr double a_dc = 0.05, a_var = 0.05;
  mean_st = (1.0 - a_dc) * mean_st + a_dc * raw_val;
  double c = raw_val - mean_st;
  var_st = (1.0 - a_var) * var_st + a_var * (c * c);
  return sd9_tanh(c / std::sqrt(var_st + 0.04));
}

static inline void cu_init_perm(int n_bnd, uint64_t seed, int *perm_out) {
  for (int i = 0; i < n_bnd; ++i) perm_out[i] = i;
  uint64_t st = seed ^ 0x517cc1b727220a95ULL;
  for (int i = n_bnd - 1; i > 0; --i) {
    st = sd9_mix64(st + uint64_t(i + 1));
    int j = int(st % uint64_t(i + 1));
    int tmp = perm_out[i];
    perm_out[i] = perm_out[j];
    perm_out[j] = tmp;
  }
}

struct V9CrossBrain {
  StreamBrainV9 brain;
  int n_sens;
  int n_mot;
  int n_bnd;
  int n_max;
  int hc;
  int hl;
  double *r_slab;
  uint64_t *u64_slab;
  uint8_t *u8_slab;
  int perm_all[CU_MAX_BND];
  double agc_mean[CU_MAX_BND];
  double agc_var[CU_MAX_BND];
  double x_buf[CU_MAX_BND];
  double h_buf[CU_MAX_BND];
  uint64_t step_allocs;
};

struct V9AVOut {
  double cos_q1;
  double cos_q2;
  double cos_q3;
  double cos_q4;
  double cos_q4_minus_q1;
  double r2_q1;
  double r2_q4;
  double r2_q4_minus_q1;
  double mse_q1;
  double mse_q4;
  double mse_reduction;
  double occluded_cos;
  double occluded_r2;
  double active_out_rms;
  double ood_silence_out_rms;
  double ood_silence_ratio;
  double awake_final;
  double weight_l1_delta;
  uint64_t runtime_allocs;
};

static inline void zero_lphi_out_dna(float *dna_copy, int hc, int hl) {
  int l_w2_off = hc * (SD9_C_IN + SD9_C_OUT) + hl * SD9_L_IN;
  for (int i = 0; i < SD9_L_OUT * hl; ++i) dna_copy[l_w2_off + i] = 0.0f;
}

extern "C" {

V9CrossBrain *v9cu_create(
    const float *dna_raw, int hc, int hl,
    int n_sens, int n_mot, int n_max, int n_init_hid,
    int enable_wire_perm, int zero_plasticity, uint64_t seed) {
  int n_bnd = n_sens + n_mot;
  if (!dna_raw || n_bnd <= 0 || n_bnd > CU_MAX_BND) return nullptr;
  if (n_max < n_bnd || n_max > SD9_MAX_NODES || (n_max % SD9_TILE) != 0) return nullptr;
  if (n_init_hid < 0 || n_init_hid > n_max - n_bnd) return nullptr;
  if (hc < 1 || hc > SD9_MAX_H || hl < 1 || hl > SD9_MAX_H) return nullptr;

  auto *cb = new V9CrossBrain();
  cb->n_sens = n_sens;
  cb->n_mot  = n_mot;
  cb->n_bnd  = n_bnd;
  cb->n_max  = n_max;
  cb->hc     = hc;
  cb->hl     = hl;
  cb->step_allocs = 0;

  cb->r_slab   = new Real[StreamBrainV9::required_real_count(n_max)];
  cb->u64_slab = new uint64_t[StreamBrainV9::required_u64_count(n_max)];
  cb->u8_slab  = new uint8_t[StreamBrainV9::required_u8_count(n_max)];

  int nf = StreamDNAv9::float_count(hc, hl);
  float *dna_use = new float[nf];
  std::memcpy(dna_use, dna_raw, size_t(nf) * sizeof(float));
  if (zero_plasticity) zero_lphi_out_dna(dna_use, hc, hl);

  cb->brain.bind_arena(n_bnd, n_max, cb->r_slab, cb->u64_slab, cb->u8_slab);
  cb->brain.init_birth(dna_use, hc, hl, n_init_hid, seed ? seed : 1ULL);
  delete[] dna_use;

  if (enable_wire_perm) {
    cu_init_perm(n_bnd, seed ^ 0xa5a5a5a5a5a5a5a5ULL, cb->perm_all);
  } else {
    for (int i = 0; i < n_bnd; ++i) cb->perm_all[i] = i;
  }
  for (int i = 0; i < CU_MAX_BND; ++i) {
    cb->agc_mean[i] = 0.0;
    cb->agc_var[i]  = 0.0;
    cb->x_buf[i]    = 0.0;
    cb->h_buf[i]    = 0.0;
  }
  return cb;
}

void v9cu_destroy(V9CrossBrain *cb) {
  if (!cb) return;
  delete[] cb->r_slab;
  delete[] cb->u64_slab;
  delete[] cb->u8_slab;
  delete cb;
}

// Mid-life plasticity freeze ONLY for the causal NoHeal ablation in Exam A1 (zeroes L_phi output weights)
void v9cu_freeze_plasticity(V9CrossBrain *cb) {
  if (!cb) return;
  for (int i = 0; i < SD9_L_OUT * cb->hl; ++i) cb->brain.dna.l_w2[i] = Real(0);
}

// Single zero-malloc FP64 tick: applies Receptor AGC + full perm_all wire permutation -> StreamBrainV9::step()
void v9cu_step(
    V9CrossBrain *cb,
    const double *raw_sens,
    double blood_dE,
    double blood_E,
    double raw_E,
    double *raw_mot_out,
    double *brain_atp_out,
    int *n_awake_out,
    uint64_t *allocs_out) {
  if (!cb) return;
  g_cu_alloc_count.store(0, std::memory_order_relaxed);
  g_cu_alloc_armed.store(true, std::memory_order_relaxed);

  for (int i = 0; i < cb->n_bnd; ++i) cb->x_buf[i] = 0.0;
  for (int s = 0; s < cb->n_sens; ++s) {
    double v = cu_apply_agc(raw_sens[s], cb->agc_mean[s], cb->agc_var[s]);
    cb->x_buf[cb->perm_all[s]] = v;
  }
  BrainStepMetrics met = cb->brain.step(cb->x_buf, blood_dE, blood_E, raw_E, cb->h_buf, false);
  for (int m = 0; m < cb->n_mot; ++m) {
    raw_mot_out[m] = cb->h_buf[cb->perm_all[cb->n_sens + m]];
  }

  g_cu_alloc_armed.store(false, std::memory_order_relaxed);
  uint64_t a = g_cu_alloc_count.load(std::memory_order_relaxed);
  cb->step_allocs += a;
  if (brain_atp_out) *brain_atp_out = met.brain_atp;
  if (n_awake_out) *n_awake_out = met.n_awake_total;
  if (allocs_out) *allocs_out = cb->step_allocs;
}

// Exam B: Continuous 16 kHz-equivalent Multi-Formant Audio + Visual Stream (FP64, 0 runtime malloc)
// 32 continuous AV sensory channels (16 Mel-band spectral envelopes + 16 coupled visual motion/luminance)
// + 16 continuous predictive boundary channels (N_bnd = 48, full 48-wire birth permutation, physical AGC).
// Phases inside ONE seamless continuous stream (ZERO external mode switches):
//   Ticks   0..559 : Q1..Q4 active continuous Audio-Visual stream (140 ticks/quartile)
//   Ticks 560..679 : Visual occlusion (visual channels = 0.0, audio continues; predicts full 16-ch target)
//   Ticks 680..799 : OOD total silence (all 32 audio+visual channels = 0.0; measures output restraint)
int v9cu_run_av_stream(
    const float *dna_raw, int hc, int hl,
    int n_max, int n_init_hid,
    int enable_wire_perm, int zero_plasticity,
    uint64_t stream_seed, V9AVOut *out) {
  constexpr int N_SENS = 32;
  constexpr int N_OUT  = 16;
  constexpr int N_BND  = N_SENS + N_OUT; // 48
  constexpr int T_Q    = 140;
  constexpr int T_ACT  = 4 * T_Q;        // 560
  constexpr int T_OCC  = 120;            // 560..679
  constexpr int T_SIL  = 120;            // 680..799
  constexpr int T_TOT  = T_ACT + T_OCC + T_SIL; // 800

  if (!dna_raw || !out) return -1;
  V9CrossBrain *cb = v9cu_create(
      dna_raw, hc, hl, N_SENS, N_OUT, n_max, n_init_hid,
      enable_wire_perm, zero_plasticity, stream_seed);
  if (!cb) return -2;

  // Deterministic per-stream physical AV source parameters (randomized per stream seed)
  auto u01 = [&](uint64_t k) { return sd9_u01(stream_seed ^ (k * 0x9e3779b97f4a7c15ULL)); };
  double f0_base[3], f0_mod[3], f1_center[3], f2_center[3], phase_a[3], v_freq[3], v_phase[3];
  for (int s = 0; s < 3; ++s) {
    f0_base[s]   = 0.06 + 0.14 * u01(10 + s);
    f0_mod[s]    = 0.015 + 0.03 * u01(20 + s);
    f1_center[s] = 2.0 + 4.5 * u01(30 + s);
    f2_center[s] = 8.5 + 5.5 * u01(40 + s);
    phase_a[s]   = 6.28318530718 * u01(50 + s);
    v_freq[s]    = 0.04 + 0.10 * u01(60 + s);
    v_phase[s]   = 6.28318530718 * u01(70 + s);
  }
  // Random orthogonal-ish mixing weights from 3 physical sources to 16 visual & 16 target channels
  double vis_proj[16][3];
  for (int i = 0; i < 16; ++i) {
    for (int s = 0; s < 3; ++s) {
      vis_proj[i][s] = 0.5 * sd9_hash_normal(stream_seed + 100ULL, uint64_t(i * 7 + s));
    }
  }

  // Separate Receptor AGC state for the next-step 16-ch AV target (bounded in [-1, 1], same law)
  double tgt_agc_m[N_OUT] = {0.0};
  double tgt_agc_v[N_OUT] = {0.0};
  double prev_pred[N_OUT] = {0.0};
  double raw_sens[N_SENS];
  double raw_out[N_OUT];

  // Quartile accumulators
  double q_mse[4] = {0}, q_var[4] = {0}, q_cos[4] = {0};
  int    q_cnt[4] = {0};
  double occ_mse = 0.0, occ_var = 0.0, occ_cos = 0.0;
  int    occ_cnt = 0;
  double act_rms_sum = 0.0, sil_rms_sum = 0.0;
  int    act_rms_cnt = 0, sil_rms_cnt = 0;
  double E_phys = 55.0;
  double prev_err = 0.5;
  int last_awake = N_BND + n_init_hid;

  g_cu_alloc_count.store(0, std::memory_order_relaxed);
  g_cu_alloc_armed.store(true, std::memory_order_relaxed);

  for (int t = 0; t < T_TOT; ++t) {
    bool is_occ = (t >= T_ACT && t < T_ACT + T_OCC);
    bool is_sil = (t >= T_ACT + T_OCC);

    // 1. Synthesize continuous multi-formant audio (16 Mel bands) + coupled visual stream (16 ch)
    double src_env[3], src_pos[3], src_vel[3];
    for (int s = 0; s < 3; ++s) {
      double dt = double(t);
      double env = 0.5 + 0.5 * std::sin(f0_base[s] * dt + phase_a[s] + 0.4 * std::sin(f0_mod[s] * dt));
      double pos = std::sin(v_freq[s] * dt + v_phase[s]);
      double vel = std::cos(v_freq[s] * dt + v_phase[s]);
      src_env[s] = env;
      src_pos[s] = pos;
      src_vel[s] = vel;
    }

    double aud[16], vis[16];
    for (int b = 0; b < 16; ++b) {
      double e_band = 0.0;
      for (int s = 0; s < 3; ++s) {
        double c1 = f1_center[s] + 1.4 * src_pos[s];
        double c2 = f2_center[s] + 1.2 * src_vel[s];
        double g1 = std::exp(-0.28 * (double(b) - c1) * (double(b) - c1));
        double g2 = 0.7 * std::exp(-0.22 * (double(b) - c2) * (double(b) - c2));
        e_band += src_env[s] * (g1 + g2);
      }
      double noise = 0.04 * sd9_hash_normal(stream_seed + 9001ULL, uint64_t(t * 32 + b));
      aud[b] = is_sil ? 0.0 : (std::log1p(2.0 * e_band) + noise);
    }
    for (int v = 0; v < 16; ++v) {
      double val = 0.0;
      for (int s = 0; s < 3; ++s) {
        val += vis_proj[v][s] * (0.65 * src_pos[s] + 0.35 * src_vel[s] * src_env[s]);
      }
      double noise = 0.04 * sd9_hash_normal(stream_seed + 9999ULL, uint64_t(t * 32 + 16 + v));
      vis[v] = (is_sil || is_occ) ? 0.0 : (val + noise);
    }

    // Ground-truth coupled 16-ch AV target (8 audio-band + 8 unoccluded visual summary)
    // Normalized by identical Receptor AGC so target lives natively in [-1, 1]
    double raw_tgt[N_OUT];
    for (int k = 0; k < 8; ++k) {
      raw_tgt[k] = 0.5 * (aud[2 * k] + aud[2 * k + 1]);
      double v_true = 0.0;
      for (int s = 0; s < 3; ++s) {
        v_true += 0.5 * (vis_proj[2 * k][s] + vis_proj[2 * k + 1][s]) * (0.65 * src_pos[s] + 0.35 * src_vel[s] * src_env[s]);
      }
      raw_tgt[8 + k] = is_sil ? 0.0 : v_true;
    }
    double tgt[N_OUT];
    for (int k = 0; k < N_OUT; ++k) {
      tgt[k] = is_sil ? 0.0 : cu_apply_agc(raw_tgt[k], tgt_agc_m[k], tgt_agc_v[k]);
    }

    // 2. Score previous tick's prediction against current tick's realized continuous AV frame!
    double mse = 0.0, dot = 0.0, np2 = 0.0, nt2 = 0.0;
    for (int k = 0; k < N_OUT; ++k) {
      double diff = prev_pred[k] - tgt[k];
      mse += diff * diff;
      dot += prev_pred[k] * tgt[k];
      np2 += prev_pred[k] * prev_pred[k];
      nt2 += tgt[k] * tgt[k];
    }
    mse /= double(N_OUT);
    double var_t = nt2 / double(N_OUT);
    double cos_v = (np2 > 1e-12 && nt2 > 1e-12) ? (dot / std::sqrt(np2 * nt2)) : 0.0;

    if (t >= 1) {
      if (t < T_ACT) {
        int q = (t - 1) / T_Q;
        if (q > 3) q = 3;
        q_mse[q] += mse;
        q_var[q] += var_t;
        q_cos[q] += cos_v;
        q_cnt[q]++;
      } else if (is_occ) {
        occ_mse += mse;
        occ_var += var_t;
        occ_cos += cos_v;
        occ_cnt++;
      }
    }

    // Pure scalar prediction-improvement bloodstream hormone (ZERO per-channel backprop!)
    // Positive when prediction error drops / aligns, negative when mismatch increases.
    double dE = is_sil
        ? (-0.5 * (np2 / double(N_OUT)))
        : (2.0 * (prev_err - mse) + 0.6 * cos_v - 0.15 * mse);
    prev_err = 0.85 * prev_err + 0.15 * mse;
    E_phys = sd9_clamp(E_phys + dE - 0.05, 5.0, 110.0);
    double blood_dE = sd9_tanh(dE);
    double blood_E  = sd9_tanh((E_phys - 55.0) / 55.0);

    // 3. Feed 32-ch continuous AV frame through Receptor AGC + full 48-wire perm_all -> brain.step()
    for (int b = 0; b < 16; ++b) raw_sens[b] = aud[b];
    for (int v = 0; v < 16; ++v) raw_sens[16 + v] = vis[v];
    for (int i = 0; i < N_BND; ++i) cb->x_buf[i] = 0.0;
    for (int s = 0; s < N_SENS; ++s) {
      double v = is_sil ? 0.0 : cu_apply_agc(raw_sens[s], cb->agc_mean[s], cb->agc_var[s]);
      cb->x_buf[cb->perm_all[s]] = v;
    }
    BrainStepMetrics met = cb->brain.step(cb->x_buf, blood_dE, blood_E, E_phys, cb->h_buf, false);
    last_awake = met.n_awake_total;
    double out_sq = 0.0;
    for (int k = 0; k < N_OUT; ++k) {
      raw_out[k] = cb->h_buf[cb->perm_all[N_SENS + k]];
      prev_pred[k] = raw_out[k];
      out_sq += raw_out[k] * raw_out[k];
    }
    double out_rms = std::sqrt(out_sq / double(N_OUT));
    if (t >= 20 && t < T_ACT) {
      act_rms_sum += out_rms;
      act_rms_cnt++;
    } else if (is_sil && t >= T_ACT + T_OCC + 20) {
      sil_rms_sum += out_rms;
      sil_rms_cnt++;
    }
  }

  g_cu_alloc_armed.store(false, std::memory_order_relaxed);
  uint64_t allocs = g_cu_alloc_count.load(std::memory_order_relaxed);

  // Plasticity weight L1 delta checksum
  double wl1 = 0.0;
  int n_init = N_BND + n_init_hid;
  for (int i = 0; i < n_max; ++i) {
    if (!cb->brain.alive[i]) continue;
    for (int j = 0; j < n_max; ++j) {
      if (!cb->brain.alive[j] || i == j) continue;
      double w0 = sd9_birth_weight_ref(
          cb->brain.birth_seed, n_init, i, j, cb->brain.uid[i], cb->brain.uid[j]);
      wl1 += sd9_abs(cb->brain.W[i * n_max + j] - w0);
    }
  }

  std::memset(out, 0, sizeof(V9AVOut));
  auto q_r2 = [&](int q) {
    double m = q_mse[q] / (q_cnt[q] ? q_cnt[q] : 1);
    double v = q_var[q] / (q_cnt[q] ? q_cnt[q] : 1);
    return 1.0 - m / (v + 1e-9);
  };
  out->cos_q1 = q_cos[0] / (q_cnt[0] ? q_cnt[0] : 1);
  out->cos_q2 = q_cos[1] / (q_cnt[1] ? q_cnt[1] : 1);
  out->cos_q3 = q_cos[2] / (q_cnt[2] ? q_cnt[2] : 1);
  out->cos_q4 = q_cos[3] / (q_cnt[3] ? q_cnt[3] : 1);
  out->cos_q4_minus_q1 = out->cos_q4 - out->cos_q1;
  out->mse_q1 = q_mse[0] / (q_cnt[0] ? q_cnt[0] : 1);
  out->mse_q4 = q_mse[3] / (q_cnt[3] ? q_cnt[3] : 1);
  out->mse_reduction = out->mse_q1 - out->mse_q4;
  out->r2_q1 = q_r2(0);
  out->r2_q4 = q_r2(3);
  out->r2_q4_minus_q1 = out->r2_q4 - out->r2_q1;
  out->occluded_cos = occ_cos / (occ_cnt ? occ_cnt : 1);
  out->occluded_r2  = 1.0 - (occ_mse / (occ_cnt ? occ_cnt : 1)) / ((occ_var / (occ_cnt ? occ_cnt : 1)) + 1e-9);
  out->active_out_rms      = act_rms_sum / (act_rms_cnt ? act_rms_cnt : 1);
  out->ood_silence_out_rms = sil_rms_sum / (sil_rms_cnt ? sil_rms_cnt : 1);
  out->ood_silence_ratio   = out->ood_silence_out_rms / (out->active_out_rms + 1e-9);
  out->awake_final         = double(last_awake);
  out->weight_l1_delta     = wl1;
  out->runtime_allocs      = allocs;

  v9cu_destroy(cb);
  return 0;
}

} // extern "C"
