// Native C++17 FP64 Blind Evaluator + Zero-Retrain H3 Scaling + Online BP-EWC Baseline (Zero-Switch v2)
#define SDNA_USE_DOUBLE
#include "bridge_env.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <omp.h>
#include <vector>

using namespace streamdna;
using namespace bridge;

// External Baseline: Online Backprop + Diagonal Fisher EWC MLP (2-layer tanh, 64 hidden)
struct OnlineBPEWC {
  static constexpr int IN_D  = D_CUE + D_BODY;
  static constexpr int HID   = 64;
  static constexpr int OUT_D = N_ACT;
  double W1[HID][IN_D], b1[HID], W2[OUT_D][HID], b2[OUT_D];
  double W1_anc[HID][IN_D], W2_anc[OUT_D][HID];
  double F1[HID][IN_D], F2[OUT_D][HID];
  double mirror_W[N_ACT][D_CUE];
  double lr, ewc_lam;

  void init(Rng &rng, double learning_rate = 0.045, double lambda_ewc = 20.0) {
    lr = learning_rate; ewc_lam = lambda_ewc;
    for (int h = 0; h < HID; h++) {
      b1[h] = 0.0;
      for (int j = 0; j < IN_D; j++) {
        W1[h][j] = 0.25 * rng.normal() / std::sqrt(double(IN_D));
        W1_anc[h][j] = W1[h][j]; F1[h][j] = 0.0;
      }
    }
    for (int o = 0; o < OUT_D; o++) {
      b2[o] = 0.0;
      for (int j = 0; j < D_CUE; j++) mirror_W[o][j] = 0.0;
      for (int h = 0; h < HID; h++) {
        W2[o][h] = 0.25 * rng.normal() / std::sqrt(double(HID));
        W2_anc[o][h] = W2[o][h]; F2[o][h] = 0.0;
      }
    }
  }

  void update_mirror(const double u_sent[N_ACT], const double obs[D_CUE], double mlr) {
    double feat[D_CUE], norm2 = 0.05;
    for (int j = 0; j < D_CUE; j++) { feat[j] = obs[j] - 0.45; norm2 += feat[j] * feat[j]; }
    double step = mlr / norm2;
    for (int i = 0; i < N_ACT; i++) {
      double pred = 0.0;
      for (int j = 0; j < D_CUE; j++) pred += mirror_W[i][j] * feat[j];
      double err = u_sent[i] - pred;
      for (int j = 0; j < D_CUE; j++) mirror_W[i][j] = sd_clamp(mirror_W[i][j] + step * err * feat[j], -4.0, 4.0);
    }
  }

  void forward(const double x[IN_D], double h_out[HID], double u_out[OUT_D]) const {
    for (int h = 0; h < HID; h++) {
      double s = b1[h];
      for (int j = 0; j < IN_D; j++) s += W1[h][j] * x[j];
      h_out[h] = std::tanh(s);
    }
    for (int o = 0; o < OUT_D; o++) {
      double s = b2[o];
      for (int h = 0; h < HID; h++) s += W2[o][h] * h_out[h];
      u_out[o] = std::tanh(s);
    }
  }

  void update(const double x[IN_D], const double u_tgt[OUT_D], bool consolidate) {
    double h_out[HID], u_out[OUT_D];
    forward(x, h_out, u_out);
    double d_out[OUT_D], d_hid[HID]{};
    for (int o = 0; o < OUT_D; o++) {
      double err = u_out[o] - u_tgt[o];
      d_out[o] = err * (1.0 - u_out[o] * u_out[o]);
    }
    for (int h = 0; h < HID; h++) {
      double s = 0.0;
      for (int o = 0; o < OUT_D; o++) s += W2[o][h] * d_out[o];
      d_hid[h] = s * (1.0 - h_out[h] * h_out[h]);
    }
    for (int o = 0; o < OUT_D; o++) {
      b2[o] -= lr * d_out[o];
      for (int h = 0; h < HID; h++) {
        double g = d_out[o] * h_out[h];
        double pen = ewc_lam * F2[o][h] * (W2[o][h] - W2_anc[o][h]);
        W2[o][h] = sd_clamp(W2[o][h] - lr * (g + pen), -4.0, 4.0);
        if (consolidate) { F2[o][h] = 0.92 * F2[o][h] + 0.08 * g * g; W2_anc[o][h] = W2[o][h]; }
      }
    }
    for (int h = 0; h < HID; h++) {
      b1[h] -= lr * d_hid[h];
      for (int j = 0; j < IN_D; j++) {
        double g = d_hid[h] * x[j];
        double pen = ewc_lam * F1[h][j] * (W1[h][j] - W1_anc[h][j]);
        W1[h][j] = sd_clamp(W1[h][j] - lr * (g + pen), -4.0, 4.0);
        if (consolidate) { F1[h][j] = 0.92 * F1[h][j] + 0.08 * g * g; W1_anc[h][j] = W1[h][j]; }
      }
    }
  }
};

static void eval_bp_ewc_seed(uint64_t seed, double &motor_im, double &heal, double &ret,
                             double &hop2, double &hop3, double &bt_avoid, double &s128_mast) {
  Rng rng(seed);
  EmbodiedBody body;
  body.init(rng);
  OnlineBPEWC net;
  net.init(rng);

  double pat[20][D_CUE];
  for (int k = 0; k < 20; k++) make_pattern(k, seed, pat[k]);

  // Same babbling advantage as UnifiedCortex
  {
    double obs[D_CUE]{}, bstate[D_BODY]{}, u[N_ACT]{};
    for (int t = 0; t < 140; t++) {
      if (t % 10 == 0) body.reset_state();
      for (int i = 0; i < N_ACT; i++) u[i] = sd_clamp(0.75 * rng.normal(), -1.0, 1.0);
      for (int s = 0; s < 5; s++) body.step(u, obs, bstate);
      net.update_mirror(u, obs, 0.30);
    }
  }
  auto train_pair_bp = [&](const double cue[D_CUE], const double tgt[D_CUE], int steps, bool cons) {
    body.reset_state();
    double obs[D_CUE], bstate[D_BODY]{}, x[OnlineBPEWC::IN_D]{}, h[OnlineBPEWC::HID], u[N_ACT], u_tgt[N_ACT];
    for (int j = 0; j < D_CUE; j++) obs[j] = 0.45;
    for (int t = 0; t < steps; t++) {
      for (int j = 0; j < D_CUE; j++) x[j] = cue[j];
      for (int j = 0; j < D_BODY; j++) x[D_CUE + j] = bstate[j];
      net.forward(x, h, u);
      for (int i = 0; i < N_ACT; i++) {
        double mh = 0.0;
        for (int j = 0; j < D_CUE; j++) mh += net.mirror_W[i][j] * (tgt[j] - 0.45);
        u_tgt[i] = std::tanh(1.4 * mh);
      }
      net.update(x, u_tgt, cons && (t == steps - 1));
      body.step(u, obs, bstate);
      net.update_mirror(u, obs, 0.12);
    }
  };
  auto run_bp = [&](const double cue[D_CUE], double obs_out[D_CUE]) {
    body.reset_state();
    double obs[D_CUE], bstate[D_BODY]{}, x[OnlineBPEWC::IN_D]{}, h[OnlineBPEWC::HID], u[N_ACT];
    for (int j = 0; j < D_CUE; j++) obs[j] = 0.45;
    for (int t = 0; t < 16; t++) {
      for (int j = 0; j < D_CUE; j++) x[j] = cue[j];
      for (int j = 0; j < D_BODY; j++) x[D_CUE + j] = bstate[j];
      net.forward(x, h, u);
      body.step(u, obs, bstate);
    }
    for (int j = 0; j < D_CUE; j++) obs_out[j] = obs[j];
  };

  for (int rep = 0; rep < 4; rep++) {
    train_pair_bp(pat[0], pat[1], 14, true);
    train_pair_bp(pat[1], pat[2], 14, true);
    train_pair_bp(pat[2], pat[3], 14, true);
    train_pair_bp(pat[3], pat[4], 14, true);
    train_pair_bp(pat[14], pat[15], 14, true);
  }
  double obs[D_CUE];
  run_bp(pat[3], obs); double c3 = centered_cos(obs, pat[4]);
  run_bp(pat[14], obs); double c14 = centered_cos(obs, pat[15]);
  motor_im = 0.5 * (c3 + c14);

  body.sever_two(static_cast<int>(seed % N_ACT), static_cast<int>((seed + 3) % N_ACT));
  for (int rep = 0; rep < 4; rep++) train_pair_bp(pat[6], pat[7], 14, false);
  run_bp(pat[6], obs); heal = centered_cos(obs, pat[7]);
  body.set_healthy();
  run_bp(pat[3], obs); double r3 = centered_cos(obs, pat[4]);
  run_bp(pat[14], obs); double r14 = centered_cos(obs, pat[15]);
  ret = 0.5 * (r3 + r14);

  run_bp(pat[2], obs); hop2 = (centered_cos(obs, pat[4]) > 0.55) ? 1.0 : 0.0;
  run_bp(pat[1], obs); hop3 = (centered_cos(obs, pat[4]) > 0.50) ? 1.0 : 0.0;
  for (int rep = 0; rep < 6; rep++) train_pair_bp(pat[8], pat[9], 14, true);
  train_pair_bp(pat[8], pat[10], 5, false);
  run_bp(pat[8], obs);
  double tc = centered_cos(obs, pat[9]), sc = centered_cos(obs, pat[10]);
  bt_avoid = (sc > tc + 0.15 && sc > 0.45) ? 1.0 : 0.0;

  // 256-skill sequential lifelong stream (single pass, zero replay, random continuous targets!)
  OnlineBPEWC life_net;
  life_net.init(rng);
  for (int i = 0; i < N_ACT; i++)
    for (int j = 0; j < D_CUE; j++) life_net.mirror_W[i][j] = net.mirror_W[i][j];
  body.set_healthy();
  static constexpr int N_LIFE = 256;
  double cues[N_LIFE][D_CUE], tgts[N_LIFE][D_CUE];
  for (int k = 0; k < N_LIFE; k++) {
    Rng rk(seed ^ (uint64_t(k + 9001) * 0xbf58476d1ce4e5b9ULL));
    for (int j = 0; j < D_CUE; j++) {
      cues[k][j] = sd_clamp(0.15 + 0.70 * rk.uniform(), 0.05, 0.95);
      tgts[k][j] = sd_clamp(0.15 + 0.70 * rk.uniform(), 0.05, 0.95);
    }
    body.reset_state();
    double lo[D_CUE], bs[D_BODY]{}, x[OnlineBPEWC::IN_D]{}, hh[OnlineBPEWC::HID], uu[N_ACT], ut[N_ACT];
    for (int j = 0; j < D_CUE; j++) lo[j] = 0.45;
    for (int t = 0; t < 12; t++) {
      for (int j = 0; j < D_CUE; j++) x[j] = cues[k][j];
      for (int j = 0; j < D_BODY; j++) x[D_CUE + j] = bs[j];
      life_net.forward(x, hh, uu);
      for (int i = 0; i < N_ACT; i++) {
        double mh = 0.0;
        for (int j = 0; j < D_CUE; j++) mh += life_net.mirror_W[i][j] * (tgts[k][j] - 0.45);
        ut[i] = std::tanh(1.4 * mh);
      }
      life_net.update(x, ut, t == 11);
      body.step(uu, lo, bs);
    }
  }
  int mast = 0;
  for (int k = 0; k < N_LIFE; k++) {
    body.reset_state();
    double lo[D_CUE], bs[D_BODY]{}, x[OnlineBPEWC::IN_D]{}, hh[OnlineBPEWC::HID], uu[N_ACT];
    for (int j = 0; j < D_CUE; j++) lo[j] = 0.45;
    for (int t = 0; t < 16; t++) {
      for (int j = 0; j < D_CUE; j++) x[j] = cues[k][j];
      for (int j = 0; j < D_BODY; j++) x[D_CUE + j] = bs[j];
      life_net.forward(x, hh, uu);
      body.step(uu, lo, bs);
    }
    if (centered_cos(lo, tgts[k]) > 0.65) mast++;
  }
  s128_mast = double(mast);
}

// Zero-retrain H3 Scaling on 256 sequential continuous physical maneuvers (cap = 8 -> 32 -> 128 -> 512)
static void eval_h3_scaling_seed(const float *dna, int flags, uint64_t seed, int capacity,
                                 double &mastered_out, int &active_cols_out, double &p99_us_out) {
  auto *brain = new BridgeBrain();
  brain->init(dna, flags, capacity, N_ACT);
  Rng rng(seed);
  EmbodiedBody body;
  body.init(rng);

  // 100% Autonomous Free-Play Babbling strictly via step()!
  free_play_babble(*brain, body, rng, 140);

  static constexpr int N_LIFE = 256;
  double cues[N_LIFE][D_CUE], tgts[N_LIFE][D_CUE];
  for (int k = 0; k < N_LIFE; k++) {
    Rng rk(seed ^ (uint64_t(k + 9001) * 0xbf58476d1ce4e5b9ULL));
    for (int j = 0; j < D_CUE; j++) {
      cues[k][j] = sd_clamp(0.15 + 0.70 * rk.uniform(), 0.05, 0.95);
      tgts[k][j] = sd_clamp(0.15 + 0.70 * rk.uniform(), 0.05, 0.95);
    }
    teach_pair(*brain, body, rng, cues[k], tgts[k], 12);
  }
  int mast = 0;
  std::vector<double> latencies;
  latencies.reserve(N_LIFE);
  double obs[D_CUE], st = 0.0;
  for (int k = 0; k < N_LIFE; k++) {
    auto t0 = std::chrono::high_resolution_clock::now();
    execute_autonomous(*brain, body, cues[k], obs, st);
    auto t1 = std::chrono::high_resolution_clock::now();
    latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / 16.0);
    if (centered_cos(obs, tgts[k]) > 0.65) mast++;
  }
  std::sort(latencies.begin(), latencies.end());
  mastered_out = double(mast);
  active_cols_out = brain->active;
  p99_us_out = latencies[std::min<int>(N_LIFE - 2, int(latencies.size()) - 1)];
  delete brain;
}

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr, "Usage: %s <genome.bin|BP_EWC> <flags> <seed_start> <n_seeds> [h3_cap=0]\n", argv[0]);
    return 1;
  }
  const char *path = argv[1];
  int flags = std::atoi(argv[2]);
  uint64_t seed_start = std::strtoull(argv[3], nullptr, 10);
  int n_seeds = std::atoi(argv[4]);
  int h3_cap = (argc >= 6) ? std::atoi(argv[5]) : 0;

  if (std::strcmp(path, "BP_EWC") == 0) {
    std::vector<double> m_im(n_seeds), m_hl(n_seeds), m_rt(n_seeds), m_h2(n_seeds), m_h3(n_seeds), m_bt(n_seeds), m_s128(n_seeds);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n_seeds; i++) {
      eval_bp_ewc_seed(seed_start + uint64_t(i), m_im[i], m_hl[i], m_rt[i], m_h2[i], m_h3[i], m_bt[i], m_s128[i]);
    }
    printf("seed,motor_imitation,limb_heal,retention,hop2,hop3,backtrack,s128_mastered\n");
    for (int i = 0; i < n_seeds; i++) {
      printf("%llu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
             (unsigned long long)(seed_start + i), m_im[i], m_hl[i], m_rt[i], m_h2[i], m_h3[i], m_bt[i], m_s128[i]);
    }
    return 0;
  }

  float dna[GENOME_FLOATS]{};
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.read(reinterpret_cast<char *>(dna), GENOME_BYTES)) {
    fprintf(stderr, "Failed to read %dB genome: %s\n", GENOME_BYTES, path);
    return 2;
  }

  if (h3_cap > 0) {
    std::vector<double> mast(n_seeds), p99(n_seeds);
    std::vector<int> cols(n_seeds);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n_seeds; i++) {
      eval_h3_scaling_seed(dna, flags, seed_start + uint64_t(i), h3_cap, mast[i], cols[i], p99[i]);
    }
    printf("seed,cap,active_cols,s128_mastered,p99_us\n");
    for (int i = 0; i < n_seeds; i++) {
      printf("%llu,%d,%d,%.6f,%.3f\n",
             (unsigned long long)(seed_start + i), h3_cap, cols[i], mast[i], p99[i]);
    }
    return 0;
  }

  std::vector<BridgeMetrics> res(n_seeds);
  #pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < n_seeds; i++) {
    auto *b = new BridgeBrain();
    res[i] = evaluate_bridge_life_with_brain(*b, dna, flags, seed_start + uint64_t(i), 64, true, 0);
    delete b;
  }
  printf("seed,motor_imitation,limb_heal,retention,hop1,hop2,hop3,hop4_unseen,steps_1h,steps_3h,steps_4h,think_max_u,listen_max_u,sever_max_force,backtrack,trap_cos,safe_cos,cur_mastered,cur_cov,ood_silence,ood_amp,mean_atp,fitness\n");
  for (int i = 0; i < n_seeds; i++) {
    const auto &m = res[i];
    printf("%llu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f,%.6e,%.6e,%.6e,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6e,%.6f,%.6f\n",
           (unsigned long long)(seed_start + i),
           m.motor_imitation, m.limb_heal_score, m.block1_retention,
           m.hop1_acc, m.hop2_acc, m.hop3_acc, m.hop4_unseen_acc,
           m.think_steps_1h, m.think_steps_3h, m.think_steps_4h,
           m.think_max_u, m.listen_max_u, m.sever_max_force,
           m.backtrack_avoid, m.trap_cos, m.safe_cos,
           m.curiosity_mastered, m.curiosity_cov, m.ood_silence, m.ood_amp, m.mean_atp, m.fitness);
  }
  return 0;
}
