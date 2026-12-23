// ============================================================================
// Native C++17 FP64 Bridge for Zero-Crutch StreamDNA v5.0 (384 B DNA)
// Drives ONE single StreamOrganism across ALL 5 pillars + Real 3D MuJoCo!
// ============================================================================
#define SD_USE_DOUBLE
#include "../../core/streamdna.hpp"
#include <cstring>

using namespace streamdna;

struct SDv5Context {
  StreamDNA dna;
  StreamOrganism org;
  Rng rng;
  Real max_u_think;

  SDv5Context(const float *raw96, int flat_tau_flag, uint64_t body_seed)
      : rng(body_seed ^ 0xdeadbeefULL), max_u_think(0.0) {
    dna.decode(raw96, flat_tau_flag != 0);
    org.reset_blank(body_seed);
  }
};

extern "C" {

void *sdv5_create(const float *raw96, int flat_tau_flag, uint64_t body_seed) {
  return new SDv5Context(raw96, flat_tau_flag, body_seed);
}

void sdv5_destroy(void *ptr) {
  delete reinterpret_cast<SDv5Context *>(ptr);
}

void sdv5_reset_wm(void *ptr) {
  reinterpret_cast<SDv5Context *>(ptr)->org.reset_temporal_memory();
}

double sdv5_settle(void *ptr, const double *x0_in, double *x0_hat_out,
                   double *l3_h_out, int depth, int use_td, int learn, int freeze_l2) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  Real xh[SD_L0_DIM];
  double r_ood = c->org.settle_cycle(
      c->dna, x0_in, xh, depth, 8, use_td != 0, learn != 0, freeze_l2 != 0);
  if (x0_hat_out) std::memcpy(x0_hat_out, xh, sizeof(double) * SD_L0_DIM);
  if (l3_h_out) std::memcpy(l3_h_out, c->org.L3.h, sizeof(double) * SD_L3_K);
  return r_ood;
}

double sdv5_think_and_gate(void *ptr, const double *x0_ext, double *x0_out,
                           int n_cycles, int use_td) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  Real mut = 0.0;
  double r_ood = c->org.think_and_gate(c->dna, x0_ext, x0_out, mut, n_cycles, use_td != 0);
  if (mut > c->max_u_think) c->max_u_think = mut;
  return r_ood;
}

double sdv5_step_wm(void *ptr, int is_silence, int learn_rec) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  if (is_silence) {
    Real zh[SD_L3_K];
    for (int k = 0; k < SD_L3_K; k++) zh[k] = 0.0;
    return c->org.step_temporal_wm(c->dna, zh, learn_rec != 0);
  }
  return c->org.step_temporal_wm(c->dna, c->org.L3.h, learn_rec != 0);
}

void sdv5_get_tau_profile(void *ptr, double *tau_ms_out) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  for (int k = 0; k < SD_L3_K; k++) {
    Real c_k = Real(k) / Real(SD_L3_K - 1);
    tau_ms_out[k] = 20.0 / c->dna.wm_alpha_of(c_k);
  }
}

void sdv5_learn_flow(void *ptr, const double *view_t, const double *u,
                     const double *view_tp1, double pain_tp1, double comfort_tp1) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  c->org.learn_sensory_flow(c->dna, view_t, u, view_tp1, pain_tp1, comfort_tp1);
}

double sdv5_imagine_flow(void *ptr, const double *view_t, const double *u, double *view_hat) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  Real vh = 0.0;
  c->org.imagine_flow_step(view_t, u, view_hat, vh);
  return vh;
}

void sdv5_dream_continuous(void *ptr, const double *cur_view, int horizon_H,
                           double *u_out, int use_wm) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  Real mut = 0.0;
  c->org.dream_continuous<16, 2, 2>(c->dna, cur_view, horizon_H, c->rng, u_out, mut, use_wm != 0);
  if (mut > c->max_u_think) c->max_u_think = mut;
}

void sdv5_dream_continuous_scaled(void *ptr, const double *cur_view, int horizon_H,
                                  int tier, double *u_out, int use_wm) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  Real mut = 0.0;
  if (tier <= 0)      c->org.dream_continuous<16, 2, 2>(c->dna, cur_view, horizon_H, c->rng, u_out, mut, use_wm != 0);
  else if (tier == 1) c->org.dream_continuous<32, 3, 2>(c->dna, cur_view, horizon_H, c->rng, u_out, mut, use_wm != 0);
  else if (tier == 2) c->org.dream_continuous<64, 4, 2>(c->dna, cur_view, horizon_H, c->rng, u_out, mut, use_wm != 0);
  else                c->org.dream_continuous<128, 4, 2>(c->dna, cur_view, horizon_H, c->rng, u_out, mut, use_wm != 0);
  if (mut > c->max_u_think) c->max_u_think = mut;
}

double sdv5_max_u_think(void *ptr) {
  return reinterpret_cast<SDv5Context *>(ptr)->max_u_think;
}

void sdv5_get_w_val(void *ptr, double *out2) {
  auto *c = reinterpret_cast<SDv5Context *>(ptr);
  out2[0] = c->org.W_val[0];
  out2[1] = c->org.W_val[1];
}

} // extern "C"
