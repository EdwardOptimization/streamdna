// ============================================================================
// Native C++17 FP64 Bridge for StreamDNA v6.0 (EXACTLY 1,024 B = 1.0 KB DNA)
// Drives ONE single StreamOrganismV6 across ALL 5 pillars + Real 3D MuJoCo
// 3-Axis Positive Scaling (9x9 & 13x13, Play=288..1200, K=16..128, Heavy 2.5x)!
// ============================================================================
#define SD6_USE_DOUBLE
#include "../../core/streamdna_v6.hpp"
#include <cstring>

using namespace streamdna6;

struct SDv6Context {
  StreamDNAv6 dna;
  StreamOrganismV6 org;
  Rng rng;
  Real max_u_think;

  SDv6Context(const float *raw256, int flat_tau_flag, uint64_t body_seed)
      : rng(body_seed ^ 0xdeadbeefULL), max_u_think(0.0) {
    dna.decode(raw256, flat_tau_flag != 0);
    org.reset_blank(body_seed);
  }
};

extern "C" {

void *sdv6_create(const float *raw256, int flat_tau_flag, uint64_t body_seed) {
  return new SDv6Context(raw256, flat_tau_flag, body_seed);
}
void sdv6_destroy(void *ptr) { delete reinterpret_cast<SDv6Context *>(ptr); }
void sdv6_reset_wm(void *ptr) { reinterpret_cast<SDv6Context *>(ptr)->org.reset_temporal_memory(); }

double sdv6_settle(void *ptr, const double *x0_in, double *x0_hat_out,
                   double *l3_h_out, int *ticks_out, int depth, int use_td, int learn, int freeze_l2) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  Real xh[SD6_L0_DIM];
  double r_ood = c->org.settle_cycle(
      c->dna, x0_in, xh, depth, 8, use_td != 0, learn != 0, freeze_l2 != 0);
  if (x0_hat_out) std::memcpy(x0_hat_out, xh, sizeof(double) * SD6_L0_DIM);
  if (l3_h_out) std::memcpy(l3_h_out, c->org.L3.h, sizeof(double) * SD6_L3_K);
  if (ticks_out) *ticks_out = c->org.last_settle_ticks;
  return r_ood;
}

double sdv6_think_and_gate(void *ptr, const double *x0_ext, double *x0_out, int n_cycles, int use_td) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  Real mut = 0.0;
  double r_ood = c->org.think_and_gate(c->dna, x0_ext, x0_out, mut, n_cycles, use_td != 0);
  if (mut > c->max_u_think) c->max_u_think = mut;
  return r_ood;
}

double sdv6_step_wm(void *ptr, int is_silence, int learn_rec) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  if (is_silence) {
    Real zh[SD6_L3_K];
    for (int k = 0; k < SD6_L3_K; k++) zh[k] = 0.0;
    return c->org.step_temporal_wm(c->dna, zh, learn_rec != 0);
  }
  return c->org.step_temporal_wm(c->dna, c->org.L3.h, learn_rec != 0);
}

void sdv6_get_tau_profile(void *ptr, double *tau_ms_out) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  for (int k = 0; k < SD6_L3_K; k++) {
    Real c_k = Real(k) / Real(SD6_L3_K - 1);
    tau_ms_out[k] = 20.0 / c->dna.wm_alpha_of(c_k);
  }
}

void sdv6_learn_play(void *ptr, const double *vt, const double *u, const double *vtp1, double pw, double cw) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  c->org.learn_play_step(c->dna, vt, u, vtp1, pw, cw);
}

void sdv6_encode_init(void *ptr, const double *vt, double *z_out) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  c->org.encode_init(c->dna, vt, z_out);
}

void sdv6_imagine(void *ptr, const double *zc, const double *u, double *zn) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  c->org.imagine_step(c->dna, zc, u, zn);
}

void sdv6_dream(void *ptr, const double *vt, int H, int tier, double *u_out, int *tel_out3, int use_wm) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  Real mut = 0.0;
  ThinkTelemetry tel{0, 0, 0};
  bool uw = (use_wm != 0);
  if (tier <= 0)      c->org.dream_anytime<16, 2, 3>(c->dna, vt, H, c->rng, u_out, mut, &tel, uw);
  else if (tier == 1) c->org.dream_anytime<32, 3, 3>(c->dna, vt, H, c->rng, u_out, mut, &tel, uw);
  else if (tier == 2) c->org.dream_anytime<64, 4, 3>(c->dna, vt, H, c->rng, u_out, mut, &tel, uw);
  else                c->org.dream_anytime<128, 4, 3>(c->dna, vt, H, c->rng, u_out, mut, &tel, uw);
  if (mut > c->max_u_think) c->max_u_think = mut;
  if (tel_out3) {
    tel_out3[0] = tel.rounds_used;
    tel_out3[1] = tel.rollouts_used;
    tel_out3[2] = tel.settle_ticks_used;
  }
}

double sdv6_max_u_think(void *ptr) { return reinterpret_cast<SDv6Context *>(ptr)->max_u_think; }

void sdv6_inspect(void *ptr, double *out4) {
  auto *c = reinterpret_cast<SDv6Context *>(ptr);
  out4[0] = c->org.W_val[0];
  out4[1] = c->org.W_val[1];
  double wm = 0.0;
  for (int r = 0; r < SD6_FLOW_H; r++)
    for (int col = 0; col < SD6_FLOW_W; col++)
      for (int i = 0; i < SD6_TR_IN; i++) {
        double a = std::abs(c->org.W_tr[r][col][i]);
        if (a > wm) wm = a;
      }
  out4[2] = wm;
  out4[3] = c->dna.think_conv_eps;
}

} // extern "C"
