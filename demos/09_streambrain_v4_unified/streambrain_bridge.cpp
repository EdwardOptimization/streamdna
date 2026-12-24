// ============================================================================
// Native C++17 FP64 Bridge for Grand-Unified StreamBrain v4.0 (Demo 09)
// Drives ONE single StreamBrain instance across ALL 5 pillars + Real 3D MuJoCo!
// ============================================================================
#define SB4_USE_DOUBLE
#include "../../core/stream_brain.hpp"
#include <cstring>
#include <cmath>

using namespace streambrain;

struct SB4Context {
  StreamBrainDNA dna;
  StreamBrain brain;
  Real pred_delta[SB4_N_ACT][4];
  Real max_u_think;

  SB4Context(const float *raw128, int flat_tau_flag, uint64_t body_seed) {
    dna.decode(raw128, flat_tau_flag != 0);
    brain.reset_blank(body_seed);
    for (int a = 0; a < SB4_N_ACT; a++)
      for (int j = 0; j < 4; j++) pred_delta[a][j] = 0.0;
    max_u_think = 0.0;
  }
};

extern "C" {

void *sb4_create(const float *raw128, int flat_tau_flag, uint64_t body_seed) {
  return new SB4Context(raw128, flat_tau_flag, body_seed);
}

void sb4_destroy(void *ptr) {
  delete reinterpret_cast<SB4Context *>(ptr);
}

void sb4_reset_blank(void *ptr, uint64_t body_seed) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  c->brain.reset_blank(body_seed);
  c->max_u_think = 0.0;
}

void sb4_reset_wm(void *ptr) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  c->brain.reset_temporal_memory();
}

// Unified settle_cycle exposed to Python/MuJoCo (any combination of vis/aud/bod/mot may be active or zero!)
double sb4_settle(void *ptr,
                  const double *vis_in, const double *aud_in,
                  const double *bod_in, const double *mot_in,
                  double *vis_hat, double *aud_hat,
                  double *bod_hat, double *mot_hat,
                  int depth, int use_td, int learn, int freeze_l2) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  BoundaryFrame in, pred;
  in.zero();
  if (vis_in) std::memcpy(in.vis, vis_in, sizeof(double) * SB4_VIS_DIM);
  if (aud_in) std::memcpy(in.aud, aud_in, sizeof(double) * SB4_AUD_DIM);
  if (bod_in) std::memcpy(in.bod, bod_in, sizeof(double) * SB4_BOD_DIM);
  if (mot_in) std::memcpy(in.mot, mot_in, sizeof(double) * SB4_MOT_DIM);

  double r_ood = c->brain.settle_cycle(
      c->dna, in, pred, depth, 8, use_td != 0, learn != 0, freeze_l2 != 0);

  if (vis_hat) std::memcpy(vis_hat, pred.vis, sizeof(double) * SB4_VIS_DIM);
  if (aud_hat) std::memcpy(aud_hat, pred.aud, sizeof(double) * SB4_AUD_DIM);
  if (bod_hat) std::memcpy(bod_hat, pred.bod, sizeof(double) * SB4_BOD_DIM);
  if (mot_hat) std::memcpy(mot_hat, pred.mot, sizeof(double) * SB4_MOT_DIM);
  return r_ood;
}

void sb4_train_vis_cls(void *ptr, int target_cls, double lr_mult) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  c->brain.train_vis_cls(c->dna, target_cls, lr_mult);
}

int sb4_predict_vis_cls(void *ptr) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  return c->brain.predict_vis_cls();
}

// 1-hop or 2-hop silent reading / motor action generation (tracks exact max|u_think| === 0.0!)
double sb4_read_and_act(void *ptr,
                        const double *vis_in, const double *aud_in,
                        double *mot_out,
                        int allow_inner_loop, int use_td) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  BoundaryFrame in;
  in.zero();
  if (vis_in) std::memcpy(in.vis, vis_in, sizeof(double) * SB4_VIS_DIM);
  if (aud_in) std::memcpy(in.aud, aud_in, sizeof(double) * SB4_AUD_DIM);
  Real mut = 0.0;
  double r_ood = c->brain.read_and_act(
      c->dna, in, mot_out, mut, allow_inner_loop != 0, use_td != 0);
  if (mut > c->max_u_think) c->max_u_think = mut;
  return r_ood;
}

// Continuous L3 temporal morphogen step (pass is_silence=1 to feed zero_h during silent delay!)
double sb4_step_wm(void *ptr, int is_silence, int learn_lat) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  if (is_silence) {
    Real zh[SB4_L3_K];
    for (int k = 0; k < SB4_L3_K; k++) zh[k] = 0.0;
    return c->brain.step_temporal_wm(c->dna, zh, learn_lat != 0);
  }
  return c->brain.step_temporal_wm(c->dna, c->brain.L3.h, learn_lat != 0);
}

// Inspect emergent L3 morphogen timescale profile tau(c_k) = 20 ms / alpha(c_k)
void sb4_get_tau_profile(void *ptr, double *tau_ms_out) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  for (int k = 0; k < SB4_L3_K; k++) {
    Real c_k = Real(k) / Real(SB4_L3_K - 1);
    tau_ms_out[k] = 20.0 / c->dna.wm_alpha_of(c_k);
  }
}

// Cache top-down predicted 3D physics delta for all 6 motor channels via unified cortex!
void sb4_cache_physics(void *ptr, double *out_6x4, int use_td) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  c->brain.cache_imagined_physics(c->dna, c->pred_delta, use_td != 0);
  if (out_6x4) {
    for (int a = 0; a < SB4_N_ACT; a++)
      for (int j = 0; j < 4; j++) out_6x4[a * 4 + j] = c->pred_delta[a][j];
  }
}

// Counterfactual Dream Mode action selection inside top-down predicted physics (u_think === 0.0!)
int sb4_dream_select(void *ptr,
                     double px, double py, double pyaw,
                     double gx, double gy,
                     const double *haz_flat, int n_haz, double y_wall,
                     int horizon_H) {
  auto *c = reinterpret_cast<SB4Context *>(ptr);
  Hazard haz[8];
  int nh = n_haz < 8 ? n_haz : 8;
  for (int i = 0; i < nh; i++) {
    haz[i].x = haz_flat[i * 3 + 0];
    haz[i].y = haz_flat[i * 3 + 1];
    haz[i].r = haz_flat[i * 3 + 2];
  }
  Real mut = 0.0;
  int a = c->brain.dream_select_action(
      c->dna, c->pred_delta, px, py, pyaw, gx, gy, haz, nh, y_wall, horizon_H, mut);
  if (mut > c->max_u_think) c->max_u_think = mut;
  return a;
}

double sb4_max_u_think(void *ptr) {
  return reinterpret_cast<SB4Context *>(ptr)->max_u_think;
}

} // extern "C"
