// ============================================================================
// StreamDNA v7.1 Gate-3 IEEE FP64 C++17 Bridge (Long-Delay Causal Attribution)
// Uses 100% FROZEN core/streamdna_v7.hpp (2,560 B DNA, ZERO W_ep, ZERO W_fam,
// ZERO episodic replay buffer — pure continuous cortical stack!).
// ============================================================================
#define SD7_USE_DOUBLE
#include "../../core/streamdna_v7.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace streamdna7;

struct Gate3Ctx {
  StreamDNAv7 dna;
  StreamBrainV7 brain;
  Rng rng;
  std::vector<Real> real_arena;
  std::vector<uint8_t> flag_arena;
  int dims[SD7_MAX_LAYERS];
  int n_layers, blk_sz;
  Real x0[20], m0[20], xout[20];
};

extern "C" {

void *v7g3_create(const float *dna_f32, int hidden_w, int n_layers, int blk_sz, uint64_t body_seed) {
  auto *ctx = new Gate3Ctx();
  ctx->dna.decode(dna_f32);
  ctx->rng = Rng(body_seed ^ 0x53a1c7e9ULL);
  ctx->n_layers = n_layers;
  ctx->blk_sz = blk_sz;
  ctx->dims[0] = 20; // 16D sensory cue + 4D motor action
  for (int l = 1; l < n_layers; l++) ctx->dims[l] = hidden_w;

  ctx->real_arena.resize(StreamBrainV7::required_real_count(ctx->dims, n_layers));
  ctx->flag_arena.resize(StreamBrainV7::required_flag_bytes(ctx->dims, n_layers, blk_sz));
  ctx->brain.init_arena(ctx->dims, n_layers, blk_sz, ctx->real_arena.data(), ctx->flag_arena.data(), body_seed);
  return ctx;
}

void v7g3_destroy(void *ptr) {
  delete static_cast<Gate3Ctx *>(ptr);
}

void v7g3_reset_blank(void *ptr, uint64_t body_seed) {
  auto *ctx = static_cast<Gate3Ctx *>(ptr);
  ctx->rng = Rng(body_seed ^ 0x53a1c7e9ULL);
  ctx->brain.init_arena(ctx->dims, ctx->n_layers, ctx->blk_sz, ctx->real_arena.data(), ctx->flag_arena.data(), body_seed);
}

// Continuous inter-trial neutral rest (NO reset_state()! Pure neutral blank scene!)
void v7g3_inter_trial(void *ptr, int n_ticks) {
  auto *ctx = static_cast<Gate3Ctx *>(ptr);
  for (int i = 0; i < 20; i++) { ctx->x0[i] = Real(0); ctx->m0[i] = Real(1); }
  for (int t = 0; t < n_ticks; t++) {
    ctx->brain.step_stream(ctx->dna, ctx->x0, ctx->m0, Real(0), ctx->xout, ctx->rng, false);
  }
}

void v7g3_observe(void *ptr, const double *cue16, int action, double valence) {
  auto *ctx = static_cast<Gate3Ctx *>(ptr);
  for (int i = 0; i < 16; i++) { ctx->x0[i] = cue16[i]; ctx->m0[i] = Real(1); }
  for (int a = 0; a < 4; a++) {
    ctx->x0[16 + a] = (a == action) ? Real(1) : Real(0);
    ctx->m0[16 + a] = Real(1);
  }
  ctx->brain.step_stream(ctx->dna, ctx->x0, ctx->m0, valence, ctx->xout, ctx->rng, true);
}

// Pure mental valence probe for candidate action (restores transient membrane state; ZERO weight mutation!)
double v7g3_predict_v(void *ptr, const double *cue16, int action) {
  auto *ctx = static_cast<Gate3Ctx *>(ptr);
  auto &B = ctx->brain;
  const int L = B.n_layers;

  // Save only transient membrane/activity buffers (weights W/M untouched because learn=false)
  std::vector<Real> sav_u, sav_h, sav_hp, sav_rate, sav_xh, sav_xp, sav_ep;
  std::vector<uint8_t> sav_act, sav_actp;
  for (int l = 0; l < L; l++) {
    int D = B.dims[l], NB = B.n_blocks[l];
    sav_u.insert(sav_u.end(), B.u[l], B.u[l] + D);
    sav_h.insert(sav_h.end(), B.h[l], B.h[l] + D);
    sav_hp.insert(sav_hp.end(), B.h_prev[l], B.h_prev[l] + D);
    sav_rate.insert(sav_rate.end(), B.rate[l], B.rate[l] + D);
    sav_xh.insert(sav_xh.end(), B.x_hat[l], B.x_hat[l] + D);
    sav_xp.insert(sav_xp.end(), B.x_pred[l], B.x_pred[l] + D);
    sav_ep.insert(sav_ep.end(), B.err_pred[l], B.err_pred[l] + D);
    sav_act.insert(sav_act.end(), B.block_active[l], B.block_active[l] + NB);
    sav_actp.insert(sav_actp.end(), B.block_active_prev[l], B.block_active_prev[l] + NB);
  }
  Real sav_g = B.g_motor, sav_vh = B.v_hat, sav_vhp = B.v_hat_prev, sav_r0 = B.last_r0;
  Rng sav_rng = ctx->rng;

  // Run 2 mental ticks with `[cue16, e_action]` (`learn = false`)
  for (int i = 0; i < 16; i++) { ctx->x0[i] = cue16[i]; ctx->m0[i] = Real(1); }
  for (int a = 0; a < 4; a++) {
    ctx->x0[16 + a] = (a == action) ? Real(1) : Real(0);
    ctx->m0[16 + a] = Real(1);
  }
  B.step_stream(ctx->dna, ctx->x0, ctx->m0, Real(0), ctx->xout, ctx->rng, false);
  B.step_stream(ctx->dna, ctx->x0, ctx->m0, Real(0), ctx->xout, ctx->rng, false);
  double vh = double(B.v_hat);

  // Restore transient state cleanly
  size_t off_d = 0, off_b = 0;
  for (int l = 0; l < L; l++) {
    int D = B.dims[l], NB = B.n_blocks[l];
    std::memcpy(B.u[l], &sav_u[off_d], (size_t)D * sizeof(Real));
    std::memcpy(B.h[l], &sav_h[off_d], (size_t)D * sizeof(Real));
    std::memcpy(B.h_prev[l], &sav_hp[off_d], (size_t)D * sizeof(Real));
    std::memcpy(B.rate[l], &sav_rate[off_d], (size_t)D * sizeof(Real));
    std::memcpy(B.x_hat[l], &sav_xh[off_d], (size_t)D * sizeof(Real));
    std::memcpy(B.x_pred[l], &sav_xp[off_d], (size_t)D * sizeof(Real));
    std::memcpy(B.err_pred[l], &sav_ep[off_d], (size_t)D * sizeof(Real));
    std::memcpy(B.block_active[l], &sav_act[off_b], (size_t)NB);
    std::memcpy(B.block_active_prev[l], &sav_actp[off_b], (size_t)NB);
    off_d += (size_t)D;
    off_b += (size_t)NB;
  }
  B.g_motor = sav_g; B.v_hat = sav_vh; B.v_hat_prev = sav_vhp; B.last_r0 = sav_r0;
  ctx->rng = sav_rng;
  return vh;
}

int v7g3_choose(void *ptr, const double *cue16, int greedy) {
  auto *ctx = static_cast<Gate3Ctx *>(ptr);
  double v[4];
  for (int a = 0; a < 4; a++) v[a] = v7g3_predict_v(ptr, cue16, a);
  if (!greedy && ctx->rng.uniform() < Real(0.20)) return int(ctx->rng.next_u64() % 4);
  int best = 0;
  double bv = v[0] + (greedy ? 0.0 : 0.05 * double(ctx->rng.normal()));
  for (int a = 1; a < 4; a++) {
    double va = v[a] + (greedy ? 0.0 : 0.05 * double(ctx->rng.normal()));
    if (va > bv) { bv = va; best = a; }
  }
  return best;
}

void v7g3_stats(void *ptr, double *out3) {
  auto *ctx = static_cast<Gate3Ctx *>(ptr);
  out3[0] = ctx->brain.total_blocks_sum > 0 ? double(ctx->brain.active_blocks_sum) / double(ctx->brain.total_blocks_sum) : 0.0;
  out3[1] = double(ctx->brain.max_u_silent);
  out3[2] = double(ctx->brain.v_hat);
}

} // extern "C"
