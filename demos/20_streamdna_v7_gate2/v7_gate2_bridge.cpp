// ============================================================================
// StreamDNA v7.1 Gate-2 IEEE FP64 C++17 Bridge (Real 3D MuJoCo Blind Audit)
// Uses 100% FROZEN core/streamdna_v7.hpp (2,560 B DNA, ZERO CEM, ZERO argmax,
// ZERO W_tr, ZERO hand-written value formula, ZERO external mode switches!).
// ============================================================================
#define SD7_USE_DOUBLE
#include "../../core/streamdna_v7.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace streamdna7;

struct Gate2Ctx {
  StreamDNAv7 dna;
  StreamBrainV7 brain;
  Rng rng;
  std::vector<Real> real_arena;
  std::vector<uint8_t> flag_arena;
  std::vector<Real> x0, m0, xout;
  int grid, d_view, d0;
  Real u_scale;
};

static inline void project_u_ball(Real u[2]) {
  Real n = std::sqrt(u[0] * u[0] + u[1] * u[1]);
  if (n > Real(1)) { u[0] /= n; u[1] /= n; }
}

extern "C" {

void *v7g2_create(const float *dna_f32, int grid, int hidden_w, int n_layers, int blk_sz, uint64_t body_seed) {
  auto *ctx = new Gate2Ctx();
  ctx->dna.decode(dna_f32);
  ctx->rng = Rng(body_seed ^ 0x61a8b3c5ULL);
  ctx->grid = grid;
  ctx->d_view = grid * grid * 2;
  ctx->d0 = ctx->d_view + 2;
  ctx->u_scale = Real(0.25) * std::sqrt(Real(ctx->d_view));

  int dims[SD7_MAX_LAYERS];
  dims[0] = ctx->d0;
  for (int l = 1; l < n_layers; l++) dims[l] = hidden_w;

  ctx->real_arena.resize(StreamBrainV7::required_real_count(dims, n_layers));
  ctx->flag_arena.resize(StreamBrainV7::required_flag_bytes(dims, n_layers, blk_sz));
  ctx->brain.init_arena(dims, n_layers, blk_sz, ctx->real_arena.data(), ctx->flag_arena.data(), body_seed);
  ctx->x0.assign(ctx->d0, Real(0));
  ctx->m0.assign(ctx->d0, Real(0));
  ctx->xout.assign(ctx->d0, Real(0));
  return ctx;
}

void v7g2_destroy(void *ptr) {
  delete static_cast<Gate2Ctx *>(ptr);
}

void v7g2_play_step(void *ptr, const double *view_t, const double *u_t, double valence_t) {
  auto *ctx = static_cast<Gate2Ctx *>(ptr);
  for (int i = 0; i < ctx->d_view; i++) {
    ctx->x0[i] = view_t[i];
    ctx->m0[i] = Real(1);
  }
  ctx->x0[ctx->d_view + 0] = ctx->u_scale * u_t[0];
  ctx->x0[ctx->d_view + 1] = ctx->u_scale * u_t[1];
  ctx->m0[ctx->d_view + 0] = Real(1);
  ctx->m0[ctx->d_view + 1] = Real(1);
  ctx->brain.step_stream(ctx->dna, ctx->x0.data(), ctx->m0.data(), valence_t, ctx->xout.data(), ctx->rng, true);
}

void v7g2_decide(void *ptr, const double *view_t, int H_dream, int K_cycles,
                 double *u_out, int *cycles_used_out) {
  auto *ctx = static_cast<Gate2Ctx *>(ptr);
  const int dv = ctx->d_view;
  const Real inv_u = Real(1) / ctx->u_scale;

  auto run_anchor = [&]() {
    for (int i = 0; i < dv; i++) { ctx->x0[i] = view_t[i]; ctx->m0[i] = Real(1); }
    ctx->x0[dv + 0] = Real(0); ctx->x0[dv + 1] = Real(0);
    ctx->m0[dv + 0] = Real(0); ctx->m0[dv + 1] = Real(0);
    ctx->brain.step_stream(ctx->dna, ctx->x0.data(), ctx->m0.data(), Real(0), ctx->xout.data(), ctx->rng, false);
  };

  if (H_dream <= 0) {
    run_anchor();
    Real u[2] = {ctx->xout[dv + 0] * inv_u, ctx->xout[dv + 1] * inv_u};
    project_u_ball(u);
    u_out[0] = u[0]; u_out[1] = u[1];
    if (cycles_used_out) *cycles_used_out = 1;
    return;
  }

  // Autonomous Counterfactual Dreaming (ZERO CEM, ZERO V_eta, ZERO hand-written value formula!):
  // Each imagined trajectory is evaluated purely by frozen StreamBrainV7's own evolved G_omega (`g_motor`).
  // Save transient membrane state so every mental simulation starts cleanly from real state v_t (0 weight mutation!).
  auto &B = ctx->brain;
  const int L = B.n_layers;
  std::vector<Real> sav_u, sav_h, sav_hp, sav_rate, sav_xh, sav_xp;
  std::vector<uint8_t> sav_act, sav_actp;
  for (int l = 0; l < L; l++) {
    int D = B.dims[l], NB = B.n_blocks[l];
    sav_u.insert(sav_u.end(), B.u[l], B.u[l] + D);
    sav_h.insert(sav_h.end(), B.h[l], B.h[l] + D);
    sav_hp.insert(sav_hp.end(), B.h_prev[l], B.h_prev[l] + D);
    sav_rate.insert(sav_rate.end(), B.rate[l], B.rate[l] + D);
    sav_xh.insert(sav_xh.end(), B.x_hat[l], B.x_hat[l] + D);
    sav_xp.insert(sav_xp.end(), B.x_pred[l], B.x_pred[l] + D);
    sav_act.insert(sav_act.end(), B.block_active[l], B.block_active[l] + NB);
    sav_actp.insert(sav_actp.end(), B.block_active_prev[l], B.block_active_prev[l] + NB);
  }
  Real sav_g = B.g_motor, sav_vh = B.v_hat, sav_vhp = B.v_hat_prev, sav_r0 = B.last_r0;

  auto restore_snap = [&]() {
    size_t od = 0, ob = 0;
    for (int l = 0; l < L; l++) {
      int D = B.dims[l], NB = B.n_blocks[l];
      std::memcpy(B.u[l], &sav_u[od], (size_t)D * sizeof(Real));
      std::memcpy(B.h[l], &sav_h[od], (size_t)D * sizeof(Real));
      std::memcpy(B.h_prev[l], &sav_hp[od], (size_t)D * sizeof(Real));
      std::memcpy(B.rate[l], &sav_rate[od], (size_t)D * sizeof(Real));
      std::memcpy(B.x_hat[l], &sav_xh[od], (size_t)D * sizeof(Real));
      std::memcpy(B.x_pred[l], &sav_xp[od], (size_t)D * sizeof(Real));
      std::memcpy(B.block_active[l], &sav_act[ob], (size_t)NB);
      std::memcpy(B.block_active_prev[l], &sav_actp[ob], (size_t)NB);
      od += (size_t)D; ob += (size_t)NB;
    }
    B.g_motor = sav_g; B.v_hat = sav_vh; B.v_hat_prev = sav_vhp; B.last_r0 = sav_r0;
  };

  Real u_final[2] = {Real(0), Real(0)};
  Real best_go = Real(-1e9);
  bool any_safe = false;
  for (int cy = 0; cy < K_cycles; cy++) {
    restore_snap();
    Real u_cand[2];
    if (cy == 0) {
      run_anchor();
      u_cand[0] = B.x_hat[0][dv + 0] * inv_u;
      u_cand[1] = B.x_hat[0][dv + 1] * inv_u;
      if (u_cand[0] * u_cand[0] + u_cand[1] * u_cand[1] < Real(1e-4)) {
        u_cand[0] = Real(0.8) * ctx->rng.normal();
        u_cand[1] = Real(0.8) * ctx->rng.normal();
      }
      restore_snap();
    } else {
      u_cand[0] = Real(0.85) * ctx->rng.normal();
      u_cand[1] = Real(0.85) * ctx->rng.normal();
    }
    project_u_ball(u_cand);

    // Autoregressive mental imagination (`H_dream` ticks):
    // G_omega (`g_motor == 0`) vetoes danger; brain's own grounded `g_motor * v_hat` scores safe trajectories (ZERO hand-written formula!)
    Real go_sum = Real(0);
    bool ok_tr = true;
    for (int t = 0; t < H_dream; t++) {
      for (int i = 0; i < dv; i++) {
        ctx->x0[i] = (t == 0) ? view_t[i] : sd7_clamp(B.x_hat[0][i], Real(0), Real(1));
        ctx->m0[i] = Real(1);
      }
      ctx->x0[dv + 0] = ctx->u_scale * u_cand[0];
      ctx->x0[dv + 1] = ctx->u_scale * u_cand[1];
      ctx->m0[dv + 0] = Real(1);
      ctx->m0[dv + 1] = Real(1);
      B.step_stream(ctx->dna, ctx->x0.data(), ctx->m0.data(), Real(0), ctx->xout.data(), ctx->rng, false);
      if (B.g_motor <= Real(0)) { ok_tr = false; break; }
      go_sum += B.g_motor * B.v_hat;
    }
    if (ok_tr && go_sum > best_go) {
      best_go = go_sum;
      any_safe = true;
      u_final[0] = u_cand[0];
      u_final[1] = u_cand[1];
    }
  }
  if (!any_safe) { u_final[0] = Real(0); u_final[1] = Real(0); }
  restore_snap();
  // Commit chosen waking perception+action continuously into waking cortical state (learn=false)
  for (int i = 0; i < dv; i++) { ctx->x0[i] = view_t[i]; ctx->m0[i] = Real(1); }
  ctx->x0[dv + 0] = ctx->u_scale * u_final[0];
  ctx->x0[dv + 1] = ctx->u_scale * u_final[1];
  ctx->m0[dv + 0] = Real(1);
  ctx->m0[dv + 1] = Real(1);
  B.step_stream(ctx->dna, ctx->x0.data(), ctx->m0.data(), Real(0), ctx->xout.data(), ctx->rng, false);

  u_out[0] = u_final[0]; u_out[1] = u_final[1];
  if (cycles_used_out) *cycles_used_out = K_cycles;
}

void v7g2_stats(void *ptr, double *out5) {
  auto *ctx = static_cast<Gate2Ctx *>(ptr);
  int ub = 0, tb = 0;
  for (int l = 1; l < ctx->brain.n_layers; l++) {
    tb += ctx->brain.n_blocks[l];
    for (int b = 0; b < ctx->brain.n_blocks[l]; b++) if (ctx->brain.block_used[l][b]) ub++;
  }
  out5[0] = tb > 0 ? double(ub) / double(tb) : 0.0;
  out5[1] = ctx->brain.total_blocks_sum > 0 ? double(ctx->brain.active_blocks_sum) / double(ctx->brain.total_blocks_sum) : 0.0;
  out5[2] = double(ctx->brain.max_u_silent);
  out5[3] = double(ctx->brain.v_hat);
  out5[4] = double(ctx->brain.g_motor);
}

} // extern "C"
