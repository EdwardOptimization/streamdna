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

  // Autonomous Counterfactual Dreaming (ZERO CEM, ZERO argmax, ZERO external value formula!):
  // Basal ganglia G_omega continuously gates safe trajectories (`g_motor > 0`) vs vetoes danger (`g_motor == 0`),
  // natively engaging C_theta exploration (`free_factor = 1 - g_motor`) until a safe detour opens the gate!
  Real u_final[2] = {Real(0), Real(0)};
  int used = K_cycles;
  for (int cy = 0; cy < K_cycles; cy++) {
    // 1) Propose premotor candidate while observing real view v_t
    run_anchor();
    Real u_cand[2] = {ctx->brain.x_hat[0][dv + 0] * inv_u, ctx->brain.x_hat[0][dv + 1] * inv_u};
    // When previous plan was vetoed (cy > 0 => g_motor == 0), premotor cortex explores a fresh continuous motor intention!
    if (cy > 0) {
      Real explore = Real(0.85) * (Real(1) - ctx->brain.g_motor);
      u_cand[0] += explore * ctx->rng.normal();
      u_cand[1] += explore * ctx->rng.normal();
    }
    project_u_ball(u_cand);

    // 2) Internal efference copy tick `[v_t, u_cand]` (action NOT sent to physical actuators!)
    for (int i = 0; i < dv; i++) { ctx->x0[i] = view_t[i]; ctx->m0[i] = Real(1); }
    ctx->x0[dv + 0] = ctx->u_scale * u_cand[0];
    ctx->x0[dv + 1] = ctx->u_scale * u_cand[1];
    ctx->m0[dv + 0] = Real(1);
    ctx->m0[dv + 1] = Real(1);
    ctx->brain.step_stream(ctx->dna, ctx->x0.data(), ctx->m0.data(), Real(0), ctx->xout.data(), ctx->rng, false);
    if (ctx->brain.g_motor <= Real(0)) continue;

    // 3) Closed-eye motor-conditioned cortical rollout (`ext_mask[view] = 0`, premotor efference copy active!)
    bool safe = true;
    std::memset(ctx->x0.data(), 0, (size_t)dv * sizeof(Real));
    std::memset(ctx->m0.data(), 0, (size_t)dv * sizeof(Real));
    ctx->x0[dv + 0] = ctx->u_scale * u_cand[0];
    ctx->x0[dv + 1] = ctx->u_scale * u_cand[1];
    ctx->m0[dv + 0] = Real(1);
    ctx->m0[dv + 1] = Real(1);
    for (int t = 0; t < H_dream; t++) {
      ctx->brain.step_stream(ctx->dna, ctx->x0.data(), ctx->m0.data(), Real(0), ctx->xout.data(), ctx->rng, false);
      if (ctx->brain.g_motor <= Real(0)) { safe = false; break; }
    }
    if (safe) {
      Real g = ctx->brain.g_motor;
      u_final[0] = g * u_cand[0];
      u_final[1] = g * u_cand[1];
      project_u_ball(u_final);
      used = cy + 1;
      break;
    }
  }
  u_out[0] = u_final[0]; u_out[1] = u_final[1];
  if (cycles_used_out) *cycles_used_out = used;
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
