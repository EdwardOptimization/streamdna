// ============================================================================
// StreamDNA v8.0 Gate-3 IEEE FP64 C++17 Bridge (Forward-Only Gated Motor Act)
// ZERO state-rewind counterfactual planning! ZERO oracle access!
// Actions are emitted directly on gated external motor wires x0_out[16..19] =
// g_motor * x_hat[0][16..19] in continuous forward time (0 runtime malloc!).
// ============================================================================
#define SD8_USE_DOUBLE
#include "../../core/streamdna_v8.hpp"
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

using namespace streamdna8;

static std::atomic<bool> g_arm{false};
static std::atomic<uint64_t> g_allocs{0};
void *operator new(std::size_t sz) {
  if (g_arm.load(std::memory_order_relaxed)) g_allocs.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct Gate3CtxV8 {
  StreamDNAv8 dna;
  StreamDNAv8 dna_closed_gate; // Identical DNA with internal motor-gate head zeroed -> g_motor == 0.0 inside step_stream()!
  StreamBrainV8 brain;
  Rng rng;
  std::vector<Real> real_arena;
  std::vector<uint8_t> flag_arena;
  int dims[SD8_MAX_LAYERS];
  int n_layers, blk_sz;
  Real x0[20], m0[20], xout[20];
};

extern "C" {
void v8g3_arm_alloc(int a) { if (a) g_allocs.store(0); g_arm.store(a != 0); }
uint64_t v8g3_get_allocs() { return g_allocs.load(); }

void *v8g3_create(const float *dna_f32, int hidden_w, int n_layers, int blk_sz, uint64_t seed) {
  auto *ctx = new Gate3CtxV8();
  ctx->dna.decode(dna_f32);
  ctx->dna_closed_gate = ctx->dna;
#if SD8_PURE_2CELL
  for (int h = 0; h < 32; h++) ctx->dna_closed_gate.c_theta[320 + 7 * 32 + h] = Real(0);
#else
  for (int h = 0; h < 16; h++) ctx->dna_closed_gate.g_omega[96 + h] = Real(0);
#endif
  ctx->rng = Rng(seed ^ 0x31415926ULL);
  ctx->n_layers = n_layers; ctx->blk_sz = blk_sz;
  ctx->dims[0] = 20;
  for (int l = 1; l < n_layers; l++) ctx->dims[l] = hidden_w;
  ctx->real_arena.resize(StreamBrainV8::required_real_count(ctx->dims, n_layers));
  ctx->flag_arena.resize(StreamBrainV8::required_flag_bytes(ctx->dims, n_layers, blk_sz));
  ctx->brain.init_arena(ctx->dims, n_layers, blk_sz, ctx->real_arena.data(), ctx->flag_arena.data(), seed);
  return ctx;
}

void v8g3_destroy(void *ptr) { delete static_cast<Gate3CtxV8 *>(ptr); }

void v8g3_reset_blank(void *ptr, uint64_t seed) {
  auto *ctx = static_cast<Gate3CtxV8 *>(ptr);
  ctx->rng = Rng(seed ^ 0x27182818ULL);
  ctx->brain.init_arena(ctx->dims, ctx->n_layers, ctx->blk_sz, ctx->real_arena.data(), ctx->flag_arena.data(), seed);
}

void v8g3_inter_trial(void *ptr, int n_ticks) {
  auto *ctx = static_cast<Gate3CtxV8 *>(ptr);
  for (int i = 0; i < 20; i++) { ctx->x0[i] = Real(0); ctx->m0[i] = Real(1); }
  for (int t = 0; t < n_ticks; t++)
    ctx->brain.step_stream(ctx->dna, ctx->x0, ctx->m0, Real(0), ctx->xout, ctx->rng, false);
}

void v8g3_observe(void *ptr, const double *cue16, int action, double valence) {
  auto *ctx = static_cast<Gate3CtxV8 *>(ptr);
  for (int i = 0; i < 16; i++) { ctx->x0[i] = cue16[i]; ctx->m0[i] = Real(1); }
  for (int a = 0; a < 4; a++) { ctx->x0[16 + a] = (a == action) ? Real(1) : Real(0); ctx->m0[16 + a] = Real(1); }
  ctx->brain.step_stream(ctx->dna, ctx->x0, ctx->m0, valence, ctx->xout, ctx->rng, true);
}

// Forward-only gated external motor readout (ZERO state rewind!).
// Presents cue16 on wires 0..15 (mask=1), leaves motor wires 16..19 unclamped (mask=0),
// and reads gated motor output x0_out[16..19] = g_motor * x_hat[0][16..19].
// When force_close_gate != 0, runs with internal motor-gate head zeroed so `g_motor == 0.0`
// genuinely inside `step_stream()` (NOT a post-hoc overwrite of out4!).
void v8g3_act(void *ptr, const double *cue16, int force_close_gate, double *out4) {
  auto *ctx = static_cast<Gate3CtxV8 *>(ptr);
  const StreamDNAv8 &d_use = force_close_gate ? ctx->dna_closed_gate : ctx->dna;
  for (int i = 0; i < 16; i++) { ctx->x0[i] = cue16[i]; ctx->m0[i] = Real(1); }
  for (int a = 0; a < 4; a++) { ctx->x0[16 + a] = Real(0); ctx->m0[16 + a] = Real(0); }
  ctx->brain.step_stream(d_use, ctx->x0, ctx->m0, Real(0), ctx->xout, ctx->rng, false);
  ctx->brain.step_stream(d_use, ctx->x0, ctx->m0, Real(0), ctx->xout, ctx->rng, false);
  for (int a = 0; a < 4; a++) out4[a] = ctx->xout[16 + a];
}

// Choose action strictly from forward gated external motor output.
// If motor gate is closed or output is silent (max|out4| <= 1e-12):
//   greedy=1 -> returns -1 (strict abstention / failure, NEVER defaults to action 0!)
//   greedy=0 -> random exploratory action in {0..3}
int v8g3_choose(void *ptr, const double *cue16, int greedy, int force_close_gate, double *out4_opt) {
  auto *ctx = static_cast<Gate3CtxV8 *>(ptr);
  double u[4];
  v8g3_act(ptr, cue16, force_close_gate, u);
  if (out4_opt != nullptr) for (int a = 0; a < 4; a++) out4_opt[a] = u[a];
  double mag = 0.0;
  for (int a = 0; a < 4; a++) if (std::fabs(u[a]) > mag) mag = std::fabs(u[a]);
  if (mag <= 1e-12) {
    if (greedy) return -1;
    return int(ctx->rng.uniform() * 4.0) & 3;
  }
  if (!greedy && ctx->rng.uniform() < 0.20) return int(ctx->rng.uniform() * 4.0) & 3;
  int best = 0; double bv = u[0] + (greedy ? 0.0 : 0.05 * ctx->rng.normal());
  int tie_cnt = 1;
  for (int a = 1; a < 4; a++) {
    double va = u[a] + (greedy ? 0.0 : 0.05 * ctx->rng.normal());
    if (va > bv + 1e-12) { bv = va; best = a; tie_cnt = 1; }
    else if (std::fabs(va - bv) <= 1e-12) {
      tie_cnt++;
      if (ctx->rng.uniform() * double(tie_cnt) < 1.0) best = a;
    }
  }
  return best;
}

void v8g3_stats(void *ptr, double *out4) {
  auto *ctx = static_cast<Gate3CtxV8 *>(ptr);
  auto &B = ctx->brain;
  out4[0] = double(B.active_blocks_sum);
  out4[1] = double(B.total_blocks_sum);
  out4[2] = B.max_u_silent;
  out4[3] = double(B.ticks);
}
}
