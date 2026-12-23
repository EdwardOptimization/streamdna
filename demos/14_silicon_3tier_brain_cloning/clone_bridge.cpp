// ============================================================================
// C++17 FP64 Bridge for #2 Silicon 3-Tier Capacity & Adult Brain Cloning
// Includes an explicit global `operator new` runtime allocation counter to
// prove ZERO runtime heap allocations during the entire organism lifetime!
// ============================================================================
#define SD6_USE_DOUBLE
#include "silicon_3tier_cortex.hpp"
#include <atomic>
#include <cstdlib>
#include <new>

using namespace streamdna6;
using namespace silicon3tier;

// Runtime allocation detector (counts every `operator new` while armed!)
static std::atomic<bool> g_alloc_armed{false};
static std::atomic<uint64_t> g_runtime_allocs{0};

void *operator new(std::size_t sz) {
  if (g_alloc_armed.load(std::memory_order_relaxed)) {
    g_runtime_allocs.fetch_add(1, std::memory_order_relaxed);
  }
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct S3TCtx {
  StreamDNAv6 dna;
  Silicon3TierBrain brain;
  Rng rng;
  Real max_u_think;

  S3TCtx(const float *raw256, uint64_t seed) : rng(seed ^ 0xdeadbeefULL), max_u_think(0.0) {
    dna.decode(raw256, false);
    brain.reset_blank(seed);
  }
};

extern "C" {

void s3t_arm_alloc_counter(int armed) {
  if (armed) g_runtime_allocs.store(0, std::memory_order_seq_cst);
  g_alloc_armed.store(armed != 0, std::memory_order_seq_cst);
}
uint64_t s3t_get_runtime_allocs() {
  return g_runtime_allocs.load(std::memory_order_seq_cst);
}

void *s3t_create(const float *raw256, uint64_t seed) { return new S3TCtx(raw256, seed); }
void s3t_destroy(void *p) { delete reinterpret_cast<S3TCtx *>(p); }
void s3t_reset_wm(void *p) { reinterpret_cast<S3TCtx *>(p)->brain.base.reset_temporal_memory(); }

double s3t_settle(void *p, const double *x0, double *xh, double *pooled_l3, int use_td, int learn) {
  auto *c = reinterpret_cast<S3TCtx *>(p);
  return c->brain.settle_3tier(c->dna, x0, xh, pooled_l3, use_td != 0, learn != 0);
}

double s3t_think_and_gate(void *p, const double *x0, double *xout, int n_cycles) {
  auto *c = reinterpret_cast<S3TCtx *>(p);
  Real mut = 0.0;
  double r = c->brain.base.think_and_gate(c->dna, x0, xout, mut, n_cycles, true);
  if (mut > c->max_u_think) c->max_u_think = mut;
  return r;
}

double s3t_step_wm(void *p, int is_sil, int learn_rec) {
  auto *c = reinterpret_cast<S3TCtx *>(p);
  if (is_sil) {
    Real zh[SD6_L3_K] = {0};
    return c->brain.base.step_temporal_wm(c->dna, zh, learn_rec != 0);
  }
  return c->brain.base.step_temporal_wm(c->dna, c->brain.base.L3.h, learn_rec != 0);
}

void s3t_learn_play(void *p, const double *vt, const double *u, const double *vtp1, double pw, double cw) {
  auto *c = reinterpret_cast<S3TCtx *>(p);
  c->brain.base.learn_play_step(c->dna, vt, u, vtp1, pw, cw);
}

void s3t_encode_init(void *p, const double *vt, double *z_out) {
  auto *c = reinterpret_cast<S3TCtx *>(p);
  c->brain.base.encode_init(c->dna, vt, z_out);
}
void s3t_imagine(void *p, const double *zc, const double *u, double *zn) {
  auto *c = reinterpret_cast<S3TCtx *>(p);
  c->brain.base.imagine_step(c->dna, zc, u, zn);
}

void s3t_dream(void *p, const double *vt, int H, int tier, double *u_out) {
  auto *c = reinterpret_cast<S3TCtx *>(p);
  Real mut = 0.0;
  if (tier <= 0)      c->brain.base.dream_anytime<16, 2, 3>(c->dna, vt, H, c->rng, u_out, mut, nullptr, true);
  else if (tier == 1) c->brain.base.dream_anytime<32, 3, 3>(c->dna, vt, H, c->rng, u_out, mut, nullptr, true);
  else                c->brain.base.dream_anytime<64, 4, 3>(c->dna, vt, H, c->rng, u_out, mut, nullptr, true);
  if (mut > c->max_u_think) c->max_u_think = mut;
}

uint64_t s3t_used_snapshot_bytes(void *p) {
  return (uint64_t)reinterpret_cast<S3TCtx *>(p)->brain.used_snapshot_bytes();
}
uint64_t s3t_export_snapshot(void *p, uint8_t *buf, uint64_t cap) {
  return (uint64_t)reinterpret_cast<S3TCtx *>(p)->brain.export_used_snapshot(buf, (size_t)cap);
}
int s3t_import_snapshot(void *p, const uint8_t *buf, uint64_t len) {
  return reinterpret_cast<S3TCtx *>(p)->brain.import_used_snapshot(buf, (size_t)len) ? 1 : 0;
}

void s3t_get_telemetry(void *p, double *out8) {
  auto t = reinterpret_cast<S3TCtx *>(p)->brain.telemetry();
  out8[0] = (double)t.reserved_units;
  out8[1] = (double)t.used_units;
  out8[2] = t.mean_active_units;
  out8[3] = t.active_over_reserved;
  out8[4] = (double)t.reserved_bytes;
  out8[5] = (double)t.used_snapshot_bytes;
  out8[6] = (double)t.cold_blocks_skipped;
  out8[7] = (double)t.used_blocks;
}

} // extern "C"
