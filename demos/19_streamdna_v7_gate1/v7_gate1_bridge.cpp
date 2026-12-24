// ============================================================================
// C++17 FP64 Bridge for StreamDNA v7.0 Universal Predictive Stack (1,152 B)
// Arbitrary depth L & per-layer widths via caller-owned flat arena!
// Includes global `operator new` hook to prove STRICTLY ZERO runtime malloc!
// ============================================================================
#define SD7_USE_DOUBLE
#include "../../core/streamdna_v7.hpp"
#include <atomic>
#include <cstdlib>
#include <new>
#include <vector>

using namespace streamdna7;

static std::atomic<bool> g_alloc_armed{false};
static std::atomic<uint64_t> g_runtime_allocs{0};

void *operator new(std::size_t sz) {
  if (g_alloc_armed.load(std::memory_order_relaxed))
    g_runtime_allocs.fetch_add(1, std::memory_order_relaxed);
  void *p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

struct SD7Ctx {
  StreamDNAv7 dna;
  StreamBrainV7 brain;
  std::vector<Real> real_arena;
  std::vector<uint8_t> flag_arena;
  Rng rng;

  SD7Ctx(const float *raw288, const int *dims, int L, int B, uint64_t seed) : rng(seed ^ 0xdeadbeefULL) {
    dna.decode(raw288);
    real_arena.resize(StreamBrainV7::required_real_count(dims, L));
    flag_arena.resize(StreamBrainV7::required_flag_bytes(dims, L, B));
    brain.init_arena(dims, L, B, real_arena.data(), flag_arena.data(), seed);
  }
};

extern "C" {
void sd7_arm_alloc(int armed) {
  if (armed) g_runtime_allocs.store(0, std::memory_order_seq_cst);
  g_alloc_armed.store(armed != 0, std::memory_order_seq_cst);
}
uint64_t sd7_get_allocs() { return g_runtime_allocs.load(std::memory_order_seq_cst); }

void *sd7_create(const float *raw288, const int *dims, int L, int B, uint64_t seed) {
  return new SD7Ctx(raw288, dims, L, B, seed);
}
void sd7_destroy(void *p) { delete reinterpret_cast<SD7Ctx *>(p); }

double sd7_step(void *p, const double *x0_ext, const double *ext_mask,
                double valence, double *x0_out, int learn) {
  auto *c = reinterpret_cast<SD7Ctx *>(p);
  return c->brain.step_stream(c->dna, x0_ext, ext_mask, valence, x0_out, c->rng, learn != 0);
}

void sd7_get_top_h(void *p, double *out_h) {
  auto *c = reinterpret_cast<SD7Ctx *>(p);
  int top = c->brain.n_layers - 1;
  std::memcpy(out_h, c->brain.h[top], (size_t)c->brain.dims[top] * sizeof(double));
}

void sd7_get_xhat0(void *p, double *out_xh) {
  auto *c = reinterpret_cast<SD7Ctx *>(p);
  std::memcpy(out_xh, c->brain.x_hat[0], (size_t)c->brain.dims[0] * sizeof(double));
}

uint64_t sd7_export_snap(void *p, uint8_t *buf, uint64_t cap) {
  return (uint64_t)reinterpret_cast<SD7Ctx *>(p)->brain.export_used_snapshot(buf, (size_t)cap);
}
int sd7_import_snap(void *p, const uint8_t *buf, uint64_t len) {
  return reinterpret_cast<SD7Ctx *>(p)->brain.import_used_snapshot(buf, (size_t)len) ? 1 : 0;
}

void sd7_telemetry(void *p, double *out10) {
  auto *c = reinterpret_cast<SD7Ctx *>(p);
  int used_b = 0, tot_b = 0;
  for (int l = 1; l < c->brain.n_layers; l++) {
    tot_b += c->brain.n_blocks[l];
    for (int b = 0; b < c->brain.n_blocks[l]; b++) if (c->brain.block_used[l][b]) used_b++;
  }
  out10[0] = (double)tot_b;
  out10[1] = (double)used_b;
  out10[2] = c->brain.total_blocks_sum > 0
           ? (double(c->brain.active_blocks_sum) / double(c->brain.total_blocks_sum)) : 0.0;
  out10[3] = (double)(c->real_arena.size() * sizeof(Real) + c->flag_arena.size());
  out10[4] = (double)c->brain.used_snapshot_bytes();
  out10[5] = c->brain.g_motor;
  out10[6] = c->brain.v_hat;
  out10[7] = c->brain.last_r0;
  out10[8] = c->brain.max_u_silent;
  out10[9] = (double)c->brain.ticks;
}
}
