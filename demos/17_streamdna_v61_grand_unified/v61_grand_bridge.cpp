// ============================================================================
// C++17 FP64 Bridge for StreamDNA v6.1 Grand-Unified Organism (1,664 B DNA)
// Includes runtime `operator new` counter to prove ZERO runtime heap allocs!
// ============================================================================
#define SD61_USE_DOUBLE
#include "../../core/streamdna_v61.hpp"
#include <atomic>
#include <cstdlib>
#include <new>

using namespace streamdna61;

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

struct SD61Ctx {
  StreamDNAv61 dna;
  StreamOrganismV61 org;
  Rng rng;
  SD61Ctx(const float *raw416, int flat_tau, uint64_t seed) : rng(seed ^ 0xdeadbeefULL) {
    dna.decode(raw416, flat_tau != 0);
    org.reset_blank(seed);
  }
};

extern "C" {
void sd61_arm_alloc(int armed) {
  if (armed) g_runtime_allocs.store(0, std::memory_order_seq_cst);
  g_alloc_armed.store(armed != 0, std::memory_order_seq_cst);
}
uint64_t sd61_get_allocs() { return g_runtime_allocs.load(std::memory_order_seq_cst); }

void *sd61_create(const float *raw416, int flat_tau, uint64_t seed) { return new SD61Ctx(raw416, flat_tau, seed); }
void sd61_destroy(void *p) { delete reinterpret_cast<SD61Ctx *>(p); }
void sd61_reset_wm(void *p) { reinterpret_cast<SD61Ctx *>(p)->org.reset_temporal_memory(); }
void sd61_reset_ep(void *p) { reinterpret_cast<SD61Ctx *>(p)->org.reset_replay_memory(); }
void sd61_clear_ep(void *p) { reinterpret_cast<SD61Ctx *>(p)->org.clear_episode(); }

double sd61_settle(void *p, const double *x0, double *xh, double *pooled_l3, int use_td, int learn) {
  auto *c = reinterpret_cast<SD61Ctx *>(p);
  return c->org.settle_3tier(c->dna, x0, xh, pooled_l3, use_td != 0, learn != 0);
}
double sd61_think_gate(void *p, const double *x0, double *xout, int n_cyc) {
  auto *c = reinterpret_cast<SD61Ctx *>(p);
  return c->org.think_and_gate(c->dna, x0, xout, n_cyc, true);
}
double sd61_step_wm(void *p, int is_sil, int learn_rec) {
  auto *c = reinterpret_cast<SD61Ctx *>(p);
  if (is_sil) { Real zh[SD61_L3_K] = {0}; return c->org.step_temporal_wm(c->dna, zh, learn_rec != 0); }
  return c->org.step_temporal_wm(c->dna, c->org.L3.h, learn_rec != 0);
}
void sd61_learn_play(void *p, const double *vt, const double *u, const double *vtp1, double pw, double cw) {
  auto *c = reinterpret_cast<SD61Ctx *>(p);
  c->org.learn_play_step(c->dna, vt, u, vtp1, pw, cw);
}
void sd61_dream(void *p, const double *vt, int H, int tier, double *u_out, int use_wm) {
  auto *c = reinterpret_cast<SD61Ctx *>(p);
  bool uw = (use_wm != 0);
  if (tier <= 0)      c->org.dream_vcell<16, 2, 3>(c->dna, vt, H, c->rng, u_out, uw);
  else if (tier == 1) c->org.dream_vcell<32, 3, 3>(c->dna, vt, H, c->rng, u_out, uw);
  else                c->org.dream_vcell<64, 3, 3>(c->dna, vt, H, c->rng, u_out, uw);
}
int sd61_ep_choose(void *p, const double *x, int greedy) {
  auto *c = reinterpret_cast<SD61Ctx *>(p);
  return c->org.ep_choose(c->dna, x, c->rng, greedy != 0);
}
double sd61_ep_q(void *p, const double *x, int a) {
  return reinterpret_cast<SD61Ctx *>(p)->org.ep_predict_q(x, a);
}
void sd61_ep_observe(void *p, const double *x, int a, double rew, int replay_mode) {
  auto *c = reinterpret_cast<SD61Ctx *>(p);
  c->org.ep_observe(c->dna, x, a, rew, c->rng, replay_mode);
}
uint64_t sd61_export_snap(void *p, uint8_t *buf, uint64_t cap) {
  return (uint64_t)reinterpret_cast<SD61Ctx *>(p)->org.export_used_snapshot(buf, (size_t)cap);
}
int sd61_import_snap(void *p, const uint8_t *buf, uint64_t len) {
  return reinterpret_cast<SD61Ctx *>(p)->org.import_used_snapshot(buf, (size_t)len) ? 1 : 0;
}
void sd61_telemetry(void *p, double *out8) {
  auto *c = reinterpret_cast<SD61Ctx *>(p);
  out8[0] = (double)SD61_RESERVED_K;
  out8[1] = (double)(c->org.used_blocks * SD61_L3_K);
  out8[2] = c->org.tick_count > 0 ? (double(c->org.active_unit_sum) / double(c->org.tick_count)) : 0.0;
  out8[3] = (double)sizeof(StreamOrganismV61);
  out8[4] = (double)c->org.used_snapshot_bytes();
  out8[5] = c->org.max_u_think;
  out8[6] = c->org.max_u_replay;
  out8[7] = (double)c->org.used_blocks;
}
}
