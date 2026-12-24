#define R5_USE_DOUBLE
#include "reverse_replay_cortex.hpp"

using namespace replay5;

struct R5Ctx {
  ReplayDNA dna;
  ReplayOrganism org;
  Rng rng;
  R5Ctx(const float *raw128, uint64_t seed) : rng(seed ^ 0xdeadbeefULL) {
    dna.decode(raw128);
    org.reset_blank();
  }
};

extern "C" {
void *r5_create(const float *raw128, uint64_t seed) { return new R5Ctx(raw128, seed); }
void r5_destroy(void *p) { delete reinterpret_cast<R5Ctx *>(p); }
void r5_reset_blank(void *p) { reinterpret_cast<R5Ctx *>(p)->org.reset_blank(); }
void r5_clear_ep(void *p) { reinterpret_cast<R5Ctx *>(p)->org.clear_episode(); }
int r5_choose(void *p, const double *x, int greedy) {
  auto *c = reinterpret_cast<R5Ctx *>(p);
  return c->org.choose_action(c->dna, x, c->rng, greedy != 0);
}
double r5_predict_q(void *p, const double *x, int a) {
  return reinterpret_cast<R5Ctx *>(p)->org.predict_q(x, a);
}
void r5_observe(void *p, const double *x, int a, double rew, int replay_mode) {
  auto *c = reinterpret_cast<R5Ctx *>(p);
  c->org.observe_step(c->dna, x, a, rew, c->rng, replay_mode);
}
double r5_max_u_replay(void *p) {
  return reinterpret_cast<R5Ctx *>(p)->org.max_u_replay;
}
}
