#define D4_USE_DOUBLE
#include "deep_latent_sheet.hpp"
#include <cstring>

using namespace deep4;

struct D4Ctx {
  DeepDNA dna;
  DeepSheetOrg org;
  Rng rng;

  D4Ctx(const float *raw224, uint64_t seed) : rng(seed ^ 0xdeadbeefULL) {
    dna.decode(raw224);
    org.reset_blank();
  }
};

extern "C" {
void *d4_create(const float *raw224, uint64_t seed) { return new D4Ctx(raw224, seed); }
void d4_destroy(void *p) { delete reinterpret_cast<D4Ctx *>(p); }
void d4_learn(void *p, const double *vt, const double *u, const double *vtp1, double pw, double cw) {
  auto *c = reinterpret_cast<D4Ctx *>(p);
  c->org.learn_play_step(c->dna, vt, u, vtp1, pw, cw);
}
void d4_encode_init(void *p, const double *vt, double *z_out) {
  auto *c = reinterpret_cast<D4Ctx *>(p);
  c->org.encode_init(c->dna, vt, z_out);
}
void d4_imagine(void *p, const double *zc, const double *u, double *zn) {
  auto *c = reinterpret_cast<D4Ctx *>(p);
  c->org.imagine_step(c->dna, zc, u, zn);
}
void d4_dream(void *p, const double *vt, int H_deep, int tier, double *u_out,
              int *stats_out3, int use_wm, int force_deep) {
  auto *c = reinterpret_cast<D4Ctx *>(p);
  ThinkStats ts{0, 0, 0};
  bool uw = (use_wm != 0), fd = (force_deep != 0);
  if (tier <= 0)      c->org.dream_adaptive<16, 2>(c->dna, vt, H_deep, c->rng, u_out, &ts, uw, fd);
  else if (tier == 1) c->org.dream_adaptive<32, 3>(c->dna, vt, H_deep, c->rng, u_out, &ts, uw, fd);
  else if (tier == 2) c->org.dream_adaptive<64, 3>(c->dna, vt, H_deep, c->rng, u_out, &ts, uw, fd);
  else                c->org.dream_adaptive<128, 3>(c->dna, vt, H_deep, c->rng, u_out, &ts, uw, fd);
  if (stats_out3) {
    stats_out3[0] = ts.engaged_deep;
    stats_out3[1] = ts.rollouts_used;
    stats_out3[2] = ts.horizon_used;
  }
}
void d4_inspect(void *p, double *out4) {
  auto *c = reinterpret_cast<D4Ctx *>(p);
  out4[0] = c->org.W_val[0];
  out4[1] = c->org.W_val[1];
  double wm = 0.0;
  for (int r = 0; r < D4_H; r++)
    for (int col = 0; col < D4_W; col++)
      for (int i = 0; i < D4_TR_IN; i++) {
        double a = std::abs(c->org.W_tr[r][col][i]);
        if (a > wm) wm = a;
      }
  out4[2] = wm;
  out4[3] = c->dna.think_prog_th;
}
}
