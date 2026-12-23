#define S5_USE_DOUBLE
#include "stage5_latent_sheet.hpp"
#include <cstring>

using namespace stage5;

struct S5Ctx {
  Stage5DNA dna;
  Stage5SheetOrg org;
  Rng rng;

  S5Ctx(const float *raw224, uint64_t seed) : rng(seed ^ 0xdeadbeefULL) {
    dna.decode(raw224);
    org.reset_blank();
  }
};

extern "C" {
void *s5_create(const float *raw224, uint64_t seed) { return new S5Ctx(raw224, seed); }
void s5_destroy(void *p) { delete reinterpret_cast<S5Ctx *>(p); }
void s5_learn(void *p, const double *vt, const double *u, const double *vtp1, double pw, double cw) {
  auto *c = reinterpret_cast<S5Ctx *>(p);
  c->org.learn_play_step(c->dna, vt, u, vtp1, pw, cw);
}
void s5_encode_init(void *p, const double *vt, double *z_out) {
  auto *c = reinterpret_cast<S5Ctx *>(p);
  c->org.encode_init(c->dna, vt, z_out);
}
void s5_imagine(void *p, const double *zc, const double *u, double *zn) {
  auto *c = reinterpret_cast<S5Ctx *>(p);
  c->org.imagine_step(c->dna, zc, u, zn);
}
void s5_dream(void *p, const double *vt, int H, int tier, double *u_out, int use_wm) {
  auto *c = reinterpret_cast<S5Ctx *>(p);
  if (tier <= 0)      c->org.dream_continuous<16, 2>(c->dna, vt, H, c->rng, u_out, use_wm != 0);
  else if (tier == 1) c->org.dream_continuous<32, 3>(c->dna, vt, H, c->rng, u_out, use_wm != 0);
  else if (tier == 2) c->org.dream_continuous<64, 4>(c->dna, vt, H, c->rng, u_out, use_wm != 0);
  else                c->org.dream_continuous<128, 4>(c->dna, vt, H, c->rng, u_out, use_wm != 0);
}
void s5_inspect(void *p, double *out4) {
  auto *c = reinterpret_cast<S5Ctx *>(p);
  out4[0] = c->org.W_val[0];
  out4[1] = c->org.W_val[1];
  double wm = 0.0;
  for (int r = 0; r < S5_H; r++)
    for (int col = 0; col < S5_W; col++)
      for (int i = 0; i < S5_TR_IN; i++) {
        double a = std::abs(c->org.W_tr[r][col][i]);
        if (a > wm) wm = a;
      }
  out4[2] = wm;
  out4[3] = c->dna.gain_sens;
}
}
