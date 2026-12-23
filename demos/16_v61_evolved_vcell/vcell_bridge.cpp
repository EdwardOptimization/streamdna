#define V61_USE_DOUBLE
#include "vcell_sheet.hpp"
#include <cstring>

using namespace vcell61;

struct V61Ctx {
  VCellDNA dna;
  VCellSheetOrg org;
  Rng rng;
  V61Ctx(const float *raw256, uint64_t seed) : rng(seed ^ 0xdeadbeefULL) {
    dna.decode(raw256);
    org.reset_blank();
  }
};

extern "C" {
void *v61_create(const float *raw256, uint64_t seed) { return new V61Ctx(raw256, seed); }
void v61_destroy(void *p) { delete reinterpret_cast<V61Ctx *>(p); }
void v61_learn(void *p, const double *vt, const double *u, const double *vtp1, double pw, double cw) {
  auto *c = reinterpret_cast<V61Ctx *>(p);
  c->org.learn_play_step(c->dna, vt, u, vtp1, pw, cw);
}
void v61_encode_init(void *p, const double *vt, double *z_out) {
  auto *c = reinterpret_cast<V61Ctx *>(p);
  c->org.encode_init(c->dna, vt, z_out);
}
void v61_imagine(void *p, const double *zc, const double *u, double *zn) {
  auto *c = reinterpret_cast<V61Ctx *>(p);
  c->org.imagine_step(c->dna, zc, u, zn);
}
void v61_dream(void *p, const double *vt, int H, int tier, double *u_out, int use_wm) {
  auto *c = reinterpret_cast<V61Ctx *>(p);
  bool uw = (use_wm != 0);
  if (tier <= 0)      c->org.dream_vcell<16, 2, 3>(c->dna, vt, H, c->rng, u_out, uw);
  else if (tier == 1) c->org.dream_vcell<32, 3, 3>(c->dna, vt, H, c->rng, u_out, uw);
  else if (tier == 2) c->org.dream_vcell<64, 3, 3>(c->dna, vt, H, c->rng, u_out, uw);
  else                c->org.dream_vcell<128, 3, 3>(c->dna, vt, H, c->rng, u_out, uw);
}
// Inspect what nonlinear value curve V_eta spontaneously evolved!
void v61_probe_vcell(const float *raw256, const double *pain_seq, const double *comf_seq, int H, double *out_scores) {
  VCellDNA dna;
  dna.decode(raw256);
  Real sv0 = 0.0, sv1 = 0.0, acc = 0.0;
  for (int t = 0; t < H; t++) {
    Real d = 0.0;
    dna.step_vcell(sv0, sv1, pain_seq[t], comf_seq[t], d);
    acc += d;
    out_scores[t] = acc;
  }
}
}
