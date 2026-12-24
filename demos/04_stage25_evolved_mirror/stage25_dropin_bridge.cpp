// Stage-2.5 Blade #1 — Zero-Re-Evolution Drop-In Bridge for Real 3D MuJoCo Demo 03:
// Replaces ONLY hand-written NLMS (fwd_W & dorsal_W) inside UnifiedCortex<20, 32>
// with the 100% pure zero-crutch evolved 160 B local SiLU cell L_phi(x_pre, y_post, y_pred, w).
// ZERO re-evolution of the 1,292 B UnifiedCortex genome! ZERO NLMS! ZERO crutches!

#define SDNA_USE_DOUBLE
#include "../../core/unified_cortex.hpp"
#include <cstring>

static float g_mirror_phi[40]{};
static bool  g_use_evolved_mirror = false;

// Pure naked 4->8->1 bias-free SiLU cell (40 floats = 160 B). ZERO crutches!
static inline double eval_mirror_cell(double x_pre, double y_post, double y_pred, double w) {
  double s0 = x_pre, s1 = y_post, s2 = y_pred, s3 = 0.25 * w;
  double acc = 0.0;
  for (int h = 0; h < 8; h++) {
    double z = (double)g_mirror_phi[h*4 + 0]*s0 + (double)g_mirror_phi[h*4 + 1]*s1
             + (double)g_mirror_phi[h*4 + 2]*s2 + (double)g_mirror_phi[h*4 + 3]*s3;
    double sig = 1.0 / (1.0 + std::exp(-streamdna::sd_clamp(z, -20.0, 20.0)));
    acc += (double)g_mirror_phi[32 + h] * (z * sig);
  }
  return 0.45 * std::tanh(acc);
}

template <int N_ACT, int D_CUE>
struct Stage25Cortex : public streamdna::UnifiedCortex<N_ACT, D_CUE, 0, 64, 256, 32> {
  using Base = streamdna::UnifiedCortex<N_ACT, D_CUE, 0, 64, 256, 32>;
  using Real = streamdna::Real;

  void step_stage25(const Real cue_raw[D_CUE], const Real demo_raw[D_CUE], const Real obs_raw[D_CUE],
                    const Real m_pos[N_ACT], const Real m_vel[N_ACT], const Real noise[N_ACT],
                    bool plastic, Real out_u[N_ACT]) {
    Real saved_prev_u[N_ACT];
    Real saved_fwd_W[D_CUE][N_ACT], saved_fwd_b[D_CUE];
    Real saved_dorsal_W[N_ACT][D_CUE];
    int  saved_fwd_active = this->fwd_active;
    for (int i = 0; i < N_ACT; i++) {
      saved_prev_u[i] = this->ch[i].prev_u;
      for (int j = 0; j < D_CUE; j++) saved_dorsal_W[i][j] = this->ch[i].dorsal_W[j];
    }
    for (int j = 0; j < D_CUE; j++) {
      saved_fwd_b[j] = this->fwd_b[j];
      for (int i = 0; i < N_ACT; i++) saved_fwd_W[j][i] = this->fwd_W[j][i];
    }

    Base::step(cue_raw, demo_raw, obs_raw, nullptr, m_pos, m_vel, noise, plastic, out_u);

    if (g_use_evolved_mirror && plastic && obs_raw) {
      bool nlms_updated = (this->fwd_active > saved_fwd_active);
      for (int i = 0; i < this->n_act; i++)
        for (int j = 0; j < D_CUE; j++) this->ch[i].dorsal_W[j] = saved_dorsal_W[i][j];
      for (int j = 0; j < D_CUE; j++) {
        this->fwd_b[j] = saved_fwd_b[j];
        for (int i = 0; i < this->n_act; i++) this->fwd_W[j][i] = saved_fwd_W[j][i];
      }
      this->fwd_active = saved_fwd_active;

      Real vel2 = Real(0);
      for (int i = 0; i < this->n_act; i++) vel2 += m_vel[i] * m_vel[i];
      Real w_steady = streamdna::sd_exp(-this->g.vel_damp * (vel2 / Real(this->n_act)));

      Real cue_e2 = 0, demo_e2 = 0, echo_e2 = 0;
      for (int j = 0; j < D_CUE; j++) {
        Real cv = cue_raw ? cue_raw[j] : 0, dv = demo_raw ? demo_raw[j] : 0;
        cue_e2 += cv*cv; demo_e2 += dv*dv; echo_e2 += this->echo[j]*this->echo[j];
      }
      Real cue_m = std::sqrt(cue_e2/D_CUE), demo_m = std::sqrt(demo_e2/D_CUE), echo_m = std::sqrt(echo_e2/D_CUE);
      Real babble_g = streamdna::sd_max(Real(0), Real(1) - this->g.babble_supp * (cue_m + demo_m + echo_m));
      Real echo_drv = std::tanh(Real(5) * echo_m);
      Real lr_scale = w_steady * streamdna::sd_max(babble_g, echo_drv * (demo_m < 0.05 ? Real(1) : Real(0)));

      if (nlms_updated && lr_scale > Real(1e-6)) {
        Real obs_c[D_CUE];
        for (int j = 0; j < D_CUE; j++) {
          obs_c[j] = obs_raw[j] - this->obs_mean[j];
          this->fwd_b[j] = this->obs_mean[j];
        }
        Real terms[N_ACT];
        for (int j = 0; j < D_CUE; j++) {
          for (int i = 0; i < this->n_act; i++) terms[i] = this->fwd_W[j][i] * saved_prev_u[i];
          streamdna::canonical_sort<N_ACT>(terms, this->n_act);
          Real pred = 0;
          for (int i = 0; i < this->n_act; i++) pred += terms[i];
          for (int i = 0; i < this->n_act; i++) {
            Real dw = lr_scale * eval_mirror_cell(saved_prev_u[i], obs_c[j], pred, this->fwd_W[j][i]);
            this->fwd_W[j][i] = streamdna::sd_clamp(this->fwd_W[j][i] + dw, Real(-3), Real(3));
          }
        }
        this->fwd_active++;

        for (int i = 0; i < this->n_act; i++) {
          Real pred = 0;
          for (int j = 0; j < D_CUE; j++) pred += this->ch[i].dorsal_W[j] * obs_c[j];
          for (int j = 0; j < D_CUE; j++) {
            Real dw = lr_scale * eval_mirror_cell(obs_c[j], saved_prev_u[i], pred, this->ch[i].dorsal_W[j]);
            this->ch[i].dorsal_W[j] = streamdna::sd_clamp(this->ch[i].dorsal_W[j] + dw, Real(-4), Real(4));
          }
        }
      }
    }
  }
};

using Cortex32 = Stage25Cortex<20, 32>;

extern "C" {
void s25_set_mirror(const float *phi, int enable) {
  if (phi) std::memcpy(g_mirror_phi, phi, 40 * sizeof(float));
  g_use_evolved_mirror = (enable != 0);
}
void *s25_create(const float *dna, int flags, int cap) {
  Cortex32 *c = new Cortex32();
  c->init(dna, flags, cap, 20);
  return (void *)c;
}
void s25_destroy(void *p) { delete (Cortex32 *)p; }
void s25_reset(void *p) { ((Cortex32 *)p)->reset_episode(); }
void s25_step(void *p, const double *c, const double *d, const double *o,
              const double *mp, const double *mv, const double *nz, int pl, double *u) {
  ((Cortex32 *)p)->step_stage25(c, d, o, mp, mv, nz, pl != 0, u);
}
int s25_cols(void *p) { return ((Cortex32 *)p)->active; }
int s25_st(void *p) { return ((Cortex32 *)p)->silent_steps_count; }
double s25_msu(void *p) { return ((Cortex32 *)p)->max_silent_u_seen; }
void s25_wm(void *p, double *w) { std::memcpy(w, ((Cortex32 *)p)->wm_cue, 32 * sizeof(double)); }
}
