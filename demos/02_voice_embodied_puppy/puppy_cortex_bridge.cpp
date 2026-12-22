// Thin C++17 FP64 C-API wrapper around UNMODIFIED core/unified_cortex.hpp (v3.2, 1,292 B)
// for Demo 05: Zero-Text Voice-Embodied 3D MuJoCo Puppy (D_CUE = 20 = 12D Raw 16kHz Cochlea + 8D Proprioception).
#define SDNA_USE_DOUBLE
#include "../../core/unified_cortex.hpp"

using Cortex20 = streamdna::UnifiedCortex<20, 20, 0, 64, 256, 32>;

extern "C" {

void *puppy_create(const float *dna, int flags, int cap) {
  auto *c = new Cortex20();
  c->init(dna, flags, cap, 20);
  return static_cast<void *>(c);
}

void puppy_destroy(void *ptr) {
  delete static_cast<Cortex20 *>(ptr);
}

void puppy_reset_episode(void *ptr) {
  static_cast<Cortex20 *>(ptr)->reset_episode();
}

void puppy_step(void *ptr,
                const double *cue_raw,
                const double *demo_raw,
                const double *obs_raw,
                const double *m_pos,
                const double *m_vel,
                const double *noise,
                int plastic,
                double *out_u) {
  auto *c = static_cast<Cortex20 *>(ptr);
  c->step(cue_raw, demo_raw, obs_raw, nullptr, m_pos, m_vel, noise, plastic != 0, out_u);
}

int puppy_active_cols(void *ptr) {
  return static_cast<Cortex20 *>(ptr)->active;
}

int puppy_silent_steps(void *ptr) {
  return static_cast<Cortex20 *>(ptr)->silent_steps_count;
}

double puppy_max_silent_u(void *ptr) {
  return static_cast<Cortex20 *>(ptr)->max_silent_u_seen;
}

void puppy_get_wm(void *ptr, double *out_wm) {
  auto *c = static_cast<Cortex20 *>(ptr);
  for (int j = 0; j < 20; j++) out_wm[j] = c->wm_cue[j];
}

} // extern "C"
