// Thin C-API bridge wrapping the EXACT UNMODIFIED core/unified_cortex.hpp (v3.2, 1,292 B)
// for Demo 03: Visual Reading -> Silent Subvocalization -> 3D Physical Action (C5 Proof).
// Unified 32D sensory manifold: [0..11] V1 Retina (64x64 head_cam RGB) + [12..23] 16kHz STRF Cochlea
//                             + [24..31] 8D Muscle-Spindle Proprioception.
// Unified 20D continuous muscle actuators: 8 limb muscles + 12 vocal-tract muscles (randomly permuted!).

#define SDNA_USE_DOUBLE
#include "../../core/unified_cortex.hpp"
#include <cstring>

using ReadingCortex = streamdna::UnifiedCortex<20, 32, 0, 64, 256, 32>;

extern "C" {

void *read_create(const float *dna, int flags, int cap) {
  ReadingCortex *c = new ReadingCortex();
  c->init(dna, flags, cap, 20);
  return (void *)c;
}

void read_destroy(void *ptr) {
  delete (ReadingCortex *)ptr;
}

void read_reset_episode(void *ptr) {
  ((ReadingCortex *)ptr)->reset_episode();
}

void read_step(void *ptr,
               const double *cue32,
               const double *demo32,
               const double *obs32,
               const double *m_pos20,
               const double *m_vel20,
               const double *noise20,
               int plastic,
               double *out_u20) {
  ((ReadingCortex *)ptr)->step(cue32, demo32, obs32, nullptr, m_pos20, m_vel20, noise20, plastic != 0, out_u20);
}

int read_active_cols(void *ptr) { return ((ReadingCortex *)ptr)->active; }
int read_silent_steps(void *ptr) { return ((ReadingCortex *)ptr)->silent_steps_count; }
double read_max_silent_u(void *ptr) { return ((ReadingCortex *)ptr)->max_silent_u_seen; }
void read_get_wm(void *ptr, double *wm32) {
  std::memcpy(wm32, ((ReadingCortex *)ptr)->wm_cue, 32 * sizeof(double));
}

} // extern "C"
