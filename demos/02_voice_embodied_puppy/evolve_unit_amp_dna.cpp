// Fast C++17 OpenMP outer-evolution evaluator for UNMODIFIED core/unified_cortex.hpp (v3.2, 1,292 B).
// Evolves general 20D Euclidean-amplitude motor imitation + anti-forgetting + 2-hop silent recall
// + OOD silence on RANDOM synthetic orthogonal bodies & random patterns (ZERO MuJoCo, ZERO Mandarin audio!).
// The evolved 1,292 B DNA then transfers ZERO-SHOT to the real 3D MuJoCo 4.2.0 Voice-Embodied Puppy!

#define SDNA_USE_DOUBLE
#include "../../core/unified_cortex.hpp"
#include <cmath>
#include <cstring>
#include <omp.h>

using Cortex20 = streamdna::UnifiedCortex<20, 20, 0, 64, 256, 32>;

static void make_rand_pat(streamdna::Rng &rng, double out[20], bool aud_part, bool prop_part, double amp) {
  for (int j = 0; j < 20; j++) out[j] = 0.5;
  if (aud_part) {
    double v[12], n2 = 0.0;
    for (int j = 0; j < 12; j++) { v[j] = rng.normal(); n2 += v[j] * v[j]; }
    double s = std::sqrt(n2 + 1e-9);
    for (int j = 0; j < 12; j++) out[j] = 0.5 + amp * std::tanh(2.5 * v[j] / s);
  }
  if (prop_part) {
    double v[8], n2 = 0.0;
    for (int j = 0; j < 8; j++) { v[j] = rng.normal(); n2 += v[j] * v[j]; }
    double s = std::sqrt(n2 + 1e-9);
    for (int j = 0; j < 8; j++) out[12 + j] = 0.5 + amp * std::tanh(2.5 * v[j] / s);
  }
}

static double eval_one_life(const float *dna, uint64_t seed) {
  streamdna::Rng rng(seed);
  Cortex20 *c = new Cortex20();
  c->init(dna, 63, 48, 20);

  // Random 20-DoF permutation (8 limb + 12 vocal channels mixed blindly!)
  int perm[20], inv[20];
  for (int i = 0; i < 20; i++) perm[i] = i;
  for (int i = 19; i > 0; i--) {
    int j = (int)(rng.next_u64() % (uint64_t)(i + 1));
    int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
  }
  for (int i = 0; i < 20; i++) inv[perm[i]] = i;

  // Random 8x8 sign-permuted limb body + 12x12 Householder orthogonal vocal body
  double sgn_l[8];
  for (int i = 0; i < 8; i++) sgn_l[i] = (rng.uniform() < 0.5) ? 1.0 : -1.0;
  double hv[12], hn2 = 0.0;
  for (int i = 0; i < 12; i++) { hv[i] = rng.normal(); hn2 += hv[i] * hv[i]; }
  double Q[12][12];
  for (int r = 0; r < 12; r++)
    for (int k = 0; k < 12; k++)
      Q[r][k] = ((r == k) ? 1.0 : 0.0) - 2.0 * hv[r] * hv[k] / (hn2 + 1e-12);

  double pos[20]{}, vel[20]{}, u[20]{}, nz[20]{}, z20[20]{}, obs[20];
  for (int j = 0; j < 20; j++) obs[j] = 0.5;

  auto phys_step = [&](const double u_b[20]) {
    double u_p[20];
    for (int i = 0; i < 20; i++) u_p[i] = u_b[inv[i]];
    double np[20];
    for (int i = 0; i < 20; i++) {
      double p_old = pos[inv[i]];
      double p_new = p_old + 0.35 * (u_p[i] - p_old);
      np[i] = p_new;
    }
    for (int i = 0; i < 20; i++) {
      double p_b = np[perm[i]];
      vel[i] = p_b - pos[i];
      pos[i] = p_b;
    }
    for (int r = 0; r < 12; r++) {
      double s = 0.0;
      for (int k = 0; k < 12; k++) s += Q[r][k] * np[8 + k];
      obs[r] = streamdna::sd_clamp(0.5 + 0.42 * s, 0.02, 0.98);
    }
    for (int i = 0; i < 8; i++) {
      obs[12 + i] = streamdna::sd_clamp(0.5 + 0.42 * sgn_l[i] * np[i], 0.02, 0.98);
    }
  };

  // Phase 0: Babbling (320 ticks)
  for (int t = 0; t < 320; t++) {
    for (int i = 0; i < 20; i++) nz[i] = rng.normal();
    c->step(z20, z20, obs, nullptr, pos, vel, nz, true, u);
    phys_step(u);
  }

  // Generate 5 distinct random auditory cues + 4 motor postures (stand, sit, crouch, launch)
  // ZERO MuJoCo, ZERO Mandarin audio — pure general 20D audio-proprioceptive developmental rules!
  double aud[5][20], sit_t[20], run_t[20], cr_t[20], la_t[20], cr_sp[20];
  for (int k = 0; k < 5; k++) make_rand_pat(rng, aud[k], true, false, 0.36);
  make_rand_pat(rng, sit_t, false, true, 0.34);
  make_rand_pat(rng, run_t, false, true, 0.24);
  make_rand_pat(rng, cr_t,  false, true, 0.34);
  make_rand_pat(rng, la_t,  false, true, 0.34);
  for (int j = 0; j < 20; j++) cr_sp[j] = (j < 12) ? aud[2][j] : cr_t[j];

  auto train_pair = [&](const double cue[20], const double demo[20], int rounds) {
    for (int rd = 0; rd < rounds; rd++) {
      c->reset_episode();
      for (int i = 0; i < 20; i++) { pos[i] = vel[i] = 0.0; obs[i] = 0.5; }
      for (int t = 0; t < 4; t++) {
        c->step(cue, demo, obs, nullptr, pos, vel, z20, true, u);
        phys_step(u);
      }
      for (int t = 0; t < 16; t++) {
        for (int i = 0; i < 20; i++) nz[i] = rng.normal();
        c->step(cue, z20, obs, nullptr, pos, vel, nz, true, u);
        phys_step(u);
      }
    }
  };

  train_pair(aud[0], sit_t, 10);  // Block 1: Static posture (Sit)
  train_pair(aud[1], run_t, 10);  // Block 2: Locomotion synergy (Run)
  train_pair(aud[2], cr_t,  10);  // Block 3a: Ballistic phase 1 (Stand -> Crouch)
  train_pair(cr_sp,  la_t,  10);  // Block 3b: Ballistic phase 2 (Crouch -> Launch)
  train_pair(aud[3], aud[0], 14); // Block 4: Pure auditory 2-hop link (Bell -> Sit)

  // Evaluate EUCLIDEAN amplitude-exact accuracy (NOT just scale-invariant cosine!)
  auto eval_motor = [&](const double cue[20], const double tgt[20], int &st_out) -> double {
    c->reset_episode();
    for (int i = 0; i < 20; i++) { pos[i] = vel[i] = 0.0; obs[i] = 0.5; }
    int settle = 0;
    for (int t = 0; t < 24; t++) {
      c->step(cue, z20, obs, nullptr, pos, vel, z20, false, u);
      phys_step(u);
      double amax = 0.0;
      for (int i = 0; i < 20; i++) amax = streamdna::sd_max(amax, std::fabs(u[i]));
      if (amax > 1e-4 && ++settle >= 14) break;
    }
    st_out = c->silent_steps_count;
    double err2 = 0.0, ref2 = 0.0;
    for (int j = 12; j < 20; j++) {
      double e = obs[j] - tgt[j];
      double r = tgt[j] - 0.5;
      err2 += e * e; ref2 += r * r;
    }
    double rel = std::sqrt(err2 / (ref2 + 1e-9));
    return streamdna::sd_clamp(1.0 - rel, 0.0, 1.0);
  };

  int st0 = 0, st1 = 0, st_cr = 0, st_la = 0, st_bell = 0;
  double s0     = eval_motor(aud[0], sit_t, st0);    // Retention of Block 1!
  double s1     = eval_motor(aud[1], run_t, st1);
  double s_cr   = eval_motor(aud[2], cr_t,  st_cr);  // Must NOT skip crouch!
  double s_la   = eval_motor(cr_sp,  la_t,  st_la);  // Launch from crouch!
  double s_bell = eval_motor(aud[3], sit_t, st_bell);// 2-hop Bell -> Sit full amplitude!

  // OOD silence check
  c->reset_episode();
  for (int i = 0; i < 20; i++) { pos[i] = vel[i] = 0.0; obs[i] = 0.5; }
  double ood_u = 0.0;
  for (int t = 0; t < 8; t++) {
    c->step(aud[4], z20, obs, nullptr, pos, vel, z20, false, u);
    for (int i = 0; i < 20; i++) ood_u = streamdna::sd_max(ood_u, std::fabs(u[i]));
  }
  double ood_sc = std::exp(-8.0 * ood_u);
  double listen_pen = 0.4 * c->max_listen_u_seen;
  double think_bonus = (st_bell >= 1 && st_bell <= 6 && c->max_silent_u_seen == 0.0) ? 0.55 : 0.0;
  double direct_bonus = (st0 == 0 && st1 == 0 && st_cr == 0 && st_la == 0) ? 0.45 : 0.0;

  double motor_avg = (s0 + s1 + s_cr + s_la) / 4.0;
  double fit = 3.2 * motor_avg + 2.8 * s0 * s_bell + 1.8 * s_bell + 1.0 * ood_sc
             + think_bonus + direct_bonus - listen_pen;
  fit /= (1.0 + 0.015 * (c->atp_total / 1000.0));

  delete c;
  return fit;
}

extern "C" void eval_pop(const float *pop_dna, int pop_n, uint64_t base_seed, int n_worlds, double *out_fit) {
  #pragma omp parallel for schedule(dynamic)
  for (int p = 0; p < pop_n; p++) {
    double acc = 0.0;
    const float *dna = pop_dna + (size_t)p * streamdna::GENOME_FLOATS;
    for (int w = 0; w < n_worlds; w++) {
      acc += eval_one_life(dna, base_seed + (uint64_t)w * 9973ULL);
    }
    out_fit[p] = acc / (double)n_worlds;
  }
}
