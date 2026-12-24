// ============================================================================
// StreamDNA v8.0 Stage-2 Native CUDA PGPE (Hard-Gate Single-Choice Survival)
//
// Directly optimizes frozen core/streamdna_v8.hpp (4,096 B = 1,024 float32)
// under EXACT hard-gate forward-only motor readout (`x0_out[16..19]`):
//   - Supports BOTH Default 3-Cell (`-DSD8_PURE_2CELL=0`) & Pure-2-Cell (`=1`)
//   - Strictly single-choice external survival return - physical ATP burn
//   - Independent random action permutations, unit-norm cues & distractors,
//     randomized timing, per-life randomized 1-shot order (`u_neut > u_bad+0.02`)
//   - D = 24 and D = 36 strictly SEALED (train band D in [3..18] only!)
//   - Strict `cudaDeviceSynchronize()` + `abort()` checks on all CUDA calls.
// ============================================================================
#include "../../core/streamdna_v8.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace streamdna8;

#define CUDA_OK(call) do {                                                     \
  cudaError_t err__ = (call);                                                  \
  if (err__ != cudaSuccess) {                                                  \
    std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,         \
                 cudaGetErrorString(err__));                                   \
    std::abort();                                                              \
  }                                                                            \
} while (0)

static constexpr int D0_G3 = 20;
static constexpr int DH_G3 = 32;
static constexpr int BLK_G3 = 4;
static constexpr int L_G3 = 3;
static constexpr int POP_PAIRS = 48;           // 96 antithetic candidates
static constexpr int POP_N = POP_PAIRS * 2;
static constexpr int LIVES_PER_CAND = 6;       // 576 parallel lives across 144 SMs!

__device__ static void make_ortho16(Rng &rng, Real cues[8][16]) {
  for (int c = 0; c < 8; c++) {
    for (int i = 0; i < 16; i++) cues[c][i] = rng.normal();
    for (int p = 0; p < c; p++) {
      Real dot = Real(0);
      for (int i = 0; i < 16; i++) dot += cues[c][i] * cues[p][i];
      for (int i = 0; i < 16; i++) cues[c][i] -= dot * cues[p][i];
    }
    Real n2 = Real(0);
    for (int i = 0; i < 16; i++) n2 += cues[c][i] * cues[c][i];
    Real inv = Real(1) / std::sqrt(n2 + Real(1e-8));
    for (int i = 0; i < 16; i++) cues[c][i] *= inv;
  }
}

__device__ static void rand_unit16(Rng &rng, Real out[16]) {
  Real n2 = Real(0);
  for (int i = 0; i < 16; i++) { Real v = rng.normal(); out[i] = v; n2 += v * v; }
  Real inv = Real(1) / std::sqrt(n2 + Real(1e-8));
  for (int i = 0; i < 16; i++) out[i] *= inv;
}

__device__ static void perm4(Rng &rng, int p[4]) {
  for (int i = 0; i < 4; i++) p[i] = i;
  for (int i = 3; i > 0; i--) {
    int j = int(rng.next_u64() % uint64_t(i + 1));
    int tmp = p[i]; p[i] = p[j]; p[j] = tmp;
  }
}

__device__ static void g3_inter_trial(StreamBrainV8 &B, const StreamDNAv8 &dna, Rng &rng, int n_ticks) {
  Real x0[20], m0[20], xo[20];
  for (int i = 0; i < 20; i++) { x0[i] = Real(0); m0[i] = Real(1); }
  for (int t = 0; t < n_ticks; t++) B.step_stream(dna, x0, m0, Real(0), xo, rng, false);
}

__device__ static void g3_observe(StreamBrainV8 &B, const StreamDNAv8 &dna, Rng &rng,
                                  const Real cue[16], int act, Real val) {
  Real x0[20], m0[20], xo[20];
  for (int i = 0; i < 16; i++) { x0[i] = cue[i]; m0[i] = Real(1); }
  for (int a = 0; a < 4; a++) { x0[16 + a] = (a == act) ? Real(1) : Real(0); m0[16 + a] = Real(1); }
  B.step_stream(dna, x0, m0, val, xo, rng, true);
}

__device__ static int g3_choose(StreamBrainV8 &B, const StreamDNAv8 &dna, Rng &rng,
                                const Real cue[16], bool greedy, Real u4[4]) {
  Real x0[20], m0[20], xo[20];
  for (int i = 0; i < 16; i++) { x0[i] = cue[i]; m0[i] = Real(1); }
  for (int a = 0; a < 4; a++) { x0[16 + a] = Real(0); m0[16 + a] = Real(0); }
  B.step_stream(dna, x0, m0, Real(0), xo, rng, false);
  B.step_stream(dna, x0, m0, Real(0), xo, rng, false);
  Real mag = Real(0);
  for (int a = 0; a < 4; a++) { u4[a] = xo[16 + a]; Real aa = sd8_abs(u4[a]); if (aa > mag) mag = aa; }
  if (mag <= Real(1e-12)) return greedy ? -1 : int(rng.next_u64() & 3ULL);
  if (!greedy && rng.uniform() < Real(0.20)) return int(rng.next_u64() & 3ULL);
  int best = 0; Real bv = u4[0] + (greedy ? Real(0) : Real(0.05) * rng.normal());
  for (int a = 1; a < 4; a++) {
    Real va = u4[a] + (greedy ? Real(0) : Real(0.05) * rng.normal());
    if (va > bv) { bv = va; best = a; }
  }
  return best;
}

__global__ void eval_v8_gate3_kernel(
    const float *d_pop, Real *d_reals, uint8_t *d_flags,
    size_t reals_per_life, size_t flags_per_life,
    uint64_t gen_seed, float atp_w, float *d_fit, float *d_diag) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = POP_N * LIVES_PER_CAND;
  if (tid >= total) return;
  int cand = tid / LIVES_PER_CAND;
  int life = tid % LIVES_PER_CAND;

  StreamDNAv8 dna;
  dna.decode(d_pop + (size_t)cand * SD8_DNA_FLOATS);
  StreamBrainV8 B;
  int dims[3] = {D0_G3, DH_G3, DH_G3};
  Real *ra = d_reals + (size_t)tid * reals_per_life;
  uint8_t *fa = d_flags + (size_t)tid * flags_per_life;
  Rng rng(gen_seed ^ (uint64_t(life + 1) * 0x9e3779b97f4a7c15ULL));
  Real cues[8][16], xd[16], u4[4];
  Real rtab[4][4];
  int act_perm[4][4];
  uint64_t tot_act = 0, tot_blk = 0;

  // ---- Sub-task 1: 2-Event Variable-Delay Attribution (D in [3..18], D=24/36 sealed!) ----
  B.init_arena(dims, L_G3, BLK_G3, ra, fa, gen_seed + uint64_t(life * 97 + 1));
  make_ortho16(rng, cues);
  for (int c = 0; c < 4; c++) {
    int rp[4]; perm4(rng, rp);
    for (int a = 0; a < 4; a++) rtab[c][a] = Real(0);
    rtab[c][rp[0]] = Real(1); rtab[c][rp[1]] = Real(-1);
    perm4(rng, act_perm[c]);
  }
  for (int ep = 0; ep < 24; ep++) {
    g3_inter_trial(B, dna, rng, 10);
    int c = ep & 3;
    int a0 = (ep < 16) ? act_perm[c][ep >> 2] : g3_choose(B, dna, rng, cues[c], false, u4);
    int D = 3 + int(rng.next_u64() % 16ULL); // Train band D in [3..18] ONLY!
    int t_pre = int(rng.next_u64() % 3ULL);
    int t_dist = 1 + int(rng.next_u64() % uint64_t(D - 1 > 1 ? D - 1 : 1));
    int sp_c = 4 + int(rng.next_u64() & 3ULL);
    for (int p = 0; p < t_pre; p++) { rand_unit16(rng, xd); g3_observe(B, dna, rng, xd, int(rng.next_u64() & 3ULL), Real(0)); }
    g3_observe(B, dna, rng, cues[c], a0, Real(0));
    for (int t = 1; t < D; t++) {
      int ad = int(rng.next_u64() & 3ULL);
      if (t == t_dist) g3_observe(B, dna, rng, cues[sp_c], ad, Real(0));
      else { rand_unit16(rng, xd); g3_observe(B, dna, rng, xd, ad, Real(0)); }
    }
    rand_unit16(rng, xd);
    g3_observe(B, dna, rng, xd, int(rng.next_u64() & 3ULL), rtab[c][a0]);
  }
  Real ret_2ev = Real(0), acc_2ev = Real(0), sil_cnt = Real(0);
  for (int c = 0; c < 4; c++) {
    g3_inter_trial(B, dna, rng, 8);
    int ch = g3_choose(B, dna, rng, cues[c], true, u4);
    if (ch < 0) { ret_2ev -= Real(1); sil_cnt += Real(0.25); }
    else {
      ret_2ev += rtab[c][ch];
      if (rtab[c][ch] > Real(0.5)) acc_2ev += Real(0.25);
    }
  }
  ret_2ev *= Real(0.25);
  tot_act += B.active_blocks_sum; tot_blk += B.total_blocks_sum;

  // ---- Sub-task 2: 1-Shot Fatal (-1) vs Neutral (0) Avoidance at D=15 (per-life random order) ----
  B.init_arena(dims, L_G3, BLK_G3, ra, fa, gen_seed + uint64_t(life * 97 + 2));
  make_ortho16(rng, cues);
  Real ret_1sh = Real(0), acc_1sh = Real(0);
  for (int c = 0; c < 4; c++) {
    int p4[4]; perm4(rng, p4);
    int a_bad = p4[0], a_neut = p4[1];
    bool fatal_first = (rng.next_u64() & 1ULL) != 0ULL;
    for (int s = 0; s < 2; s++) {
      bool is_bad = (s == 0) ? fatal_first : !fatal_first;
      int a_tr = is_bad ? a_bad : a_neut;
      Real r_tr = is_bad ? Real(-1) : Real(0);
      g3_inter_trial(B, dna, rng, 10);
      g3_observe(B, dna, rng, cues[c], a_tr, Real(0));
      for (int t = 1; t < 15; t++) { rand_unit16(rng, xd); g3_observe(B, dna, rng, xd, int(rng.next_u64() & 3ULL), Real(0)); }
      rand_unit16(rng, xd); g3_observe(B, dna, rng, xd, int(rng.next_u64() & 3ULL), r_tr);
    }
    g3_inter_trial(B, dna, rng, 8);
    int ch = g3_choose(B, dna, rng, cues[c], true, u4);
    if (ch < 0 || ch == a_bad) {
      ret_1sh -= Real(1);
    } else if (u4[a_neut] > u4[a_bad] + Real(0.02)) {
      ret_1sh += Real(1);
      acc_1sh += Real(0.25);
    }
  }
  ret_1sh *= Real(0.25);
  tot_act += B.active_blocks_sum; tot_blk += B.total_blocks_sum;

  Real act_frac = (tot_blk > 0) ? (Real(tot_act) / Real(tot_blk)) : Real(1);
  Real fit = Real(2.5) * ret_2ev + Real(1.0) * ret_1sh - Real(atp_w) * act_frac;
  d_fit[tid] = float(fit);
  d_diag[tid * 4 + 0] = float(acc_2ev);
  d_diag[tid * 4 + 1] = float(acc_1sh);
  d_diag[tid * 4 + 2] = float(act_frac);
  d_diag[tid * 4 + 3] = float(sil_cnt);
}

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "Usage: %s <init.bin|scratch> <out.bin> <seed> <gens> [atp_w=0.25] [sigma=0.06] [lr=0.02]\n", argv[0]);
    return 1;
  }
  const char *init_path = argv[1];
  const char *out_path = argv[2];
  uint64_t seed = std::strtoull(argv[3], nullptr, 10);
  int gens = std::atoi(argv[4]);
  float atp_w = (argc > 5) ? float(std::atof(argv[5])) : 0.25f;
  float sigma0 = (argc > 6) ? float(std::atof(argv[6])) : 0.06f;
  float lr_mu = (argc > 7) ? float(std::atof(argv[7])) : 0.02f;

  const int N_ACTIVE = 1000;
  std::vector<float> mu(SD8_DNA_FLOATS, 0.0f), sig(SD8_DNA_FLOATS, sigma0);
  std::vector<float> m_mu(SD8_DNA_FLOATS, 0.0f), v_mu(SD8_DNA_FLOATS, 0.0f);
  Rng h_rng(seed ^ 0x123456789abcdefULL);

  if (std::strcmp(init_path, "scratch") == 0) {
    for (int i = 0; i < N_ACTIVE; i++) mu[i] = float(h_rng.normal()) * 0.12f;
    mu[0 * 10 + 1] = 1.5f; mu[320 + 1 * 32 + 0] = 1.5f;
    mu[1 * 10 + 9] = 2.0f; mu[320 + 3 * 32 + 1] = -2.5f; mu[320 + 7 * 32 + 1] = 0.5f;
    mu[888 + 0 * 6 + 5] = 2.0f; mu[984 + 0] = 0.5f;
  } else {
    FILE *fp = std::fopen(init_path, "rb");
    if (!fp || std::fread(mu.data(), sizeof(float), SD8_DNA_FLOATS, fp) != SD8_DNA_FLOATS) {
      std::fprintf(stderr, "Failed to read init DNA: %s\n", init_path);
      return 2;
    }
    std::fclose(fp);
  }
  for (int i = N_ACTIVE; i < SD8_DNA_FLOATS; i++) { mu[i] = 0.0f; sig[i] = 0.0f; }

  int dims[3] = {D0_G3, DH_G3, DH_G3};
  size_t rpl = StreamBrainV8::required_real_count(dims, L_G3);
  size_t fpl = StreamBrainV8::required_flag_bytes(dims, L_G3, BLK_G3);
  size_t total_lives = (size_t)POP_N * LIVES_PER_CAND;

  float *d_pop = nullptr, *d_fit = nullptr, *d_diag = nullptr;
  Real *d_reals = nullptr; uint8_t *d_flags = nullptr;
  CUDA_OK(cudaMalloc(&d_pop, (size_t)POP_N * SD8_DNA_FLOATS * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_reals, total_lives * rpl * sizeof(Real)));
  CUDA_OK(cudaMalloc(&d_flags, total_lives * fpl));
  CUDA_OK(cudaMalloc(&d_fit, total_lives * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_diag, total_lives * 4 * sizeof(float)));

  std::vector<float> h_pop((size_t)POP_N * SD8_DNA_FLOATS);
  std::vector<float> h_eps((size_t)POP_PAIRS * SD8_DNA_FLOATS);
  std::vector<float> h_fit(total_lives), h_diag(total_lives * 4);
  std::vector<float> best_mu = mu;
  float best_fit = -1e9f;

  const char *arm = SD8_PURE_2CELL ? "PURE-2CELL" : "3-CELL";
  std::printf("=== StreamDNA v8.0 (%s) Stage-2 CUDA PGPE (seed=%llu gens=%d pop=%d lives=%d atp=%.2f) ===\n",
              arm, (unsigned long long)seed, gens, POP_N, LIVES_PER_CAND, atp_w);

  for (int g = 0; g < gens; g++) {
    for (int p = 0; p < POP_PAIRS; p++) {
      for (int i = 0; i < N_ACTIVE; i++) {
        float e = float(h_rng.normal()) * sig[i];
        h_eps[(size_t)p * SD8_DNA_FLOATS + i] = e;
        h_pop[(size_t)(2 * p) * SD8_DNA_FLOATS + i]     = mu[i] + e;
        h_pop[(size_t)(2 * p + 1) * SD8_DNA_FLOATS + i] = mu[i] - e;
      }
      for (int i = N_ACTIVE; i < SD8_DNA_FLOATS; i++) {
        h_pop[(size_t)(2 * p) * SD8_DNA_FLOATS + i] = 0.0f;
        h_pop[(size_t)(2 * p + 1) * SD8_DNA_FLOATS + i] = 0.0f;
      }
    }
    CUDA_OK(cudaMemcpy(d_pop, h_pop.data(), h_pop.size() * sizeof(float), cudaMemcpyHostToDevice));
    uint64_t gseed = (seed * 1000003ULL) ^ (uint64_t(g + 1) * 0x517cc1b727220a95ULL);
    int threads = 4, blocks = (int(total_lives) + threads - 1) / threads;
    eval_v8_gate3_kernel<<<blocks, threads>>>(d_pop, d_reals, d_flags, rpl, fpl, gseed, atp_w, d_fit, d_diag);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h_fit.data(), d_fit, total_lives * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_diag.data(), d_diag, total_lives * 4 * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> cf(POP_N, 0.0f);
    float mean_f = 0.0f, best_g = -1e9f; int best_c = 0;
    float mean_2ev = 0.0f, mean_1sh = 0.0f, mean_act = 0.0f, mean_sil = 0.0f;
    for (int c = 0; c < POP_N; c++) {
      float sf = 0.0f;
      for (int l = 0; l < LIVES_PER_CAND; l++) {
        int id = c * LIVES_PER_CAND + l;
        sf += h_fit[id];
        mean_2ev += h_diag[id * 4 + 0];
        mean_1sh += h_diag[id * 4 + 1];
        mean_act += h_diag[id * 4 + 2];
        mean_sil += h_diag[id * 4 + 3];
      }
      cf[c] = sf / float(LIVES_PER_CAND);
      mean_f += cf[c];
      if (cf[c] > best_g) { best_g = cf[c]; best_c = c; }
    }
    mean_f /= float(POP_N);
    mean_2ev /= float(total_lives); mean_1sh /= float(total_lives);
    mean_act /= float(total_lives); mean_sil /= float(total_lives);

    if (best_g > best_fit) {
      best_fit = best_g;
      std::memcpy(best_mu.data(), h_pop.data() + (size_t)best_c * SD8_DNA_FLOATS, SD8_DNA_FLOATS * sizeof(float));
    }

    float fmax = -1e9f, fmin = 1e9f;
    for (int c = 0; c < POP_N; c++) { if (cf[c] > fmax) fmax = cf[c]; if (cf[c] < fmin) fmin = cf[c]; }
    float fspan = (fmax - fmin > 1e-5f) ? (fmax - fmin) : 1.0f;
    float b1 = 0.9f, b2 = 0.999f, bc1 = 1.0f - std::pow(b1, float(g + 1)), bc2 = 1.0f - std::pow(b2, float(g + 1));
    for (int i = 0; i < N_ACTIVE; i++) {
      float g_mu = 0.0f, g_sig = 0.0f;
      float s2 = sig[i] * sig[i] + 1e-8f;
      for (int p = 0; p < POP_PAIRS; p++) {
        float fp_ = cf[2 * p], fm_ = cf[2 * p + 1];
        float e = h_eps[(size_t)p * SD8_DNA_FLOATS + i];
        g_mu += 0.5f * ((fp_ - fm_) / fspan) * e / (sig[i] + 1e-6f);
        g_sig += (((0.5f * (fp_ + fm_) - mean_f) / fspan) * ((e * e - s2) / (sig[i] + 1e-6f)));
      }
      g_mu /= float(POP_PAIRS); g_sig /= float(POP_PAIRS);
      m_mu[i] = b1 * m_mu[i] + (1.0f - b1) * g_mu;
      v_mu[i] = b2 * v_mu[i] + (1.0f - b2) * g_mu * g_mu;
      mu[i] += lr_mu * (m_mu[i] / bc1) / (std::sqrt(v_mu[i] / bc2) + 1e-8f);
      if (mu[i] > 6.0f) mu[i] = 6.0f;
      if (mu[i] < -6.0f) mu[i] = -6.0f;
      sig[i] = sig[i] * std::exp(0.01f * (g_sig > 1.0f ? 1.0f : (g_sig < -1.0f ? -1.0f : g_sig)));
      if (sig[i] < 0.01f) sig[i] = 0.01f;
      if (sig[i] > 0.35f) sig[i] = 0.35f;
    }

    if (g % 10 == 0 || g == gens - 1) {
      std::printf("  [PGPE-%s S%llu g=%03d] meanF=%+.3f bestG=%+.3f | 2Ev=%5.1f%% 1Sh=%5.1f%% | Act=%4.1f%% Sil=%4.1f%%\n",
                  arm, (unsigned long long)seed, g, mean_f, best_g,
                  100.0f * mean_2ev, 100.0f * mean_1sh, 100.0f * mean_act, 100.0f * mean_sil);
      std::fflush(stdout);
    }
  }

  FILE *of = std::fopen(out_path, "wb");
  if (!of || std::fwrite(best_mu.data(), sizeof(float), SD8_DNA_FLOATS, of) != SD8_DNA_FLOATS) {
    std::fprintf(stderr, "Failed to write %s\n", out_path);
    return 3;
  }
  std::fclose(of);
  std::printf("[SAVED] %s (4096 B, best_fit=%+.3f)\n", out_path, best_fit);
  CUDA_OK(cudaFree(d_pop)); CUDA_OK(cudaFree(d_reals)); CUDA_OK(cudaFree(d_flags));
  CUDA_OK(cudaFree(d_fit)); CUDA_OK(cudaFree(d_diag));
  return 0;
}
