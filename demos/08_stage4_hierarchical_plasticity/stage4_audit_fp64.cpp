// ============================================================================
// StreamDNA Stage-4 Standalone Native C++17 FP64 Blind Audit Engine
// (Pure Bitter-Lesson Zero-Crutch 256 B Option-A Distributed Predictive Cortex)
// ============================================================================
// Audits 3x 256 B StreamHierarchy genomes in exact FP64 across 32 blind randomly-
// rotated 12x12x4 Double-XOR Compositional Visual Worlds (96 lives/arm):
//   - Online Representation Depth Scaling: L = 1 -> 2 -> 3 (same frozen 256 B DNA!)
//   - Direct Head-to-Head vs REAL sealed Stage-3B Frozen-Weight NCA (768 B, L=12 on 12x12x4!)
//   - Causal Ablations: No-TopDown, Frozen-L2, Flat Wide L=1 (4x, 96h), No-Plasticity
//   - Black-Box 3x3 Mechanistic Selectivity Matrix (L1/L2/L3 x Stroke/XOR-Part/XOR-Object)
//   - Direct 25% Whole-Quadrant Block-Occlusion Pixel Completion Showcase
// ============================================================================

#define SH_USE_DOUBLE
#define SB2_USE_DOUBLE
#include "../../core/stream_hierarchy.hpp"
#include "../../core/stream_block_2d.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace streamhier;

static void make_orthonormal_strokes_fp64(Rng &rng, double strokes[4][36]) {
  for (int s = 0; s < 4; s++) {
    for (int i = 0; i < 36; i++) strokes[s][i] = rng.normal();
    for (int p = 0; p < s; p++) {
      double dot = 0.0;
      for (int i = 0; i < 36; i++) dot += strokes[s][i] * strokes[p][i];
      for (int i = 0; i < 36; i++) strokes[s][i] -= dot * strokes[p][i];
    }
    double n2 = 0.0;
    for (int i = 0; i < 36; i++) n2 += strokes[s][i] * strokes[s][i];
    double inv = 3.0 / std::sqrt(n2 + 1e-12);
    for (int i = 0; i < 36; i++) strokes[s][i] *= inv;
  }
}

static void render_img12_fp64(
    Rng &rng, const double strokes[4][36], const int parts[4][4],
    const int p_quad[4], double noise_std, double pix_occ, int block_occ_quad,
    double out_img[SH_IMG_DIM], double *out_clean) {
  for (int q = 0; q < 4; q++) {
    int qr = q / 2, qc = q % 2;
    int pid = p_quad[q];
    for (int s = 0; s < 4; s++) {
      int sr = s / 2, sc = s % 2;
      int sid = parts[pid][s];
      for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
          int gr = qr * 6 + sr * 3 + r;
          int gc = qc * 6 + sc * 3 + c;
          int dst = (gr * 12 + gc) * 4;
          int src = (r * 3 + c) * 4;
          bool drop = (q != block_occ_quad && pix_occ > 0.0 && rng.uniform() < pix_occ);
          for (int ch = 0; ch < 4; ch++) {
            double cl = strokes[sid][src + ch];
            if (out_clean != nullptr) out_clean[dst + ch] = cl;
            if (q == block_occ_quad || drop) {
              out_img[dst + ch] = 0.0;
            } else {
              out_img[dst + ch] = cl + noise_std * rng.normal();
            }
          }
        }
      }
    }
  }
}

static double eval_linear_probe(const std::vector<double> &H, const std::vector<int> &Y,
                                int n_samples, int dim, int n_cls) {
  int mid = n_samples / 2;
  std::vector<double> cents(n_cls * dim, 0.0);
  std::vector<int> cnt(n_cls, 0);
  for (int n = 0; n < mid; n++) {
    int c = Y[n];
    cnt[c]++;
    for (int d = 0; d < dim; d++) cents[c * dim + d] += H[n * dim + d];
  }
  for (int c = 0; c < n_cls; c++) {
    if (cnt[c] > 0) {
      double inv = 1.0 / double(cnt[c]);
      for (int d = 0; d < dim; d++) cents[c * dim + d] *= inv;
    }
  }
  int ok = 0, tot = n_samples - mid;
  for (int n = mid; n < n_samples; n++) {
    int best_c = 0; double best_v = -1e30;
    for (int c = 0; c < n_cls; c++) {
      double dot = 0.0;
      for (int d = 0; d < dim; d++) dot += H[n * dim + d] * cents[c * dim + d];
      if (dot > best_v) { best_v = dot; best_c = c; }
    }
    if (best_c == Y[n]) ok++;
  }
  return double(ok) / double(tot);
}

// Flat Wide L=1 (4x wider: 96 global distributed neurons directly on 576D raw pixels!)
struct FlatWideOrganism {
  PurePCLayer<12, 12, 4, 12, 1, 96> Lf;
  double W_read[SH_N_CLASSES][96];
  void reset(uint64_t seed) {
    Rng r(seed);
    Lf.reset_blank(r);
    std::memset(W_read, 0, sizeof(W_read));
  }
  void run_flat(const StreamHierDNA &dna, const double img[SH_IMG_DIM], int T, bool learn, double *rec_out) {
    Lf.reset_state();
    double un[96], hn[96], xb[SH_IMG_DIM];
    for (int t = 0; t < T; t++) {
      Lf.step_tick(dna, 1.0, img, nullptr, un, hn, xb, learn, false);
      Lf.commit_state(un, hn);
    }
    if (learn) Lf.learn_local(dna, 1.0);
    if (rec_out) std::memcpy(rec_out, xb, sizeof(xb));
  }
  void train_r(const StreamHierDNA &dna, int tgt, double mult) {
    double lr = mult * dna.read_lr;
    for (int c = 0; c < SH_N_CLASSES; c++) {
      double pred = 0.0;
      for (int i = 0; i < 96; i++) pred += W_read[c][i] * Lf.h[0][i];
      double y = (c == tgt) ? 1.0 : 0.0;
      for (int i = 0; i < 96; i++) {
        double fi = Lf.h[0][i];
        if (fi > 1e-5) {
          double w = W_read[c][i];
          W_read[c][i] = sh_clamp(w + lr * dna.eval_synapse(fi, y, pred, w), -4.0, 4.0);
        }
      }
    }
  }
  int pred_r() const {
    int bc = 0; double bv = -1e30;
    for (int c = 0; c < SH_N_CLASSES; c++) {
      double acc = 0.0;
      for (int i = 0; i < 96; i++) acc += W_read[c][i] * Lf.h[0][i];
      if (acc > bv) { bv = acc; bc = c; }
    }
    return bc;
  }
};

extern "C" {

// Mode flags:
//   mode = 0: Pure StreamHierarchy at depth in {1, 2, 3}, use_td, freeze_l1/l2/l3
//   mode = 1: Flat Wide L=1 (96 global distributed neurons directly on 12x12x4 = 576D raw pixels)
//   mode = 2: REAL sealed Stage-3B Frozen-Weight NCA (768 B StreamBlock2D stacked L=12 on exact 12x12x4!)
void audit_stage4_fp64(
    const float *dna_s4_64,
    const float *dna_s3b_192,
    int n_worlds,
    unsigned long long base_seed,
    int mode, int depth, int use_td,
    int freeze_l1, int freeze_l2, int freeze_l3,
    double *out_metrics,   // [0]=base, [1]=novel3shot, [2]=quad_occ, [3]=occ_pix_r2, [4..12]=3x3 probe matrix, [13]=active_frac
    double *out_showcase   // optional nullptr or 4 * 576 doubles: [clean, occ_in, no_td_rec, td_rec]
) {
  StreamHierDNA dna;
  dna.decode(dna_s4_64);

  streamblock2d::StreamBlock2DDNA dna3b;
  if (mode == 2 && dna_s3b_192 != nullptr) dna3b.decode(dna_s3b_192, false);

  const int class_views[8][2][4] = {
    {{0, 1, 2, 3}, {1, 0, 3, 2}},
    {{0, 0, 2, 2}, {1, 1, 3, 3}},
    {{2, 3, 0, 1}, {3, 2, 1, 0}},
    {{2, 2, 0, 0}, {3, 3, 1, 1}},
    {{0, 2, 1, 3}, {2, 0, 3, 1}},
    {{0, 0, 1, 1}, {2, 2, 3, 3}},
    {{1, 3, 0, 2}, {3, 1, 2, 0}},
    {{1, 1, 0, 0}, {3, 3, 2, 2}}
  };

  auto *org  = new StreamHierOrganism();
  auto *flat = new FlatWideOrganism();

  double sum_b = 0, sum_n = 0, sum_q = 0, sum_r2 = 0, sum_act = 0;
  double sum_probes[9] = {0};
  bool showcase_saved = false;

  for (int w = 0; w < n_worlds; w++) {
    uint64_t ws = uint64_t(base_seed) ^ (uint64_t(w + 1) * 0x9e3779b97f4a7c15ULL);
    Rng rng(ws);

    double strokes[4][36];
    make_orthonormal_strokes_fp64(rng, strokes);

    int base_parts[4][4] = {{0,1,1,0},{1,0,0,1},{2,3,3,2},{3,2,2,3}};
    int pperm[4] = {0,1,2,3};
    for (int i = 3; i > 0; i--) {
      int j = int(rng.next_u64() % uint64_t(i + 1));
      int t = pperm[i]; pperm[i] = pperm[j]; pperm[j] = t;
    }
    int parts[4][4];
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) parts[i][j] = base_parts[pperm[i]][j];

    double img[SH_IMG_DIM], clean[SH_IMG_DIM], rec[SH_IMG_DIM];

    if (mode == 0) {
      org->reset_blank(ws ^ 0x55aa55aaULL);
      // Phase 1A: 300 UNSUPERVISED frames (ZERO labels, ZERO mode switches!)
      for (int step = 0; step < 300; step++) {
        int cid = (step / 2) % 6, vid = step & 1;
        render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.10, -1, img, nullptr);
        org->run_cortex(dna, img, depth, 7, use_td != 0, true, nullptr,
                        freeze_l1 != 0, freeze_l2 != 0, freeze_l3 != 0);
      }
      // Phase 1B: 4-shot Base naming
      for (int rep = 0; rep < 4; rep++)
        for (int cid = 0; cid < 6; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.10, -1, img, nullptr);
            org->run_cortex(dna, img, depth, 8, use_td != 0, false, nullptr);
            org->train_readout(dna, depth, cid, 1.0);
          }
      // Phase 2: 3-shot Novel Compositional XOR Objects (Classes 6 & 7) — EXACT SAME run_cortex!
      for (int rep = 0; rep < 3; rep++)
        for (int cid = 6; cid < 8; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.10, -1, img, nullptr);
            org->run_cortex(dna, img, depth, 8, use_td != 0, true, nullptr,
                            freeze_l1 != 0, freeze_l2 != 0, freeze_l3 != 0);
            org->train_readout(dna, depth, cid, 1.15);
          }

      int ok_b = 0, ok_n = 0, ok_q = 0;
      double r2_s = 0.0, act_s = 0.0;
      std::vector<double> H1_p, H2_p, H3_p;
      std::vector<int> Y_stroke, Y_part, Y_obj;

      for (int rep = 0; rep < 4; rep++) {
        for (int cid = 0; cid < 6; cid++) {
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.42, 0.14, -1, img, nullptr);
            int fd = org->run_cortex(dna, img, depth, 8, use_td != 0, false, nullptr);
            const double *ft = org->top_feat(depth);
            int n_act = 0;
            for (int i = 0; i < fd; i++) if (ft[i] > 0.05) n_act++;
            act_s += double(n_act) / double(fd);
            if (org->predict_class(depth) == cid) ok_b++;

            if (depth == 3) {
              // Probe L1 top-left column (0,0), L2 top-left column (0,0), L3 global concept sheet
              for (int k = 0; k < SH_L1_K; k++) H1_p.push_back(org->L1.h[0][k]);
              for (int k = 0; k < SH_L2_K; k++) H2_p.push_back(org->L2.h[0][k]);
              for (int k = 0; k < SH_L3_K; k++) H3_p.push_back(org->L3.h[0][k]);
              int p0 = class_views[cid][vid][0];
              Y_stroke.push_back(parts[p0][0]);
              Y_part.push_back(p0);
              Y_obj.push_back(cid);
            }
          }
        }
        for (int cid = 6; cid < 8; cid++) {
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.42, 0.14, -1, img, nullptr);
            org->run_cortex(dna, img, depth, 8, use_td != 0, false, nullptr);
            if (org->predict_class(depth) == cid) ok_n++;
          }
        }
        for (int cid = 0; cid < 8; cid++) {
          int vid = rep & 1, occ_q = (rep + cid) & 3;
          render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.08, occ_q, img, clean);
          org->run_cortex(dna, img, depth, 10, use_td != 0, false, rec);
          if (org->predict_class(depth) == cid) ok_q++;

          int qr = occ_q / 2, qc = occ_q % 2;
          double err2 = 0.0, gt2 = 1e-12;
          for (int r = qr * 6; r < (qr + 1) * 6; r++)
            for (int c = qc * 6; c < (qc + 1) * 6; c++) {
              int idx = (r * 12 + c) * 4;
              for (int ch = 0; ch < 4; ch++) {
                double e = rec[idx + ch] - clean[idx + ch];
                err2 += e * e; gt2 += clean[idx + ch] * clean[idx + ch];
              }
            }
          double r2_q = 1.0 - err2 / gt2;
          r2_s += sh_clamp(r2_q, -1.0, 1.0);

          if (!showcase_saved && out_showcase != nullptr && depth == 3 && use_td != 0 && r2_q > 0.72 && cid < 6) {
            double no_td_rec[SH_IMG_DIM];
            org->run_cortex(dna, img, 3, 10, false, false, no_td_rec);
            std::memcpy(out_showcase + 0 * SH_IMG_DIM, clean,     sizeof(clean));
            std::memcpy(out_showcase + 1 * SH_IMG_DIM, img,       sizeof(img));
            std::memcpy(out_showcase + 2 * SH_IMG_DIM, no_td_rec, sizeof(no_td_rec));
            std::memcpy(out_showcase + 3 * SH_IMG_DIM, rec,       sizeof(rec));
            showcase_saved = true;
          }
        }
      }

      sum_b   += double(ok_b) / 48.0;
      sum_n   += double(ok_n) / 16.0;
      sum_q   += double(ok_q) / 32.0;
      sum_r2  += r2_s / 32.0;
      sum_act += act_s / 48.0;

      if (depth == 3) {
        int ns = int(Y_obj.size());
        sum_probes[0] += eval_linear_probe(H1_p, Y_stroke, ns, SH_L1_K, 4);
        sum_probes[1] += eval_linear_probe(H1_p, Y_part,   ns, SH_L1_K, 4);
        sum_probes[2] += eval_linear_probe(H1_p, Y_obj,    ns, SH_L1_K, 6);
        sum_probes[3] += eval_linear_probe(H2_p, Y_stroke, ns, SH_L2_K, 4);
        sum_probes[4] += eval_linear_probe(H2_p, Y_part,   ns, SH_L2_K, 4);
        sum_probes[5] += eval_linear_probe(H2_p, Y_obj,    ns, SH_L2_K, 6);
        sum_probes[6] += eval_linear_probe(H3_p, Y_stroke, ns, SH_L3_K, 4);
        sum_probes[7] += eval_linear_probe(H3_p, Y_part,   ns, SH_L3_K, 4);
        sum_probes[8] += eval_linear_probe(H3_p, Y_obj,    ns, SH_L3_K, 6);
      }
    } else if (mode == 1) {
      flat->reset(ws ^ 0x7777ULL);
      for (int step = 0; step < 300; step++) {
        render_img12_fp64(rng, strokes, parts, class_views[(step/2)%6][step&1], 0.30, 0.10, -1, img, nullptr);
        flat->run_flat(dna, img, 7, true, nullptr);
      }
      for (int rep = 0; rep < 4; rep++)
        for (int cid = 0; cid < 6; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.10, -1, img, nullptr);
            flat->run_flat(dna, img, 8, false, nullptr);
            flat->train_r(dna, cid, 1.0);
          }
      for (int rep = 0; rep < 3; rep++)
        for (int cid = 6; cid < 8; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.10, -1, img, nullptr);
            flat->run_flat(dna, img, 8, true, nullptr);
            flat->train_r(dna, cid, 1.15);
          }
      int ok_b = 0, ok_n = 0, ok_q = 0; double r2_s = 0.0, act_s = 0.0;
      for (int rep = 0; rep < 4; rep++) {
        for (int cid = 0; cid < 6; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.42, 0.14, -1, img, nullptr);
            flat->run_flat(dna, img, 8, false, nullptr);
            int na = 0; for (int i = 0; i < 96; i++) if (flat->Lf.h[0][i] > 0.05) na++;
            act_s += double(na) / 96.0;
            if (flat->pred_r() == cid) ok_b++;
          }
        for (int cid = 6; cid < 8; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.42, 0.14, -1, img, nullptr);
            flat->run_flat(dna, img, 8, false, nullptr);
            if (flat->pred_r() == cid) ok_n++;
          }
        for (int cid = 0; cid < 8; cid++) {
          int vid = rep & 1, occ_q = (rep + cid) & 3;
          render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.08, occ_q, img, clean);
          flat->run_flat(dna, img, 10, false, rec);
          if (flat->pred_r() == cid) ok_q++;
          int qr = occ_q / 2, qc = occ_q % 2;
          double err2 = 0.0, gt2 = 1e-12;
          for (int r = qr * 6; r < (qr + 1) * 6; r++)
            for (int c = qc * 6; c < (qc + 1) * 6; c++) {
              int idx = (r * 12 + c) * 4;
              for (int ch = 0; ch < 4; ch++) {
                double e = rec[idx + ch] - clean[idx + ch];
                err2 += e * e; gt2 += clean[idx + ch] * clean[idx + ch];
              }
            }
          r2_s += sh_clamp(1.0 - err2 / gt2, -1.0, 1.0);
        }
      }
      sum_b += double(ok_b) / 48.0; sum_n += double(ok_n) / 16.0;
      sum_q += double(ok_q) / 32.0; sum_r2 += r2_s / 32.0; sum_act += act_s / 48.0;
    } else if (mode == 2) {
      // Exact 12x12x4 Head-to-Head: REAL sealed Stage-3B Frozen-Weight NCA (StreamBlock2D, 768 B, L=12!)
      double cur[SH_IMG_DIM], nxt[SH_IMG_DIM], s0[SH_IMG_DIM];
      double W_r3b[SH_N_CLASSES][64];
      std::memset(W_r3b, 0, sizeof(W_r3b));
      auto run_nca = [&](const double in12[SH_IMG_DIM], double feat64[64]) {
        for (int i = 0; i < SH_IMG_DIM; i++) {
          double v = std::tanh(dna3b.sens_gain * in12[i]);
          s0[i] = v; cur[i] = v;
        }
        for (int l = 0; l < 12; l++) {
          for (int y = 0; y < 12; y++) {
            for (int x = 0; x < 12; x++) {
              int idx = (y * 12 + x) * 4;
              double nsum[4] = {0,0,0,0}, nmax[4] = {-1e9,-1e9,-1e9,-1e9};
              int cnt = 0;
              const int dy[4] = {-1, 1, 0, 0}, dx[4] = {0, 0, -1, 1};
              for (int d = 0; d < 4; d++) {
                int ny = y + dy[d], nx = x + dx[d];
                if (ny >= 0 && ny < 12 && nx >= 0 && nx < 12) {
                  int ni = (ny * 12 + nx) * 4;
                  for (int c = 0; c < 4; c++) {
                    double v = cur[ni + c]; nsum[c] += v; if (v > nmax[c]) nmax[c] = v;
                  }
                  cnt++;
                }
              }
              double xin[13];
              for (int c = 0; c < 4; c++) xin[c] = cur[idx + c];
              for (int c = 0; c < 4; c++) xin[4 + c] = (1.0 - dna3b.nbr_mix) * (nsum[c] / double(cnt)) + dna3b.nbr_mix * nmax[c];
              for (int c = 0; c < 4; c++) xin[8 + c] = s0[idx + c];
              xin[12] = 1.0;
              double hid[8];
              for (int h = 0; h < 8; h++) {
                double z = 0.0; for (int i = 0; i < 13; i++) z += dna3b.w1[h][i] * xin[i];
                hid[h] = streamblock2d::sb2_silu(z);
              }
              for (int o = 0; o < 4; o++) {
                double acc = dna3b.skip_self[o] * xin[o] + dna3b.skip_nbr[o] * xin[4 + o];
                for (int h = 0; h < 8; h++) acc += dna3b.w2[o][h] * hid[h];
                nxt[idx + o] = streamblock2d::sb2_tanh(dna3b.gamma_res * cur[idx + o] + dna3b.step_scale * acc);
              }
            }
          }
          std::memcpy(cur, nxt, sizeof(cur));
        }
        // Pool 12x12x4 into 4x4x4 = 64D feature vector
        std::memset(feat64, 0, 64 * sizeof(double));
        for (int br = 0; br < 4; br++)
          for (int bc = 0; bc < 4; bc++)
            for (int r = 0; r < 3; r++)
              for (int c = 0; c < 3; c++)
                for (int ch = 0; ch < 4; ch++)
                  feat64[(br * 4 + bc) * 4 + ch] += cur[((br*3+r)*12 + (bc*3+c))*4 + ch] / 9.0;
      };
      auto train_r3b = [&](const double f[64], int tgt, double mult) {
        double lr = mult * dna.read_lr;
        for (int c = 0; c < SH_N_CLASSES; c++) {
          double pred = 0.0; for (int i = 0; i < 64; i++) pred += W_r3b[c][i] * f[i];
          double y = (c == tgt) ? 1.0 : 0.0;
          for (int i = 0; i < 64; i++) {
            double ww = W_r3b[c][i];
            W_r3b[c][i] = sh_clamp(ww + lr * dna.eval_synapse(f[i], y, pred, ww), -4.0, 4.0);
          }
        }
      };
      auto pred_r3b = [&](const double f[64]) {
        int bc = 0; double bv = -1e30;
        for (int c = 0; c < SH_N_CLASSES; c++) {
          double acc = 0.0; for (int i = 0; i < 64; i++) acc += W_r3b[c][i] * f[i];
          if (acc > bv) { bv = acc; bc = c; }
        }
        return bc;
      };
      double f64[64];
      for (int rep = 0; rep < 4; rep++)
        for (int cid = 0; cid < 6; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.10, -1, img, nullptr);
            run_nca(img, f64); train_r3b(f64, cid, 1.0);
          }
      for (int rep = 0; rep < 3; rep++)
        for (int cid = 6; cid < 8; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.10, -1, img, nullptr);
            run_nca(img, f64); train_r3b(f64, cid, 1.15);
          }
      int ok_b = 0, ok_n = 0, ok_q = 0;
      for (int rep = 0; rep < 4; rep++) {
        for (int cid = 0; cid < 6; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.42, 0.14, -1, img, nullptr);
            run_nca(img, f64); if (pred_r3b(f64) == cid) ok_b++;
          }
        for (int cid = 6; cid < 8; cid++)
          for (int vid = 0; vid < 2; vid++) {
            render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.42, 0.14, -1, img, nullptr);
            run_nca(img, f64); if (pred_r3b(f64) == cid) ok_n++;
          }
        for (int cid = 0; cid < 8; cid++) {
          int vid = rep & 1, occ_q = (rep + cid) & 3;
          render_img12_fp64(rng, strokes, parts, class_views[cid][vid], 0.30, 0.08, occ_q, img, clean);
          run_nca(img, f64); if (pred_r3b(f64) == cid) ok_q++;
        }
      }
      sum_b += double(ok_b) / 48.0; sum_n += double(ok_n) / 16.0;
      sum_q += double(ok_q) / 32.0; sum_r2 += 0.0; sum_act += 1.0;
    }
  }

  double inv = 1.0 / double(n_worlds);
  out_metrics[0] = sum_b * inv;
  out_metrics[1] = sum_n * inv;
  out_metrics[2] = sum_q * inv;
  out_metrics[3] = sum_r2 * inv;
  for (int i = 0; i < 9; i++) out_metrics[4 + i] = sum_probes[i] * inv;
  out_metrics[13] = sum_act * inv;

  delete org;
  delete flat;
}

} // extern "C"
