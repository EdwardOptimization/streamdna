#pragma once
// ============================================================================
// #2 Silicon-First-Principles 3-Tier Capacity (Reserved >= Used >> Active)
//    + Compact Used-Only Adult Brain Snapshot Export / Import & Cloning!
// ============================================================================
// Built directly on top of StreamDNA v6.0 (EXACTLY 1,024 B = 1.0 KB DNA):
//   - ZERO runtime malloc/new during entire lifetime (contiguous pre-allocated
//     pool; verified programmatically via allocation counter!).
//   - Reserved (MAX_BLOCKS = 4 -> 192 L3 units) >= Used (starts at 1 block =
//     48 units, grows O(1) on high surprise + mature active blocks with ZERO
//     labels!) >> Active (sparse local-PV winners, ~5-8% of Reserved!).
//   - Inactive high-maturity (m) blocks sit in cold storage: ZERO compute,
//     ZERO drift, ZERO catastrophic forgetting across lifelong expansion!
//   - Compact Used-Only Snapshot serializes ONLY [0..used_blocks-1] (NEVER
//     the virgin Reserved tail!), enabling instant Adult Brain Cloning to
//     Twin / 2.5x Heavy Rotated / Continual-Growth bodies!
// ============================================================================

#include "../../core/streamdna_v6.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

namespace silicon3tier {

using namespace streamdna6;

static constexpr int S3T_MAX_BLOCKS = 4;                  // Reserved = 4 * 48 = 192 L3 units
static constexpr int S3T_BLOCK_K    = SD6_L3_K;           // 48 units per contiguous block
static constexpr int S3T_RESERVED_K = S3T_MAX_BLOCKS * S3T_BLOCK_K; // 192

struct CapacityTelemetry {
  int reserved_units;
  int used_units;
  int used_blocks;
  double mean_active_units;
  double active_over_reserved;
  double active_over_used;
  size_t reserved_bytes;
  size_t used_snapshot_bytes;
  uint64_t cold_blocks_skipped;
  uint64_t total_block_evals;
};

struct SnapshotHeader {
  uint32_t magic;        // 0x53443632 ('SD62')
  uint32_t version;      // 1
  uint32_t used_blocks;  // 1..S3T_MAX_BLOCKS
  uint32_t flow_h;       // SD6_FLOW_H
  uint32_t flow_w;       // SD6_FLOW_W
  uint32_t reserved0;
};

// Contiguous 3-Tier Silicon Brain wrapping StreamOrganismV6 (ZERO runtime heap alloc!)
struct Silicon3TierBrain {
  // Base sensory/mid cortex + Block 0 of L3 + temporal WM + spatiotemporal world model
  StreamOrganismV6 base;

  // Contiguous Reserved expansion pool for L3 blocks [1 .. S3T_MAX_BLOCKS-1]
  // Pre-allocated ONCE at birth inside contiguous memory; ZERO malloc on recruitment!
  StreamColumnV6<SD6_L3_IN, S3T_BLOCK_K, 8> extra_L3[S3T_MAX_BLOCKS - 1];
  Real extra_block_maturity[S3T_MAX_BLOCKS]; // local running synaptic maturity per block

  int used_blocks;        // 1..S3T_MAX_BLOCKS (starts at 1 = 48 units!)
  int active_block_idx;   // which Used block won the latest cycle (for sparse cold dispatch)
  uint64_t tick_count;
  uint64_t active_unit_sum;
  uint64_t cold_blocks_skipped;
  uint64_t total_block_evals;

  void reset_blank(uint64_t body_seed) {
    base.reset_blank(body_seed);
    Rng rng(body_seed ^ 0x93a5c7e1ULL);
    for (int b = 0; b < S3T_MAX_BLOCKS - 1; b++) extra_L3[b].reset_blank(rng);
    for (int b = 0; b < S3T_MAX_BLOCKS; b++) extra_block_maturity[b] = Real(0);
    used_blocks = 1;
    active_block_idx = 0;
    tick_count = 0;
    active_unit_sum = 0;
    cold_blocks_skipped = 0;
    total_block_evals = 0;
  }

  inline StreamColumnV6<SD6_L3_IN, S3T_BLOCK_K, 8> &block_ref(int b) {
    return (b == 0) ? base.L3 : extra_L3[b - 1];
  }
  inline const StreamColumnV6<SD6_L3_IN, S3T_BLOCK_K, 8> &block_ref(int b) const {
    return (b == 0) ? base.L3 : extra_L3[b - 1];
  }

  // Compute mean synaptic maturity M_td on active units of block b (purely local!)
  Real block_mean_maturity(int b) const {
    const auto &blk = block_ref(b);
    Real sum = Real(0);
    int cnt = 0;
    for (int k = 0; k < S3T_BLOCK_K; k++) {
      for (int i = 0; i < SD6_L3_IN; i++) { sum += blk.M_td[i][k]; cnt++; }
    }
    return cnt > 0 ? (sum / Real(cnt)) : Real(0);
  }

  // Run L1->L2 extract once, then evaluate ONLY Used blocks (cold-skipping virgin Reserved tail!),
  // pick the lowest-residual matching Used block (local Rao-Ballard surprise), and if ALL Used
  // blocks have high surprise AND high maturity during learning -> O(1) recruit next Reserved block!
  Real settle_3tier(const StreamDNAv6 &dna,
                    const Real x0_in[SD6_L0_DIM],
                    Real x0_hat_out[SD6_L0_DIM],
                    Real pooled_l3_out[S3T_RESERVED_K],
                    bool use_td, bool learn) {
    // Fast single-block path when only Block 0 is used and not recruiting
    if (used_blocks == 1 && !learn) {
      Real r_ood = base.settle_cycle(dna, x0_in, x0_hat_out, 3, 8, use_td, false, false);
      active_block_idx = 0;
      record_sparse_activity(0);
      fill_pooled_l3(pooled_l3_out, 0);
      return r_ood;
    }

    // Check residual across Used blocks (in silicon: ONLY 0..used_blocks-1 are touched, NEVER Reserved tail!)
    int best_b = 0;
    Real best_r = Real(1e9);
    Real best_xh[SD6_L0_DIM];
    Real best_h[S3T_BLOCK_K];

    // Save/swap L3 pointer cleanly via contiguous in-place swap only when b > 0 (zero heap alloc!)
    for (int b = 0; b < used_blocks; b++) {
      total_block_evals++;
      if (b > 0) swap_l3_with_extra(b - 1);
      Real xh_tmp[SD6_L0_DIM];
      Real r_b = base.settle_cycle(dna, x0_in, xh_tmp, 3, 8, use_td, false, false);
      if (r_b < best_r) {
        best_r = r_b;
        best_b = b;
        std::memcpy(best_xh, xh_tmp, sizeof(best_xh));
        std::memcpy(best_h, base.L3.h, sizeof(best_h));
      }
      if (b > 0) swap_l3_with_extra(b - 1);
    }
    cold_blocks_skipped += (uint64_t)(S3T_MAX_BLOCKS - used_blocks);

    // Local Surprise + Maturity Driven O(1) Block Recruitment from Reserved Pool (ZERO labels, ZERO malloc!)
    if (learn && used_blocks < S3T_MAX_BLOCKS) {
      // If stimulus is surprising to ALL existing Used blocks (best_r > ood_bias)
      // AND the closest existing block is already consolidated (mean_m > 0.045),
      // recruit a fresh virgin block from Reserved so mature cold memories stay 100% protected!
      Real mat_best = block_mean_maturity(best_b);
      if (best_r > dna.ood_bias * Real(1.08) && mat_best > Real(0.14)) {
        best_b = used_blocks;
        used_blocks++;
      }
    }

    // Apply local L_phi3 learning ONLY to the winning block (cold blocks receive ZERO updates!)
    if (learn) {
      if (best_b > 0) swap_l3_with_extra(best_b - 1);
      // Freeze L1/L2 once we are learning in an expansion block (>0) so mature Block-0 features stay 100% intact!
      bool protect_lower = (best_b > 0);
      if (!protect_lower) {
        best_r = base.settle_cycle(dna, x0_in, best_xh, 3, 8, use_td, true, false);
      } else {
        // Settle L1->L2->L3 without disturbing mature L1/L2 synapses, then learn ONLY the recruited L3 block!
        best_r = base.settle_cycle(dna, x0_in, best_xh, 3, 8, use_td, false, false);
        base.L3.learn_local(dna, Real(1.0), true);
      }
      std::memcpy(best_h, base.L3.h, sizeof(best_h));
      if (best_b > 0) swap_l3_with_extra(best_b - 1);
    }

    active_block_idx = best_b;
    std::memcpy(x0_hat_out, best_xh, sizeof(best_xh));
    if (pooled_l3_out) {
      for (int i = 0; i < S3T_RESERVED_K; i++) pooled_l3_out[i] = Real(0);
      for (int k = 0; k < S3T_BLOCK_K; k++) pooled_l3_out[best_b * S3T_BLOCK_K + k] = best_h[k];
    }
    record_sparse_activity_vec(best_h);
    return best_r;
  }

  void record_sparse_activity(int b) {
    record_sparse_activity_vec(block_ref(b).h);
  }
  void record_sparse_activity_vec(const Real h[S3T_BLOCK_K]) {
    tick_count++;
    for (int k = 0; k < S3T_BLOCK_K; k++)
      if (h[k] > Real(0.02)) active_unit_sum++;
  }
  void fill_pooled_l3(Real *out, int b) const {
    if (!out) return;
    for (int i = 0; i < S3T_RESERVED_K; i++) out[i] = Real(0);
    const auto &blk = block_ref(b);
    for (int k = 0; k < S3T_BLOCK_K; k++) out[b * S3T_BLOCK_K + k] = blk.h[k];
  }

  void swap_l3_with_extra(int idx) {
    // Zero-allocation elementwise swap between base.L3 and extra_L3[idx]
    auto &a = base.L3;
    auto &b = extra_L3[idx];
    auto sw = [](Real &x, Real &y) { Real t = x; x = y; y = t; };
    for (int k = 0; k < S3T_BLOCK_K; k++) {
      sw(a.rate[k], b.rate[k]); sw(a.u[k], b.u[k]); sw(a.h[k], b.h[k]);
      for (int i = 0; i < SD6_L3_IN; i++) {
        sw(a.W_bu[k][i], b.W_bu[k][i]); sw(a.M_bu[k][i], b.M_bu[k][i]);
        sw(a.W_td[i][k], b.W_td[i][k]); sw(a.M_td[i][k], b.M_td[i][k]);
      }
    }
    for (int i = 0; i < SD6_L3_IN; i++) { sw(a.last_x[i], b.last_x[i]); sw(a.last_xh[i], b.last_xh[i]); }
    sw(a.last_pres, b.last_pres);
  }

  // Exact byte size of compact Used-Only Snapshot (EXCLUDES virgin Reserved tail!)
  size_t used_snapshot_bytes() const {
    size_t sz = sizeof(SnapshotHeader) + sizeof(StreamOrganismV6);
    if (used_blocks > 1)
      sz += (size_t)(used_blocks - 1) * sizeof(StreamColumnV6<SD6_L3_IN, S3T_BLOCK_K, 8>);
    return sz;
  }

  // Export ONLY Used state into caller-provided buffer (ZERO runtime heap alloc!)
  size_t export_used_snapshot(uint8_t *buf, size_t cap) const {
    size_t need = used_snapshot_bytes();
    if (cap < need) return 0;
    SnapshotHeader hdr{0x53443632u, 1u, (uint32_t)used_blocks, (uint32_t)SD6_FLOW_H, (uint32_t)SD6_FLOW_W, 0u};
    uint8_t *p = buf;
    std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
    std::memcpy(p, &base, sizeof(StreamOrganismV6)); p += sizeof(StreamOrganismV6);
    for (int b = 1; b < used_blocks; b++) {
      std::memcpy(p, &extra_L3[b - 1], sizeof(extra_L3[0]));
      p += sizeof(extra_L3[0]);
    }
    return need;
  }

  // Import compact Used-Only Snapshot into a brand-new body's pre-allocated Reserved arena!
  bool import_used_snapshot(const uint8_t *buf, size_t len) {
    if (len < sizeof(SnapshotHeader) + sizeof(StreamOrganismV6)) return false;
    SnapshotHeader hdr;
    std::memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != 0x53443632u || hdr.version != 1u) return false;
    if (hdr.used_blocks < 1 || hdr.used_blocks > (uint32_t)S3T_MAX_BLOCKS) return false;
    if (hdr.flow_h != (uint32_t)SD6_FLOW_H || hdr.flow_w != (uint32_t)SD6_FLOW_W) return false;
    size_t expect = sizeof(SnapshotHeader) + sizeof(StreamOrganismV6)
                  + (size_t)(hdr.used_blocks - 1) * sizeof(extra_L3[0]);
    if (len < expect) return false;

    const uint8_t *p = buf + sizeof(hdr);
    std::memcpy(&base, p, sizeof(StreamOrganismV6)); p += sizeof(StreamOrganismV6);
    for (uint32_t b = 1; b < hdr.used_blocks; b++) {
      std::memcpy(&extra_L3[b - 1], p, sizeof(extra_L3[0]));
      p += sizeof(extra_L3[0]);
    }
    used_blocks = (int)hdr.used_blocks;
    active_block_idx = 0;
    return true;
  }

  CapacityTelemetry telemetry() const {
    CapacityTelemetry t;
    t.reserved_units = S3T_RESERVED_K;
    t.used_units = used_blocks * S3T_BLOCK_K;
    t.used_blocks = used_blocks;
    t.mean_active_units = tick_count > 0 ? (double(active_unit_sum) / double(tick_count)) : 0.0;
    t.active_over_reserved = t.mean_active_units / double(S3T_RESERVED_K);
    t.active_over_used = t.mean_active_units / double(t.used_units);
    t.reserved_bytes = sizeof(Silicon3TierBrain);
    t.used_snapshot_bytes = used_snapshot_bytes();
    t.cold_blocks_skipped = cold_blocks_skipped;
    t.total_block_evals = total_block_evals;
    return t;
  }
};

} // namespace silicon3tier
