# StreamDNA Research & Autonomous Execution Rules (`AGENTS.md`)

**Mission**: Discover a minimal, scale-ready digital DNA (`core/streamdna_v7.hpp`, ~1–4 KB) that grows general continual intelligence from **pure zero prior (`mu = 0.0`)** inside a single homogeneous neural stack (`Input → [Bidirectional Predictive Layer]×L → Output`)—strictly following the **Bitter Lesson** so every gain comes from generality and scale, never human crutches.

---

## 1. Architecture North Star (What Must Stay Pure)

- **Single Ultra-Thin Substrate**: Arbitrary depth `L = 2..32`, arbitrary widths `D_0..D_{L-1}`, one flat pre-allocated arena (`0` runtime `malloc/new`), hardware block-zero skip on inactive blocks, compact `Used`-only cloning.
- **Immutable Growth Program (`StreamDNA`)**: Only generic local micro-circuits (`C_theta` neuron cell, `L_phi` synaptic plasticity cell, `G_omega` continuous motor gate) with **zero hand-tuned biological scalar ranges in `decode()`**.
- **Permanently Banned Legacy Scaffolding** (never re-introduce):
  - Multi-skin cortical shells (`Sensory / Temporal / Episodic / Cognitive` separate modules),
  - Hand-coded planners / `CEM` / `W_tr[9][9]` / `W_ep[4][16]` / `W_fam` / `u_mem` / `W_rec` / 2D advection,
  - Artificial C++ tree data structures (`CoarseToFinePool` frontier-leaf promotion trees),
  - External mode switches (`free_run_clamp`, `reset_state()`), hardcoded pain/comfort channel indices, or fitness penalties on internal proxies.

---

## 2. The `core/` Constitution (6 Hard Red Lines)

Treat `core/streamdna_v7.hpp` like Transformer primitives (`Attention + MLP + RMSNorm`): **frozen by default, branchless GEMM-ready**.

1. **Pure Tensor / GEMM Purity**:
   - **NEVER** add value-dependent, layer-index, or channel-index branches inside `core/` forward or plasticity loops (e.g., `if (xi != 0)` zero-masking tricks, `if (l == 0 && ext_mask <= 0) continue`, hardcoded modality slices like `256 / 272 / 280` or `i == 0` pain).
   - Every core linear/norm step must map directly to branchless Tensor/GEMM (or block-sparse GEMM) ops.
2. **Single Learning Rule & Single Error Source**:
   - **NEVER** hand-split `W_bu` and `W_td` into different C++ loss functions (e.g., K-Means `src - w_k` for `W_bu` vs `err_pred` for `W_td`). `W_td`, `W_bu`, and `W_val` must share the same `L_phi` cell and unified predictive-coding dynamics (`err_pred` + NLMS `1 / (1 + ||h||^2)`).
3. **No Per-Neuron RNG Stream Branching**:
   - Never gate `rng.normal()` on per-neuron floating thresholds (e.g., `if (namp > 1e-5)`), which causes chaotic RNG stream desync under tiny perturbations.
4. **`core/` Is Frozen by Default**:
   - **NEVER** edit `core/` reflexively just because a benchmark score is low.
5. **Never Water Down Audits**:
   - **NEVER** weaken `audit_*.py` difficulty to raise scores (e.g., removing mid-delay distractors, shrinking OOD sets, loosening match thresholds). Audits may only grow stricter or add parallel metrics while preserving prior baselines.
6. **Two Mandatory Pre-Edit Filters + One-Patch Stop Rule (No "Physics Disguise" for Hacks)**:
   - Before proposing ANY edit to `core/`, explicitly verify:
     1. *Does it stay smooth and Lipschitz-continuous under `±1e-5 .. ±1e-3` real sensor noise on silent wires?*
     2. *Does it still map cleanly to standard GEMM / block-sparse GEMM at `D = 1,000,000` and `L = 32`?*
   - If either answer is no or uncertain, reject the edit.
   - **One-Patch Stop Rule**: If a proposed `core/` edit hits an edge-case failure in `test_anti_crutch.py` and needs a 2nd patch or magic constant (e.g., tie-break `+ 0.05`, `min(g_abs, g_rel)` patch algebra) to pass, **IMMEDIATELY REVERT `core/`** — a true first-principles primitive is 1 clean textbook line, never a multi-patch algebraic workaround.
   - **Autonomous `/goal` Freeze**: During autonomous `/goal` execution, `core/streamdna_v7.hpp` is **strictly bugfix & subtraction only**; adding any new mathematical primitive to `core/` requires explicit user review first.

---

## 2.5. Evolution Fitness Purity Constitution (Zero Reward Engineering / Zero Internal Peeking)

`evolve_*.cu` fitness is equally bound by First Principles & the Bitter Lesson (mechanically scanned by `tests/test_anti_crutch.py` Check 6):

1. **External Observable Consequences Only**:
   - **NEVER** peek at unobserved internal states (e.g., internal `x_hat` on unobserved modalities or fallback `x_hat` when external `xout == 0`) to reward an organism for silent "almost right" guesses. Score ONLY external observable outcomes!
2. **Real Physical Metabolic / Compute Cost Only**:
   - **NEVER** fabricate synthetic bonus multipliers like `(1 - act_frac) * vis * cm * ood`.
   - Model metabolic/compute scarcity physically: an **unconditional additive energy/ATP drain** (`- c_atp * act_frac`) or a hard compute/energy budget where firing unnecessary blocks genuinely costs survival energy.
3. **No Hand-Sculpted Coupling Hacks**:
   - **NEVER** invent synthetic cross-metric coupling gates (`syn_gate = sqrt(a * b)`) or stack 15+ hand-tweaked shaping coefficients to push PGPE over a specific benchmark bar. Keep task weights clean, simple, and uniform; if an organism trades off a capability, improve environment diversity (`B`, widths, correlation, conflict) or evolution compute instead!

---

## 3. Reversed Debugging Priority (Evidence Before Hypothesis)

When any metric lags or fails blind audit, **ALWAYS** follow this exact order:

0. **Run a 3-Second Trace First (Never Guess!)**:
   - Print exact per-tick `r0`, `g_motor`, `||x_hat||` per slice, `cos(x_hat, target)`, and real feature overlap matrices (like real Mandarin STRF cosine similarity) before forming any hypothesis.
1. **Check Real Implementation Bugs**:
   - CUDA cross-warp shared-memory races (e.g., Warp 0 writing `[32..47]` while Warp 1 clears `[tx]` without `__syncthreads()` — rule: *each thread `tx` writes ONLY its own index `[tx]`!*),
   - Shared-memory reduction buffer clobbers (`red0/red1` overwritten before read),
   - 1-tick time misalignment (`err_pred` vs `x_hat`), `STRIDE_W` / arena overflow, FP32-vs-FP64 parity mismatch, or stale snapshot state.
2. **Upgrade Evolution Realism & Compute (Preferred Bitter-Lesson Lever)**:
   - Unequal-width & unequal-energy multimodal boundaries (`10×–30×` energy ratios),
   - Multi-scale geometry diversity during evolution (varying `B ∈ {8, 16}`, depth `L`, width `D`),
   - Realistic correlated/overlapping stimuli (`cos = 0.45..0.75` between classes & OOD, NOT toy `cos = 0.0` orthogonal vectors),
   - Realistic `±1e-3` sensor noise floor on all boundary wires,
   - Real physical conflict tasks + unconditional additive metabolic/compute energy drain (`- c_atp * act_frac`),
   - Scale up population, generations, or DNA micro-circuit width (`1 KB → 2–4 KB`).
3. **Modify `core/` ONLY as a Last Resort**:
   - Must satisfy all 6 Red Lines in Section 2 AND pass `python3 tests/test_anti_crutch.py` **100% GREEN** before compiling or launching on GPU.

---

## 4. The 4-Gate Quantitative Staircase (Zero Premature Advancement)

**Hard Rule**: Never advance to Gate `k+1` until Gate `k` clears its strict local IEEE FP64 zero-retrain blind audit!

- **Gate 1 — Unified Continual Cortex (Zero-Retrain `48D → 280D`, 3 Geometries `L3_Std / L3_Wide / L4_Deep`, 36 lives/geom)**:
  - Vision Base / Novel / 25%-Occluded: `≥ 90% / ≥ 90% / ≥ 80%` (`OccR² ≥ +0.60`),
  - Real 16 kHz Mandarin Voice & Post-Continual Retention: `≥ 80%` with minimal forgetting,
  - Continuous Silent Reading (`Vis → imagined Aud → Motor`): `≥ 65%`,
  - Exact-0 OOD Silence (`max|u_sil| == 0.0`): `≥ 90%`,
  - Directed Sequence (`A→B→C→D`): `≥ 95%` (`R² ≥ +0.90`),
  - Native Working Memory (ZERO `u_mem`/`W_rec`): Pure Silence `24t / Unseen 48t ≥ 80%` AND Mid-Delay Distractor `WM_Dist ≥ 50%`,
  - Strictly `max_runtime_allocs == 0`, exact Twin 0-shot snapshot parity, and healthy width scaling (`L3_Wide ≥ L3_Std`).
- **Gate 2 — Autonomous Counterfactual Dreaming & Embodied Physics (EXACT SAME `core/streamdna_v7.hpp`, ZERO CEM / ZERO `W_tr`)**:
  - Uses native grounded `valence` + `L_phi`-learned `v_hat` + `G_omega` to autonomously suppress unsafe action, run closed-loop cortical rollouts (`m0 = 0`), and control continuous 2D/3D MuJoCo bodies without any external planner or mode switch.
- **Gate 3 — Long-Delay Causal Attribution (`D = 15 / 24`, EXACT SAME `core/streamdna_v7.hpp`, ZERO `W_ep` / `W_fam`)**:
  - Solves delayed-consequence credit assignment natively inside the continuous multi-timescale stack.
- **Gate 4 — Real Cluttered High-Dim Physical World & Scaling Laws**:
  - High-dim RGB-D / multi-DoF contact manipulation / dynamic obstacles, demonstrating monotonic Scaling Laws across width, depth, and DNA capacity.

### Anti-Loop & Escalation Discipline
- **3-Round Pivot Rule**: If 3 consecutive runs on the same Gate produce no meaningful gain on the strict blind audit, STOP micro-tuning, run a deep 3-second trace diagnosis, and pivot to a structurally cleaner hypothesis.
- **Stop & Ask User**: Only halt autonomous runs when hitting an unrecoverable blocker (hardware/quota failure) or a fundamental paradigm decision (e.g., changing `core/` primitives beyond pure bugfixes/subtractions, or pushing to `main`).

---

## 5. Mandatory Verification, GPU & Git Hygiene

1. **Mandatory Pre-GPU Gate**:
   - Run `python3 tests/test_anti_crutch.py` locally after ANY edit to `core/` or `evolve_*.cu`. All 7 checks must pass before launching GPU runs.
2. **Remote RTX 5090 Operations**:
   - Read SSH credentials from `/home/quyaonan/workspace/.autodl_ssh.txt` via `grep`/`sed` (never `source` unquoted `SSH_CMD`).
   - Always prepend `export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:$PATH`.
   - Always launch remote training detached (`setsid nohup python -u ... </dev/null >/root/streamdna/<log>.log 2>&1 &`) so SSH disconnects or local cancellations never interrupt GPU work.
   - Never use `pkill -f` with a pattern that matches your own SSH command string; kill by explicit PID or `[r]un_...` bracket trick.
   - Always check `cudaDeviceSynchronize()` and `std::abort()` on any CUDA kernel error.
3. **Git, Docs & Cleanliness**:
   - **NEVER** touch `main` (`62eff2e`) without explicit user approval.
   - Planned 3-milestone `main` history: (1) `62eff2e` base `v3.2` → (2) squashed `b6cd18b` `v6.1` (only after aligning its `README.md` and technical report!) → (3) future squashed `v7.0` scale-ready foundation.
   - Back up verified `v7.0` milestones on a clean research branch (e.g., `research/v7-scale-ready`) with `JOURNEY.md` updated.
   - **NEVER** commit compiled `*.so` / `*.o` binaries, temp logs, or any credentials/hosts/usernames (`seetacloud`, `autodl`, `quyaonan`, `root@`).
4. **Environment Isolation**:
   - **NEVER** touch `/home/quyaonan/workspace/basic_mind`, any Google Colab GPU session, or the busy local RTX 5080.
