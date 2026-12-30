# Conjecture: A Minimal Digital DNA for Unified Embodied Intelligence

> **Historical conjecture (v3.2).** The text below preserves the original [microcolumn design](core/unified_cortex.hpp), its hypotheses and proposed tests. The claims about biology, monotonic scaling and repository-wide invariants reflect that early proposal. They are not established findings of the v1 paper.
>
> For v7.1 through v9.4, including the two-cell graph, activity normalization, event-driven energy costs and unresolved results, see the [README](README.md), [preprint](paper/streamdna_digital_phylogeny.pdf) and [independent audit](paper/INDEPENDENT_FINAL_AUDIT.md).

> **Core Thesis**
> 1. **Evolution discovers *developmental & local plasticity rules*, not static task weights.**
> 2. **One uniform geometric substrate — with NO brain/cerebellum split — suffices for both real-time motor control and multi-step abstract cognition.**
> 3. **If nature discovered this via physical selection, machines can evolve it orders of magnitude faster and scale it without retraining.**

---

## 1. The Structural Bottleneck of Today's Embodied AI

Mainstream embodied AI splits intelligence into two incompatible pieces:
- a **frozen / offline-trained "brain"** (billion-parameter VLA/LLM trained via global backpropagation on static datasets), bolted onto
- a **separate "cerebellum"** (task-specific RL/MPC low-level controller).

This split creates four systemic failure modes: changing morphology breaks the policy, mid-life physical injury collapses control, online adaptation triggers catastrophic forgetting, and scaling capacity requires retraining the entire model from scratch.

Nature solves the problem differently. A biological genome cannot store gigabytes of static motor trajectories or world facts. Instead, it encodes a **compact developmental and local plasticity program** (~hundreds of bytes of effective local rules). Every individual is born nearly blank and grows both sensorimotor skill and abstract reasoning through continuous physical interaction under metabolic (ATP) constraints.

---

## 2. Four Separately Falsifiable Propositions

| Proposition | Claim | Falsifiable Test |
|---|---|---|
| **H1 · Compact Local Rule** | Learning, consolidation, and multi-step reasoning rules can be encoded in `~0.25–1.3 KB` (`256–400 B` specialized cores; `1,292 B` Stage-2 unlabeled unified cortex) of shared local parameters, initialized from `0.0` with zero weight freezing. | Starting from blank synapses (`0` columns, `0` weights) on unseen random bodies/worlds, the evolved compact program outperforms blank clones, split-frozen baselines, and online backprop+EWC. |
| **H2 · Unified Substrate (No Brain/Cerebellum Split)** | Motor control and System-2 cognition are instances of the *exact same* continuous manifold matching ($\rho$), local plasticity, sparse spatial routing, and silent internal rollout (`u ≡ 0`). | One single header (`core/unified_cortex.hpp`) with zero branch-specific hacks simultaneously drives coupled physical control, mid-life limb severance self-healing, multi-hop silent planning, counterfactual pain avoidance, and epistemic curiosity. |
| **H3 · Zero-Retrain Scaling** | Freezing the evolved compact DNA and only increasing the individual's microcolumn capacity (`cap`) monotonically increases lifelong skill mastery while maintaining microsecond latency via `SparseCortex`. | Sweep `cap` (`8 → 32 → 128 → 512 → 4,096`) with the **exact same frozen DNA bytes** and verify monotonic mastery gain + constant `O(1)` latency (`< 20 μs` CPU FP64). |
| **H4 · Four-Pillar Bilevel Evolution** | Rather than waiting for slow open-ended ecological evolution (prone to passive local optima), four minimal developmental pressures suffice to evolve general learners at scale: **Supervised feedback × Imitation × Anti-Forgetting × Anti-Memorization (OOD/Exploration ÷ ATP)**. | Co-evolve all genome parameters from `0.0` via PGPE-ClipUp + multiplicative developmental gating; verify across **multiple independent evolutionary seeds** and blind FP64 evaluation. |

---

## 3. Hard Anti-Cheating & Falsification Discipline

Every claim in this repository obeys strict engineering invariants checked by `audit/verify.py`:
1. **Zero backpropagation, zero global softmax, zero tokenizers, zero anatomical channel labels.**
2. **Exact actuator-channel permutation equivariance** (`< 1e-14` in FP64 across 48 random permutations).
3. **Exact zero-input zero-drift** (`0.000e+00` across 10,000 ticks).
4. **Hard silent-thought motor guard**: during internal multi-step planning, external actuator command `max|u| ≡ 0.000e+00`.
5. **Hard severed-limb zero-force guard**: severed actuators exert strictly `0.000e+00` physical force across every simulation substep.
6. **Honest prior disclosure**: `PRIORS_LEDGER.md` explicitly separates evolved DNA bytes (`1,292 B` in Stage-2 `v3.2`) from the fixed local dynamical substrate (`core/unified_cortex.hpp`).
