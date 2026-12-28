# Simulated Five-Persona Referee Review & Point-by-Point Revision Log (Round 1)

**Manuscript**: *StreamDNA: Zero-Retrain Scaling, Activity-Normalized Plasticity, and Event-Driven Metabolic Digital Phylogeny from a 1-KB Two-Cell Genome* (`paper/streamdna_digital_phylogeny.tex`)  
**Target Readership / Venue Calibration**: Senior arXiv (`cs.NE` / `cs.LG` / `q-bio.NC`) readership and specialist referees in continual reinforcement learning, evolved plasticity, computational neuroscience, and artificial life (*Neural Computation* / *Nature Machine Intelligence* / *Artificial Life* rigor standard).  
**Audit Ground Truth**: Frozen C++17 headers (`core/streamdna_v7.hpp`..`core/streamdna_v94.hpp`, `core/world2d_v9.hpp`..`core/world2d_v94.hpp`) and sealed IEEE-754 FP64 JSON receipts (`results/22..28_*/`).

---

## Phase 0: Reviewer Panel Configuration

| Slot | Role | Configured Persona & Analytical Lens |
|---|---|---|
| **EIC** | Editor-in-Chief | Senior editor bridging neural computation and artificial life; evaluates narrative cohesion across `v7.1 -> v9.4`, falsification candor, self-containment, and publication typesetting quality. |
| **Reviewer 1** | Methodology & Dynamical Systems | Specialist in $\mu$P width scaling (Yang & Hu 2021), stochastic dynamical systems, IEEE-754 numerical invariants, and hierarchical experimental statistics ($n_{\text{outer}}=3$ vs.\ $n_{\text{inner}}=128$). |
| **Reviewer 2** | Domain: Evolved Plasticity & ALife | Specialist in meta-learned Hebbian plasticity, differentiable neuromodulation, and topology growth (Miconi, Risi, Kirsch, Stanley, Clune lens). |
| **Reviewer 3** | Cross-Disciplinary: Computational Neuroscience | Specialist in three-factor neoHebbian eligibility traces and cortical signaling energetics (Gerstner, Zador, Attwell & Laughlin lens). |
| **Devil's Advocate** | Adversarial Falsification Critic | Challenges core survival/scaling interpretations, checks cross-slice evaluation consistency (`128`-world vs.\ `64`-world subsets), and probes negative-fitness ecological trade-offs. |

---

## Phase 1: Independent Five-Persona Referee Reports

### 1. Editor-in-Chief Assessment
**Strengths**: The manuscript presents an unusually transparent five-generation progression (`v7.1 -> v8.0 -> v9.1 -> v9.3 -> v9.4`) where each architectural change is motivated by a quantitative failure mode diagnosed in the preceding generation (`D ≈ 1–2` credit wall $\to$ dual traces; 16-D prediction failure $\to$ 1-float $\delta_i$; extensive head-tax scaling dip $\to$ event-driven synaptic ATP). Removing unpublished external dependencies makes the paper self-contained.

**Issues Requiring Revision**:
- **[P0-EIC1 — Typesetting & Margin Overflow]**: In the Phase-1 PDF build, Tables 1–4 overflow the right margin by `83 pt` to `185.5 pt`, Eq. (3) overflows by `37.6 pt`, six body paragraphs have minor `\texttt` overfull boxes (`1.3–30.7 pt`), and `hyperref` emits 23 PDF-bookmark token warnings on math/macro section titles. Every table and equation must fit strictly within `\linewidth` with zero PDF-bookmark warnings.

---

### 2. Reviewer 1 (Methodology, $\mu$P Scaling & Statistical Inference)
**Strengths**: Hardware/software verification discipline (`0` runtime `malloc` via `operator new` interception, `0.00e+00` FP64 permutation/tiling/mitosis/duplication checks, `sm_120` PTX zero-spill and FP32$\leftrightarrow$FP64 parity $|\Delta F| \le 2.88\times 10^{-4}$) is exemplary.

**Findings**:
- **[P0-M1 — Exact JSON Audit Match in Table 1 (`v8.0`) and Section 6.1 (`v9.1` Exam B)]**:
  1. Cross-checking `results/23_streamdna_v8_gate3/audit_v8_2cell_gate3.json` shows that for `Pure-2-Cell` seed `303` under `Reward Reversed`, `L3_Std {20,64,64}` is **`1.9%`** (`0.01875`), `L3_Wide {20,128,128}` is **`6.2%`** (`0.0625`), and `L4_Deep {20,64,64,64}` is **`3.1%`** (`0.03125`). The Abstract, text, and Table 1 row for `L3_Std` currently print `3.1%` (inherited from an earlier summary mixing `L3_Std` peak `95.0%` with `L4_Deep` reversed `3.1%`). Fix Table 1 (include `L4_Deep` or report `1.9%` on `L3_Std`) and align the text/abstract.
  2. In `results/25_streamdna_v91_phylogeny/audit_v91_cross_universe.json` (`exam_b_continuous_av`), `0.053` (`0.05269`) is `ood_silence_ratio` (the ratio of OOD-silence output RMS to active output RMS, i.e., $18.98\times$ quieter during silence than during active drive), whereas `Gen-0` has `ood_silence_ratio = 2.223` ($42.2\times$ higher ratio). State this ratio definition precisely.
- **[P0-M2 — Exact C++ Execution-Order Fidelity in Eq. (7), Bloodstream Signals, and Energy Residual]**:
  1. In `core/streamdna_v94.hpp` (lines 579–583), `hid_frac` divides by `max(1, N_max - N_bnd)` (avoiding `0/0` if $N_{\max}=N_{\text{bnd}}$), `spike_sum` is summed in Step 3 over the *pre-mitosis/apoptosis* active set $\mathcal{A}_t$, whereas the denominators `n_awake` and `n_hid` in Step 5 use the *post-mitosis/apoptosis* active count $|\mathcal{A}_t^+|$ and $N_{\text{hid}}^+(t)$. Make $\mathcal{A}_t$ vs.\ $\mathcal{A}_t^+$ and $\max(1, N_{\max}-N_{\text{bnd}})$ explicit in Eq. (7).
  2. Write out the explicit closed-form bloodstream definitions from `v94_bridge.cpp` ($\Delta E_{\text{blood}} = \tanh(\Delta e_{t-1})$, $E_{\text{blood}} = \tanh(E_{\text{raw}}/55 - 1)$ in 2D; scaled by $1.5$ and $1.0$ in 3D `Quad8`/`Hand16`) and the exact closed-system per-tick metabolic energy conservation equation $E_{\text{err}}(t) = |(E_0 + E_{\text{ing}} - E_{\text{basal}} - E_{\text{musc}} - E_{\text{brain}} - E_{\text{dmg}} - c_{\text{repro}}N_{\text{repro}}) - E_{\text{raw}}(t)|$.
- **[P1-M3 — Two-Level Hierarchical Inference Disclosure]**: Explicitly distinguish outer-loop evolutionary replication ($n_{\text{outer}} = 3$ unfiltered seeds, `ddof = 1`, where minimum two-sided rank $p = 0.25$) from inner-loop paired behavioral testing ($n_{\text{inner}} = 128$ paired worlds/episodes per frozen genome, where two-sided Wilcoxon signed-rank tests measure within-genome causal plasticity $\Delta L_\phi$ and post-amputation healing `sevDiD`).

---

### 3. Reviewer 2 (Domain: Evolved Plasticity, Meta-Learning & Artificial Life)
**Strengths**: The paired `dendrite` vs.\ `no_dendrite` ablation with identical parameter tensors (`280` floats $= 1{,}120\text{ B}$ at $H=10$) and identical SplitMix64 seed streams cleanly isolates the 1-float somatic-to-synapse channel $\delta_i$.

**Findings**:
- **[P1-D1 — Sharper Comparison to VSML, Backpropamine, and Random-Network Hebbian ES]**: Clarify in Section 2 how `StreamDNA v9.4` differs structurally from *VSML* (Kirsch & Schmidhuber 2021, which uses permutation-symmetric edge RNNs on fixed graphs with external supervised/RL episode interfaces) and *Backpropamine* / *Najarro & Risi* (which optimize per-connection or fixed-topology rules without dormant neurogenesis or event-driven metabolic constraints).
- **[P1-D2 — Interpreting Gene-Duplication Rejection in `v9.4 dendrite`]**: Highlight an important mechanistic contrast in Table 2: under the strict paired 128-world duplication gate (`mean_diff > +0.50` and `LCB90 > 0`), all three `v9.4 dendrite` seeds rejected $H \to 2H$ expansions (`[10, 10, 10]`, staying at $1{,}120\text{ B}$) yet unlocked $+8.17$ runtime hidden-interneuron scaling, whereas `no_dendrite` accepted duplications up to $H \in \{20, 40\}$ (`2,240–4,480 B`) yet pruned internal neurons back to $40.0\text{--}40.1$ and gained only $+1.22$. This shows that widening the *micro-circuit genome* cannot substitute for missing local somatic-to-synapse information flow $\delta_i$.

---

### 4. Reviewer 3 (Computational Neuroscience & Cortical Energetics)
**Strengths**: Connecting artificial hidden-layer collapse in open-ended neuroevolution to cortical signaling energetics (Attwell & Laughlin 2001) and three-factor neoHebbian learning (Fr\'emaux & Gerstner 2016; Gerstner et al. 2018) bridges neurobiology and meta-learning productively.

**Findings**:
- **[P1-N1 — Intensive Organ-Budget Scaling vs.\ Extensive Biophysical Caloric Scaling]**: Be precise when citing Attwell & Laughlin (2001): in biological cortex, action potentials and synaptic transmission indeed dominate over resting potential maintenance, *and* total metabolic cost still grows extensively with total active neuron count across species. Eq. (7) combines Attwell-Laughlin *event-driven sparsity* (zero spike/vesicle cost inside the dead zone) with *pool-normalized intensive budgeting* (holding full-pool caloric scale invariant as $N_{\max}$ increases, analogous to $\mu$P discretizing a fixed-energy cortical sheet at finer resolution). State both aspects clearly so neuroscientists do not misread pool normalization itself as a claim that larger biological brains burn no extra calories.

---

### 5. Devil's Advocate Report (Adversarial Falsification)
**Strongest Counter-Argument**:
> Across Stages 3–6 in Table 2 (`128` blind worlds), `v9.4 dendrite` achieves mean Darwinian fitnesses of `-63.53`, `-60.48`, `-58.30`, and `-58.48`, while a completely inert zero-motor `passive_stone` achieves `-60.67`, `-59.01`, `-58.26`, and `-58.74`. A skeptical reader will ask: if an evolved organism with 49 awake neurons and online plasticity barely matches or slightly trails an immobile stone in net energy fitness on Stages 3–5, has evolution actually learned ecological competence, or merely learned to dampen toxic random motion (`[NO_PLAST]` at `-67.6` to `-90.9`) back toward stillness? Furthermore, the headline Stage-6 scaling score of `-52.81 ± 1.83` (`+8.17` over `n48h0`) comes from the `64`-world `width_scaling` subset (`wi ∈ [0, 64)`), whereas the `128`-world Stage-6 mean for the exact same `n64h8` champions is `-58.48 ± 1.55` (`wi ∈ [0, 128)`). Unless the manuscript explicitly reconciles these two evaluation slices and explains the physical hibernation floor of `passive_stone` under death-settled `-38` toxins, readers may suspect cherry-picking between `64`-world and `128`-world evaluations.

**Categorized Issues**:
- **[P0-DA1 (CRITICAL) — Reconcile `128`-World Primary Audit (`-58.48`) and `64`-World Width-Scaling Slice (`-52.81`)]**: State explicitly in Section 7.1 and Table 3's caption that `audit_v94_full.py` evaluates `wi ∈ [0, 128)` for primary stage tables/baselines and the prefix `wi ∈ [0, 64)` for the 60-run width-scaling and 6-biome retention sweeps. Emphasize that `+8.17` (`n64h8 -52.81` vs.\ `n48h0 -60.98`) and `+6.98` (`dendrite -52.81` vs.\ `no_dendrite -59.79`) are **exact paired comparisons on the identical 64 worlds**, while on the full 128-world set `dendrite` (`-58.48`) beats `no_dendrite` (`-59.45`, `+0.97`) and `passive_stone` (`-58.74`, `+0.26`) with $11.7\times$ higher reproduction (`0.091` vs.\ `0.008`).
- **[P1-DA2 (MAJOR) — Explain the `passive_stone` Hibernation Local Optimum vs.\ Active Foraging Hazard]**: Explain transparently why death-settled `-38` delayed toxins, predators, and seasonal drought create a severe movement hazard in `S3..S6`: any unadapted moving policy (`[NO_PLAST]`, `true_spin`, `true_ballistic`) plunges to `-67.6 .. -104.2`, whereas `passive_stone` pays zero muscle/spike ATP and avoids collisions (`~ -58.7`, `repro ≤ 0.008`). Evolved `v9.4` lineages actively move, crack solo shells, and reproduce (`0.04–0.11/life`, `f/t = 1.02–1.27`), using $L_\phi$ to survive active foraging (`ΔL_phi = +9.15 .. +27.85`), yet cannot decisively surpass the `-58` energy ceiling until high-value alcove (`+65`) and cooperative prey (`+65`) resources (`0/128` at `pop = 96`) are unlocked.

---

## Phase 2: Editorial Decision & Point-by-Point Revision Matrix

**Initial Editorial Decision**: **Minor-to-Moderate Revision Required** (blocked from Acceptance strictly until `P0-DA1`, `P0-M1`, `P0-M2`, and `P0-EIC1` are resolved and verified).

### Point-by-Point Resolution Matrix (Verified Against Revised Manuscript)

| ID | Severity | Finding Summary | Resolution Implemented in `paper/streamdna_digital_phylogeny.tex` | Status |
|---|---|---|---|---|
| **P0-DA1** | CRITICAL | Reconcile `128`-world (`-58.48`) vs.\ `64`-world (`-52.81`) Stage-6 evaluation slices and baseline comparisons. | Explicitly documented `wi ∈ [0, 64)` vs.\ `wi ∈ [0, 128)` in Table 3 caption and Section 7.1; distinguished exact paired 64-world differences (`+8.17` vs.\ `n48h0`, `+6.98` vs.\ `no_dendrite`) from the 128-world `passive_stone` reference (`-58.74`, `+0.26` full-set margin with $11.7\times$ reproduction). | **RESOLVED & VERIFIED** |
| **P0-M1** | P0 | Fix `v8.0` `Pure-2-Cell` `L3_Std` `S303` reward-reversed (`1.9%`, with `3.1%` on `L4_Deep`) and `v9.1` `Exam B` OOD ratio definition (`0.053`). | Added `L4_Deep {20,64,64,64}` rows to Table 1 (`L3_Std 1.9%`, `L3_Wide 6.2%`, `L4_Deep 3.1%`), updated Abstract/Section 5 text to `1.9%` (`3.1%` on `L4_Deep`), and stated `ood_silence_ratio = 0.053` ($18.9\times$ below active RMS; $42.2\times$ below `Gen-0` `2.223`). | **RESOLVED & VERIFIED** |
| **P0-M2** | P0 | Exact C++ pre/post-mitosis active sets ($\mathcal{A}_t$ vs.\ $\mathcal{A}_t^+$) and $\max(1, N_{\max}-N_{\text{bnd}})$ in Eq. (7); explicit bloodstream & energy-residual equations. | Updated Eq. (7) to match `core/streamdna_v94.hpp` lines 579–583 identically; added explicit $\Delta E_{\text{blood}}, E_{\text{blood}}$ formulas and the exact closed-system tick energy balance equation $E_{\text{err}}(t)$ in Section 4.1. | **RESOLVED & VERIFIED** |
| **P0-EIC1** | P0 | Eliminate all table/equation `Overfull \hbox` (`83–185 pt`) and `hyperref` PDF-bookmark warnings. | Wrapped wide tables cleanly within `\linewidth`, formatted Eq. (3) as two-line display, added `\texorpdfstring` to all section headings, and eliminated overfull boxes (`0` errors, `0` warnings/overfulls). | **RESOLVED & VERIFIED** |
| **P1-M3** | P1 | Clarify hierarchical units of inference ($n_{\text{outer}}=3$ seeds vs.\ $n_{\text{inner}}=128$ paired episodes). | Added explicit statistical-design statement in Section 1 (`Methodological Discipline`), noting $n_{\text{outer}}=3$ (`ddof=1`) cohort reporting vs.\ $n_{\text{inner}}=128$ within-champion paired Wilcoxon tests. | **RESOLVED & VERIFIED** |
| **P1-D1** | P1 | Sharpen structural comparison to *VSML*, *Backpropamine*, and *Najarro & Risi*. | Expanded Section 2 (`Evolved Plasticity`) contrasting fixed-graph edge-RNN message passing against dormant zero-shock neurogenesis, Activity-$\mu$P under variable sparsity, and closed-energy survival. | **RESOLVED & VERIFIED** |
| **P1-D2** | P1 | Interpret why `v9.4 dendrite` stayed at `1,120 B` ($H=10$) while `no_dendrite` duplicated to `2.2–4.5 KB` yet pruned hidden cells. | Added mechanistic analysis in Section 7.1 showing that micro-circuit parameter duplication cannot substitute for the missing 1-float dendritic messenger $\delta_i$. | **RESOLVED & VERIFIED** |
| **P1-N1** | P1 | Distinguish Attwell-Laughlin event sparsity from pool-normalized intensive organ budgeting. | Added explicit biophysical discussion after Eq. (7) distinguishing zero resting/dead-zone event sparsity from fixed-budget intensive resolution scaling across $N_{\max}$. | **RESOLVED & VERIFIED** |
| **P1-DA2** | P1 | Explain why `S3..S6` net fitness hovers near `passive_stone` hibernation (`~ -58.7`) while `[NO_PLAST]` collapses (`-67.6 .. -90.9`). | Added explicit ecological hazard & hibernation-floor analysis in Section 7.1 and Section 8 (`Limitations #1`). | **RESOLVED & VERIFIED** |

**Post-Revision Re-Review Verdict (`re-review` Verification)**: **Accept for arXiv Preprint Release** — all 4 P0/CRITICAL defects and all 5 P1 methodological/domain critiques are verified resolved in `paper/streamdna_digital_phylogeny.tex`.
