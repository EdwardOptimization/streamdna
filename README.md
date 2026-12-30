# StreamDNA · Embodied Digital Phylogeny from `v7.1` to `v9.4`

[**Read the arXiv v1 Preprint (PDF)**](paper/streamdna_digital_phylogeny.pdf) · [LaTeX](paper/streamdna_digital_phylogeny.tex) · [Source bundle](paper/arxiv_streamdna_v1.tar.gz) · [Independent audit](paper/INDEPENDENT_FINAL_AUDIT.md) · [Submission guide](paper/ARXIV_SUBMISSION_GUIDE.md) · [`paper/README.md`](paper/README.md)

The [`paper/` directory](paper/README.md) distinguishes the current 16-page `arXiv v1` manuscript (`v7.1–v9.4`) from the wiki-pinned historical `v9.1` Markdown draft ([`paper/streamdna_digital_phylogeny.md`](paper/streamdna_digital_phylogeny.md)).

**Can an evolved local learning rule transfer to larger networks and unfamiliar bodies without retraining?** `StreamDNA` freezes the inherited genome at deployment ("zero-retrain") while synaptic states continue to adapt online during each lifetime. Across five sealed generations (`v7.1 -> v8.0 -> v9.1 -> v9.3 -> v9.4`), we progressively remove anatomical scaffolds—layer boundaries, coordinate tags, `(1 - m)` consolidation multipliers, separate motor gates, and explicit trace formulas—down to an index-symmetric **`Pure-2-Cell`** directed graph (shared vertex cell $C_\theta$ + shared directed-edge cell $L_\phi$).

> **Scope and statistics.** Evolutionary cohorts include all three seeds (101, 202, 303). Error bars across seeds use sample SD. The smallest two-sided exact signed-rank $p$ for three nonzero untied pairs is 0.25. The 3D Wilcoxon tests compare paired scores within each champion on 128 common episode seeds, with nominal two-sided $p$ values and no multiplicity adjustment. Genome sizes count inherited `float32` parameters including padding. They exclude the interpreter, sensors, body, energy model and search procedure. Allocation counts cover instrumented C++ stepping loops. $\Delta L_\phi$ denotes the score with plasticity enabled minus the score with edge updates disabled. The [historical priors ledger](PRIORS_LEDGER.md) documents earlier prototypes.

**Reading the headline results.** The v9.4 width comparison uses the first 64 of the 128 primary worlds. Changing pool capacity and initial hidden count together improved mean S6 fitness by **+8.17** in the archive and **+5.72** on CPU replay. Only 10/40 configurations matched both mean and SD within 1e−8. Larger pools did not improve monotonically. Concurrent sensor changes prevent attribution to ATP pricing alone. Hand retention matched a static cradle, and every quadruped champion scored below static standing.

---

## Summary Across Five Sealed Generations

| Generation | Observed genome bytes | Core Question & Principal Observation | Sealed CPU FP64 Evidence & Code |
| :--- | :--- | :--- | :--- |
| **`v7.1`** | `2,560 B` (`640 × f32`) | Widening frozen `48D`-evolved hidden layers `32×` (`D = 64 -> 2,048`) raises `Vis_Base` `74.5% -> 100.0%` and distractor memory `WM_Dist` `58.3% -> 93.1%` while self-sparsifying (`59.2% -> 47.2%`), but exposes a `D ≈ 1–2` tick delayed-credit ceiling (`57.8% -> 27.8% -> 24.4%`). | [`deployment_scaling_v71.json`](results/22_v71_deployment_scaling/deployment_scaling_v71.json) · [`audit_v71_gate3.json`](results/21_streamdna_v7_gate3/audit_v71_gate3.json) · [`core/streamdna_v7.hpp`](core/streamdna_v7.hpp) |
| **`v8.0`** | `4,096 B` (`1,024 × f32`) | Local dual-timescale eligibility traces `(E_f, E_s)` reach `77.5 ± 21.7%` `D = 15` one-shot attribution (`3-Cell` on `L3_Wide`) and `62.5 ± 23.3%` after ablating `(1 - m)` and $G_\omega$ (`Pure-2-Cell`), while four-action multi-cue accuracy at delays 15 and 36 remains near chance (`24.4–31.7%` vs `25%`). | [`audit_v8_3cell_gate3.json`](results/23_streamdna_v8_gate3/audit_v8_3cell_gate3.json) · [`audit_v8_2cell_gate3.json`](results/23_streamdna_v8_gate3/audit_v8_2cell_gate3.json) · [`core/streamdna_v8.hpp`](core/streamdna_v8.hpp) |
| **`v9.0–v9.1`** | `1,040–8,320 B` (`H = 10..80`) | Removing all layer/index tags, a self-growing `Pure-2-Cell` graph evolves across six energy-accounted 2D biomes (`S1..S6`). One final duplication + search (`4,160 -> 8,320 B`) gains `+9.66` on blind `S6`, whereas three earlier expansions lose fitness and death-truncated toxins inflate ballistic baselines. | [v9.0](results/24_streamdna_v9_phylogeny/summary_v9_phylogeny.json) · [`summary_v91_phylogeny.json`](results/25_streamdna_v91_phylogeny/summary_v91_phylogeny.json) · [`audit_v91_cross_universe.json`](results/25_streamdna_v91_phylogeny/audit_v91_cross_universe.json) · [`core/streamdna_v9.hpp`](core/streamdna_v9.hpp) |
| **`v9.3`** | `1,120–2,240 B` (`H = 10..20`) | With toxin settlement, Complete Activity-$\mu$P scaling $(E_{\text{pre}} + 1)^{-1/2}$ and a one-float dendritic scalar $\delta_i$, the dendrite arm shows mean plasticity contrasts of +21.30 to +40.35 on S2–S6. Under per-cell and per-edge ATP charges, the S6 width contrast is **−0.99**. | [`audit_v93_full_5090.json`](results/27_streamdna_v93_5090/audit_v93_full_5090.json) · [`audit_v93_cross_universe_3d.json`](results/27_streamdna_v93_5090/audit_v93_cross_universe_3d.json) · [`core/streamdna_v93.hpp`](core/streamdna_v93.hpp) |
| **`v9.4`** | `1,120 B` (`dendrite`), `1,120–4,480 B` (`no_dend`) | Attwell–Laughlin-inspired event costs, pool normalization, `500`-tick receptor drift, and steeper local chemoreception accompany a positive `S6` `n48h0 -> n64h8` contrast (**`+8.17`** archived / **`+5.72`** local CPU replay vs **`+1.22`** control) with all three `dendrite` genomes staying at `1,120 B`. Across both arms, `Hand16-3D` retention matches the static cradle at `768/768` (100.0%). | [`audit_v94_full_5090.json`](results/28_streamdna_v94_5090/audit_v94_full_5090.json) · [`audit_v94_cross_universe_3d.json`](results/28_streamdna_v94_5090/audit_v94_cross_universe_3d.json) · [`core/streamdna_v94.hpp`](core/streamdna_v94.hpp) |

### Reproduce the v1 comparisons

Use a disposable checkout to regenerate the tracked figures. From the repository root on CPU (`CUDA_VISIBLE_DEVICES=""`) with Python 3, NumPy, SciPy, Matplotlib, MuJoCo, and a C++17 compiler, these four commands verify all 15 wiki SHA-256 fingerprints, regenerate all four `arXiv v1` figures using archived data, replay the 64-world `v9.3/v9.4` width sweeps in temporary directories, and run the 128-episode `v9.4` 3D MuJoCo cross-universe transfer exam (writing to `/tmp` so sealed `results/` stay untouched):

```bash
CUDA_VISIBLE_DEVICES="" python3 -IB wiki/tools/wiki.py check
CUDA_VISIBLE_DEVICES="" python3 -IB paper/make_figures.py
CUDA_VISIBLE_DEVICES="" python3 -IB paper/replay_width.py
CUDA_VISIBLE_DEVICES="" python3 -IB demos/27_streamdna_v94_event_atp/eval_v94_cross_universe.py --n-seeds 128 --out-json /tmp/streamdna_v94_3d.json
```

### 4-Repository Research Program

| Role | Repository | Core Focus |
| :--- | :--- | :--- |
| **Flagship Synthesis** | [**`scaling-local-optimizers-up`**](https://github.com/EdwardOptimization/scaling-local-optimizers-up) | *Scaling Local Optimizers Up: From Zero-Retrain Deployment Power Laws to Minimal Digital Phylogeny* |
| **Embodied Phylogeny (this repository)** | [**`streamdna`**](https://github.com/EdwardOptimization/streamdna) | `v7.1–v9.4` zero-retrain deployment scaling, delayed credit, Activity-$\mu$P plasticity, and event-driven metabolic phylogeny across six 2D biomes and two 3D MuJoCo bodies |
| **Streaming Language** | [**`bilevel-llm`**](https://github.com/EdwardOptimization/bilevel-llm) | Streaming language models and online adaptation |
| **3D Body & Speech** | [**`basic-mind`**](https://github.com/EdwardOptimization/basic-mind) | Embodied control and speech experiments |

---

## 1. Foundations: `32×` Deployment Width Scaling (`v7.1`) & Two-Cell Delayed Attribution (`v8.0`)

![Foundational Zero-Retrain Width Scaling (v7.1) and Two-Cell Scaffold Ablation (v8.0)](paper/figures/fig1_v71_v80_foundations.png)

*Figure 1 (`paper/figures/fig1_v71_v80_foundations.png`): **(a)** Widening frozen `2,560 B` `v7.1 G1-r5` `32×` (`D = 64 -> 2,048`, `36` blind FP64 lives/width, `allocs = 0`) is summarized by descriptive curves $y(D) = y_\infty - c D^{-\alpha}$ fit on `D <= 512` and extrapolated to `D ∈ {1024, 2048}` (legend $R^2$ across all six widths). **(b)** Monotonic 16-neuron block self-sparsification (`3.27×` timing ratio against denser `G1-r3` at `D = 2048`) and zero-shot 3D MuJoCo quadruped dynamics scaling. **(c)** `v8.0` (`4,096 B`, `L3_Wide`) `D = 15` one-shot credit assignment, four negative controls, multi-cue interference (`14` intervening distractors), and `Pure-2-Cell` scaffold ablation.*

### 1.1 `StreamDNA v7.1` (`2,560 B`): `32×` Width Fits and Observed Limits
`StreamDNA v7.1` ([`core/streamdna_v7.hpp`](core/streamdna_v7.hpp), `630` active `float32` parameters + `10` padding floats = `2,560 B`) parameterizes an asymmetric predictive stack ($W_{\text{bu}} \neq W_{\text{td}}^\top$, contiguous 16-neuron blocks) with three shared SiLU micro-circuits: neuron/threshold cell $C_\theta$ (`8 -> 24 -> 5`), synaptic and `(1 - m)`-metaplastic cell $L_\phi$ (`8 -> 20 -> 3`), and motor gate $G_\omega$ (`6 -> 14 -> 1`).

Evaluating frozen `G1-r5` (evolved only on `48D` streams) across `D ∈ {64, 128, 256, 512, 1024, 2048}` (`n = 3` seeds × `12` blind FP64 lives = `36` lives/width, `allocs = 0`; [`deployment_scaling_v71.json`](results/22_v71_deployment_scaling/deployment_scaling_v71.json)):
- **Gate-1 (`L3 {280, D, D}`)**: `Vis_Base` rises `74.5% -> 100.0%` ($R^2 = 0.9994$, held-out `D ∈ {1024, 2048}` MAE `0.004`), `25%`-occluded `Vis_Occluded` rises `69.9% -> 97.7%` ($R^2 = 0.9916$), mid-delay distractor working memory `WM_Dist` climbs `58.3% -> 93.1%` (`+34.8 pp`, $R^2 = 0.9804$, MAE `0.017`), and 12-object opposite-sign continual `PostRd_Hard` improves from `3.7%` to `64.8%` at `D = 1024` (`58.3%` at `D = 2048`, $R^2 = 0.9266$). Active 16-neuron block usage self-sparsifies monotonically (`59.2% -> 47.2%`), giving a `3.27×` C++ FP64 wall-clock ratio at `D = 2048` (`55.2` vs `180.3 ms/tick` against denser companion [`G1-r3`](results/22_v71_deployment_scaling/deployment_scaling_v71_g1r3.json); `3.24 ms/tick` inference; note that this compares different genomes and does not isolate block skipping).
- **Zero-Shot 3D MuJoCo Dynamics (`L2 {164, D}`) & Falsified Boundaries**: Deployed without retraining into 3D quadruped trajectories, `G1-r5` scales visual prediction `VisR2` `+0.701 -> +0.861` ($R^2 = 0.997$) and `ValCorr` `+0.183 -> +0.504` (`Active: 56.1% -> 41.4%`), but records **`0.0%` closed-loop `9×9` canyon traversal** ([`audit_v71_gate2.json`](results/20_streamdna_v7_gate2/audit_v71_gate2.json)) and a **`D ≈ 1–2` tick delayed-attribution horizon** ([`audit_v71_gate3.json`](results/21_streamdna_v7_gate3/audit_v71_gate3.json): `57.8% -> 27.8% -> 24.4%` at delays `1, 2, 3` in `G1-r5` across three seeds, versus `64.4%, 34.4%, 23.1%` in separate Route-B seed `101`) in these tests. The value readout has no explicit multi-tick synaptic eligibility trace.

### 1.2 `StreamDNA v8.0` (`4,096 B`): Dual Eligibility Traces & `Pure-2-Cell` Scaffold Ablation
`StreamDNA v8.0` ([`core/streamdna_v8.hpp`](core/streamdna_v8.hpp), `1,024 × float32 = 4,096 B`) introduces local dual-timescale synaptic eligibility traces $(E_f, E_s)$ with DNA-learned decay rates and zero episodic buffers, alongside a compile-time **`Pure-2-Cell` ablation** (`-DSD8_PURE_2CELL=1`) that deletes both `(1 - m)` consolidation and $G_\omega$ ([`audit_v8_3cell_gate3.json`](results/23_streamdna_v8_gate3/audit_v8_3cell_gate3.json), [`audit_v8_2cell_gate3.json`](results/23_streamdna_v8_gate3/audit_v8_2cell_gate3.json)):

| Arm | Runtime Geometry | `1-Shot D=15` (`S303`) | Rew. Rem. | Rew. Shuf. | Rew. Rev. (`S303`) | Gate Closed | Multi `D15 / D36` | Active |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3-Cell` | `L3_Std {20,64,64}` | `75.4 ± 28.4%` (`98.8%`) | `44.8%` | `45.4%` | **`12.7%`** (**`0.0%`**) | **`0.0%`** | `31.5% / 29.8%` | `54.9%` |
| `3-Cell` | `L3_Wide {20,128,128}` | **`77.5 ± 21.7%`** (`96.2%`) | `41.9%` | `45.2%` | **`10.8%`** (`1.2%`) | **`0.0%`** | `30.4% / 29.6%` | `57.0%` |
| `3-Cell` | `L4_Deep {20,64,64,64}` | `75.4 ± 28.4%` (`98.8%`) | `45.0%` | `45.4%` | **`12.3%`** (**`0.0%`**) | **`0.0%`** | `31.7% / 29.4%` | `48.4%` |
| `Pure-2-Cell` | `L3_Std {20,64,64}` | `59.6 ± 32.1%` (**`95.0%`**) | `38.1%` | `40.0%` | **`21.5%`** (**`1.9%`**) | **`0.0%`** | `25.4% / 26.9%` | **`31.6%`** |
| `Pure-2-Cell` | `L3_Wide {20,128,128}` | `62.5 ± 23.3%` (`89.4%`) | `41.5%` | `44.6%` | **`26.2%`** (`6.2%`) | **`0.0%`** | `26.2% / 24.4%` | **`37.5%`** |
| `Pure-2-Cell` | `L4_Deep {20,64,64,64}` | `61.7 ± 28.7%` (`94.4%`) | `38.1%` | `40.6%` | **`19.8%`** (**`3.1%`**) | **`0.0%`** | `25.4% / 28.1%` | **`45.4%`** |

`Pure-2-Cell` retains one-shot `D = 15` performance with explicit eligibility traces (`62.5 ± 23.3%` on `L3_Wide`; seed `303` reaching `95.0% -> 1.9%` reversed on `L3_Std` and `94.4% -> 3.1%` on `L4_Deep`), while exposing substantial between-seed variation (SD 23.3–32.1 pp). Across both arms the separate four-way multi-cue assay with `D - 1` (14 or 35) intervening distractors gives 24.4–31.7% against 25% chance. Closing the gate forces a failure by design.

---

## 2. Six-Stage Physical Phylogeny (`v9.1`), Complete Activity-$\mu$P & Dendritic Messaging (`v9.3`)

![Index-Symmetric Pure-2-Cell Architecture, v9.1 Phylogeny, and v9.3 Activity-muP Dual-Arm Ablation](paper/figures/fig2_v91_v93_phylogeny_mup.png)

*Figure 2 (`paper/figures/fig2_v91_v93_phylogeny_mup.png`): **(a)** Index-symmetric `Pure-2-Cell` graph (`v9.3/v9.4`) combining per-wire Receptor AGC, mandatory all-wire birth permutation $\Pi$, Activity-$\mu$P scaling $(E_{\text{pre}}+1)^{-1/2}$, vertex cell $C_\theta$ (`8 -> H_c -> 7`) emitting trophic $\tau_i^{\text{tr}}$ and unlabeled single-scalar dendritic messenger $\delta_i = \tanh(o_6)$, and directed edge cell $L_\phi$ (`10 -> H_l -> 3`). **(b)** `v9.1` vs `v9.0` six-stage blind trajectory (`n = 3`, `64` blind worlds). **(c)** `v9.3` paired dual-arm online plasticity contrast $\Delta L_\phi$ across `128` poison-settled blind FP64 worlds (`dendrite` vs `no_dendrite`).*

### 2.1 Index-Symmetric `Pure-2-Cell` Substrate & `World2DV9` Ecology
`StreamDNA v9` ([`core/streamdna_v9.hpp`](core/streamdna_v9.hpp) through [`core/streamdna_v94.hpp`](core/streamdna_v94.hpp)) removes every layer boundary, coordinate tag ($c_{\text{depth}}, c_{\text{time}}$), layer-wide $S_{\max}$ competition, hardcoded trace equation, and `learn=false` mode switch:
- **Flat Dormant-Capable Node Pool ($N_{\max} \bmod 16 = 0$, `allocs = 0`)**: The first $N_{\text{bnd}}$ nodes are boundary sensory/motor wires (always awake, shuffled at birth by a seeded permutation $\Pi \in S_{N_{\text{bnd}}}$ across all `40` wires in 2D physics/`Quad8-3D` or `48` wires in `Hand16-3D`). Internal slots $i \ge N_{\text{bnd}}$ start awake ($N_{\text{init,hid}}$) or dormant ($\text{alive}_i = 0 \Rightarrow u_i = h_i = 0, W_{\cdot i} = W_{i\cdot} = 0$), awakening via zero-outgoing-weight mitosis ($W_{m,k} \equiv 0$, zero immediate motor shock) when energy covers the cost and $\tau_{p^*}^{\text{tr}} > 0$ and returning to dormancy via apoptosis when silent with low activity and trophic signal.
- **Per-Wire Receptor AGC**: Each raw sensor wire $z_k(t)$ passes through an independent exponential mean/variance filter ($\mu_k(0)=0, v_k(0)=1$), outputting $\tilde{z}_k(t) = \tanh\big((z_k(t)-\mu_k(t))/\sqrt{v_k(t)+0.04}\big)$.
- **Six 2D stages in v9.4 (`1,200` ticks, $E_0 = 55.0$, basal drain `0.105/tick`, reproduction threshold `108.0` / cost `35.0`, $F_{\text{phys}} = \Delta E_{\text{net}} + 25.0 N_{\text{repro}} + 0.005 T_{\text{alive}}$)**:
  - **`S1` Tidepool (`20×20 m`)**: 16 nutrients and 16 one-tick toxins under per-life rotated chemical/RGB axes and `0.03` drift.
  - **`S2` Delayed Poison + Visual XOR + Occlusion**: 4 vision-occluding boulders, `20%` probability of odor camouflage, rotated 4-quadrant RGB XOR class, and `[10, 200]`-tick digestion delays.
  - **`S3` Randomized Morphology, Polarity Flips, Predator & Tick-220 Injury (`24×24 m`)**: Per-life randomized body scale/reach, $\pm 1$ actuator polarity flips, fleeing prey, pursuing predator, and mid-life actuator impairment at tick `220`.
  - **`S4` Rigid-Body Tools, Armored Shells & Narrow U-Alcove**: Movable tool capsules, 4 solo-crushable shells, seasonal modulation, and a narrow U-alcove (`gap = 0.84 m < 1.224 m` minimum torso width).
  - **`S5` Cross-Morphology Surviving Experienced Elders**: Two conspecific elders can adapt for up to `180` ticks before focal birth, audited against reinitialized `Naive Peer` and `Absent Peer` controls.
  - **`S6` Shared-Air `16×16` Wave Acoustics & Heavy Cooperative Prey**: Continuous vocalization (`ear = peers + self`) alongside two heavy armored prey (`mass = 14.0`, `fracture_impulse = 12.6`).

### 2.2 From `v9.1` Diagnostics to `v9.3` Complete Activity-$\mu$P and $\delta_i$
In `v9.1` (`pop = 512`, `64` blind worlds/seed; [`summary_v91_phylogeny.json`](results/25_streamdna_v91_phylogeny/summary_v91_phylogeny.json)), calibrating Stage 3–6 encounter density and rotating backward replay yielded positive cohort reproduction (`0.15–0.61/life`) and $\Delta L_\phi > 0$ across `S1..S6` (`S4 -27.40 ± 22.39`, $\Delta L_\phi = +27.73$; `S303` third neutral duplication + optimization `4,160 -> 8,320 B` improving blind `S6` by `+9.66`), plus positive within-champion MuJoCo score contrasts in `4/4` `Hand16-3D` ($p \le 1.98\times 10^{-9}$) and `3/4` `Quad8-3D` ($p \le 2.84\times 10^{-3}$) checkpoints (three S6 seeds and selected S4 seed 202, [`audit_v91_cross_universe.json`](results/25_streamdna_v91_phylogeny/audit_v91_cross_universe.json)). However, mechanistic re-audits ([`audit_v91_tier1_mechanistic.json`](results/25_streamdna_v91_phylogeny/audit_v91_tier1_mechanistic.json)) motivated four observations:
1. **Sensory prediction.** On v9.1 Exam B, S4 seed 202 had a mean silence/active RMS ratio of 0.053 (random genomes 2.223). Last-quarter prediction cosine averaged −0.002 ± 0.004 across S6 seeds. A [separately optimized v9.2 probe](results/26_streamdna_v92_dendritic/verify_v92_h2.json) on a different 16-D stream scored 0.9995 ± 0.0001 with the messenger and 0.9969 ± 0.0043 without it. This is not a matched test of the v9.1 failure.
2. **Zero post-birth mitosis** in primary `v9.1` audits at unamortized cost $c_{\text{mit}} = 6.0$.
3. **Early duplications followed by search** losing `10.72, 4.09, 1.46` points on blind `S1, S2, S3`.
4. **Death-truncated stomach toxins**: Undigested negative stomach payloads were discarded on death, inflating blind `true_ballistic_cruise` means on S3–S6.

`StreamDNA v9.3` (`192f206`, [`core/streamdna_v93.hpp`](core/streamdna_v93.hpp), [`core/world2d_v93.hpp`](core/world2d_v93.hpp)) settled all remaining negative stomach toxins upon death and horizon, lowered mitosis to $c_{\text{mit}} = 0.25$, required a paired `128`-world duplication gate ($\bar{\Delta} > 0.50$ and $\bar{\Delta} - 1.2816 s_\Delta / \sqrt{128} > 0$), initialized active birth weights at $O(1)$ (`0.35` times a deterministic normal draw keyed by the two cell IDs), and introduced **Complete Activity-$\mu$P** heuristic scaling by instantaneous presynaptic energy $E_{\text{pre}}(t) = \sum_j h_j(t-1)^2$,

$$
\alpha_{\mu\text{P}}(t) = \frac{1}{\sqrt{E_{\text{pre}}(t) + 1}}, \qquad I_i(t) = \alpha_{\mu\text{P}}(t)\sum_{j \in \mathcal{A}_t} W_{ij}(t)\,h_j(t-1), \qquad W_{ij}' = \mathrm{clamp}_{[-4,4]}\!\big(W_{ij} + \alpha_{\mu\text{P}}(t)\,\Delta \tilde{W}_{ij}\big),
$$

alongside a dual-arm ablation of the unlabeled somatic-to-synapse dendritic scalar $\delta_i = \tanh(o_6)$ (`dendrite` vs compile-time `-DSD93_NO_DENDRITE=1` `no_dendrite` with equal initial genome size $|\Theta| = 4(15H_c + 13H_l) = 1,120\text{ B}$ at $H_c = H_l = 10$).

| Stage (`128` Blind Worlds) | Stone / Spin / Ballistic | `dendrite` Fitness | `dendrite` $\Delta L_\phi$ | `dendrite` Awake / Mit ($H$) | `no_dendrite` Fitness | `no_dendrite` $\Delta L_\phi$ | `no_dendrite` Awake / Mit ($H$) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| **`v9.3 S1`** | `-52.74 / -53.37 / -51.89` | `-44.44 ± 5.22` | `+7.11 ± 4.16` | `48.0 /` **`5.33`** (`20,10,10`) | **`-39.58 ± 10.31`** | `+4.04 ± 8.00` | `45.2 / 0.13` (`10,10,10`) |
| **`v9.3 S2`** | `-53.00 / -53.93 / -64.61` | **`-56.79 ± 2.76`** | `+29.03 ± 10.10` | `48.0 /` **`5.33`** (`20,10,10`) | `-59.48 ± 12.27` | **`+32.63 ± 26.70`** | `40.9 / 0.00` (`10,20,10`) |
| **`v9.3 S3`** | `-61.27 / -70.25 / -104.30` | **`-63.17 ± 3.62`** | **`+40.35 ± 5.90`** | `48.0 /` **`5.33`** (`20,10,10`) | `-65.88 ± 3.27` | `+22.92 ± 21.53` | `42.4 / 0.00` (`10,20,10`) |
| **`v9.3 S4`** | `-59.74 / -66.89 / -83.07` | **`-60.33 ± 3.77`** | **`+32.06 ± 3.52`** | `48.1 /` **`5.34`** (`20,10,10`) | `-67.85 ± 1.18` | `+8.29 ± 13.16` | `42.5 / 0.00` (`10,20,10`) |
| **`v9.3 S5`** | `-59.10 / -61.49 / -69.13` | `-58.75 ± 1.01` | **`+23.16 ± 4.95`** | `48.1 /` **`5.33`** (`20,10,10`) | **`-58.37 ± 0.86`** | `+18.45 ± 16.85` | `41.2 / 0.00` (`10,20,10`) |
| **`v9.3 S6`** | `-60.49 / -63.60 / -72.29` | `-61.53 ± 1.29` | **`+21.30 ± 4.03`** | `48.0 /` **`5.34`** (`20,10,10`) | **`-58.23 ± 6.11`** | `+12.42 ± 14.65` | `40.4 / 0.00` (`10,20,10`) |
| **`v9.4 S1`** | `-52.53 / -53.39 / -51.81` | **`-49.13 ± 5.22`** | `+3.26 ± 3.52` | **`58.1 / 10.63`** (`10,10,10`) | `-49.35 ± 4.00` | **`+5.68 ± 2.32`** | `55.4 / 10.12` (`10,10,10`) |
| **`v9.4 S2`** | `-52.74 / -53.94 / -64.31` | `-52.03 ± 4.97` | **`+27.85 ± 4.59`** | **`48.6 / 5.33`** (`10,10,10`) | **`-51.88 ± 4.01`** | `+21.86 ± 20.87` | `40.0 / 0.24` (`10,10,10`) |
| **`v9.4 S3`** | `-60.67 / -70.01 / -104.22` | `-63.53 ± 2.17` | **`+27.35 ± 11.16`** | **`49.2 / 5.33`** (`10,10,10`) | **`-62.20 ± 0.57`** | `+12.55 ± 13.65` | `40.0 / 1.52` (`10,10,10`) |
| **`v9.4 S4`** | `-59.01 / -67.62 / -82.18` | `-60.48 ± 5.03` | `+14.83 ± 14.35` | **`48.8 / 5.33`** (`10,10,10`) | **`-58.48 ± 4.70`** | **`+29.57 ± 24.06`** | `40.0 / 0.05` (`10,20,10`) |
| **`v9.4 S5`** | `-58.26 / -62.16 / -68.73` | `-58.30 ± 0.51` | `+11.53 ± 21.09` | **`48.6 / 5.33`** (`10,10,10`) | **`-56.84 ± 4.11`** | **`+16.73 ± 9.64`** | `40.0 / 0.21` (`20,40,10`) |
| **`v9.4 S6`** | `-58.74 / -63.83 / -74.96` | **`-58.48 ± 1.55`** | `+9.15 ± 7.12` | **`49.3 / 5.33`** (`10,10,10`) | `-59.45 ± 1.39` | **`+9.72 ± 13.89`** | `40.1 / 0.01` (`20,40,10`) |

**The `v9.3` cost model and width results**: Although `v9.3 dendrite` had higher mean $\Delta L_\phi$ than the control on `S1` and `S3–S6`, showed post-birth mitosis (`5.33–5.34`, `s303` reaching `awake = 64.0`), and achieved `768/768` (`100.0%`) `Hand16-3D` palm retention, `v9.3` charged an *extensive* per-cell and quadratic active-edge tax every tick, $\mathrm{ATP}_{\text{ext}}(t) = c_{\text{mit}}\mathbb{I}_{\text{mit}} + c_{\text{cell}} N_{\text{hid}}^+(t) + c_{\text{spike}}\sum_{i \in \mathcal{A}_t} |h_i'(t)| + c_{\text{syn}}|\mathcal{A}_t|(|\mathcal{A}_t|-1)$, even when neurons sat silent inside their dead zone ($h_i' = 0$). Under this bill, `24` quiet hidden cells and `4,032` directed edges in a full `64`-slot pool drained energy unconditionally, accompanying a negative zero-retrain `S6` width contrast (`n48h0 -59.77 -> n64h8 -60.76 -> n256h8 -63.18`, **`-0.99`**) and leaving high-awake `dendrite` behind pruned `no_dendrite` on `S6` (`-61.53` vs `-58.23`).

---

## 3. Event-Driven Cortical Energetics & Hidden-Interneuron Scaling (`StreamDNA v9.4`)

![StreamDNA v9.4 Event-Driven Cortical Energetics, Hidden-Interneuron Scaling, and Mechanistic Audits](paper/figures/fig3_v94_event_atp_scaling.png)

*Figure 3 (`paper/figures/fig3_v94_event_atp_scaling.png`): **(a)** Stage-6 zero-retrain brain-size scaling (`64`-world prefix): archived `v9.4 dendrite` improves by `+8.17` from `n48h0` to `n64h8` (`+5.72` in local CPU replay) vs `+1.22` on `no_dendrite`, reversing `v9.3`'s `-0.99` decline. **(b)** Final awake node counts across `S1..S6` (`128` blind worlds), contrasting sustained `dendrite` neurogenesis (`s303` at `64.0` on `S2–S6`) against `no_dendrite` means near the `40`-wire boundary on S2–S6 (`40.0–40.1`). **(c)** Descriptive Stage-5 plasticity-adjusted Social `NetDiD` and Stage-6 focal ear-muting $\Delta F_{\text{ac}}$ (`128` paired worlds; individual seeds shown, mixed signs). **(d)** Zero-shot 6-biome backward retention of `S6` champions on `64` worlds alongside separate `128`-world baseline references.*

### 3.1 Pool-Normalized Event-Driven Synaptic ATP & Sensory Revisions
`StreamDNA v9.4` (`0fd1345`, [`core/streamdna_v94.hpp`](core/streamdna_v94.hpp), [`core/world2d_v94.hpp`](core/world2d_v94.hpp), $\max|E_{\text{err}}| \le 3.52\times 10^{-12}$ on primary plastic runs, `allocs = 0`) bundles two receptor/ecology updates—slower `500`-tick receptor drift ($\alpha_{\text{dc}} = 0.002, \alpha_{\text{var}} = 0.02$) and steeper bilateral chemical attenuation $(1 + 0.35 d^2)^{-1}$ (from $(1 + 0.08 d^2)^{-1}$)—with **pool-normalized intensive event-driven synaptic ATP**:

$$
\mathrm{ATP}_{\text{v9.4}}(t) = c_{\text{mit}}^{\text{eff}}\mathbb{I}_{\text{mit}} + (24\,c_{\text{cell}})\frac{N_{\text{hid}}^+(t)}{\max(1, N_{\max}-N_{\text{bnd}})} + (48\,c_{\text{spike}})\frac{\sum_{i \in \mathcal{A}_t}|h_i'(t)|}{\max(1, |\mathcal{A}_t^+|)} + (2304\,c_{\text{syn}})\frac{N_{\text{fire}}(t-1)}{\max(1, |\mathcal{A}_t^+|)},
$$

Here $\mathcal{A}_t$ and $\mathcal{A}_t^+$ denote the awake sets before and after mitosis and apoptosis. The firing count is $N_{\text{fire}}(t-1) = \sum_{j=0}^{N_{\max}-1}\mathbb{I}[h_j(t-1)\neq 0]$ and $c_{\text{mit}}^{\text{eff}} = 0.25 \cdot \frac{24}{\max(24, N_{\max}-N_{\text{bnd}})}$. In this model inspired by Attwell and Laughlin (2001), neurons silent inside their dead zone ($h_i'=0, h_{j,t-1}=0$) incur zero spike or presynaptic vesicle-release charge and minimal resting maintenance (`0.012/tick` at full pool occupancy vs `0.105/tick` body basal drain); separately, normalizing by pool capacity and $|\mathcal{A}_t^+|$ (`2304 = 48^2`) is our modeling choice to hold organ-level metabolic scale $O(1)$ across $N_{\max} \in [48, 256]$ (while $L_\phi$ updates are still evaluated on all awake directed edges).

### 3.2 Stage-4 & Stage-6 Width-Scaling Sweeps, Evaluation Slices, and CPU Replay Sensitivity

We separate the **`128`-world primary Stage-6 audit** (`wi ∈ [0, 128)`, Table in Section 2.2) from its **`64`-world prefix** (`wi ∈ [0, 64)`, used for the 60-batch width-scaling and 6-biome retention sweeps in [`audit_v94_full_5090.json`](results/28_streamdna_v94_5090/audit_v94_full_5090.json)):
- **128-World Primary Stage 6**: `v9.4 dendrite` scores **`-58.48 ± 1.55`** (`repro = 0.091`, food/toxin `1.27`; local CPU replay `-58.69 ± 1.33`), nominally above `no_dendrite` (`-59.45 ± 1.39`, `repro = 0.060`), `128`-world `passive_stone` (`-58.74`, `repro = 0.008`, giving the dendrite arm 11.7 times the stone reproduction rate before rounding), `true_spin` (`-63.83`), and `true_ballistic` (`-74.96`).
- **64-World Zero-Retrain Width Sweep (`nMhK` denotes pool capacity $N_{\max} = M$, birth awake hidden nodes $N_{\text{init,hid}} = K$ beyond $N_{\text{bnd}} = 40$)**:

| Version & Arm | Stage (`wi ∈ [0, 64)`) | `n48h0` | `n64h8` | `n128h8` | `n128h48` | `n256h8` | Archived Gain (`n64h8 - n48h0`) | Local CPU Replay Gain |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v9.3 dendrite` | `S4` | `-58.73 ± 6.76` | `-58.75 ± 4.39` | `-65.87 ± 13.54` | `-62.14 ± 7.15` | `-64.32 ± 11.02` | `-0.02` | `-0.02` |
| `v9.3 dendrite` | `S6` | `-59.77 ± 4.24` | `-60.76 ± 0.60` | `-63.85 ± 5.25` | `-62.72 ± 3.01` | `-63.18 ± 4.11` | **`-0.99`** | **`-0.99`** |
| `v9.3 no_dendrite` | `S6` | `-56.11 ± 6.09` | `-55.88 ± 8.55` | `-55.88 ± 8.55` | `-57.25 ± 4.50` | `-55.88 ± 8.55` | `+0.24` | `-0.28` |
| `v9.3 no_dendrite` | `S4` | `-70.14 ± 8.76` | `-72.24 ± 3.03` | `-72.24 ± 3.03` | `-68.70 ± 6.63` | `-72.24 ± 3.03` | `-2.10` | `-2.10` |
| `v9.4 dendrite` | `S4` | `-60.70 ± 0.28` | `-62.19 ± 8.55` | `-62.53 ± 5.43` | `-60.76 ± 4.35` | `-61.79 ± 5.74` | `-1.49` | `-1.15` |
| **`v9.4 dendrite`** | **`S6`** | **`-60.98 ± 3.62`** | **`-52.81 ± 1.83`** | **`-59.38 ± 2.36`** | **`-57.54 ± 4.02`** | **`-57.79 ± 3.45`** | **`+8.17`** | **`+5.72`** |
| `v9.4 no_dendrite` | `S4` | `-61.24 ± 6.00` | `-60.69 ± 6.23` | `-61.04 ± 6.07` | `-61.04 ± 6.07` | `-60.44 ± 6.37` | `+0.55` | `+0.55` |
| **`v9.4 no_dendrite`** | **`S6`** | `-61.00 ± 2.18` | `-59.79 ± 1.35` | `-60.52 ± 1.77` | `-60.11 ± 1.40` | `-59.44 ± 1.47` | **`+1.22`** | **`+1.22`** |

- **Numerical Sensitivity & Scope Disclosures ([`paper/INDEPENDENT_FINAL_AUDIT.md`](paper/INDEPENDENT_FINAL_AUDIT.md), [`paper/replay_width.py`](paper/replay_width.py), [`paper/width_replay.csv`](paper/width_replay.csv))**:
  - In the archived receipt, `v9.4 dendrite` improves by **`+8.17`** on the paired 64-world `S6` prefix (`6.7×` `no_dendrite`'s **`+1.22`**, and `+6.98` ahead of `no_dendrite n64h8 -59.79`; local 64-world `passive_stone` is `-56.66`). Recompiling the unchanged C++ bridge locally (`GCC 13.3`, `glibc 2.39`) yields `-59.37 ± 4.72` to `-53.65 ± 3.11` (paired seed changes `-1.14, +4.42, +13.87`, mean **`+5.72`**, SD `7.59`) versus **`+1.22`** without the messenger. The positive direction replicates, while exact 2D replay magnitude varies with numerical settings. The precise cause remains unresolved.
  - `n48h0 -> n64h8` changes both pool capacity and initial hidden count for every agent. Relative to `n48h0`, the archived v9.4 S6 dendrite gains at `n128h8`, `n128h48` and `n256h8` are +1.60, +3.44 and +3.19. S4 drops by 1.49 at `n64h8`. Receptor drift and chemoreception changed alongside the ATP rule, so its separate effect remains unresolved.
- **Genome Compactness vs. Duplication**: Under the paired 128-world duplication gate, all three `v9.4 dendrite` lineages rejected every triggered $H \to 2H$ expansion and stayed at **`1,120 B` (`H = 10`)** across `S1..S6` while sustaining internal interneurons (`awake = 48.6–58.1`; `s303` reaching `awake = 64.0, mit = 16.0` on `S2–S6`). Conversely, `no_dendrite` accepted duplications to `2,240–4,480 B` (`H ∈ {20, 40}` on `s101/s202`) yet pruned internal cells via apoptosis back to `40.0–40.1` on `S2–S6` (because endpoints differ in evolved parameters and capacity, this does not prove wider genomes could never substitute for $\delta_i$).
- **Descriptive Social & Acoustic Contrasts (`128` Paired Worlds)**: Stage-5 plasticity-adjusted Social `NetDiD` averages `+2.54 ± 4.21` (`s101 -1.77, s202 +2.76, s303 +6.63`) on `dendrite` vs `+1.22 ± 3.16` (`-1.36, +0.27, +4.75`) on `no_dendrite`; Stage-6 focal ear-muting $\Delta F_{\text{ac}}$ averages `+2.76 ± 2.73` (`+3.73, -0.31, +4.87`) vs `+0.06 ± 2.94` (`+2.09, -3.32, +1.40`). With `2/3` positive seeds and mixed signs, both remain descriptive rather than confirmed population effects.

---

## 4. Zero-Retrain 3D MuJoCo Cross-Universe Transfer & Open Frontiers

![StreamDNA v9.4 Zero-Retrain 3D MuJoCo Cross-Universe Transfer](paper/figures/fig4_v94_cross_universe_3d.png)

*Figure 4 (`paper/figures/fig4_v94_cross_universe_3d.png`): Zero-retrain 3D MuJoCo transfer of all six 2D-evolved `v9.4` Stage-6 champions (`128` paired CPU FP64 episodes/champion, `allocs = 0`, mandatory birth wire shuffle; [`audit_v94_cross_universe_3d.json`](results/28_streamdna_v94_5090/audit_v94_cross_universe_3d.json), local CPU replay matching all archived metrics and all 18 paired test values). **(a)** `Hand16-3D` (`N_bnd = 48`): `768/768` (`100.0%`) palm retention matching static cradle, with positive score contrasts in five champions, four with nominal within-champion Wilcoxon $p < 0.05$. **(b)** `Quad8-3D` (`N_bnd = 40`): `dendrite` (`+39.38 ± 16.23`) vs `no_dendrite` (`+27.23 ± 22.41`), both below static standing (`+60.00`) under blind 40-wire shuffle. **(c)** Tick-200 leg-actuator loss contrast (post-injury score difference against freezing $L_\phi$ at tick `200`).*

### 4.1 Six-Champion 3D MuJoCo Transfer Table (`n_inner = 128` Paired Episodes/Champion)

In 3D MuJoCo ([`eval_v94_cross_universe.py`](demos/27_streamdna_v94_event_atp/eval_v94_cross_universe.py)), task-specific feedback increments $d_t$ drive the bounded bloodstream reserve without deducting brain ATP. Tick-200 injury in `Quad8-3D` sets two actuator force limits on one leg to zero. In total, `119, 128, 100` `dendrite` and `113, 89, 71` `no_dendrite` episodes in seed order survived to tick `200`. Earlier terminations contribute zero to both post scores. `Post gain` (`severance_post_did`) compares continued plasticity against freezing $L_\phi$ at tick `200` without an uninjured comparison.

| Arm / Seed | DNA Bytes | `Quad8-3D` Score ($\Delta L_\phi$, $p$) | `Quad8-3D` Fwd / Up | `Quad8-3D` Post Gain ($p$) | `Hand16-3D` Score ($\Delta L_\phi$, $p$) | `Hand16-3D` Palm / sphere angular speed (rad/s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Zero-Motor` | — | `+60.00` | `0.000 m / 1.000` | — | `+74.80` | `100.0% / 0.030` |
| `dendrite s101` | `1,120 B` | `+26.97` (`-20.19`, `1.9e-2`) | `+0.017 m / 0.911` | `-12.05` (`1.8e-2`) | `+73.31` (`+0.61`, `0.152`) | **`100.0%`** `/ 1.253` |
| **`dendrite s202`** | `1,120 B` | **`+57.74`** (**`+0.90`**, **`2.1e-4`**) | `+0.072 m /` **`0.982`** | **`+0.49`** (**`9.8e-6`**) | `+72.51` (`-6.68`, `1.6e-2`) | **`100.0%`** `/ 0.352` |
| **`dendrite s303`** | `1,120 B` | `+33.42` (`-10.82`, `0.206`) | `-0.085 m / 0.837` | `+0.00` (`1.00`) | **`+73.99`** (**`+8.22`**, **`1.2e-22`**) | **`100.0%`** `/ 0.413` |
| **`dendrite` (`n = 3`)** | `1,120 B` | **`+39.38 ± 16.23`** (`-10.04`) | `+0.001 m /` **`0.910`** | `-3.85 ± 7.10` | **`+73.27 ± 0.74`** (`+0.72`) | **`100.0%`** `/ 0.672` |
| **`no_dend s101`** | `2,240 B` | **`+51.24`** (**`+0.98`**, **`1.5e-6`**) | **`+0.143 m`** `/ 0.903` | **`+1.46`** (**`4.1e-5`**) | `+70.46` (**`+16.28`**, **`2.7e-9`**) | **`100.0%`** `/ 0.933` |
| `no_dend s202` | `4,480 B` | `+23.57` (`-21.78`, `0.190`) | `-0.109 m / 0.752` | `+0.00` (`1.00`) | `+73.54` (**`+8.90`**, **`1.1e-22`**) | **`100.0%`** `/ 0.242` |
| `no_dend s303` | `1,120 B` | `+6.88` (`-35.33`, `5.0e-7`) | `-0.120 m / 0.736` | `-2.74` (`2.6e-2`) | **`+74.63`** (**`+7.08`**, **`1.1e-19`**) | **`100.0%`** `/ 0.983` |
| **`no_dend` (`n = 3`)** | `1.1–4.5 KB` | `+27.23 ± 22.41` (`-18.71`) | `-0.029 m / 0.797` | `-0.43 ± 2.13` | `+72.88 ± 2.16` (**`+10.75`**) | **`100.0%`** `/ 0.719` |

### 4.2 Four Open Quantitative Boundaries
1. **Tool use and cooperation.** At reported population 96, each tested v9.4 S4 and S6 champion recorded **0/128** deep-crevice extractions (65 energy units). Only S6 includes heavy prey (80 energy units), with **0/128** cooperative fractures per champion. Ordinary shell fractures totaled 3–16 events per batch, and mean grasp durations ranged from 0.008 to 3.56 ticks per life.
2. **Width Non-Monotonicity & `n = 3` Social/Acoustic Variance**: The `S4 dendrite` width contrast remains `-1.49`, larger `S6` pools (`n128..n256`) do not improve monotonically over `n64h8`, and `n = 3` outer seeds yield mixed signs on `S5 NetDiD` and `S6` acoustic muting.
3. **Blind 40-Wire 3D Locomotion**: Under random 40-wire birth shuffling, all six `Quad8-3D` champion means fall below static standing (`+60.00` over `400` ticks), and cohort-mean post-injury contrasts are negative despite two individually significant positive cases (`dendrite s202` and `no_dend s101`).
4. **Multi-Cue Interference (`v8.0`)**: Four-way multi-cue attribution across `14` or `35` intervening distractors remains at `24.4–31.7%` (near `25%` chance).

---

## 5. Repository Map & Historical Verification Suite

### 5.1 Anti-Crutch Gates & Historical Reproduction Commands

Run these drivers in a disposable checkout. Some regenerate files under `results/`. The v8 driver imports a sibling module and requires PyTorch.

```bash
# Automated anti-crutch, all-wire permutation equivariance, zero-alloc & negative-mutation gates:
CUDA_VISIBLE_DEVICES="" python3 -IB tests/test_anti_crutch.py       # v7.1 (7/7 checks)
CUDA_VISIBLE_DEVICES="" python3 -IB tests/test_anti_crutch_v8.py    # v8.0 (10/10 checks + 6/6 mutations)
CUDA_VISIBLE_DEVICES="" python3 -IB tests/test_anti_crutch_v9.py    # v9.1 (18/18 checks + 15/15 mutations)
CUDA_VISIBLE_DEVICES="" python3 -IB tests/test_anti_crutch_v92.py   # v9.2 dendritic + partial muP gate
CUDA_VISIBLE_DEVICES="" python3 -IB tests/test_anti_crutch_v93.py   # v9.3 Complete Activity-muP gate
CUDA_VISIBLE_DEVICES="" python3 -IB tests/test_anti_crutch_v94.py   # v9.4 Event-Driven ATP + slow-drift gate

# Historical v7.1 32x scaling, v8.0 D=15 attribution & v9.1/v9.3 cross-universe CPU FP64 evaluations:
CUDA_VISIBLE_DEVICES="" python3 -IB demos/22_v71_deployment_scaling/run_deployment_scaling_sweep.py
CUDA_VISIBLE_DEVICES="" python3 -B demos/23_streamdna_v8_core/audit_v8_gate3.py --seeds 101 202 303 --lives 40
CUDA_VISIBLE_DEVICES="" python3 -B demos/23_streamdna_v8_core/audit_v8_gate3.py --seeds 101 202 303 --lives 40 --pure-2cell
CUDA_VISIBLE_DEVICES="" python3 -IB demos/24_streamdna_v9_phylogeny/eval_v91_cross_universe.py --n-episodes 128
CUDA_VISIBLE_DEVICES="" python3 -IB demos/26_streamdna_v93_mup/eval_v93_cross_universe.py --n-seeds 128 --out-json /tmp/streamdna_v93_3d.json
```

### 5.2 Repository Map

Earlier prototypes (`v3.2–v6.1`, including 16 kHz Mandarin voice control [`media/demo_voice_puppy.gif`](media/demo_voice_puppy.gif), silent flashcard reading [`media/demo_visual_reading.gif`](media/demo_visual_reading.gif), and the earlier technical report [`paper/streamdna_tech_report.pdf`](paper/streamdna_tech_report.pdf)) are documented in historical material including [`JOURNEY.md`](JOURNEY.md), [`CONJECTURE.md`](CONJECTURE.md), and [`PRIORS_LEDGER.md`](PRIORS_LEDGER.md).

| Path | Contents |
| :--- | :--- |
| [`core/streamdna_v7.hpp`](core/streamdna_v7.hpp) | Sealed `v7.1` (`2,560 B`) asymmetric predictive stack (`C_theta`, `L_phi`, `G_omega`, 16-neuron block zero-skipping, `allocs = 0`) |
| [`core/streamdna_v8.hpp`](core/streamdna_v8.hpp) | Sealed `v8.0` (`4,096 B`) dual local synaptic eligibility-trace core (`3-Cell` and `-DSD8_PURE_2CELL=1`) |
| [`core/streamdna_v9.hpp`](core/streamdna_v9.hpp) & [`core/world2d_v9.hpp`](core/world2d_v9.hpp) | `v9.0/v9.1` (`1,040–8,320 B`) index-symmetric `Pure-2-Cell` self-growing graph & 6-stage 2D capsule/acoustic ecology |
| [`core/streamdna_v92.hpp`](core/streamdna_v92.hpp) & [`core/world2d_v92.hpp`](core/world2d_v92.hpp) | `v9.2` [probe and evolution code](demos/25_streamdna_v92_dendritic/), unlabeled dendritic messenger $\delta_i$ & death/horizon stomach-toxin settlement |
| [`core/streamdna_v93.hpp`](core/streamdna_v93.hpp) & [`core/world2d_v93.hpp`](core/world2d_v93.hpp) | `v9.3` (`192f206`) Complete Activity-$\mu$P $(E_{\text{pre}}+1)^{-1/2}$ dual-arm (`dendrite` vs `no_dendrite`) graph under extensive per-cell/edge ATP |
| [`core/streamdna_v94.hpp`](core/streamdna_v94.hpp) & [`core/world2d_v94.hpp`](core/world2d_v94.hpp) | `v9.4` (`0fd1345`) pool-normalized event-driven synaptic ATP, `500`-tick receptor drift, and $(1+0.35d^2)^{-1}$ local chemoreception |
| [`demos/19_streamdna_v7_gate1/`](demos/19_streamdna_v7_gate1/) – [`demos/22_v71_deployment_scaling/`](demos/22_v71_deployment_scaling/) | `v7.1` Gate 1–3 pipelines, PyTorch twin (`v7_torch_twin.py`), and `32×` zero-retrain deployment width-scaling sweep |
| [`demos/23_streamdna_v8_core/`](demos/23_streamdna_v8_core/) | `v8.0` PyTorch twin (`v8_torch_twin.py`), `D = 15` Gate-3 negative controls, and Gate-1 preservation audits |
| [`demos/24_streamdna_v9_phylogeny/`](demos/24_streamdna_v9_phylogeny/), [`v9.2`](demos/25_streamdna_v92_dendritic/), [`v9.3`](demos/26_streamdna_v93_mup/) and [`demos/27_streamdna_v94_event_atp/`](demos/27_streamdna_v94_event_atp/) | Fused `sm_120` CUDA evolution kernels, C++17 FP64 audit bridges, and 3D MuJoCo cross-universe evaluators (`v9.0–v9.4`) |
| [`tests/test_anti_crutch*.py`](tests/) | Mechanical anti-crutch, all-wire permutation equivariance, zero-heap-allocation, and mutation-trap test suites (`v7.1–v9.4`) |
| [`v7.1`](results/19_streamdna_v7_gate1/)–[scaling](results/22_v71_deployment_scaling/), [`v8`](results/23_streamdna_v8_gate3/), [`v9.0`](results/24_streamdna_v9_phylogeny/), [`v9.1`](results/25_streamdna_v91_phylogeny/), [`v9.2`](results/26_streamdna_v92_5090/), [`v9.3`](results/27_streamdna_v93_5090/) and [`results/28_streamdna_v94_5090/`](results/28_streamdna_v94_5090/) | Frozen `.bin` genomes, lineage logs, GPU/CPU parity receipts, and IEEE-754 FP64 JSON audit receipts (`v7.1–v9.4`) |
| [`paper/`](paper/README.md) | 16-page `arXiv v1` manuscript ([PDF](paper/streamdna_digital_phylogeny.pdf), [TeX](paper/streamdna_digital_phylogeny.tex), [`.bib`](paper/references.bib), [tarball](paper/arxiv_streamdna_v1.tar.gz)), [figure generator](paper/make_figures.py), [CPU width replay](paper/replay_width.py), and [independent audit](paper/INDEPENDENT_FINAL_AUDIT.md) |
| [`wiki/`](wiki/README.md) | SHA-256 source-fingerprinted research knowledge base (`python3 -IB wiki/tools/wiki.py check`) |
