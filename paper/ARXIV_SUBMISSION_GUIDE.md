# arXiv Submission Package & Scholar Outreach Guide (`StreamDNA v9.4`)

## 1. Ready-to-Upload Source Tarball Verification

- **Package Path**: `paper/arxiv_streamdna_v1.tar.gz` (`183 KB`, well below arXiv's `50 MB` and repo's `5 MB` limits; `root/root` tar ownership headers with `0` local path leaks)
- **Tarball Contents (6 files)**:
  - `streamdna_digital_phylogeny.tex` (main manuscript; inputs `.bbl` directly for deterministic AutoTeX / TeXLive compilation)
  - `streamdna_digital_phylogeny.bbl` (pre-compiled `abbrvnat` bibliography from `paper/references.bib`, 30 verified entries with DOIs)
  - `figures/fig1_v71_v80_foundations.pdf`
  - `figures/fig2_v91_v93_phylogeny_mup.pdf`
  - `figures/fig3_v94_event_atp_scaling.pdf`
  - `figures/fig4_v94_cross_universe_3d.pdf`
- **Standalone Build Verification**: Extracted into an empty `/tmp/test_arxiv_build/` directory without `references.bib` or parent repository files and compiled offline from scratch (`16 pages`, `0` errors, `0` warnings, `0` undefined citations/references, `0` overfull boxes).

---

## 2. Ready-to-Paste arXiv Metadata Fields

- **Title**:
```text
StreamDNA: Zero-Retrain Scaling, Activity-Normalized Plasticity, and Event-Driven Metabolic Digital Phylogeny from a 1-KB Two-Cell Genome
```

- **Authors**:
```text
Edward
```

- **Primary Category**: `cs.NE` (Neural and Evolutionary Computing)
- **Cross-List Categories**: `cs.LG` (Machine Learning), `q-bio.NC` (Neurons and Cognition)
- **License**: CC BY 4.0 (`http://creativecommons.org/licenses/by/4.0/`)
- **Comments**:
```text
16 pages, 4 figures, 4 tables. Code, frozen genomes, and IEEE-754 FP64 audit receipts: https://github.com/EdwardOptimization/streamdna
```

- **Plain-Text Abstract** (verified `1,912 <= 1,920` characters):
```text
Biological nervous systems compress developmental and synaptic plasticity rules into a compact genome while wiring adult connectivity online without backpropagation. Yet evolved-plasticity models typically use fixed small topologies or rely on anatomical scaffolds, mode switches, and proxy rewards. Across five audited StreamDNA generations (v7.1 to v9.4; C++17/CUDA, zero runtime malloc, unfiltered n=3 seeds, ddof=1, IEEE FP64 blind evaluation), we strip away scaffolds while scaling runtime width, ecological pressure, and metabolic realism. (1) Widening a frozen 2,560 B 3-cell rule (v7.1, evolved at 48D) 32x (D=64 to 2,048) yields saturating power laws across 280D vision (74.5% to 100.0%, R^2=0.9994) and distractor working memory (58.3% to 93.1%, R^2=0.9804), 3.26x C++ sparse speedup, and 0-shot 3D MuJoCo dynamics transfer, while exposing a D=1-2 credit wall. (2) DNA-learned dual eligibility traces (v8.0, 4,096 B) solve leak-free D=15 attribution (77.5 +- 21.7%) and survive ablating (1-m) consolidation and motor gate G_omega (Pure-2-Cell: 62.5 +- 23.3%). (3) Removing neuron/layer coordinates and proxy rewards (v9.1), an index-symmetric Pure-2-Cell graph (C_theta + L_phi, 40-wire birth permutation) evolves under energy conservation across six 2D biomes (S1..S6) with 1 to 8 KB neutral gene duplication (+9.66 on S6). (4) Settling stomach toxins on death and adding Activity-muP (E_pre+1)^(-1/2) plus a 1-float unlabeled dendritic scalar delta_i (v9.3) lifts online plasticity (Delta L_phi = +21.30 to +40.35 on S2..S6) and neurogenesis (mit = 5.33 vs 0.00), while exposing an extensive per-cell metabolic tax. (5) Attwell-Laughlin event-driven synaptic ATP (v9.4) unlocks +8.17 S6 hidden-neuron scaling (vs no_dendrite +1.22), 768/768 (100.0%) 3D Hand16 palm retention (p<=1.1e-19), and per-seed Quad8 amputation healing (p<=4.1e-5), while reporting 0/128 alcove and 2-agent fracture at pop=96.
```

---

## 3. Technical Outreach Emails (`120–150` Words Each, Zero Fluff)

### (a) To Prof. Richard S. Sutton & Prof. A. Rupam Mahmood (Continual Streaming Adaptation & Activity-$\mu$P)

**Subject**: Preprint: Removing anatomical scaffolds in streaming local-plasticity graphs (Activity-muP & 32x width scaling)

```text
Dear Prof. Sutton and Prof. Mahmood,

Guided by The Bitter Lesson and your work on continual plasticity, I am sharing an arXiv preprint, "StreamDNA," testing what remains required for lifelong streaming adaptation once backpropagation, episode resets, layer/node indices, and proxy rewards are removed.

Freezing a 2.5 KB local rule evolved at 48D and widening runtime layers 32x (D = 64 to 2,048) yields predictable saturating power laws (R^2 = 0.980-0.999) and 3.26x C++ block-sparse speedups. Removing all coordinates into an index-symmetric two-cell graph (vertex C_theta, synapse L_phi, mandatory 40-wire birth permutation) exposed two scaling bottlenecks: sparse-activity variance drift and per-neuron metabolic head taxes. Normalizing currents and updates via Activity-muP, (E_pre + 1)^(-1/2), under event-driven synaptic ATP unlocks +8.17 zero-retrain hidden-neuron scaling and zero-shot 3D MuJoCo limb-amputation recovery, while failing on multi-step tool extraction at pop=96.

Preprint and FP64 code: https://github.com/EdwardOptimization/streamdna

Best regards,
Edward
```

### (b) To Dr. Thomas Miconi & Prof. Sebastian Risi (Evolved Homogeneous Plasticity & Scaling Past Saturation)

**Subject**: Preprint: Scaling index-free Pure-2-Cell evolved plasticity across runtime width and 6-stage physics

```text
Dear Dr. Miconi and Prof. Risi,

Building directly on differentiable neuromodulated plasticity and random-network Hebbian meta-learning, I wanted to share a new preprint ("StreamDNA") investigating how minimal homogeneous plasticity genomes scale across runtime graph size and multi-stage physical ecologies.

We strip away neuron/layer coordinates, (1-m) consolidation multipliers, and pre*post products, leaving a 1,120-byte Pure-2-Cell graph (C_theta vertex + L_phi directed edge) born with random weights and full 40-wire sensory-motor permutation. Across a paired 6-stage 2D rigid-body/acoustic phylogeny (unfiltered n=3 seeds), adding one unlabeled somatic-to-synapse scalar delta_i alongside Activity-muP scaling (E_pre + 1)^(-1/2) and event-driven synaptic ATP unlocks spontaneous neurogenesis and +8.17 zero-retrain hidden-interneuron scaling (6.7x over delta_i = 0, even when delta_i = 0 duplicates genome width to 4.5 KB). Zero-shot 3D MuJoCo Hand16 transfer retains 768/768 spheres (p <= 1.1e-19), while two-agent shell cracking remains 0/128 at pop=96.

Code and champions: https://github.com/EdwardOptimization/streamdna

Best regards,
Edward
```

### (c) To Prof. Wulfram Gerstner's Group (Three-Factor Eligibility Traces & Attwell-Laughlin Metabolic Gating)

**Subject**: Preprint: Evolved three-factor traces, dendritic messaging, and Attwell-Laughlin energetics in self-growing graphs

```text
Dear Prof. Gerstner,

Motivated by your framework on behavioral-timescale neoHebbian three-factor learning and Attwell and Laughlin's cortical energy budget, I am sharing an arXiv preprint ("StreamDNA") examining how eligibility traces, local dendritic feedback, and signaling metabolism interact in evolved plastic networks.

In a homogeneous two-cell graph (1,120 B genome, zero hardcoded trace decays or pre*post products), two unlabeled synaptic states modulated by scalar energy change solve leak-free 15-step delayed attribution (up to 95.0%, inverting to 1.9% under reward reversal) and 200-tick delayed toxin avoidance. Adding a 1-float unlabeled somatic-to-synapse messenger delta_i markedly amplifies lifetime plasticity (Delta L_phi = +21.3 to +40.4) and neurogenesis, yet per-cell maintenance taxes penalize larger hidden pools. Switching to dead-zone event-driven spike and vesicle-release costs reverses this dip into +8.17 hidden-interneuron scaling, while 35-distractor trace overwrite (25-32%) remains an open boundary.

Preprint and C++17 FP64 audits: https://github.com/EdwardOptimization/streamdna

Best regards,
Edward
```
