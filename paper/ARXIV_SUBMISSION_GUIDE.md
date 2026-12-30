# arXiv Submission Package & Scholar Outreach Guide (`StreamDNA v9.4`)

## 1. Ready-to-Upload Source Tarball Verification

- **Package Path**: `paper/arxiv_streamdna_v1.tar.gz` (`184,430 bytes`, well below the requested 5 MB limit; `0/0` tar ownership headers with `0` local path leaks)
- **Archive SHA-256** `27704fa59c36ed22d18e8c16bbbe2d291a2846e4712d98dcd9c6ba3b94497911`
- **Tarball Contents (6 files)**:
  - `streamdna_digital_phylogeny.tex` (main manuscript; inputs `.bbl` directly for deterministic AutoTeX / TeXLive compilation)
  - `streamdna_digital_phylogeny.bbl` (pre-compiled `abbrvnat` bibliography from `paper/references.bib`, 31 entries, including preprints and a diploma thesis)
  - `figures/fig1_v71_v80_foundations.pdf`
  - `figures/fig2_v91_v93_phylogeny_mup.pdf`
  - `figures/fig3_v94_event_atp_scaling.pdf`
  - `figures/fig4_v94_cross_universe_3d.pdf`
- **Standalone Build Verification**: Extracted into a new empty directory without `references.bib` or parent repository files and compiled offline with three pdfLaTeX passes (`16 pages`, byte-identical to the 759,452-byte release PDF, final log with `0` errors, `0` warnings, `0` undefined citations/references, `0` overfull boxes).

---

## 2. Ready-to-Paste arXiv Metadata Fields

The [arXiv taxonomy](https://arxiv.org/category_taxonomy) lists all three codes. The abstract uses ASCII and requires no MathJax macros. The [audit](INDEPENDENT_FINAL_AUDIT.md) explains the 2D replay discrepancy. Confirm disclosures and license before submission.

- **Title**:
```text
StreamDNA: Zero-Retrain Scaling, Activity-Normalized Plasticity, and Event-Driven Metabolic Digital Phylogeny from a 1-KB Two-Cell Genome
```

- **Authors**:
```text
Yaonan Qu
```

- **Primary Category**: `cs.NE` (Neural and Evolutionary Computing)
- **Suggested cross-lists**: `cs.LG` (Machine Learning), `q-bio.NC` (Neurons and Cognition)
- **Proposed license for author review**: CC BY 4.0 (`http://creativecommons.org/licenses/by/4.0/`)
- **Comments**:
```text
16 pages, 4 figures, 4 tables. Code, frozen genomes, and IEEE-754 FP64 audit receipts: https://github.com/EdwardOptimization/streamdna
```

- **Plain-Text Abstract** (verified `1451 <= 1,920` bytes):
```text
Can an evolved local learning rule transfer to larger networks and unfamiliar bodies without retraining? We study five generations of StreamDNA using three evolutionary seeds per arm. Widening a frozen 2,560-byte rule from 64 to 2,048 units per hidden layer raises vision accuracy from 74.5% to 100.0% and distractor memory from 58.3% to 93.1%. Dual eligibility traces support 15-step one-shot attribution even after removing a motor gate and a consolidation multiplier (62.5 +/- 23.3%, mean +/- sample SD). We then evolve a vertex and an edge rule across six simulated 2D environments. With activity-normalized currents and updates and one dendritic scalar, adding hidden neurons still reduces mean final-stage fitness under extensive metabolic costs (v9.3). With pool-normalized event costs and revised sensors (v9.4), expanding from 48 to 64 slots and from zero to eight initially active hidden neurons improves fitness by 8.17 points on a paired 64-world prefix (1.22 without the messenger). A local CPU replay yields 5.72 points. The contrast is sensitive to numerical environment and does not isolate the effect of energy pricing. In MuJoCo, all six champions retain a ball throughout 768 hand episodes, matching a static cradle. After disabling one leg's actuators, two champions benefit from continued plasticity. All six quadruped mean scores fall below static standing. Deep-crevice extraction and cooperative shell fracture remain unsolved.
```

---

## 3. Draft outreach emails

### (a) To Prof. Richard S. Sutton & Prof. A. Rupam Mahmood (Continual Streaming Adaptation & Activity-$\mu$P)

**Subject**: Preprint: Removing anatomical scaffolds in streaming local-plasticity graphs (Activity-muP & 32x width scaling)

```text
Dear Prof. Sutton and Prof. Mahmood,

Your work on continual plasticity motivated a question in our StreamDNA preprint. How far can a frozen local learning rule transfer when only the runtime network grows?

Widening the hidden layers of a 2,560-byte rule from 64 to 2,048 units raised distractor memory accuracy from 58.3% to 93.1%. In a later recurrent graph, we normalized both synaptic updates and currents by presynaptic activity. With event-based signaling costs and revised sensors, enlarging the pool and adding eight initially active hidden neurons improved final-stage fitness by 8.17 points on 64 paired worlds. A separate CPU replay yielded 5.72 points. I would value your perspective on evaluating such sensitivity across computing environments.

Paper and code: https://github.com/EdwardOptimization/streamdna

Best regards,
Yaonan Qu
```

### (b) To Dr. Thomas Miconi & Prof. Sebastian Risi (Evolved Homogeneous Plasticity & Scaling Past Saturation)

**Subject**: Preprint: Scaling index-free Pure-2-Cell evolved plasticity across runtime width and 6-stage physics

```text
Dear Dr. Miconi and Prof. Risi,

I am sharing StreamDNA, a preprint inspired by your research on evolved and differentiable plasticity. We evolved a shared vertex rule and a shared directed-edge rule in six simulated physical environments.

We compared three lineages per arm with and without a learned scalar message from the postsynaptic cell. With the message, all three final genomes stayed at 1,120 bytes. Two control genomes expanded to 2,240 and 4,480 bytes. In a MuJoCo transfer test all six champions retained the ball in all 768 hand episodes, matching the static cradle. Continued plasticity increased hand scores in four champions at nominal p below 0.05. Cooperative shell fracture remained unsolved in 128 worlds per champion.

Paper and code: https://github.com/EdwardOptimization/streamdna

Best regards,
Yaonan Qu
```

### (c) To Prof. Wulfram Gerstner's Group (Three-Factor Eligibility Traces & Attwell-Laughlin Metabolic Gating)

**Subject**: Preprint: Delayed credit and energy costs in self-growing graphs

```text
Dear Prof. Gerstner,

Your work on eligibility traces motivated our study of delayed attribution in StreamDNA. With two explicit traces and learned decay rates, a 4,096-byte two-cell rule reached 62.5% mean one-shot accuracy at a delay of 15 ticks across three evolutionary seeds. In a separate four-action test with 35 intervening distractors, the same wide geometry reached only 24.4%.

We later replaced explicit traces with two learned synaptic states and studied a scalar dendritic message. Inspired by Attwell and Laughlin, we charged for signaling events and separately normalized costs by pool size. The final-stage width contrast improved, although receptor settings changed too. I would welcome your thoughts on separating the contributions of activity and maintenance costs.

Paper and code: https://github.com/EdwardOptimization/streamdna

Best regards,
Yaonan Qu
```
