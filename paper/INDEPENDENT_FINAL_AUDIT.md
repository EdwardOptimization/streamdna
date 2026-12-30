# StreamDNA arXiv v1 independent final audit

The original audit of writer commit `329f3863e51368e67d8d4006719fa5fe81e7daac` was sealed at `6800db3`. This pre-upload revision checks the subsequent manuscript and front-page edits, rebuilds both artifacts and refreshes the documentation fingerprints. The numerical replay below belongs to the original CPU audit. This revision rechecked stored results and replay data without rerunning evolution or submitting to arXiv.

| Gate | Decision | Evidence |
|---|---|---|
| 1. Results and methods | Qualified pass | Corrected receipt reporting. Exact 2D width replication remains **NOT_PROVEN**. |
| 2. Referee and bibliography | Pass after revision | Nine objections revisited, 31 cited works checked. |
| 3. Typesetting and privacy | Pass | Clean final log, no unresolved references or local identifiers found. |
| 4. Visual review | Pass after revision | All 16 pages inspected at a render resolution of 150 dpi. |
| 5. Offline archive | Pass | Six source files, three passes, 16 matching pages. |
| 6. Submission and repository | Pass | Front pages and submission kit synchronized. The historical Markdown stays pinned. All 177 manifest entries and 15 wiki fingerprints pass. |

## 1. What replicated

Reviewed the v7, v8, v9, v93 and v94 interpreters, 2D world, v94 bridge and evaluation code against the manuscript and figure inputs. Checked the local wiki and umbrella project ledger against the underlying results. The v9.1 cross-universe receipt is in [25_streamdna_v91_phylogeny](../results/25_streamdna_v91_phylogeny/). The other principal evidence directories are [21](../results/21_streamdna_v7_gate3/), [22](../results/22_v71_deployment_scaling/), [23](../results/23_streamdna_v8_gate3/), [24](../results/24_streamdna_v9_phylogeny/), [27](../results/27_streamdna_v93_5090/) and [28](../results/28_streamdna_v94_5090/).

Recomputed means and sample SDs wherever per-seed values were available. For v9.3 and v9.4 this included 72 lineage records across two versions, two arms, six stages and seeds 101, 202 and 303. Checked checkpoint lengths and recorded SHA-256 prefixes, allocation counters, matched plasticity contrasts and triggered duplication decisions. No omitted seeds were found in the declared cohorts. A single v7.1 transfer example and the additional v9.1 S4 checkpoint are distinguished from cohort estimates. The archive cannot exclude unreported exploratory searches or establish every training launch option.

### The 2D discrepancy

The primary stage audit uses worlds 0–127. Width and retention use 0–63 from the same sequence. The +5.93 comparison mixed subsets and was removed. The full v9.4 S6 dendrite mean is −58.48 ± 1.55 against stone −58.74. The independent replay gave −58.69 ± 1.33 against −58.74. The locally measured 64-world stone value was −56.66.

For the [width replay](replay_width.py), compiled the unchanged bridges in temporary directories and tested 40 configurations × 3 seeds × 64 worlds. The [comparison file](width_replay.csv) preserves local seed scores and both sets of summaries. Only 10/40 configurations matched both archived mean and SD within 1e−8. The largest absolute mean difference was 1.638716. The archived width summaries lack per-seed scores.

| S6 change from n48h0 to n64h8 | Archived | CPU replay |
|---|---:|---:|
| v9.3 dendrite | −0.99 | −0.99 |
| v9.3 no_dendrite | +0.24 | −0.28 |
| v9.4 dendrite | +8.17 | +5.72 |
| v9.4 no_dendrite | +1.22 | +1.22 |

For v9.4 dendrite the archived endpoints were −60.98 ± 3.62 and −52.81 ± 1.83. Local endpoints were −59.37 ± 4.72 and −53.65 ± 3.11, with paired changes −1.14, +4.42 and +13.87 (mean +5.72, SD 7.59). The archived S4 change was −1.49. Larger pools did not improve monotonically. Width changes pool size and initially active hidden count for all agents. Across releases, receptor drift and chemoreception also changed. These comparisons cannot establish a unique causal effect of ATP pricing.

With the same S6 v9.4 dendrite 101 genome on 128 worlds, the archived score was −57.2630 and the local score −57.8919. Disabling FMA, AVX2 and AVX dispatch through glibc tunables yielded −61.1354. This demonstrates numerical sensitivity. The original numerical environment is insufficiently pinned to attribute the discrepancy. Local tools included GCC 13.3, glibc 2.39, Python 3.12.12, NumPy 2.4.3, SciPy 1.17.1, MuJoCo 4.0.0 and Matplotlib 3.10.8.

For each of the six tested v9.4 champions per stage, the 128-world replay confirmed zero deep-crevice extractions in S4 and S6 and zero cooperative heavy-shell fractures in S6. Population 96 is a reported training setting. The launch command cannot be recovered from the checkpoint alone.

### Transfer and inference

Both v9.3 and v9.4 CPU MuJoCo replays matched every archived field except elapsed time, including all 18 paired test values per version. For v9.4 the six champions retained the sphere for all planned ticks in 768/768 hand episodes, matching the static cradle. Wilcoxon tests concern paired scores. Sphere angular speed is distinct from joint speed.

Under the blind 40-wire permutation, v9.4 Quad8-3D scored +39.38 ± 16.23 and +27.23 ± 22.41. Every champion mean was below static standing (+60.00). Simulated amputation sets two actuator force limits to zero at tick 200. In seed order, 119/128/100 dendrite and 113/89/71 control episodes reached the intervention out of 128 each. The recorded post-injury comparison uses a freeze control and lacks the uninjured contrast required for a full difference-in-differences estimate. Dendrite 202 gained +0.49 (p = 9.81e−6) and control 101 gained +1.46 (p = 4.14e−5). Two differences were zero and two negative. Nominal paired tests describe individual champions. The outer sample remains three evolutionary seeds per arm.

### Other corrections

- Restored the v7.1 G1-r5 transfer values 57.8%, 27.8% and 24.4%. The 64.4%, 34.4% and 23.1% values belonged to another checkpoint. The r3/r5 ratio rounds to 3.27 and compares different genomes.
- Corrected D−1 intervening ticks and limited the 25% chance reference to the four-action assay. Distinguished the v9.1 S4 audiovisual example from the S6 cohort and the v9.2 prediction fixture.
- Corrected the gain control denominator to `sqrt(v + 0.04)` and checked the nonlinear transformation, pre/post-mitosis sets, intensive denominator and blood reserve clipping. Distinguished the 2D resource balance from the 3D feedback scores. Corrected physical thresholds, event units, rounding of residual bounds and uncertainty labels.

## 2. Independent review of Round 1

The [review matrix](REFEREE_REVIEW_ROUND1.md) records the writer's earlier assessment. Its blanket acceptance overstated what had been shown.

| Item | Final disposition |
|---|---|
| P0-DA1 | Separated the 128-world and 64-world comparisons and disclosed the replay discrepancy. |
| P0-M1 | Verified seed 303 reversed accuracy 1.9% standard, 6.2% wide and 3.1% deep. Identified 0.053 as the S4-202 silence/active RMS ratio versus random 2.223. |
| P0-M2 | Checked the event bill and active sets. Corrected gain control and qualified energy accounting. |
| P0-EIC1 | Rebuilt the tables, inspected equations and checked bookmarks and final logs. |
| P1-M3 | Separated sample SD across seeds from paired within-champion episode tests. |
| P1-D1 | Checked comparisons to VSML, Backpropamine and Najarro and Risi. |
| P1-D2 | Retained the 1,120-byte observation and removed the inference that capacity cannot substitute for the messenger. |
| P1-N1 | Separated event-dependent signaling from pool normalization and documented concurrent sensor changes. |
| P1-DA2 | Compared matched passive and plasticity controls, including survival costs and interpretation limits. |

Checked 17 DOI records through Crossref and 13 other records against publication, author or preprint sources. For the additional record, verified the title, all five authors and publication data against [Confavreux et al., PLOS Computational Biology 21(4), e1012910 (2025)](https://doi.org/10.1371/journal.pcbi.1012910). Regenerated the `abbrvnat` bibliography and reconciled all 31 cited keys. Corrections included [Bengio et al.](https://doi.org/10.1109/IJCNN.1991.155621), the [Hoffmann et al. conference title](https://papers.nips.cc/paper_files/paper/2022/hash/c1e2faff6f588870935f114ebe04a3e5-Abstract-Conference.html), [Sun et al.](https://arxiv.org/abs/2407.04620), [Tensor Programs V](https://arxiv.org/abs/2203.03466) and [Schmidhuber's diploma thesis](https://people.idsia.ch/~juergen/diploma1987ocr.pdf). Preprints are identified as such.

Section 2 now describes the multiple solutions reported in the spiking-network study without imputing an unsupported result about regularizers. The full [Najarro and Risi rule](https://arxiv.org/pdf/2007.02686) evolves four Hebbian coefficients and one learning rate per synapse. Its parameter count is linear in connections, quadratic in neurons only for dense connectivity. StreamDNA's inherited size is constant across runtime pool sizes at fixed rule widths. The contribution sentence now includes the missing conjunction, and the post-injury field is named `severance_post_did` as in the JSON.

## 3–5. Publication artifacts

Built from clean auxiliaries with pdfTeX 1.40.25 (TeX Live 2023). Extracted the final archive into a new empty directory outside the repository. Ran `pdflatex -interaction=nonstopmode -halt-on-error streamdna_digital_phylogeny.tex` three times offline in each location. Both final logs had zero errors, warnings, unresolved references or citations, overfull boxes and underfull boxes. Scanned source, bibliography, figures, PDF text, metadata and decoded PDF objects for local paths and machine identifiers. No leaks were found.

Inspected all pages 1–16 rendered with `pdftoppm -png -r 150`. Adjusted title and reference pagination, table headings, vertex labels, baseline visibility, legends and significance labels. The two builds have identical extracted text and 16/16 identical page renders. For this revision, visually rechecked changed pages 1–5, 7, 13, 15 and 16. With `SOURCE_DATE_EPOCH=1798588800`, `FORCE_SOURCE_DATE=1` and UTC, both final PDFs are byte-identical at 759,452 bytes including the trailer. Raw and decoded PDF data and archive headers passed the local path and hostname scan.

The 184,430-byte gzip archive contains exactly the TeX, BBL and four PDF figures, all regular files with numeric owner/group 0/0. Extracted content matches the working sources byte for byte. No external bibliography, generated auxiliary files or network access are required for this build with the TeX dependencies installed.

## 6. Submission and integrity

The corrected byline, PDF author metadata, contribution statement, submission metadata and outreach signatures all use Yaonan Qu. The contact email and repository URL are unchanged. Rebuilt both PDFs offline in three passes and checked author text on pages 1 and 15.

The [guide](ARXIV_SUBMISSION_GUIDE.md) contains a 137-byte ASCII title and 1,451-byte ASCII abstract (1,588 bytes combined). Neither requires math macros. Confirmed cs.NE, cs.LG and q-bio.NC in the [arXiv taxonomy](https://arxiv.org/category_taxonomy) and checked all three draft messages against the reported results. Category and license selections remain author decisions.

The [repository front page](../README.md) and [paper directory](README.md) point to the v9.4 PDF and TeX. An attempted historical draft header change triggered a fingerprint failure in `v71-v80-scaling-and-2cell.md`. Restored the exact original bytes of `streamdna_digital_phylogeny.md` (SHA-256 `f7ee8f5e462a79f1467fee3fc87da16a973b9d51838f915e1115289fa58e8a61`). Direct links to that draft still show v9.1. Changing its contents requires a coordinated wiki fingerprint update outside this release's authorized scope.

Rechecked the [README](../README.md) against the sealed JSON and the replay CSV. All 34 attribution, stage, width and champion/arm rows agree. The v9.3 primary genomes span 1,120–2,240 bytes. The archived v9.4 S6 dendrite gains at `n128h8`, `n128h48` and `n256h8` are +1.60, +3.44 and +3.19 relative to `n48h0`. Five hand score differences are positive, four at nominal p below 0.05. Heavy prey appear in S6 only. Fixed the v8 sibling import and explicit v9.1 episode count in the reproduction commands. The [conjecture](../CONJECTURE.md) labels the original v3.2 hypotheses as historical. Verified relative links and the reproduction anchor.

`CUDA_VISIBLE_DEVICES="" python3 -IB wiki/tools/wiki.py check` passed 7 wiki files and 15/15 source fingerprints. `sha256sum -c checksums.sha256 --quiet` passed 177/177 without warnings. Only the root CONJECTURE.md, JOURNEY.md and README.md hashes changed. JOURNEY.md itself is unchanged. All other 174 entries are byte-identical to `6800db3`. No sealed code, tests, results, wiki files or ledgers changed.

## SHA-256 from the paper directory

```text
3fc22a87bf27c76adbbe9bb966b17806b1dedaf9ea8f49dde66fafe6644daf48  streamdna_digital_phylogeny.pdf
02387b0a2ce74913627d1b387fe494e8816510d70ae28bf1637f75d56764c54c  streamdna_digital_phylogeny.tex
97292da274e7882ea52f9f8d86551197cf4524b714cfb648b2cc94db3038f73c  streamdna_digital_phylogeny.bbl
27704fa59c36ed22d18e8c16bbbe2d291a2846e4712d98dcd9c6ba3b94497911  arxiv_streamdna_v1.tar.gz
967d5fdec6fc590174c5711b64d6320652d23d0d4a455487585a8a492498c044  references.bib
db89d83298bf7a4d3204a771cbea7835371a189495a7a791b67cee1a375e4388  figures/fig1_v71_v80_foundations.pdf
9bd7e388f119e880c3a6fd16ecfeca87a8bc57a9a0ba940724743b34b6bb4963  figures/fig2_v91_v93_phylogeny_mup.pdf
f01f7a022f8decf671dbb25734d1153c23259f34b7eb24dc41b2f069d26e2f22  figures/fig3_v94_event_atp_scaling.pdf
0b73d1b48b84544c7a63c9c2c77e656aacf5ad3b07fa4c0707719d1a698e5704  figures/fig4_v94_cross_universe_3d.pdf
2c587c459b5cd284140090dbf85838108202fd9d204b609f26ad83a6378b9f8e  make_figures.py
f733fe7cd23bfefe5e32eb5395f316b3722e9aef312f03cf8a304f0a58232120  replay_width.py
236d571225d86d63f5f320f3cdfcce6fe812fe6884491240d864bfbab1e86725  width_replay.csv
```
