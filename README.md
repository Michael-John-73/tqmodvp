# TrustMark-Q Multi-Observation Decision Verification Protocol

We evaluate when a blind TrustMark-Q receiver can release a message while meeting image-level error and recovery limits. We fixed the Q encoder and decoder, embedding strength, and BCH_5 schema. We compared the public decoder's first return with schema checks, continued search, and acceptance based on agreement with a re-encoded candidate.

## Verification workflow

![Figure 1. TrustMark-Q verification workflow on COCO image 255965](figures/fig1_verification_flow.png)

**Figure 1.** We insert a Q watermark, create a central crop retaining 75% of each side, and decode four orientations. Only the 270° view of the crop returns a message, with schema 2. The public first-return rule releases that message, and the distance-only and combined rules abstain. We compare the final return with the embedded message after the receiver commits. Photograph adapted from Pierre-Selim, [The cat next door](https://www.flickr.com/photos/pierre-selim/6277341642/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). [PDF figure](figures/fig1_verification_flow.pdf)

## Image-level operating range

We count a return as a false acceptance (FA) on an image without the experimental Q watermark. On marked images, a return counts as exact recovery (ER) if the schema and all 61 payload bits match, and as a wrong-message return (WM) otherwise. We use all marked originals as the WM and ER denominator, including abstentions. A configuration qualifies when the simultaneous upper bounds for each registered FA group and for WM are at most 1%, and the simultaneous lower bound for ER is at least 90%.

![Figure 2. Joint decisions for 12 receiver rules across 16 edits](figures/fig2_operating_map.png)

**Figure 2.** We applied the 12 rules to the same four-view observations across 16 edits on 7,959 independent originals. We observed 0 qualifying edits for public first return, 10 for continued schema-matched search, and 14 each for the three-bit distance rule and the primary combined rule. [PDF figure](figures/fig2_operating_map.pdf)

![Figure 3. Recovery under cropping and joint decisions by Hamming radius](figures/fig3_transfer_radius.png)

**Figure 3.** We measured exact recovery on marked DiffusionDB originals at three central crop sizes (a). Crop percentages give the fraction of each original side retained. We evaluated six distance thresholds on the earlier archived observations (b). [PDF figure](figures/fig3_transfer_radius.pdf)

## Hypotheses and independent evidence

| Hypothesis | Evidence | Result |
| --- | --- | --- |
| H1 · False acceptance limits | Schema-checked rotation search passed all 18 edit-by-negative-group FA checks across six edits. The largest simultaneous FA upper bound was 0.859%. | Supported for the selected receiver and tested conditions |
| H2 · Wrong-message and exact-recovery limits | All six edits passed both marked-image limits. At 90° rotation, we observed 6 wrong messages and 2,812 exact recoveries among 3,000 marked originals. The simultaneous WM upper bound was 0.651%; the ER lower bound was 92.097%. | Supported for the selected receiver and tested conditions |
| H3 · Conditional validity of expanded search | Rotation search passed the five conditions in which the original-view receiver qualified. The original-view receiver failed the eligibility condition at 90°. | Supported for the five eligible conditions |
| H4 · Qualification after calibration and freeze | The frozen schema-checked rotation receiver reproduced all 30 required decisions on 9,000 unused originals. | Supported |
| R1 · Sequential inspection range | On 6,000 independent originals, both frozen radius rules met all five joint criteria at each registered cap from one through six. Both exactly recovered the same 1,999 of 2,000 marked originals by inspection three, with zero new exact recoveries at inspections four through six. | Supported for the registered order |
| R2 · Superiority of the radius schedule | At cap six, the schedule gained zero and lost zero exact recoveries relative to the fixed radius (Holm-adjusted $p=1$). | Superiority unestablished |

We counted each of the three negative groups separately. The H1–H4 test had 3,000 originals per group, and the R1–R2 test had 2,000 per group. The natural negatives supplied matched marked positives.

### Paired exact recovery in registered order

| Inspection cap | Fixed radius 3 | Schedule (2, 2, 3, 3, 4, 4) | Gains | Losses | Holm-adjusted $p$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,921 | 1,874 | 0 | 47 | $1.71\times10^{-13}$ |
| 2 | 1,976 | 1,964 | 0 | 12 | 0.00488 |
| 3–6 (each) | 1,999 | 1,999 | 0 | 0 | 1 |

We calculated paired gains and losses for the schedule relative to the fixed radius on the same 2,000 marked originals. The registered order is JPEG quality 60, resize to 75% followed by JPEG85, 90% central crop, 90° rotation followed by JPEG85, Gaussian noise with standard deviation 0.01, and no edit.

### Post hoc order sensitivity

We replayed the 720 permutations of the six archived versions on the same test cohort. When the 90% central crop occupied positions four through six, both rules showed additional exact recoveries after inspection three. When the crop occupied positions one through three, neither showed any. Exchanging versions three and four shifted 10 fixed-rule and 11 scheduled-rule recoveries to later inspections. Each rule retained the same final recovery set for that exchange. We interpret these results as sensitivity to order on the archived cohort.

## Final analysis records and reproduction

| Path | Contents |
| --- | --- |
| [protocol/analysis_history.md](protocol/analysis_history.md) | We link the final reported analyses to their original registrations, the sequential freeze, and the recorded statistical amendment. |
| [results/tables.md](results/tables.md) | We provide Tables 1–5 in Markdown and as separate CSV files in the same folder. |
| [Figure 2 decisions](results/figure2_decisions.csv) · [Figure 3 crop recovery](results/figure3_crop_recovery.csv) · [Figure 3 radius summary](results/figure3_radius_summary.csv) | We provide the plotted aggregate values. |
| [results/inputs](results/inputs) and [results/provenance.csv](results/provenance.csv) | We extract the final aggregate inputs from the submission supplement and list each source and digest. |
| [scripts/build_manuscript_outputs.py](scripts/build_manuscript_outputs.py) | We recompute the exact intervals, joint states and paired comparisons, then rebuild Tables 1–5 and Figures 2–3. The reconstructed figures preserve the data and use an independent layout. |
| [data/sequential_replay_reference.zip](data/sequential_replay_reference.zip) and [records/](records/) | We provide seven final S7 reference files and the anonymized calibration and test observations for decision-level replay. |
| [reproduce_sequential.py](reproduce_sequential.py) and [reproduce_posthoc_order.py](reproduce_posthoc_order.py) | We replay the frozen comparison and the 720-order post hoc analysis. |
| [study_code](study_code) and [figures](figures) | We provide the analysis and receiver sources and the original manuscript artwork. |

We rebuilt the public tables and figures with Python 3.13, Matplotlib 3.10.9, NumPy 2.4.6, and SciPy 1.17.1. We regenerate these tables and figures from the aggregate inputs in this repository.

```text
python -m pip install -r requirements.txt
python -X utf8 scripts/build_manuscript_outputs.py --output reproduced
```

We compared all table rows with the LaTeX manuscript and compared the figure data with the official graphics and archived supplement. We verified file identity against [SHA256SUMS](SHA256SUMS).

### Decision-level replay

We store the registered contract, frozen rule selection, endpoint and cap tables, paired exact-recovery outcomes and diagnostics, and all 1,440 policy-order result rows in [the replay reference ZIP](data/sequential_replay_reference.zip). We copied these seven S7 files byte-for-byte from our final analysis records.

We provide [calibration.npz](records/calibration.npz) and [test.npz](records/test.npz). Each file represents 6,000 originals through 8,000 original-population entries, including paired marked and unmarked versions of natural originals. We store group labels, randomized original ordinals, local equality codes for candidates, Hamming distances and truth-match flags. The packets contain no images, source identifiers, watermark payloads or model logits.

```text
python -X utf8 reproduce_sequential.py data/sequential_replay_reference.zip
python -X utf8 reproduce_posthoc_order.py data/sequential_replay_reference.zip
```

We use the first command to verify the two frozen rules and the registered R1 and R2 decisions. We use the second command to verify the post hoc order comparison on the same test cohort. We archived the earlier aggregate analysis in [Zenodo v1.0.0](https://doi.org/10.5281/zenodo.25162578).

We used [COCO 2017](https://cocodataset.org/#download) and [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb) from their public distributors, and the [Adobe TrustMark implementation and Q checkpoints](https://github.com/adobe/trustmark/tree/010a8f3bf885eec6f2aaa418380afc41d68bb3e5). Image-to-packet inference also depends on the source images, model weights, and measurement environment.
