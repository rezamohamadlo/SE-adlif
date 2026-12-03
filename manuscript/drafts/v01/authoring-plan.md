# Manuscript scope and evidence plan

## First review scope

The manuscript follows the writing instructions in [the supervisor's Word guideline for v01](manuscript_guideline.docx), also available as [Markdown](../../guidance/supervisor-manuscript-guideline.md), including its working title and request to review the framework before drafting detailed results. The earlier [supervisor guideline](../../../supervisor_guideline.md) supplies the experimental questions. The manuscript is in English; discussion of revisions with the authors is in Persian. The current [Word draft](manuscript-draft.docx) and its [Markdown source](manuscript-draft.md) contain the abstract, introduction, related work, method equations, two comparison tables, and an appendix with the figure and table plan.

The manuscript's main claim is that the four defined changes have different, condition-dependent effects. The novelty discussion focuses on the exact construction and parent comparison. Section 2 now cites 15 primary sources, including recent work on temporal self-distillation and selective alignment, and direct precedents for dual-state gating, independent spike feedback, and adaptive thresholds. The comparisons support the specific distinctions stated in the draft. An exhaustive priority review remains open for publication.

## Planned complete manuscript

| Section | Current state | Purpose and evidence |
|---|---|---|
| Abstract | Drafted | Preliminary findings constrained by authenticated stage-8 and finalized permutation evidence |
| 1 Introduction | Drafted | Research question, four modifications, scope, and contributions |
| 2 Background and Related Work | Drafted and expanded | Fifteen primary references and Table 1 map prior designs to the changes evaluated here |
| 3 Proposed Adaptive Mechanisms | Drafted | Equations 1–19 and Table 2, checked against preserved study source |
| 4 Experimental Setup | Reserved | Dataset-specific saved configs, fixed cohorts, checkpoint identities, numerical modes, original statistical families, and historical test exposure |
| 5 Comparative Performance Analysis | Reserved | Accuracy and supervised CE separately; per-seed and paired comparisons; no test-selected winner |
| 6 Spike Activity and Computational Cost Analysis | Reserved | Hidden-layer activity, parameters, operation accounting, and descriptive timings across historical sessions |
| 7 Temporal Characteristics and Sensitivity Analysis | Reserved | Input descriptors, exploratory associations, transformations, limited gradient cohorts, and both diagnostic-input origins |
| 8 Discussion | Reserved | Conditional benefits, inconsistent seeds, mechanism limits, scope of novelty, and independent-validation needs |
| 9 Conclusion | Reserved | Supported findings without universal superiority, causal mediation, or energy claims |

## Figures and insertion locations

Figures 1–5 require new explanatory diagrams. Figures 6–8 have authenticated numerical sources and existing candidate plots, but the journal layouts have not been assembled. Preparing a figure from saved summaries does not authorize new scientific aggregation or experiment execution.

| Figure | Intended content and first reference | Source and preparation state |
|---|---|---|
| 1 | Parent/variant overview; Section 1 and opening of Section 3 | SE-adLIF → MT → AMT/MT-TC/SA-MT; SE-adLIF → DTH → LT-DTH. New diagram pending, using Equations 1–18 |
| 2 | AMT activity traces and dynamic mixture; Section 3.3 | Equations 6–9; preserved `models/ours/amt_adlif.py`. New diagram pending |
| 3 | MT-TC overlapping windows and eligibility mask; Section 3.4 | Equations 10–12; preserved `functional/temporal_consistency.py` and `models/ours/mt_consistency.py`. New diagram pending; distinguish training windows from diagnostics |
| 4 | Shared versus independent branch spike feedback; Section 3.5 | Equations 7, 13–14; preserved `models/ours/sa_mt_adlif.py`. New diagram pending |
| 5 | DTH controller and learned LT-DTH decays; Section 3.6 | Equations 8, 15–18; preserved DTH/LT-DTH source. New diagram pending; label neuron-specific versus layer-scalar quantities |
| 6 | Classification performance by dataset, parent pair, and seed; Section 5 | [Stage-8 per-seed ordinary test/cost records](../../../results/experiments/adaptation_stage8_synthesis_v1/COST_AND_TEST_PER_SEED.csv), [validation records](../../../results/experiments/adaptation_stage8_synthesis_v1/VALIDATION_PER_SEED.csv), and [aggregates](../../../results/experiments/adaptation_stage8_synthesis_v1/AGGREGATES.json). Saved data available; publication figure pending. Keep validation and historically exposed tests separate |
| 7 | Hidden spikes, operations, and forward timing; Section 6 | [Activity extents](../../../results/experiments/adaptation_stage8_synthesis_v1/ACTIVITY_EXTENTS.csv), [cost identities](../../../results/experiments/adaptation_stage8_synthesis_v1/COST_RECORDS.json), and [paired differences](../../../results/experiments/adaptation_stage8_synthesis_v1/PAIRED_COST_DIFFERENCES.csv). Saved data available; publication figure pending. Historical sessions are not controlled speed/energy comparisons |
| 8 | Temporal sensitivity, absolute permutation performance, and both optimization origins; Section 7 | [Finalized permutation summary](../../../results/experiments/adaptation_temporal_permutation_finalized_v1/SUMMARY.json), [interventions](../../../results/experiments/adaptation_stage8_synthesis_v1/INTERVENTIONS.csv), [paired gradient profiles](../../../results/experiments/adaptation_stage7_suite_v1/presentation_v1/SUMMARY.md), and [origin controls](../../../results/experiments/adaptation_stage7_suite_v1/origin_controls_v1/SUMMARY.md). Existing plots available; likely requires multiple panels or supplementary figures |

Supplementary figures should retain input feature distributions, class-specific sensitivity maps, original/altered input examples, individual seed points, and the direct MT-TC output-window diagnostics. The gradient cohorts contain 40 SHD*, 70 SSC, and 30 ECG records per checkpoint; diagnostic optimization uses four fixed records per checkpoint. These scopes must appear in captions rather than be implied to cover full-validation gradients.

## Tables and insertion locations

| Table | Intended comparison and first reference | Authoritative source and state |
|---|---|---|
| 1 | Related-work distinctions; Section 2 | Drafted. Primary papers in Section 2, including LT-Gate, DEXAT, generalized integrate-and-fire models, and temporal self-distillation and selective alignment |
| 2 | Mathematical and structural differences from each parent; Section 3.7 | Drafted. Preserved mechanism code and exact saved parameter-count differences |
| 3 | Datasets, preprocessing, training, seeds, and numerical modes; Section 4 | [Paper baseline](../../../config/paper_baseline.yaml), [stage-8 manifest](../../../results/experiments/adaptation_stage8_synthesis_v1/MANIFEST.json), [cost records](../../../results/experiments/adaptation_stage8_synthesis_v1/COST_RECORDS.json), and checkpoint-associated resolved configs. Assembly pending; manifests/configs must determine settings, not recollection |
| 4 | Classification accuracy and paired accuracy gaps; Section 5 | [Aggregates](../../../results/experiments/adaptation_stage8_synthesis_v1/AGGREGATES.json), [validation per seed](../../../results/experiments/adaptation_stage8_synthesis_v1/VALIDATION_PER_SEED.csv), and [ordinary test per seed](../../../results/experiments/adaptation_stage8_synthesis_v1/COST_AND_TEST_PER_SEED.csv). Saved evidence available; assembly pending |
| 5 | Supervised CE and parent-minus-variant benefit; Section 5 | Same stage-8 validation/aggregate files. Absolute ordinary CE is read from per-seed records; no JS penalty included. Assembly pending |
| 6 | Parameters, hidden spikes, operation estimates, and descriptive timing; Section 6 | Stage-8 aggregate/cost/activity files and paired cost differences. Assembly pending; preserve stored-length versus padded-length accounting and historical ECG input-projection convention |
| 7 | Temporal scaling at 0.9/1.1; Section 7 | [Saved interventions](../../../results/experiments/adaptation_stage8_synthesis_v1/INTERVENTIONS.csv) and corresponding authenticated dataset/pair packages. Assembly pending; retain original interval families and descriptive ECG scope |
| 8 | 5/10/20-frame permutation; Section 7 | [Finalized summary](../../../results/experiments/adaptation_temporal_permutation_finalized_v1/SUMMARY.json). All 24 dataset/pair/width groups available. Include absolute accuracy/CE and per-seed relative benefit; ECG is explicitly absent |
| 9 | Random 10% event deletion; Section 7 | Saved interventions and original paired evaluation packages. Assembly pending; event removal changes multiple descriptors jointly |
| 10 | Constrained input optimization versus exact-budget random controls; Section 7 | [Origin summary](../../../results/experiments/adaptation_stage7_suite_v1/origin_controls_v1/ORIGIN_ROLE_SUMMARY.csv) and [stage-8 diagnostic origins](../../../results/experiments/adaptation_stage8_synthesis_v1/DIAGNOSTIC_ORIGINS.csv). Assembly pending; report both parent- and variant-selected origins and retain ineffective attempts |

The feature–benefit coefficient table, learned trace descriptors, detailed output-window diagnostics, complete per-seed data, and input-feature quantiles can be supplementary tables if needed. They remain part of the evidence rather than being omitted because effects are mixed.

In an accuracy or CE table, bold denotes the best value within the explicitly identified dataset, split, metric, and comparison set; the parent receives bold when it performs best. Ties remain ties at the reported precision. A best mean is not a significance result. Avoid ranking historical timing values with bold. If a numeric paper baseline is introduced, apply the repository's Δ paper rule using compatible metrics and unrounded local means; the present draft makes no numeric paper-baseline comparison.

## Evidence and writing decisions

The [fresh preservation/report audit](../../../docs/audits/local-preservation-supervisor-fourth-report-2026-11-28.json) authenticates the saved evidence and identifies six current-source deviations. Method equations therefore use the preserved study source rather than silently documenting later opt-in extensions. Five affected original files are available in the [stage-7 source snapshot](../../../results/experiments/adaptation_stage7_suite_v1/source_snapshot/files); the original `cost_records.py` is recoverable from Git revision `f0bf2e16`. No frozen source, checkpoint, result, or manifest is changed for manuscript writing.

The [fourth report](../../../fourth_report.pdf) guides the narrative, while numerical claims are traced to the saved summaries. The historical stage-8 report predates full window permutation; its earlier statement that permutation was not included is not the current coverage statement. Use finalized permutation evidence rather than the failed `full_v1` serialization status or the pilot subset. Define training seeds explicitly as 42, 123, and 456; do not carry undefined A/B/C aliases into the manuscript.

The first review should focus on the research framing, the exact mathematical distinctions, and the boundaries of novelty. Subsequent writing will assemble Sections 4–9 and their tables from the listed evidence. The journal, author list, affiliations, final citation style, data/code release destination, and target length remain open. No additional experiment is needed merely to begin that writing, and no independent confirmation is implied by manuscript preparation.
