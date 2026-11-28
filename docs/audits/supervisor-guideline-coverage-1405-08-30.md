# Guideline coverage audit — 30 Aban 1405 (21 November 2026)

**Finding: the core registered exploratory work is implemented, executed and
reported; not every suggestion or mechanistic question in the guideline has
been fully implemented, answered or displayed in the PDF.** Four report sections
are present, but section coverage is not equivalent to complete scientific
coverage of every request. An inconclusive result counts as a reported finding;
it does not constitute a demonstrated mechanism.

Scope: read-only comparison of the original request in
[supervisor_guideline.md](../../supervisor_guideline.md), current
[Persian report](../../supervisor-guideline-report-fa.md), analytical source code,
saved summaries and existing completion/review records. The historical assistant
appendix in the guideline is not treated as an extra request from the recipient.
No tests, neural execution, feature extraction, fitting, bootstrap or new
statistical aggregation were performed. This is a coverage audit, not a fresh
verification of every checkpoint or binary gradient array. The accompanying
[audit record](supervisor-guideline-coverage-1405-08-30.json) binds the inspected
inputs and records focused report/output checks.

## Request-to-implementation-to-report matrix

“Covered” below always retains the recorded dataset, seed, cohort and exploratory
limits. Suggested or conditional work is distinguished from direct core requests.

| Guideline request | Implemented/executed evidence | Report coverage | Assessment |
|---|---|---|---|
| Inspect existing article-related model/analysis code and explain reuse/adaptation | [Stage-6 code inventory and adaptation map](supervisor-stage6-closeout-2026-11-16.md); ordinary forward, aggregation, SLAYER and signed ECG adapters reused | Intro subsection on available code and article limits | Covered for the available local infrastructure. A separate upstream analytical-figure package was not identified. Exact figure reproduction was not required by the guideline and is not claimed; a method-by-method external upstream parity audit is unverified. |
| Start with a base-model analysis, then apply comparable analyses to the four algorithms | AMT/MT pilot history; four stage-6 pairs; [stage-7 review](../../results/experiments/adaptation_stage7_suite_v1/POST_RUN_REVIEW.json) | Scope, gradient subsection, controlled experiments | Covered with saved protocols. Gradient `highest` diagnostics remain separate from ordinary `high` scores. |
| Compare AMT with its corresponding baseline | Saved AMT derives from MT in this study | Section 1 pairs table and direct paired validation comparisons | Covered as AMT/MT; do not substitute SE-adLIF as its direct mechanism parent. |
| Compare MT-TC/MT, SA-MT/MT, LT-DTH/DTH on three datasets | 54 unique checkpoints, three matching seeds, 12 pair/dataset groups | Section 1 validation, historical test, cost tables | Covered within recorded exploratory protocol. Historical test exposure prevents an independent-test-confirmation claim. |
| Mean and SD across independent training runs | Three distinct training seeds 42/123/456; fixed SHD* split seed 42; shared parents explicitly reused | Sections 1, 3, 4 and per-seed permutation table | Covered; repeated records, corruption replicates and shared parents are not extra seeds. |
| Use actual network input representation for quantitative features | [Count descriptors](../../scripts/adaptation_analysis/features.py); signed ECG extension in `scripts/adaptation_ecg_extension/runtime.py` | Section 2 definitions/units | Covered; physical support is separated from padding; ECG signed counts cannot be replaced by a signed sum. |
| Input event counts, rate and sparsity / active or low-activity channel fractions | `total_spikes`, `mean_rate_hz`, `active_channel_fraction`, `active_bin_fraction` exist in count descriptors; raw feature evidence retained | Input rate distribution shown; count/channel activity mentioned, but their numeric distributions are not displayed in the PDF | Partial reporting. A separate defined low-activity-channel threshold/fraction is not established by active/nonzero fraction. Hidden-layer firing fractions in Section 1 are not input sparsity. |
| Short/long window rate variability | Executed `fast_slow_contrast` operational descriptor from complete short/long windows | Section 2 and Section 3 coefficients | Covered for the selected normalized contrast. Separate fast/slow variability curves are not a substitute already present; broader descriptor coverage was explicitly optional. |
| CV-ISI when reliable per-channel data permit | No executed CV-ISI workflow identified; current report says it was not measured | Section 2 and final limitations explicitly disclose it | Not implemented; a suggested descriptor, not grounds to claim the selected-feature analysis failed. Reliable estimation/representation needs its own protocol; framed fast/slow contrast is not CV-ISI. |
| Autocorrelation and temporal scale | Executed first 1/e crossing within a finite horizon; SSC censoring retained | Distribution table/plot and associations; limits explicit | Covered as a selected timescale descriptor. Full lag-by-lag ACF curves are not in the main PDF; this descriptor is not neuronal memory time. |
| Observe distributions on all three datasets without presuming dataset ordering | Stage-8 saved rate/contrast/ACF distributions, 1,631/9,981/30 records | Section 2 multi-dataset table and plot | Covered for three selected features. The guideline expressly permits focusing on two or three instead of exhaustive descriptor coverage. |
| Burst-related / transient / sustained patterns | Contrast, sensitivity profiles and controlled interventions are available | Contrast is explicitly not a general burst measure | Partial scientific coverage. No separately operationalized burstiness stratification or direct controlled transient-versus-sustained comparison is established by these proxies. |
| Input gradients or optimized diagnostic inputs and comparable algorithm figures, if feasible | 2,520 primary gradients, 432 repeats, 216 input attempts, both origins and matched controls; limited class-balanced cohorts | Section 2 embeds three paired-profile figures; Section 4 diagnostic result table/figure | Covered in registered diagnostic cohorts, not full SHD*/SSC gradient validation. SLAYER sensitivities are surrogate derivatives, not causal attention. |
| Class-dependent input patterns / interpretable examples | [Saved class profiles and individual original/altered input figures](../../results/experiments/adaptation_stage7_suite_v1/presentation_v1/SUMMARY.md) | SHD*/SSC class images and full example collection are linked, not embedded | Partial standalone presentation. A recipient receiving only the PDF cannot follow local repository references to see those examples. ECG diagnostic evidence is record-based and is not a complete per-class characterization. |
| Per-record loss benefit and association with temporal features | Four pair-specific association workflows, common definition of supervised CE benefit | Section 3 coefficient table, assumptions and per-mechanism interpretation | Covered for two selected features; association is not sufficient causal explanation. |
| AMT fast/slow contrast hypothesis | Adjusted contrasts and ACF associations; condition-specific interventions | Sections 3 and 4 final hypothesis table | Tested at the registered feature level; evidence is insufficient for a general positive claim. A negative/inconclusive answer is not an implementation gap. |
| MT-TC: benefit for stable adjacent useful evidence and possible harm for brief cues | [SHD window diagnostics](../../results/experiments/adaptation_mt_tc_full_validation_v1/window_evidence_v1/SUMMARY.md), [SSC diagnostics](../../results/experiments/adaptation_ssc_windows_v1/SUMMARY.md): JS, true-class probabilities/concentration, window CE/accuracy | Section 3 describes seed-dependent directions and correctly refuses smoothing = useful evidence | Partial. There is no direct registered stable-versus-brief evidence/benefit design establishing the requested conditional mechanism. No confidence-benefit regression was automatically performed; that regression could be mathematically coupled and is not a required shortcut. The numerical diagnostic tables/plots are linked rather than fully reproduced in the PDF. |
| SA-MT: whether independent fast/slow adaptation helps transient-versus-sustained activity | Contrast/ACF associations, surrogate diagnostics and interventions | Sections 3 and 4 final hypothesis table | Tested through selected proxies, with inconclusive/mixed results. A separate isolated transient/sustained manipulation is not established. |
| LT-DTH input-timescale relationship and learned constants when available | ACF-benefit analysis, time scaling and permutation; [saved SHD constants](../../results/experiments/adaptation_lt_dth_full_validation_v1); [SSC parameters](../../results/experiments/adaptation_ssc_suite_v2/pairs/lt_dth/evaluation/parameters) | Section 3 displays SHD layer/trace means/SDs and links SSC raw records | Partial. SSC constants are recorded but not numerically displayed in the PDF; no equivalent ECG parameter table was found in the reviewed ECG packages. No new joint learned-constant/input-feature analysis establishes adaptation of model-level constants to per-record timescales. These are different statistical units, so repeating one layer constant per record would be invalid. |
| Control dataset, duration and classification difficulty as feasible | Separate dataset designs; SHD*/SSC class/speaker/log-duration/activity controls; ECG rate/class fractions with constant-length term removed | Section 3 explicitly describes controls and remaining confounding | Covered as partial adjustment, not complete difficulty control. No independent comprehensive sample-difficulty measure or causal identification is established. |
| Controlled temporal stretching/compression | 0.9 and 1.1 on all three datasets; aligned ECG input/label/mask mapping | Section 4.2, preserved/changed factors table | Covered for these registered scales. ECG changes event counts/class proportions jointly; not an isolated timescale intervention. |
| Controlled window reordering while preserving channel counts | Full SHD*/SSC runs and [verified finalized package](../../results/experiments/adaptation_temporal_permutation_finalized_v1/POST_RUN_REVIEW.json) | Section 4.3: 24 groups, three seed effects, absolute accuracy, CE appendix and two plots | Covered for full SHD*/SSC. Not just pilot evidence. ECG explicitly blocked pending a defensible temporal-label-region contract. The original MemoryError is historical; repaired results are completed and verified. |
| Random event deletion at specified ratios | Registered 10% deletion with repeats in the three-dataset stage-6 evaluations | Section 4.4 and intervention contract table | Covered for one nonzero dose. A multi-dose sensitivity curve is not executed or claimed; extending severity is optional additional scope. |
| State changed/preserved properties and evaluate frozen models trained on original data | Registered source-high protocols, immutable checkpoints, saved targets/masks and shared transformed inputs | Section 4 intervention descriptions | Covered; changing windows can alter semantic class meaning even when numerical labels are fixed. |
| Training/evaluation on corrupted data, if feasible, separately | Not executed in this study | Final limitations explicitly disclose absence | Conditional suggestion not implemented. Additional training must be separately designed and user-launched; it is not authorized merely by this audit. |
| Four main reporting sections | Current Markdown/PDF/Word and [presentation checks](../exports/persian-research-report-1405-08-30/REVIEW.json) | Exactly four main numbered sections, then conclusion/appendices | Covered; date is 30 Aban 1405 and supervisor-facing wording is removed. |
| Output spike counts and inference time, with no spike-to-energy shortcut | 54 saved cost records; hidden L1/L2 spike counts; output layer is a nonspiking integrator | Section 1 includes firing activity, timings, paired cost differences and caveats | Covered with architecture-appropriate clarification: actual output-layer spike count is not defined. No invented output spikes, controlled speed superiority or measured energy claim. |
| Per-algorithm conclusion, strength of evidence and limits | Per-algorithm associations and intervention evidence including negative results | Section 3 interpretation, Section 4.6 hypothesis table, conclusion | Covered as mixed/insufficient/conditional evidence; no requirement to declare a statistically unsupported winner. |
| No new architecture at this stage | This report and permutation extension add no architecture or model training; frozen scientific source used for permutation | Intro/code contract and limitations | Covered for this study. Newer unrelated model development preserved elsewhere in branch history is not evidence for these conclusions. |

## What remains and what would actually improve the report

1. **Scientific blocker:** ECG temporal permutation is not executed. It needs a
   defensible independent temporal-label-region policy, or an explicit accepted
   exclusion; do not move labels or assume all same-argmax intervals are clinically
   interchangeable.
2. **Direct mechanistic coverage:** MT-TC's useful stable/brief-evidence question
   and the LT-DTH learned-constant/input-timescale relationship remain only partly
   addressed. SA-MT's transient/sustained interpretation likewise uses proxies.
   Do not turn mixed proxy evidence into a confirmed mechanism.
3. **Report-only opportunities using already saved evidence:** include selected
   class profiles and original/altered example images directly in the PDF; show
   a compact numerical MT-TC window-diagnostic table; display saved SSC time
   constants per seed without pretending they are independent record observations.
   These are presentation gaps, not reasons to rerun inference. New descriptive
   aggregates, feature distributions or parameter/feature fits would still be
   scientific analysis and must remain user-launched under the repository rules.
4. **Suggested feature work not done:** CV-ISI, an explicitly defined low-activity
   fraction and a separate burstiness descriptor. The guideline explicitly allows
   selecting two or three meaningful features; these are not all mandatory for
   the existing selected-feature report. State the selected scope honestly.
5. **Conditional optional work:** training on altered data, more scales/densities,
   exhaustive full-validation gradients, upstream analytical parity, and controlled
   energy studies are not prerequisites imposed by this audit. Exact upstream
   figure repetition was explicitly not the objective; energy was not requested
   as an actual measurement. None should be silently promised or marked complete.

## Completion decision

Keep the completed stage-6/7/8 ledgers and the full SHD*/SSC permutation completion
intact. Those ledgers certify their **registered bounded scopes**, not blanket
fulfillment of every idea in the original guideline. The appropriate description
is **a completed exploratory comparison with explicitly partial mechanistic
coverage and a blocked ECG permutation extension**. The rebuilt report already
discloses the main scientific limitations; no finding here warrants rewriting
saved result values or retroactively marking the original registered work failed.

This audit does not modify the report, launch missing analyses, or grant a new
experiment/training authorization. The report remains the reviewed four-section
version; the roadmap is updated with this more precise coverage assessment.
