# CIFAR10-DVS validation search for six recurrent heads

The seven-model pilot recorded 83.33% validation and 100% clean training accuracy for SE-adLIF at seed 41011. The prior DTH search gained 1.44 percentage points at its screening seed by replacing 48×48 event maps with 96×96 maps. This search first screens that change at seed 41011 for SE-adLIF, MT, LT-DTH, MT-TC, AMT and SA-MT. The encoder continues to receive 128×128 inputs. The crop and cutout distances scale with the native event-map sizes. Each run starts with the pinned ImageNet ConvNeXt-Tiny weights and a freshly initialized recurrent head and optimizer.

The scheduler tries additional spatial resolutions, a shorter membrane timescale, within-animal temporal CE, lighter EventMix, a lower learning rate or more readout dropout. The initial six screens have priority. Afterward the scheduler prioritizes heads whose best completed screen remains at or below 84%. Fresh confirmation seeds are 46021 and 47033. A qualifying screen requires at least 1,513 correct predictions among 1,800 validation recordings. Single-seed scores and confirmation results are reported with their seed counts. MT-TC retains its training-only consistency loss. The held-out test split is excluded throughout.

Model, preprocessing and seed changes have distinct output identities under `results/experiments/cifar10dvs_convnext_six_head_search_v1/`. The search uses PC1 and stops at 07:00 Tehran time on Sunday, 27 December 2026. A repeat of the same command restores the last optimizer checkpoint and validates completed receipts before continuing. This task has explicit researcher authorization for agent-run training and monitoring until that cutoff.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.six_head_search --check-only
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.six_head_search
```

A separate branch initializes only the ConvNeXt encoder from the validated 96×96 DTH checkpoint that reached 84.78%. Each target head starts from fresh weights and a fresh optimizer. It fine-tunes the whole model for 65 epochs on the same training data and split. These scores describe transfer from a CIFAR10-DVS-adapted encoder and have separate result identities. [DTH encoder source](../../results/experiments/cifar10dvs_dth_convnext_temporal_detail_v1/convnext_eight_temporal96/CIFAR10DVS/seed_36007/RESULT.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.six_head_encoder_transfer
```

After the transfer screens, repeat qualifying configurations with the two registered fresh seeds. Publish the combined evidence from the completed receipts.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.six_head_review --confirm-transfer
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.six_head_review
```

After the search is closed, the selected-checkpoint evaluator uses the seven exact single-seed receipts listed in `CLOSEOUT.json`, including the earlier DTH checkpoint. It records ordinary test accuracy on the existing 1,000-record test split with matching 96×96 event maps. The evaluator freezes the selection before opening the test cache and saves resumable per-checkpoint results under `results/experiments/cifar10dvs_convnext_six_head_search_v1/selected_test/`. These are selected-run test scores. Earlier CIFAR10-DVS protocols have used this test split. The separate five-seed study has its own evaluator.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.selected_search_test --check-only
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.selected_search_test
```

[SE-adLIF pilot receipt](../../results/experiments/cifar10dvs_convnext_seven_pilot_v1/SE_adLIF/CIFAR10DVS/seed_41011/RESULT.json) · [DTH search results](../../results/experiments/cifar10dvs_dth_arch_search_v1/SEARCH_RESULTS.md)

## Seven-head continuation

On 26 December the researcher reopened the validation search for all seven heads through 07:00 Tehran time the following morning. PC1 resumed the unfinished ImageNet-initialized MT-TC run from its last optimizer checkpoint. A separate branch starts all seven recurrent heads from fresh weights using the authenticated DTH-adapted encoder and the same 96×96 event maps, seed, optimizer and 65-epoch budget as the earlier encoder-transfer sweep. The first variant shifts part of each training frame’s event mass toward an adjacent frame and retains that mass at the ends. Validation uses the ordinary event counts and single-model inference. Later variants adjust EventMix, the within-animal loss or jitter strength. Each trial has a distinct result directory.

The seven test receipts from the earlier fixed selection were already present when this search reopened. The continuation uses only training and validation evidence for selection. The new runs have no test scores.

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.seven_head_temporal_search
```

## Parallel screening

PC2's queue varies the encoder and readout learning rates at 96×96. PC3's queue uses native 128×128 event maps, then varies the within-animal loss or EventMix. Both queues use training seed 41011, fresh head weights and the same DTH encoder source. Their result directories and validation receipts are separate from the temporal-jitter queue. The scheduler cutoff remains 07:00 Tehran time on Sunday, 27 December 2026.

On 26 December, all 21 PC2 trial definitions passed preflight on its RTX 4090 after the encoder and cache transfer. The researcher authorized this session to start and monitor the PC2 queue directly. The first 65-epoch SE-adLIF slow-encoder screen was verified after transfer. At seed 41011 it reached 85.44% validation accuracy and 100.00% clean training accuracy. The PC2 queue then advanced to DTH. [Run authorization and launch](../../results/experiments/cifar10dvs_convnext_seven_head_rate_search_v1/SESSION.json) · [Verified validation summary](../../results/experiments/cifar10dvs_convnext_seven_head_temporal_search_v1/BEST_RESULTS.md)

PC1's completed DTH temporal-jitter screen reached 85.50% validation on seed 41011. A follow-up queue on PC2 passed preflight with preview rates. It waits for all 21 rate screens and verifies their receipts before choosing each model's best rate pair by validation accuracy and cross-entropy. It combines that pair with training-only jitter and starts fresh readouts from the common DTH encoder. DTH has priority because the individual jitter screen improved its validation result. The follow-up has its own output directory and uses the same cutoff.

PC2 completed and transferred the first rate pair for all seven models. The common encoder rate of `4e-5` and readout rate of `2e-4` gave 85.39% to 86.11% validation accuracy on seed 41011, with AMT highest at 86.11%. [Transfer receipts](../../results/provenance/cifar10dvs-model-search-v1-pc2-rate-transfer.json)

The spatial queue passed local preflight. The researcher limited the overnight search to PC1 and PC2. On 27 December, PC3's domain connection recovered and the account-specific SSH key path allowed sign-in from PC1. Python in the project environment detected the RTX 4090 over SSH. PC3's original CIFAR10-DVS archive and native event cache were missing from the checkout. The spatial queue is deferred. Its `--check-only` verifies the data and encoder, and `--prepare-data` can build a native event cache from the original archive and verify the checksum.

## Overnight closeout

The PC1 and PC2 search processes reached the 07:00 Tehran cutoff on 27 December. The shutdown was verified on both machines. PC2 completed all 21 rate screens and three combined screens, and PC1 completed 13 temporal-jitter screens. The in-progress checkpoints were preserved at epochs 136 and 26 on PC1 and epoch 25 on PC2. The best completed validation results ranged from 85.39% to 86.11% at seed 41011. AMT reached the highest value with encoder learning rate `4e-5` and readout learning rate `2e-4`. Five-seed confirmation remains pending. [Verified results](../../results/experiments/cifar10dvs_convnext_seven_head_temporal_search_v1/BEST_RESULTS.md) · [Closeout evidence](../../results/experiments/cifar10dvs_convnext_seven_head_temporal_search_v1/OVERNIGHT_CLOSEOUT.json)

## Exploratory test of validation runner-ups

The shortlist fixes the second and third completed seed-41011 checkpoints for each model by validation accuracy, with lower validation cross-entropy breaking ties. It records each selected checkpoint, epoch and checksum. The user-launched queue evaluates ordinary inference on the same 1,000 held-out recordings and saves results under `results/experiments/cifar10dvs_convnext_runner_up_test_v1/`. A choice made using these test scores remains exploratory and requires fresh held-out data for independent confirmation. [Frozen shortlist](../../results/experiments/cifar10dvs_convnext_runner_up_test_v1/SELECTION.json)

```powershell
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.runner_up_search_test --check-only
.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth_arch_search.runner_up_search_test
```
