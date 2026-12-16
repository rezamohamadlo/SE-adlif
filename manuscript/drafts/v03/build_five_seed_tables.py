"""Build the v03 manuscript tables from authenticated saved results."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cost_records import normalized_record
from omegaconf import OmegaConf
from project_paths import local_path, portable_path


DRAFT = Path("manuscript/drafts/v03")
EVIDENCE = DRAFT / "evidence-map.json"
OUTPUT = DRAFT / "five-seed-results.md"
STAGE8 = Path("results/experiments/adaptation_stage8_synthesis_v1")
BACKUP = Path("results/provenance/manuscript-v03-three-pc-export-2026-12-13.json")
MODELS = {"SE_adLIF": "SE-adLIF", "MT_SE_adLIF": "MT", "DTH_SE_adLIF": "DTH",
          "AMT_SE_adLIF": "AMT", "MT_TC_SE_adLIF": "MT-TC", "SA_MT_SE_adLIF": "SA-MT",
          "LT_DTH_SE_adLIF": "LT-DTH"}
PARENTS = {"AMT_SE_adLIF": "MT_SE_adLIF", "MT_TC_SE_adLIF": "MT_SE_adLIF",
           "SA_MT_SE_adLIF": "MT_SE_adLIF", "LT_DTH_SE_adLIF": "DTH_SE_adLIF"}
SEEDS = (42, 123, 456, 789, 1011)
DATASETS = {
    "SHD": ("SHD*", 300, 256, 0.01, "sum_softmax_over_time"),
    "SSC": ("SSC", 40, 256, 0.006, "mean_membrane_potentials"),
    "ECG": ("ECG", 400, 64, 0.01, "summed_membrane_potentials"),
}
HIDDEN_WIDTHS = {"SHD": 360, "SSC": 720, "ECG": 36}
SHARED_CONFIG = {"scheduler": "plateau", "patience": 9999, "factor": 0.9, "dropout": 0.15,
                 "gradient_clip_val": 1.5, "alpha": 5.0, "dt": 1.0, "two_layers": True}
METRICS = ("total_parameters", "trainable_parameters", "spikes_l1_per_sample", "spikes_l2_per_sample",
           "spikes_total_per_sample", "firing_l1_percent", "firing_l2_percent", "synops_per_sample",
           "arithmetic_gflops_test_padded", "dense_gflops_test_padded", "forward_ms_per_sample")
SHD_LABEL_HASHES = {
    "int32": "88f5a8b3331f870504b4b9175806c5a2481f42ae2c7e135b08ab004bea709d08",
    "int64": "f09ddaa3b6d2b01f7b4686325b09cd9c28c537ed5a23f239abc866cf2ca99637",
}
T95_DF4 = 2.7764451051977987


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def key(record):
    return record["dataset"], record["model"], record["seed"]


def collect(evidence):
    backup = load(BACKUP)
    stage_complete = load(STAGE8 / "COMPLETE.json")
    require(backup["status"] == "copied_and_verified" and len(backup["runs"]) == 45,
            "The three-PC backup has an unexpected scope")
    require(stage_complete["status"] == "complete" and stage_complete["stage8_scoped_complete"],
            "Missing verified stage-8 evidence")
    for name in ("MANIFEST.json", "COST_RECORDS.json", "VALIDATION_PER_SEED.csv"):
        path = STAGE8 / name
        require(sha(ROOT / path) == stage_complete["outputs"][path.as_posix()],
                f"Stage-8 output hash mismatch: {path}")
    stage_manifest = load(STAGE8 / "MANIFEST.json")
    stage_cost_rows = load(STAGE8 / "COST_RECORDS.json")
    stage_runs = {key(row): row for row in stage_cost_rows}
    study_runs = {key(row): row for row in backup["runs"]}
    reference = {(row["dataset"], "SE_adLIF", row["seed"]): row for row in evidence["reference_records"]
                 if row["status"] == "matched_settings" and row["dataset"] != "ECG"}
    expected = {(dataset, model, seed) for dataset in DATASETS for model in MODELS for seed in SEEDS}
    require(len(stage_runs) == len(stage_cost_rows) == 54 and len(study_runs) == 45 and len(reference) == 6
            and len(set(stage_runs) | set(study_runs) | set(reference)) == len(expected)
            and (set(stage_runs) | set(study_runs) | set(reference)) == expected, "Unexpected run roster")

    validation = {}
    with (ROOT / STAGE8 / "VALIDATION_PER_SEED.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            for role in ("parent", "variant"):
                run = row["dataset"], row[role], int(row["seed"])
                values = float(row[f"{role}_accuracy"]), float(row[f"{role}_loss"])
                require(run not in validation or validation[run] == values, f"Conflicting validation anchors: {run}")
                validation[run] = values
    require(validation.keys() == stage_runs.keys(), "Stage-8 validation coverage differs")

    study_hashes = {item["path"]: item["sha256"] for item in backup["files"]}
    source_rows = []
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                run = (dataset, model, seed)
                if run in study_runs:
                    folder = Path(study_runs[run]["path"])
                    record = folder / "COST_RESULTS.json"
                    config = folder / "FULL_RUN_CONFIG.json"
                    ledger = study_hashes
                    cohort = "three_pc_study"
                    extra = {}
                elif run in stage_runs:
                    record = Path(stage_runs[run]["cost_record"])
                    folder = record.parent
                    config = folder / "FULL_RUN_CONFIG.json"
                    ledger = stage_manifest["source_files_sha256"]
                    cohort = "stage8_original_seeds"
                    extra = {}
                else:
                    original = reference[run]["sources"]
                    record = Path(original["cost"]["path"])
                    folder = record.parent
                    config = Path(original["training_config"]["path"])
                    ledger = {item["path"]: item["sha256"] for item in original.values()}
                    cohort = "matched_original_reference"
                    extra = {name: Path(original[name]["path"])
                             for name in ("reference_record", "final_test_sidecar", "selected_checkpoint") if name in original}
                histories = sorted(local_path(folder, ROOT, must_exist=True).glob("logs/mlp_snn/version_*/metrics.csv"))
                require(len(histories) == 1, f"Expected one metrics history: {run}")
                paths = dict(cost=record, training_config=config, metrics=Path(portable_path(histories[0], ROOT)), **extra)
                if (ROOT / folder / "RESULT.json").is_file():
                    paths["result_record"] = folder / "RESULT.json"
                source_rows.append(check_run(run, paths, ledger, cohort, stage_runs.get(run), validation.get(run)))
    return source_rows


def check_run(run, paths, ledger, cohort, stage, validation):
    dataset, model, seed = run
    _, epochs, batch, lr, loss = DATASETS[dataset]
    evidence = {}
    for name, path in paths.items():
        relative = portable_path(path, ROOT)
        digest = sha(local_path(relative, ROOT, must_exist=True))
        locally_cross_checked = name == "result_record" or (name == "training_config" and stage is not None)
        if not locally_cross_checked or relative in ledger:
            require(ledger.get(relative) == digest, f"Unverified {name}: {relative}")
        evidence[name] = dict(path=relative, sha256=digest)
    config = OmegaConf.to_container(OmegaConf.load(ROOT / paths["training_config"]), resolve=True)
    require((config["random_seed"], config["n_epochs"], config["batch_size"], config["lr"],
             config["loss_agg"], config["early_stopping"], config["tracking_metric"]) ==
            (seed, epochs, batch, lr, loss, False, "val_acc"), f"Run config mismatch: {run}")
    require(config.get("model_variant", model) == model and config.get("tracking_mode", "max") == "max"
            and config.get("paper_baseline_version", "paper_classification_v1") == "paper_classification_v1",
            f"Baseline/model mismatch: {run}")
    require(all(config[field] == value for field, value in SHARED_CONFIG.items()) and
            config["l1"]["n_neurons"] == config["l2"]["n_neurons"] == HIDDEN_WIDTHS[dataset],
            f"Shared optimization or width mismatch: {run}")
    dataset_config = config["dataset"]
    if dataset == "SHD":
        require((dataset_config["random_seed"], dataset_config["validate_on"],
                 dataset_config["additional_test_set_validation"]) == (42, 0.2, False), f"SHD* split mismatch: {run}")
    if dataset == "ECG":
        require((dataset_config["random_seed"], dataset_config["valid_fraction"]) == (42, 0.05), f"ECG split mismatch: {run}")
    if dataset in ("SHD", "SSC"):
        require((dataset_config["spatial_factor"], dataset_config["time_factor"], dataset_config["window_size"],
                 dataset_config["ignore_first_timesteps"], dataset_config["pad_to_min_size"]) ==
                (0.2, 0.001, 4, 10, 250 if dataset == "SHD" else 300), f"Speech preprocessing mismatch: {run}")
    if model == "MT_TC_SE_adLIF":
        require(config["training_objective"] == "mt_temporal_consistency_v1" and
                (config["temporal_consistency"]["weight"], config["temporal_consistency"]["window"]) == (0.1, 5),
                f"MT-TC objective mismatch: {run}")

    cost = normalized_record(load(paths["cost"]))
    require((cost["dataset"], cost["seed"], cost["status"]) == (dataset, seed, "complete"), f"Cost mismatch: {run}")
    saved_config = cost["saved_config"]
    for field in ("random_seed", "n_epochs", "batch_size", "lr", "loss_agg", "early_stopping", "tracking_metric", *SHARED_CONFIG):
        require(config[field] == saved_config[field], f"Launcher and checkpoint config differ on {field}: {run}")
    checkpoint = portable_path(cost["checkpoint"], ROOT)
    if "selected_checkpoint" in paths:
        canonical = paths["selected_checkpoint"].as_posix()
        historical = canonical.replace("results/valid/reference/", "results/valid/SE_adLIF/", 1)
        require(checkpoint in (canonical, historical), f"Unregistered reference checkpoint relocation: {run}")
        checkpoint = canonical
    digest = sha(local_path(checkpoint, ROOT, must_exist=True))
    require(digest == cost["checkpoint_sha256"] == ledger.get(checkpoint), f"Checkpoint hash mismatch: {run}")
    epoch = cost["best_epoch"]
    require(Path(checkpoint).name.startswith(f"epoch={epoch}-") and 0 <= epoch < epochs,
            f"Checkpoint epoch mismatch: {run}")
    evidence["checkpoint"] = dict(path=checkpoint, sha256=digest)
    evidence.pop("selected_checkpoint", None)
    with (ROOT / paths["metrics"]).open(encoding="utf-8-sig", newline="") as stream:
        history = list(csv.DictReader(stream))
    valid = [row for row in history if row.get("val_acc")]
    require([int(row["epoch"]) for row in valid] == list(range(epochs)), f"Incomplete validation history: {run}")
    acc, ce = float(valid[epoch]["val_acc"]), float(valid[epoch]["val_loss"])
    require(acc == max(float(row["val_acc"]) for row in valid), f"Checkpoint is not validation-best: {run}")
    if validation:
        require(abs(acc - validation[0]) <= 1e-6 and abs(ce - validation[1]) <= 1e-5,
                f"Saved validation and stage-8 anchor disagree: {run}")
    tests = [row for row in history if row.get("test_acc")]
    require(len(tests) == 1 or (not tests and "final_test_sidecar" in paths), f"Missing or mixed test history: {run}")
    if tests:
        require(int(tests[0]["epoch"]) == epochs, f"Unexpected test epoch: {run}")
    else:
        tests = [load(paths["final_test_sidecar"])["metrics"]]
    test_acc, test_ce = float(tests[0]["test_acc"]), float(tests[0]["test_loss"])
    for name in ("result_record", "reference_record", "final_test_sidecar"):
        if name in paths:
            saved = load(paths[name])
            metrics = saved.get("metrics", saved)
            recorded_checkpoint = Path(saved["checkpoint"])
            if recorded_checkpoint.parts[0] == "ckpt":
                recorded_checkpoint = paths[name].parent / recorded_checkpoint
            require((metrics["test_acc"], metrics["test_loss"]) == (test_acc, test_ce) and
                    portable_path(recorded_checkpoint, ROOT) == checkpoint and
                    saved.get("checkpoint_sha256", digest) == digest and saved.get("best_epoch", epoch) == epoch and
                    abs(saved.get("val_acc", acc) - acc) <= 1e-6, f"Test sidecar disagrees: {run}")
    measurements = cost["measurements"]
    require(abs(test_acc - measurements["reproduced_test_acc"]) <= 1e-6, f"Test and cost disagree: {run}")
    if stage:
        require(test_acc == stage["test_accuracy"] and digest == stage["checkpoint_sha256"],
                f"Stage-8 test identity differs: {run}")
    values = {name: measurements[name] for name in METRICS}
    require(all(math.isfinite(value) for value in (acc, ce, test_acc, test_ce, *values.values())),
            f"Nonfinite result: {run}")
    return dict(dataset=dataset, model=model, seed=seed, cohort=cohort, best_epoch=epoch,
                epochs=epochs, batch_size=batch, recorded_protocol=config["evaluation_protocol"],
                validation_accuracy=acc, validation_ce=ce, test_accuracy=test_acc, test_ce=test_ce,
                measurements=values, cost_version=cost["version"], data_sha256=cost["data_sha256"],
                environment={name: cost["environment"].get(name) for name in ("gpu", "torch", "cuda", "python", "matmul_precision")},
                sources=evidence)


def summarize(values, places, signed=False):
    sign = "+" if signed else ""
    average = mean(values)
    if round(average, places) == 0:
        average = 0.0
    return f"{average:{sign},.{places}f} ± {stdev(values):,.{places}f}"


def paired_values(index, dataset, model, parent, split):
    pairs = [(index[dataset, model, seed], index[dataset, parent, seed]) for seed in SEEDS]
    return (
        [100 * (variant[f"{split}_accuracy"] - baseline[f"{split}_accuracy"]) for variant, baseline in pairs],
        [baseline[f"{split}_ce"] - variant[f"{split}_ce"] for variant, baseline in pairs],
    )


def t_interval(values, places):
    require(len(values) == len(SEEDS), "Unexpected paired sample size")
    average = mean(values)
    radius = T95_DF4 * stdev(values) / math.sqrt(len(values))
    return f"[{average - radius:+.{places}f}, {average + radius:+.{places}f}]"


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    require(all(len(row) == len(headers) for row in lines), "Table row width mismatch")
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def make_report(rows):
    index = {key(row): row for row in rows}
    for dataset in DATASETS:
        digests = {row["data_sha256"] for row in rows if row["dataset"] == dataset}
        if dataset == "SHD":
            require(digests == set(SHD_LABEL_HASHES.values()), "Unexpected SHD* test-batch fingerprint")
            require(all(row["data_sha256"] == SHD_LABEL_HASHES["int32" if row["seed"] == 789 else "int64"]
                        for row in rows if row["dataset"] == dataset), "SHD* fingerprint cohort differs")
        else:
            require(len(digests) == 1, f"Unmatched test-batch fingerprints: {dataset}")
    sections = [
        "# Five-seed main results for manuscript v03",
        "The comparison covers 105 runs across seven models, three datasets and training seeds 42, 123, 456, 789 and 1011. "
        "SE-adLIF is the locally trained implementation of the published reference architecture. The original three-seed tables are retained as a separate review snapshot. "
        "[Three-seed reference evidence](reference-evidence.md)",
        "Each checkpoint was selected by maximum Untransformed Validation accuracy. Validation accuracy and supervised cross-entropy (CE) come from that checkpoint's saved epoch. "
        "The ordinary final test evaluated the corresponding saved checkpoint without test-time augmentation. Earlier test scores were observed during model development. The five-seed test summaries therefore describe performance on the fixed benchmark test sets. "
        "SHD* uses 20% of the official training set for validation, ECG uses 5%, and both fix the split seed at 42. SSC uses the official validation set. "
        "Supervised CE uses sum of frame softmaxes on SHD*, the mean membrane potential on SSC, and temporal block sums on ECG. MT-TC also uses its training-only Jensen–Shannon penalty. "
        "[Protocol and source ledger](evidence-map.json)",
        "The SHD* test-batch fingerprint for seed 789 is reproduced by storing the same label values as `int32` instead of `int64` before hashing. "
        "Both digests were reproduced from the same cached inputs, label values, masks and lengths. Classification CE converts targets to `torch.long`. "
        "[Fingerprint evidence](evidence-map.json)",
        "## Classification performance",
        "Entries are means ± sample standard deviations across five runs. Accuracy is given in percent and supervised CE is in the dataset's loss units.",
    ]
    performance, activity, compute = [], [], []
    for dataset, (label, *_settings) in DATASETS.items():
        for model, short in MODELS.items():
            cohort = [index[dataset, model, seed] for seed in SEEDS]
            values = [item["measurements"] for item in cohort]
            total = {item["total_parameters"] for item in values}
            trainable = {item["trainable_parameters"] for item in values}
            require(len(total) == len(trainable) == 1, f"Parameter count differs within cohort: {(dataset, model)}")
            performance.append([label, short, len(cohort), *[
                summarize([row[field] * scale for row in cohort], places)
                for field, scale, places in (("validation_accuracy", 100, 3), ("validation_ce", 1, 5),
                                             ("test_accuracy", 100, 3), ("test_ce", 1, 5))]])
            activity.append([label, short, len(cohort), f"{next(iter(total)):,}", f"{next(iter(trainable)):,}", *[
                summarize([row[field] for row in values], places)
                for field, places in (("spikes_total_per_sample", 1), ("firing_l1_percent", 2), ("firing_l2_percent", 2))]])
            compute.append([label, short, len(cohort), *[
                summarize([row[field] * scale for row in values], places)
                for field, scale, places in (("synops_per_sample", 1e-6, 3), ("dense_gflops_test_padded", 1, 5),
                                             ("arithmetic_gflops_test_padded", 1, 5), ("forward_ms_per_sample", 1, 3))]])
    sections.extend([
        table(["Dataset", "Model", "n", "Untransformed Validation accuracy (%)", "Validation CE",
               "Ordinary test accuracy (%)", "Test CE"], performance),
        "## Hidden spike activity and parameters",
        "Spikes are counted over both hidden layers per stored test sequence, including the saved minimum padding and burn-in. "
        "Firing fractions are percentages per neuron and timestep on the same extent. Parameter counts are constant across the five seeds in each row.",
        table(["Dataset", "Model", "n", "Parameters", "Trainable parameters", "Hidden spikes / sequence",
               "L1 firing (%)", "L2 firing (%)"], activity),
        "## Estimated operations and saved forward time",
        "SynOps count estimated event-driven fan-out. The saved ECG convention excludes the analog input projection from SynOps. "
        "Dense and arithmetic GFLOPs use batch-padded execution, and arithmetic adds measured scalar totals under the saved counting convention. "
        "Forward time is synchronized forward wall time per sample, excluding loading, transfer, loss and prediction reduction. "
        "Times summarize separate recorded sessions and are descriptive. Spike counts and operation estimates do not measure energy.",
        table(["Dataset", "Model", "n", "SynOps / sequence (millions)", "Dense GFLOPs / sample",
               "Arithmetic GFLOPs / sample", "Forward ms / sample"], compute),
    ])

    spike_differences = []
    for dataset, (label, *_settings) in DATASETS.items():
        for variant, parent in PARENTS.items():
            pairs = [(index[dataset, variant, seed]["measurements"], index[dataset, parent, seed]["measurements"])
                     for seed in SEEDS]
            differences = [summarize([new[field] - base[field] for new, base in pairs], places, signed=True)
                           for field, places in (("spikes_total_per_sample", 1), ("firing_l1_percent", 2),
                                                 ("firing_l2_percent", 2))]
            spike_differences.append([label, f"{MODELS[variant]} / {MODELS[parent]}", len(SEEDS), *differences])
    sections.extend([
        "## Matched spike activity differences",
        "Differences are extension minus direct parent. Positive values indicate more activity in the extension. "
        "Firing fraction differences are in percentage points. Values are means ± sample standard deviations across matched seed differences.",
        table(["Dataset", "Extension / parent", "Paired n", "Hidden spikes / sequence", "L1 firing (pp)", "L2 firing (pp)"],
              spike_differences),
    ])

    paired_display = []
    comparisons = ([(variant, parent) for variant, parent in PARENTS.items()] +
                   [("MT_SE_adLIF", "SE_adLIF"), ("DTH_SE_adLIF", "SE_adLIF")])
    sections.extend([
        "## Matched performance differences",
        "Accuracy differences are model minus comparator in percentage points (pp). CE benefits are comparator minus model. "
        "Positive values favor the first model. Each row uses the same five seeds on both sides. "
        "The nominal paired 95% Student t intervals use the five seed differences with four degrees of freedom. "
        "They are unadjusted, descriptive of training-seed variation on fixed evaluation splits and sensitive to individual seeds. "
        "The test intervals are exploratory because earlier test results informed development.",
    ])
    for title, subset in (("Extensions versus direct parents", comparisons[:4]),
                          ("Parent models versus SE-adLIF", comparisons[4:])):
        entries = []
        for dataset, (label, *_settings) in DATASETS.items():
            for model, parent in subset:
                for split, split_label in (("validation", "Validation"), ("test", "Test")):
                    accuracy, ce = paired_values(index, dataset, model, parent, split)
                    pair = f"{MODELS[model]} / {MODELS[parent]}"
                    entries.append([label, pair, split_label, len(SEEDS), summarize(accuracy, 3, signed=True),
                                    t_interval(accuracy, 3), summarize(ce, 5, signed=True), t_interval(ce, 5)])
                    paired_display.append([label, pair, split_label, *[f"{a:+.3f} / {b:+.5f}"
                                                                      for a, b in zip(accuracy, ce)]])
        sections.extend([f"### {title}", table(["Dataset", "Model / comparator", "Split", "Paired n",
                                                 "Accuracy difference (pp)", "95% interval (pp)", "CE benefit",
                                                 "95% interval (CE)"], entries)])
    sections.extend([
        "## Paired performance by seed",
        "Each seed cell gives the accuracy difference in pp followed by CE benefit. The order and signs use the definitions above.",
        table(["Dataset", "Model / comparator", "Split", *map(str, SEEDS)], paired_display),
        "## Absolute results by seed",
        "Every row gives the selected epoch (zero-based), the saved validation and test metrics, and hidden spike counts. "
        "Additional per-layer and compute measurements, environments, full-precision values and checksums are recorded in the evidence map. "
        "[Evidence map](evidence-map.json)",
    ])
    for dataset, (label, *_settings) in DATASETS.items():
        subset = []
        for row in rows:
            if row["dataset"] != dataset:
                continue
            path = row["sources"]["metrics"]["path"]
            subset.append([MODELS[row["model"]], row["seed"], row["best_epoch"], f"{100 * row['validation_accuracy']:.4f}",
                           f"{row['validation_ce']:.6f}", f"{100 * row['test_accuracy']:.4f}", f"{row['test_ce']:.6f}",
                           f"{row['measurements']['spikes_total_per_sample']:,.1f}", f"[Metrics](../../../{path})"])
        sections.extend([f"### {label}", table(["Model", "Seed", "Best epoch", "Validation accuracy (%)", "Validation CE",
                                                 "Test accuracy (%)", "Test CE", "Hidden spikes / sequence", "Source"], subset)])
    return "\n\n".join(sections) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="compare generated content with the two saved artifacts")
    args = parser.parse_args(argv)
    evidence = load(EVIDENCE)
    rows = collect(evidence)
    report = make_report(rows)
    sources = (BACKUP, STAGE8 / "COMPLETE.json", STAGE8 / "MANIFEST.json", STAGE8 / "COST_RECORDS.json",
               STAGE8 / "VALIDATION_PER_SEED.csv")
    section = dict(review_date="2026-12-13", status="tables_prepared_pending_manuscript_review",
                   tables=OUTPUT.as_posix(), tables_sha256=hashlib.sha256(report.encode()).hexdigest(),
                   seeds=list(SEEDS), run_count=len(rows), source_packages=[dict(path=p.as_posix(), sha256=sha(ROOT / p)) for p in sources],
                   intervals=dict(method="two-sided paired Student t on seed differences", confidence_level=0.95,
                                  degrees_of_freedom=4, multiple_comparison_adjustment=False),
                   shd_test_fingerprint_reconciliation=dict(
                       evidence="Both saved digests reproduced using the same 2264 local cached test records and batch size 256. "
                                "Only target tensor dtype changed before hashing; input, mask and length bytes were identical.",
                       cache_path="data/cache/SHD/controlled_v2_61555efccb7a8796/test", records=2264, batch_size=256,
                       hashed_tensor_order=["inputs", "targets", "block_indices", "sequence_lengths"],
                       seed_789_label_dtype="int32", other_seed_label_dtype="int64", hashes=SHD_LABEL_HASHES,
                       model_evaluation_performed=False),
                   records=rows)
    if args.verify_only:
        require((ROOT / OUTPUT).read_bytes() == report.encode(), "Saved tables differ from authenticated sources")
        require(evidence["five_seed_comparison"] == section, "Saved evidence map differs from authenticated sources")
    else:
        evidence["status"] = "five_seed_tables_prepared_pending_manuscript_review"
        evidence["five_seed_comparison"] = section
        (ROOT / OUTPUT).write_text(report, encoding="utf-8", newline="\n")
        (ROOT / EVIDENCE).write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8", newline="\r\n")
    print(f"Verified {len(rows)} saved runs across {len(DATASETS)} datasets and {len(SEEDS)} seeds.")


if __name__ == "__main__":
    main()
