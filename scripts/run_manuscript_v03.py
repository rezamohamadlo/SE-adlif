"""Schedule the manuscript v03 main comparisons through the standard runner."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

import runner
from extended_seed_study import study_lock
from project_paths import local_path, portable_path


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "config/studies/manuscript_v03_main_v1.yaml"
DATA_FILES = {
    "SHD": ("SHDWrapper/shd_train.h5", "SHDWrapper/shd_test.h5"),
    "SSC": ("SSCWrapper/ssc_train.h5", "SSCWrapper/ssc_valid.h5", "SSCWrapper/ssc_test.h5"),
    "ECG": ("QTDB/QTDB_train.mat", "QTDB/QTDB_test.mat"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("reference-repair", "additional-seeds"), required=True)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATA_FILES))
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--measure-existing-costs", action="store_true")
    args = parser.parse_args(argv)

    spec = OmegaConf.to_container(OmegaConf.load(SPEC), resolve=True)
    baseline = OmegaConf.load(local_path(spec["inherits"], ROOT, must_exist=True)).paper_baseline
    original_seeds = tuple(baseline.reproduction_policy.training_seeds)
    extra_seeds = tuple(spec["additional_seeds"])
    reference = spec["reference_model"]
    pairs = spec["experimental_pairs"]
    all_models = tuple(dict.fromkeys((reference, *pairs.values(), *pairs)))
    output = local_path(spec["output_root"], ROOT)
    if not output.is_relative_to(ROOT / "results/experiments") or output.name != spec["version"]:
        parser.error("The study output must be its versioned directory under results/experiments")

    if args.phase == "reference-repair":
        allowed = (tuple(spec["reference_repair_datasets"]), (reference,), original_seeds)
    else:
        allowed = (tuple(spec["datasets"]), all_models, extra_seeds)
    datasets, models, seeds = (
        tuple(dict.fromkeys(requested)) if requested else permitted
        for requested, permitted in zip((args.datasets, args.models, args.seeds), allowed)
    )
    for label, selection, permitted in zip(("datasets", "models", "seeds"), (datasets, models, seeds), allowed):
        if not set(selection).issubset(permitted):
            parser.error(f"{args.phase} permits only {label} {', '.join(map(str, permitted))}")

    for dataset in datasets:
        for name in DATA_FILES[dataset]:
            local_path(f"data/{name}", ROOT, must_exist=True)

    # Widen only this process's seed allowlist. The shared runner still
    # resolves configurations, resumes training and evaluates the best checkpoint.
    runner_args = [
        "--models", *models, "--datasets", *datasets, "--seeds", *map(str, seeds),
        "--logdir", portable_path(output, ROOT),
    ]
    if args.measure_existing_costs:
        runner_args.append("--measure-existing-costs")
    saved_seeds = runner.SEEDS
    runner.SEEDS = (*original_seeds, *extra_seeds)
    try:
        if args.dry_run:
            runner.main([*runner_args, "--dry-run"])
        else:
            with study_lock(output):
                runner.main(runner_args)
    finally:
        runner.SEEDS = saved_seeds


if __name__ == "__main__":
    main()
