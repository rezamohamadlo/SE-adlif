"""Run the frozen CIFAR10-DVS five-seed extension across three PCs."""

import argparse
from contextlib import contextmanager
from statistics import mean, stdev
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import seven_model_pilot as pilot

VERSION = 'cifar10dvs_convnext_seven_full_v1'
OUTPUT = f'results/experiments/{VERSION}'
SEEDS = (41011, 42013, 43019, 44021, 45007)
A, B = pilot.MODEL_GROUPS.values()
REUSE = {(A[0], SEEDS[0]): 1, (B[0], SEEDS[0]): 2}
PARENTS = dict(zip(pilot.MODELS[1:], (A[0], A[1], A[0], B[0], B[0], B[0])))
PILOT = pilot.parent
ENGINE = pilot.ENGINE
INITIAL_WEIGHTS = 'ImageNet-1K ConvNeXt-Tiny with fresh recurrent readout'


def jobs(models, seeds):
    return tuple((model, seed) for seed in seeds for model in models)


ASSIGNMENTS = {
    1: jobs(A[1:], SEEDS[:1]) + jobs(A, SEEDS[1:4]),
    2: jobs(B[1:], SEEDS[:1]) + jobs(B, SEEDS[1:3]),
    3: jobs(A, SEEDS[-1:]) + jobs(B, SEEDS[3:]),
}


def study_config():
    expected = set(jobs(pilot.MODELS, SEEDS))
    schedule = [job for group in ASSIGNMENTS.values() for job in group] + list(REUSE)
    if len(schedule) != len(expected) or set(schedule) != expected or pilot.SEED != SEEDS[0]:
        raise ValueError('The study schedule must cover all 35 model/seed pairs once')
    recipes, layers = pilot.study_config()
    original = pilot.fingerprint(recipes, layers)
    script = local_path('scripts/cifar10dvs_dth_arch_search/seven_model_full.py')
    source = ENGINE.digest([VERSION, original, SEEDS, script.read_text(encoding='utf-8')])
    return recipes, layers, original, source


def run_folder(model, seed):
    root = pilot.OUTPUT if (model, seed) in REUSE else OUTPUT
    return local_path(root) / model / 'CIFAR10DVS' / f'seed_{seed}'


def receipt_for(model, seed, study):
    recipes, layers, original, source = study
    folder = run_folder(model, seed)
    path = folder / 'RESULT.json'
    if not path.is_file():
        return None
    result = ENGINE.read_json(path)
    reused = (model, seed) in REUSE
    cfg = dict(study=pilot.VERSION if reused else VERSION, trial=model, seed=seed, recipe=recipes[model], model=model,
               cache_sha256=pilot.CACHE_SHA, manifest_sha256=PILOT.MANIFEST, split_seed=42,
               source_sha256=original if reused else source, paper_baseline=layers[model]['baseline'],
               dth=[layers[model][key] for key in ('l1', 'l2')], dtype='bfloat16_autocast_float32_dth',
               initial_weights=INITIAL_WEIGHTS, test_evaluated=False)
    checkpoint = local_path(result['best_checkpoint'], must_exist=True)
    accuracy = result['validation_accuracy']
    if (result['status'] != 'complete' or result['config'] != cfg or ENGINE.read_json(folder / 'FULL_RUN_CONFIG.json') != cfg
            or result['completed_epochs'] != recipes[model]['epochs'] or not 1 <= result['selected_epoch'] <= result['completed_epochs']
            or not 0 <= accuracy <= 1 or abs(result['validation_correct'] / 1800 - accuracy) > 1e-10
            or checkpoint.parent != folder / 'ckpt' or ENGINE.sha256(checkpoint) != result['best_checkpoint_sha256']
            or ENGINE.sha256(folder / 'metrics.csv') != result['metrics_sha256']):
        raise ValueError(f'Unexpected validation history or checkpoint for {model} seed {seed}')
    return dict(model=model, seed=seed, reused_pilot=reused, result=portable_path(path),
                result_sha256=ENGINE.sha256(path), checkpoint=portable_path(checkpoint),
                checkpoint_sha256=result['best_checkpoint_sha256'], selected_epoch=result['selected_epoch'],
                train=result['clean_train_accuracy'], validation=accuracy, validation_ce=result['validation_ce'])


def collect_runs(study):
    return [receipt_for(model, seed, study) or dict(model=model, seed=seed) for model, seed in jobs(pilot.MODELS, SEEDS)]


@contextmanager
def execution(source, recipes):
    freeze, utc = ENGINE.freeze, ENGINE.utc
    no_deadline = object()

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = INITIAL_WEIGHTS
        return freeze(path, payload)

    torch.set_float32_matmul_precision('high')
    with patch.multiple(PILOT, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=recipes,
                        SpikingVgg=pilot.build_model, run_epoch=pilot.build_epoch(PILOT.run_epoch),
                        CUTOFF=no_deadline, check_time=lambda: None), \
         patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source, freeze=freeze_config,
                        utc=lambda timestamp=None: None if timestamp is no_deadline else utc(timestamp)):
        yield


def summarize(root, study):
    from . import seven_model_test as testing

    rows = collect_runs(study)
    testing.attach_results(root, rows)
    atomic_json(root / 'SUMMARY.json', dict(study=VERSION, seeds=SEEDS, split_seed=42, rows=rows))
    lines = ['# CIFAR10-DVS ConvNeXt five-seed comparison', '',
             'Accuracies are means and sample SDs over the five matched training seeds.', '',
             '| Model | Training accuracy | Validation accuracy | Test accuracy |', '|---|---:|---:|---:|']

    def score(subset, field):
        values = [row[field] for row in subset if field in row]
        if len(values) != len(SEEDS):
            return f'Pending ({len(values)}/{len(SEEDS)})'
        return f'{mean(values):.2%} ± {stdev(values):.2%}'

    for model in pilot.MODELS:
        subset = [row for row in rows if row['model'] == model]
        lines.append(f'| {model} | {score(subset, "train")} | {score(subset, "validation")} | {score(subset, "test")} |')
    lines += ['', 'Paired accuracy differences in percentage points use each mechanism’s parent.', '',
              '| Model | Parent | Validation Δ (pp) | Test Δ (pp) |', '|---|---|---:|---:|']
    by_job = {(row['model'], row['seed']): row for row in rows}

    def delta(model, parent_model, field):
        pairs = [(by_job[model, seed], by_job[parent_model, seed]) for seed in SEEDS]
        values = [100 * (left[field] - right[field]) for left, right in pairs if field in left and field in right]
        if len(values) != len(SEEDS):
            return f'Pending ({len(values)}/{len(SEEDS)})'
        return f'{mean(values):+.2f} ± {stdev(values):.2f}'

    for model, parent_model in PARENTS.items():
        lines.append(f'| {model} | {parent_model} | {delta(model, parent_model, "validation")} | {delta(model, parent_model, "test")} |')
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')
    print(f'{sum("validation" in row for row in rows)}/35 training receipts and {sum("test" in row for row in rows)}/35 test receipts verified')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pc', type=int, choices=ASSIGNMENTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--summarize', action='store_true')
    mode.add_argument('--evaluate-test', action='store_true')
    args = parser.parse_args(argv)
    if args.pc and (args.summarize or args.evaluate_test) or not any(vars(args).values()):
        parser.error('Select --pc [--check-only], --summarize, --evaluate-test or --check-only')
    study = study_config()
    recipes, layers, _, source = study
    root = local_path(OUTPUT)
    if args.summarize:
        with study_lock(root):
            summarize(root, study)
        return
    if args.evaluate_test:
        from . import seven_model_test as testing

        with study_lock(root):
            testing.evaluate(root, collect_runs(study), study)
            summarize(root, study)
        return
    pilot.verify_inputs()
    if not torch.cuda.is_available():
        raise ValueError('The study requires CUDA')
    pending = tuple(job for queue in ASSIGNMENTS.values() for job in queue) if not args.pc else ASSIGNMENTS[args.pc]
    imported = [job for job, pc in REUSE.items() if not args.pc or pc == args.pc]
    if args.check_only:
        for model in dict.fromkeys(model for model, _ in pending):
            pilot.build_model(recipes[model], layers[model])
        for model, seed in pending + tuple(imported):
            receipt = receipt_for(model, seed, study)
            status = 'verified' if receipt else ('waiting for pilot' if (model, seed) in REUSE else 'ready')
            print(f'{model} | seed {seed} | {status}')
        print(f'{len(pending)} assigned training jobs | {torch.cuda.get_device_name()}')
        return
    with study_lock(local_path(pilot.OUTPUT)), study_lock(root), execution(source, recipes), \
         ENGINE.attempt(root, phase='five_seed_queue', pc=args.pc, jobs=pending):
        for model, seed in imported:
            if not receipt_for(model, seed, study):
                raise ValueError(f'Wait for the {model} pilot to complete before starting this queue')
        data, cache = PILOT.datasets()
        if cache != pilot.CACHE_SHA:
            raise ValueError('Verified event-count cache changed')
        for model, seed in pending:
            result = PILOT.train(model, seed, data, cache, layers[model], source)
            print(f'{model}/{seed} | validation {result["validation_accuracy"]:.2%}', flush=True)
    with study_lock(root):
        summarize(root, study)


if __name__ == '__main__':
    main()
