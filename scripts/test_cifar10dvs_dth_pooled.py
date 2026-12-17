"""Score the two validation-selected pooled DTH checkpoints on CIFAR10-DVS."""

import argparse
import csv
from importlib.metadata import version
import math
from statistics import mean, stdev
from unittest.mock import patch

import torch

from datasets.cifar10dvs import read_manifest, sha256
from extended_seed_study import atomic_json, load_run_checkpoint, study_lock
from project_paths import local_path, portable_path
from scripts import run_cifar10dvs_dth_pooled_confirmation as confirmation
from scripts import run_cifar10dvs_dth_screen as screen
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts import test_cifar10dvs_spatial_shift as ordinary_test
from scripts import test_cifar10dvs_spatial_shift_models as baseline_test
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, atomic_text, pilot_settings, source_identity


VERSION = 'cifar10dvs_dth_pooled_test_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/test_cifar10dvs_dth_pooled.py'


def build_evaluation():
    baseline_root = local_path(baseline_test.OUTPUT)
    baseline_plan_path = baseline_root / 'EVALUATION_PLAN.json'
    baseline = read_json(baseline_plan_path)
    baseline_plan_sha = sha256(baseline_plan_path)
    data_root, settings = pilot_settings()
    manifest, manifest_sha, _ = read_manifest(
        data_root, settings, baseline['data_manifest_sha256'], verify_frames=True,
    )
    test_samples = sum(sample['split'] == 'test' for sample in manifest['samples'])
    if test_samples != 1000 or manifest['frames_sha256'] != baseline['binary_frames_sha256']:
        raise ValueError('The test inputs differ from the sealed CIFAR10-DVS reference split.')
    frozen = dict(
        study=VERSION, purpose='exploratory test evaluation on the previously used split',
        selection='best validation accuracy', test_time_augmentation=False, test_samples=test_samples,
        data_manifest_sha256=manifest_sha, binary_frames_sha256=manifest['frames_sha256'],
        source_sha256=source_identity(normalized=True, extra=(LAUNCHER, ordinary_test.LAUNCHER,
                          baseline_test.LAUNCHER, screen.LAUNCHER, confirmation.LAUNCHER, 'module/tau_trainers.py')),
        environment=dict(gpu=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                         matmul_precision='high', packages={name: version(name) for name in
                         ('torch', 'pytorch-lightning', 'torchmetrics', 'omegaconf')}),
        runs=[],
    )
    seed_123, = screen.build_plans((confirmation.VARIANT,))
    configs = {}
    for plan in (confirmation.build_plan(), seed_123):
        directory, config, seed = plan['directory'], plan['config'], plan['seed']
        if shift_models.inspect_plan(plan) != 'complete':
            raise ValueError(f'Complete validation evidence is required: {directory}')
        result_path = directory / shift_models.spatial.RESULT
        receipt = read_json(result_path)
        epoch = receipt['selected_epoch']
        last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
        best = load_run_checkpoint(receipt['best_checkpoint'], config)
        if (last['epoch'] + 1 != config['n_epochs'] or best['epoch'] != epoch
                or config['cifar10dvs_stem'] != 'pooled' or config['run_test'] is not False):
            raise ValueError(f'Incompatible pooled checkpoint: {directory}')

        control, = (run for run in baseline['runs'] if run['model'] == screen.MODEL and run['seed'] == seed)
        path = baseline_root / screen.MODEL / DATASET / f'seed_{seed}' / 'TEST_RESULTS.json'
        control_result = read_json(path)
        if control_result['plan_sha256'] != baseline_plan_sha or control_result['frozen_run'] != control:
            raise ValueError(f'Unmatched two-pixel DTH test record: {path}')
        baseline_acc = ordinary_test.checked_metrics(control_result['metrics'])['test_acc']
        test_config = dict(config['dataset'])
        test_config.pop('augmentation_seed')
        test_config.pop('max_shift')
        test_config['_target_'] = 'datasets.cifar10dvs.CIFAR10DVSLDM'
        if test_config != control['test_dataset']:
            raise ValueError(f'Test data settings differ from the matched baseline: {directory}')
        with (directory / METRICS).open(newline='', encoding='utf-8-sig') as file:
            train_accuracy, = (float(row['train_acc_epoch']) for row in csv.DictReader(file)
                               if row.get('train_acc_epoch') and int(row['epoch']) == epoch)
        if not math.isfinite(train_accuracy) or not 0 <= train_accuracy <= 1:
            raise ValueError(f'Invalid selected-epoch training accuracy: {directory}')
        frozen['runs'].append(dict(
            seed=seed, selected_epoch=epoch, checkpoint=receipt['best_checkpoint'],
            checkpoint_sha256=receipt['hashes']['best_checkpoint'],
            validation_record=portable_path(result_path), validation_record_sha256=sha256(result_path),
            training_accuracy=train_accuracy, validation_accuracy=receipt['validation_accuracy'],
            baseline_test_accuracy=baseline_acc, baseline_test_record=portable_path(path),
            baseline_test_record_sha256=sha256(path), test_dataset=test_config,
        ))
        configs[seed] = config
    return frozen, configs


def write_report(output, records):
    lines = [
        '# CIFAR10-DVS pooled DTH test accuracy', '',
        'Each checkpoint was selected by validation accuracy. Training accuracy is measured on shifted inputs. '
        'Ordinary inference on the 1,000 previously evaluated test recordings is exploratory.', '',
        '| Seed | Selected epoch | Train | Validation | Test | Two-pixel DTH test | Test gain (pp) |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for record in records:
        row, metrics = record['frozen_run'], record['metrics']
        test, baseline = metrics['test_acc'], row['baseline_test_accuracy']
        lines.append(f'| {row["seed"]} | {row["selected_epoch"] + 1} | {row["training_accuracy"]:.2%} | '
                     f'{row["validation_accuracy"]:.2%} | {test:.2%} | {baseline:.2%} | {100 * (test - baseline):+.2f} |')
    accuracies = [100 * record['metrics']['test_acc'] for record in records]
    mean_accuracy, sample_sd = mean(accuracies), stdev(accuracies)
    lines += ['', f'Mean test accuracy across {len(records)} seeds: {mean_accuracy:.2f}% (sample SD {sample_sd:.2f} pp).']
    atomic_json(output / 'SUMMARY.json', dict(study=VERSION, status='complete', runs=records,
                test_accuracy_mean_pct=mean_accuracy, test_accuracy_sample_sd_pp=sample_sd))
    atomic_text(output / 'SUMMARY.md', '\n'.join(lines) + '\n')
    print(f'Saved {portable_path(output / "SUMMARY.md")}.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        frozen, configs = build_evaluation()
        output = local_path(OUTPUT)
        plan = output / 'EVALUATION_PLAN.json'
        if args.check_only:
            if plan.exists() and read_json(plan) != frozen:
                raise ValueError('The existing frozen evaluation plan differs.')
            for entry in frozen['runs']:
                print(f'Seed {entry["seed"]} | verified selected epoch {entry["selected_epoch"] + 1}')
            print(f'Two pooled checkpoints verified for {frozen["test_samples"]:,} test recordings.')
            return
        with study_lock(output):
            if plan.exists():
                if read_json(plan) != frozen:
                    raise ValueError('The existing frozen evaluation plan differs.')
            else:
                atomic_json(plan, frozen)
            plan_sha = sha256(plan)
            records = []
            for entry in frozen['runs']:
                seed = entry['seed']
                path = output / f'seed_{seed}' / 'TEST_RESULTS.json'
                if path.exists():
                    record = read_json(path)
                    if record['plan_sha256'] != plan_sha or record['frozen_run'] != entry:
                        raise ValueError(f'Existing test result differs from the frozen plan: {path}')
                    ordinary_test.checked_metrics(record['metrics'])
                else:
                    with patch.object(ordinary_test, 'build_training_model', screen.DTHWithSpatialStem):
                        metrics = ordinary_test.score_checkpoint(entry, configs[seed], frozen['test_samples'])
                    record = dict(plan_sha256=plan_sha, frozen_run=entry, metrics=metrics)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_json(path, record)
                records.append(record)
                print(f'Seed {seed}: test accuracy {record["metrics"]["test_acc"]:.2%}.', flush=True)
            write_report(output, records)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
