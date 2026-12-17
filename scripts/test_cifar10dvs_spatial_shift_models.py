"""Score the four validation-selected MT and DTH checkpoints on CIFAR10-DVS."""

import argparse
import csv
from importlib.metadata import version
import math
from statistics import mean, stdev

import torch

from datasets.cifar10dvs import read_manifest, sha256
from extended_seed_study import atomic_json, checkpoint_selection, load_run_checkpoint, study_lock
from project_paths import local_path, portable_path
from scripts import run_cifar10dvs_spatial_shift_models as study
from scripts import test_cifar10dvs_spatial_shift as reference_test
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import METRICS, atomic_text, pilot_settings, source_identity


VERSION = 'cifar10dvs_spatial_shift_models_test_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/test_cifar10dvs_spatial_shift_models.py'


def build_evaluation():
    reference = read_json(local_path(f'{reference_test.OUTPUT}/EVALUATION_PLAN.json', must_exist=True))
    data_root, settings = pilot_settings()
    manifest, manifest_sha, _ = read_manifest(
        data_root, settings, reference['data_manifest_sha256'], verify_frames=True,
    )
    test_samples = sum(sample['split'] == 'test' for sample in manifest['samples'])
    if test_samples != 1000 or manifest['frames_sha256'] != reference['binary_frames_sha256']:
        raise ValueError('The test inputs differ from the sealed CIFAR10-DVS reference split.')
    frozen = dict(
        study=VERSION, purpose='exploratory test evaluation on the previously used split',
        selection='best validation accuracy', test_time_augmentation=False, test_samples=test_samples,
        data_manifest_sha256=manifest_sha, binary_frames_sha256=manifest['frames_sha256'],
        source_sha256=source_identity(normalized=True, extra=(
            LAUNCHER, reference_test.LAUNCHER, study.LAUNCHER, 'module/tau_trainers.py',
        )),
        environment=dict(gpu=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                         matmul_precision='high', packages={name: version(name) for name in
                         ('torch', 'pytorch-lightning', 'torchmetrics', 'omegaconf')}),
        runs=[],
    )
    configs = {}
    for model in study.MODELS.values():
        for plan in study.build_plans(model):
            directory, config, seed = plan['directory'], plan['config'], plan['seed']
            if study.inspect_plan(plan) != 'complete':
                raise ValueError(f'Complete validation evidence is required: {directory}')
            receipt_path = directory / study.spatial.RESULT
            receipt = read_json(receipt_path)
            best_path = local_path(receipt['best_checkpoint'], must_exist=True)
            last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
            best, score = checkpoint_selection(last, directory)
            epoch = receipt['selected_epoch']
            if (best != best_path or load_run_checkpoint(best_path, config)['epoch'] != epoch
                    or last['epoch'] + 1 != config['n_epochs']
                    or not math.isclose(score, receipt['validation_accuracy'], abs_tol=1e-7)):
                raise ValueError(f'Selected checkpoint disagrees with the verified training run: {directory}')

            control_path = local_path(receipt['unaugmented_reference']['path'], must_exist=True)
            if sha256(control_path) != receipt['unaugmented_reference']['sha256']:
                raise ValueError(f'Unaugmented baseline receipt changed: {control_path}')
            control = read_json(control_path)
            test_config = dict(config['dataset'])
            test_config.pop('augmentation_seed')
            test_config.pop('max_shift')
            test_config['_target_'] = 'datasets.cifar10dvs.CIFAR10DVSLDM'
            control_config = read_json(control_path.parent / 'FULL_RUN_CONFIG.json')
            if test_config != control_config['dataset'] or test_config != reference['runs'][0]['test_dataset']:
                raise ValueError(f'Test data settings differ from the matched baseline: {directory}')
            with (directory / METRICS).open(newline='', encoding='utf-8-sig') as file:
                train_accuracy, = (float(row['train_acc_epoch']) for row in csv.DictReader(file)
                                   if row.get('train_acc_epoch') and int(row['epoch']) == epoch)
            if not math.isfinite(train_accuracy) or not 0 <= train_accuracy <= 1:
                raise ValueError(f'Invalid selected-epoch training accuracy: {directory}')
            frozen['runs'].append(dict(
                model=model, seed=seed, selected_epoch=epoch, checkpoint=receipt['best_checkpoint'],
                checkpoint_sha256=receipt['hashes']['best_checkpoint'],
                validation_record=portable_path(receipt_path), validation_record_sha256=sha256(receipt_path),
                training_accuracy=train_accuracy, validation_accuracy=receipt['validation_accuracy'],
                baseline_test_result=portable_path(control_path),
                baseline_test_result_sha256=receipt['unaugmented_reference']['sha256'],
                baseline_test_accuracy=control['metrics']['test_acc'], test_dataset=test_config,
            ))
            configs[model, seed] = config
    return frozen, configs


def save_report(output, records):
    labels = {model: label for label, model in study.MODELS.items()}
    lines = [
        '# CIFAR10-DVS MT and DTH test accuracy with two-pixel training augmentation', '',
        'Each checkpoint was selected by validation accuracy. Training accuracy is measured on shifted inputs. '
        'Test scores use ordinary inference on the 1,000 previously evaluated recordings and are exploratory.', '',
        '| Model | Seed | Selected epoch | Train | Validation | Test | Unaugmented test | Test gain (pp) | Validation minus test (pp) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for record in records:
        row, metrics = record['frozen_run'], record['metrics']
        test = metrics['test_acc']
        delta = 100 * (test - row['baseline_test_accuracy'])
        gap = 100 * (row['validation_accuracy'] - test)
        lines.append(
            f'| {labels[row["model"]]} | {row["seed"]} | {row["selected_epoch"] + 1} | '
            f'{row["training_accuracy"]:.2%} | {row["validation_accuracy"]:.2%} | {test:.2%} | '
            f'{row["baseline_test_accuracy"]:.2%} | {delta:+.2f} | {gap:+.2f} |'
        )
    lines += ['', '| Model | Seeds | Mean test accuracy (sample SD) | Mean paired test gain (sample SD) |',
              '|---|---:|---:|---:|']
    summaries = {}
    for model, label in labels.items():
        matched = [record for record in records if record['frozen_run']['model'] == model]
        accuracies = [100 * record['metrics']['test_acc'] for record in matched]
        gains = [100 * (record['metrics']['test_acc'] - record['frozen_run']['baseline_test_accuracy'])
                 for record in matched]
        summaries[model] = dict(n_seeds=len(matched), test_accuracy_mean_pct=mean(accuracies),
                                test_accuracy_sample_sd_pp=stdev(accuracies),
                                paired_test_gain_mean_pp=mean(gains), paired_test_gain_sample_sd_pp=stdev(gains))
        lines.append(f'| {label} | {len(matched)} | {mean(accuracies):.2f}% ({stdev(accuracies):.2f} pp) | '
                     f'{mean(gains):+.2f} pp ({stdev(gains):.2f} pp) |')
    atomic_json(output / 'SUMMARY.json', dict(study=VERSION, status='complete', runs=records, models=summaries))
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
                print(f'{entry["model"]} seed {entry["seed"]} | verified selected epoch {entry["selected_epoch"] + 1}')
            print(f'Four checkpoints verified for {frozen["test_samples"]:,} test recordings.')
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
                model, seed = entry['model'], entry['seed']
                result = output / model / 'CIFAR10DVS' / f'seed_{seed}' / 'TEST_RESULTS.json'
                if result.exists():
                    record = read_json(result)
                    if record['plan_sha256'] != plan_sha or record['frozen_run'] != entry:
                        raise ValueError(f'Existing test record differs from the frozen plan: {result}')
                    reference_test.checked_metrics(record['metrics'])
                else:
                    metrics = reference_test.score_checkpoint(entry, configs[model, seed], frozen['test_samples'])
                    record = dict(plan_sha256=plan_sha, frozen_run=entry, metrics=metrics)
                    result.parent.mkdir(parents=True, exist_ok=True)
                    atomic_json(result, record)
                records.append(record)
                print(f'{model} seed {seed}: test accuracy {record["metrics"]["test_acc"]:.2%}.', flush=True)
            save_report(output, records)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
