"""Evaluate the five frozen two-pixel checkpoints with ordinary binary test inputs."""

import argparse
import csv
from importlib.metadata import version
import math
from statistics import mean, stdev

from omegaconf import OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.strategies import SingleDeviceStrategy
import torch

from datasets.cifar10dvs import CIFAR10DVSLDM, read_manifest, sha256
from extended_seed_study import atomic_json, checkpoint_selection, load_run_checkpoint, study_lock
from models.pl_module import build_training_model
from project_paths import local_path, portable_path
from scripts import run_cifar10dvs_spatial_shift_five_seed as five
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import METRICS, atomic_text, pilot_settings, source_identity


VERSION = 'cifar10dvs_spatial_shift_test_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/test_cifar10dvs_spatial_shift.py'


def build_evaluation():
    pilot = five.pilot
    plans = [pilot.build_plan(seed) for seed in pilot.SEEDS]
    anchor = plans[0]['config']
    manifest_sha = anchor['dataset']['manifest_sha256']
    controls = five.baseline_records(manifest_sha)
    plans.extend(five.build_additional_plan(seed, anchor, controls) for seed in five.ADDITIONAL)
    root, settings = pilot_settings()
    manifest, _, _ = read_manifest(root, settings, manifest_sha, verify_frames=True)
    test_samples = sum(sample['split'] == 'test' for sample in manifest['samples'])
    if test_samples != 1000:
        raise ValueError('The sealed CIFAR10-DVS test split must have 1,000 recordings.')
    frozen = dict(
        study=VERSION, purpose='exploratory test evaluation on the previously used split',
        selection='best validation accuracy', test_time_augmentation=False,
        test_samples=test_samples, data_manifest_sha256=manifest_sha,
        binary_frames_sha256=manifest['frames_sha256'],
        source_sha256=source_identity(normalized=True, extra=(LAUNCHER, 'module/tau_trainers.py')),
        environment=dict(gpu=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                         matmul_precision='high', packages={name: version(name) for name in
                         ('torch', 'pytorch-lightning', 'torchmetrics', 'omegaconf')}),
        runs=[],
    )
    for plan in plans:
        directory, config, seed = plan['directory'], plan['config'], plan['seed']
        if pilot.inspect_plan(plan) != 'complete':
            raise ValueError(f'Complete validation evidence is required: {directory}')
        result_path = directory / pilot.RESULT
        record = read_json(result_path)
        if (record['study'] != pilot.VERSION or record['max_shift'] != pilot.MAX_SHIFT
                or record['manifest_sha256'] != manifest_sha or config['run_test'] is not False):
            raise ValueError(f'Incompatible augmentation study: {directory}')
        best_path = local_path(record['best_checkpoint'], must_exist=True)
        last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
        best, score = checkpoint_selection(last, directory)
        checkpoint = load_run_checkpoint(best_path, config)
        epoch = record['selected_epoch']
        if (best != best_path or checkpoint['epoch'] != epoch or last['epoch'] + 1 != config['n_epochs']
                or not math.isclose(score, record['validation_accuracy'], abs_tol=1e-7)):
            raise ValueError(f'Selected checkpoint disagrees with the verified training run: {directory}')
        baseline, baseline_config = controls[seed]
        data_config = dict(config['dataset'])
        data_config.pop('augmentation_seed')
        data_config.pop('max_shift')
        data_config['_target_'] = 'datasets.cifar10dvs.CIFAR10DVSLDM'
        if data_config != baseline_config['dataset']:
            raise ValueError(f'Test data settings differ from the matched baseline: {directory}')
        with (directory / METRICS).open(newline='', encoding='utf-8-sig') as file:
            accuracy, = (float(row['train_acc_epoch']) for row in csv.DictReader(file)
                         if row.get('train_acc_epoch') and int(row['epoch']) == epoch)
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError(f'Invalid selected-epoch training accuracy: {directory}')
        frozen['runs'].append(dict(
            seed=seed, selected_epoch=epoch, checkpoint=record['best_checkpoint'],
            checkpoint_sha256=record['hashes']['best_checkpoint'],
            validation_record=portable_path(result_path), validation_record_sha256=sha256(result_path),
            training_accuracy=accuracy, validation_accuracy=record['validation_accuracy'],
            baseline_test_accuracy=baseline['metrics']['test_acc'],
            baseline_checkpoint_sha256=baseline['checkpoint_sha256'],
            test_dataset=data_config,
        ))
    return frozen, {plan['seed']: plan['config'] for plan in plans}


def checked_metrics(metrics):
    accuracy, loss = float(metrics['test_acc']), float(metrics['test_loss'])
    if not math.isfinite(accuracy) or not 0 <= accuracy <= 1 or not math.isfinite(loss) or loss < 0:
        raise ValueError('Test accuracy or cross-entropy is invalid.')
    return dict(test_acc=accuracy, test_loss=loss)


def score_checkpoint(entry, config, expected_count):
    path = local_path(entry['checkpoint'], must_exist=True)
    if sha256(path) != entry['checkpoint_sha256']:
        raise ValueError(f'Frozen checkpoint changed: {path}')
    stored = load_run_checkpoint(path, config)
    pl.seed_everything(entry['seed'], workers=True)
    torch.set_float32_matmul_precision('high')
    model = build_training_model(OmegaConf.create(config))
    model.load_state_dict(stored['state_dict'], strict=True)
    dataset = {key: value for key, value in entry['test_dataset'].items() if key != '_target_'}
    data = CIFAR10DVSLDM(**dataset)
    trainer = pl.Trainer(accelerator='gpu', strategy=SingleDeviceStrategy(device=config['device']),
                         logger=False, enable_checkpointing=False, enable_model_summary=False)
    metrics = checked_metrics(trainer.test(model, datamodule=data, verbose=False)[0])
    if len(data.data['test']) != expected_count:
        raise ValueError(f'Unexpected number of test recordings: seed {entry["seed"]}')
    return metrics


def save_report(output, records):
    lines = [
        '# CIFAR10-DVS two-pixel augmentation test results', '',
        'Ordinary inference on the fixed 1,000-record test split using five validation-selected checkpoints. '
        'This split was previously used for the baseline, so the results are exploratory.',
        'Training accuracy is for shifted inputs. Training and validation accuracies come from the selected epoch.', '',
        '| Seed | Train accuracy | Validation accuracy | Test accuracy | Baseline test | Test gain (pp) | Validation–test gap (pp) |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for record in records:
        row, metrics = record['frozen_run'], record['metrics']
        test = metrics['test_acc']
        gain = 100 * (test - row['baseline_test_accuracy'])
        gap = 100 * (row['validation_accuracy'] - test)
        lines.append(f'| {row["seed"]} | {row["training_accuracy"]:.2%} | {row["validation_accuracy"]:.2%} | '
                     f'{test:.2%} | {row["baseline_test_accuracy"]:.2%} | {gain:+.2f} | {gap:+.2f} |')
    accuracy = [100 * record['metrics']['test_acc'] for record in records]
    baseline = [100 * record['frozen_run']['baseline_test_accuracy'] for record in records]
    differences = [value - control for value, control in zip(accuracy, baseline, strict=True)]
    summary = dict(study=VERSION, status='complete', runs=records,
                   baseline_test_mean=mean(baseline), test_accuracy_mean=mean(accuracy),
                   test_accuracy_sample_sd=stdev(accuracy), paired_test_gain_mean_pp=mean(differences),
                   paired_test_gain_sample_sd_pp=stdev(differences))
    lines += ['', f'Mean test accuracy: {summary["test_accuracy_mean"]:.2f}% '
              f'(sample SD {summary["test_accuracy_sample_sd"]:.2f} pp).',
              f'Mean paired test gain: {summary["paired_test_gain_mean_pp"]:+.2f} pp '
              f'(sample SD {summary["paired_test_gain_sample_sd_pp"]:.2f} pp).']
    atomic_json(output / 'SUMMARY.json', summary)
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
                print(f'Seed {entry["seed"]}: verified selected epoch {entry["selected_epoch"]}; {entry["checkpoint"]}')
            print('Data and all five selected checkpoints verified. No test inference performed.')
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
                result = output / f'seed_{seed}' / 'TEST_RESULTS.json'
                if result.exists():
                    record = read_json(result)
                    if record['plan_sha256'] != plan_sha or record['frozen_run'] != entry:
                        raise ValueError(f'Existing test record differs from the frozen plan: {result}')
                    checked_metrics(record['metrics'])
                else:
                    metrics = score_checkpoint(entry, configs[seed], frozen['test_samples'])
                    record = dict(plan_sha256=plan_sha, frozen_run=entry, metrics=metrics)
                    result.parent.mkdir(parents=True, exist_ok=True)
                    atomic_json(result, record)
                records.append(record)
                print(f'Seed {seed}: test accuracy {record["metrics"]["test_acc"]:.2%}.', flush=True)
            save_report(output, records)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
