"""Run one matched, validation-only SE-adLIF spatial-shift experiment."""

import argparse
from copy import deepcopy
import json
import math
import subprocess
import sys

import torch

import runner
from datasets.cifar10dvs import read_manifest
from extended_seed_study import (
    atomic_json, checkpoint_selection, inspect_resume, load_run_checkpoint,
    read_provenance, reject_test_artifacts, study_lock, validation_rows, write_provenance,
)
from project_paths import ROOT, local_path, portable_path
from scripts.run_cifar10dvs_dropout import baseline_records, fingerprint_files, selected_metrics
from scripts.run_cifar10dvs_full import TRANSFER, read_json
from scripts.run_cifar10dvs_pilot import DATASET, pilot_protocol, pilot_settings, source_identity


VERSION = 'cifar10dvs_spatial_shift_v1'
OUTPUT = f'results/experiments/{VERSION}'
SEEDS = (42, 123)
MODEL = 'SE_adLIF'
DATA_TARGET = 'datasets.cifar10dvs_spatial_shift.SpatialShiftCIFAR10DVS'
MAX_SHIFT = 2
RESULT = 'SPATIAL_SHIFT_RESULT.json'


def build_plan(seed):
    transfer = read_json(ROOT / TRANSFER)
    root, settings = pilot_settings()
    _, manifest_sha, _ = read_manifest(root, settings, transfer['data_manifest_sha256'], verify_frames=True)
    control, baseline = baseline_records(manifest_sha)[seed]
    source_sha = source_identity(normalized=True, extra=(
        'scripts/run_cifar10dvs_spatial_shift.py', 'datasets/cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'extended_seed_study.py', 'evaluation_protocol.py',
    ))
    deviations = ['train-only spatial shifts up to two pixels with zero fill', 'test disabled']
    with pilot_protocol(manifest_sha, version=VERSION, seeds=SEEDS, source_sha=source_sha):
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': DATA_TARGET,
            'dataset.augmentation_seed': seed,
            'dataset.max_shift': MAX_SHIFT,
            'run_test': False,
            'paper_baseline_deviations': deviations,
            'launcher_script': 'scripts/run_cifar10dvs_spatial_shift.py',
        })
        plan = runner.build_plan(MODEL, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
    config = plan['config']
    expected = deepcopy(baseline)
    expected.update(logdir=f'{OUTPUT}/{MODEL}/{DATASET}/seed_{seed}', launcher_logdir=OUTPUT,
                    launcher_script='scripts/run_cifar10dvs_spatial_shift.py',
                    evaluation_protocol=VERSION, run_test=False, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha)
    expected['dataset'].update(_target_=DATA_TARGET, augmentation_seed=seed, max_shift=MAX_SHIFT)
    if config != expected or config['dropout'] != 0.15 or config.get('evaluation') or config.get('evaluation_file'):
        different = sorted(key for key in expected.keys() | config.keys() if expected.get(key) != config.get(key))
        raise ValueError(f'Unexpected differences from the frozen baseline: {different}')
    plan['baseline_validation_accuracy'] = control['val_acc']
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(config["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    return plan


def inspect_plan(plan):
    directory = plan['directory']
    reject_test_artifacts(directory)
    if not directory.exists():
        return 'new'
    config_path = directory / 'FULL_RUN_CONFIG.json'
    if config_path.is_file() and read_json(config_path) != plan['config']:
        raise ValueError(f'Resolved configuration changed: {directory}')
    if (directory / RESULT).is_file():
        record = read_json(directory / RESULT)
        best = local_path(record['best_checkpoint'], must_exist=True)
        if (not config_path.is_file() or best.parent != directory / 'ckpt'
                or record['seed'] != plan['seed'] or record['hashes'] != fingerprint_files(directory, best)):
            raise ValueError(f'Spatial-shift result identity changed: {directory}')
        accuracy, _, maximum = selected_metrics(directory, plan['config'], record['selected_epoch'])
        if accuracy != record['validation_accuracy'] or accuracy != maximum:
            raise ValueError(f'Validation record disagrees with saved metrics: {directory}')
        return 'complete'
    if (directory / 'ckpt/last.ckpt').is_file():
        if not config_path.is_file():
            raise ValueError(f'Missing resolved configuration: {directory}')
        inspect_resume(directory, plan['config'], ROOT)
        return 'resume'
    if {path.name for path in directory.iterdir()} - {'FULL_RUN_CONFIG.json', 'LAUNCH_ENVIRONMENTS.json'}:
        raise ValueError(f'Unexpected files in a run without a checkpoint: {directory}')
    return 'new'


def publish_result(plan):
    directory, config = plan['directory'], plan['config']
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
    best, score = checkpoint_selection(last, directory)
    epoch = load_run_checkpoint(best, config)['epoch']
    accuracy, loss, maximum = selected_metrics(directory, config, epoch)
    if last['epoch'] + 1 != config['n_epochs'] or accuracy != maximum or not math.isclose(accuracy, score, abs_tol=1e-7):
        raise ValueError(f'Checkpoints disagree with the complete validation history: {directory}')
    atomic_json(directory / RESULT, dict(
        study=VERSION, seed=plan['seed'], max_shift=MAX_SHIFT, manifest_sha256=config['dataset']['manifest_sha256'],
        validation_accuracy=accuracy, validation_ce=loss, selected_epoch=epoch,
        baseline_validation_accuracy=plan['baseline_validation_accuracy'],
        best_checkpoint=portable_path(best), hashes=fingerprint_files(directory, best),
    ))
    print(f'Seed {plan["seed"]}: validation accuracy {accuracy:.2%}. Saved {portable_path(directory / RESULT)}.')


def train(plan):
    directory, config = plan['directory'], plan['config']
    status = inspect_plan(plan)
    print(f'{portable_path(directory)} | {status}', flush=True)
    if status == 'complete':
        return
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'FULL_RUN_CONFIG.json'
    if not config_path.exists():
        atomic_json(config_path, config)
    if (directory / 'LAUNCH_ENVIRONMENTS.json').exists():
        read_provenance(directory, ROOT)
    overrides = list(plan['overrides'])
    if status == 'resume':
        if len(validation_rows(directory, config)) == config['n_epochs']:
            publish_result(plan)
            return
        overrides.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    write_provenance(directory, ROOT)
    subprocess.run([sys.executable, str(ROOT / 'run.py'), *overrides], cwd=ROOT, check=True)
    publish_result(plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=SEEDS)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.seed)
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        if args.check_only:
            print(f'{portable_path(plan["directory"])} | {inspect_plan(plan)}')
            print(f'Cache verified. Train-only shifts up to {MAX_SHIFT} pixels. Test disabled.')
            return
        with study_lock(local_path(OUTPUT)):
            train(plan)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
