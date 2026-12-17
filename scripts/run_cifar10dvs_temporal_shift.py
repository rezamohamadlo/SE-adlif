"""Screen a two-bin temporal shift against the matched spatial-only runs."""

import argparse
from copy import deepcopy
import json
import math
import subprocess
import sys

import torch

import runner
from datasets.cifar10dvs import sha256
from extended_seed_study import (
    atomic_json, checkpoint_selection, load_run_checkpoint,
    read_provenance, study_lock, validation_rows, write_provenance,
)
from project_paths import ROOT, local_path, portable_path
from scripts import run_cifar10dvs_spatial_shift as spatial
from scripts.run_cifar10dvs_dropout import fingerprint_files, selected_metrics
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, pilot_protocol, source_identity


VERSION = 'cifar10dvs_temporal_shift_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_temporal_shift.py'
DATA_TARGET = 'datasets.cifar10dvs_temporal_shift.TemporalShiftCIFAR10DVS'
MAX_TEMPORAL_SHIFT = 2


def build_plan(seed):
    reference = spatial.build_plan(seed)
    if spatial.inspect_plan(reference) != 'complete':
        raise ValueError(f'The verified spatial-only run is required for seed {seed}.')
    receipt = reference['directory'] / spatial.RESULT
    control = reference['config']
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        LAUNCHER, 'datasets/cifar10dvs_temporal_shift.py',
        'scripts/run_cifar10dvs_spatial_shift.py', 'datasets/cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'extended_seed_study.py', 'evaluation_protocol.py',
    ))
    deviations = [*control['paper_baseline_deviations'], 'train-only temporal shifts up to two bins with zero fill']
    with pilot_protocol(manifest_sha, version=VERSION, seeds=spatial.SEEDS, source_sha=source_sha):
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': DATA_TARGET,
            'dataset.augmentation_seed': seed,
            'dataset.max_shift': spatial.MAX_SHIFT,
            'dataset.max_temporal_shift': MAX_TEMPORAL_SHIFT,
            'run_test': False,
            'paper_baseline_deviations': deviations,
            'launcher_script': LAUNCHER,
        })
        plan = runner.build_plan(spatial.MODEL, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected.update(logdir=f'{OUTPUT}/{spatial.MODEL}/{DATASET}/seed_{seed}', launcher_logdir=OUTPUT,
                    launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha)
    expected['dataset'].update(_target_=DATA_TARGET, max_temporal_shift=MAX_TEMPORAL_SHIFT)
    config = plan['config']
    if config != expected or config['run_test'] is not False:
        different = sorted(key for key in expected.keys() | config.keys() if expected.get(key) != config.get(key))
        raise ValueError(f'Unexpected differences from the spatial-only run: {different}')
    plan['baseline_validation_accuracy'] = reference['baseline_validation_accuracy']
    plan['spatial_reference'] = dict(path=portable_path(receipt), sha256=sha256(receipt),
                                    validation_accuracy=read_json(receipt)['validation_accuracy'])
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(config["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    return plan


def publish_result(plan):
    directory, config = plan['directory'], plan['config']
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
    best, score = checkpoint_selection(last, directory)
    epoch = load_run_checkpoint(best, config)['epoch']
    accuracy, loss, maximum = selected_metrics(directory, config, epoch)
    if last['epoch'] + 1 != config['n_epochs'] or accuracy != maximum or not math.isclose(accuracy, score, abs_tol=1e-7):
        raise ValueError(f'Checkpoints disagree with the complete validation history: {directory}')
    atomic_json(directory / spatial.RESULT, dict(
        study=VERSION, seed=plan['seed'], max_shift=spatial.MAX_SHIFT, max_temporal_shift=MAX_TEMPORAL_SHIFT,
        manifest_sha256=config['dataset']['manifest_sha256'],
        validation_accuracy=accuracy, validation_ce=loss, selected_epoch=epoch,
        baseline_validation_accuracy=plan['baseline_validation_accuracy'], spatial_reference=plan['spatial_reference'],
        best_checkpoint=portable_path(best), hashes=fingerprint_files(directory, best),
    ))
    print(f'Seed {plan["seed"]}: validation accuracy {accuracy:.2%}. Saved {portable_path(directory / spatial.RESULT)}.')


def train(plan):
    directory, config = plan['directory'], plan['config']
    status = spatial.inspect_plan(plan)
    print(f'{portable_path(directory)} | {status}', flush=True)
    if status == 'complete':
        record = read_json(directory / spatial.RESULT)
        if record['spatial_reference'] != plan['spatial_reference']:
            raise ValueError(f'The spatial-only reference changed: {directory}')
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
    parser.add_argument('--seed', required=True, type=int, choices=spatial.SEEDS)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.seed)
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        if args.check_only:
            status = spatial.inspect_plan(plan)
            control = plan['spatial_reference']['validation_accuracy']
            print(f'{portable_path(plan["directory"])} | {status} | spatial-only reference {control:.2%}')
            print('Binary input, two-pixel spatial shifts and two-bin temporal shifts in training. Test disabled.')
            return
        with study_lock(local_path(OUTPUT)):
            train(plan)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
