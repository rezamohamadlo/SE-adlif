"""Repeat the pooled DTH screen winner on CIFAR10-DVS seed 42."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch

import run as training
import runner
from datasets.cifar10dvs import sha256
from extended_seed_study import atomic_json, study_lock, validation_rows, write_provenance
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import run_cifar10dvs_dth_screen as screen
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, pilot_protocol, source_identity


VERSION = 'cifar10dvs_dth_pooled_confirmation_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_dth_pooled_confirmation.py'
MODEL = screen.MODEL
VARIANT = 'pooled'
SEED = 42
DESTINATION = f'{OUTPUT}/{MODEL}/{DATASET}/seed_{SEED}'


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    directory = local_path(DESTINATION)
    if local_path(resolved['logdir']) != directory or Path.cwd().resolve() != directory:
        raise ValueError('The worker can only write to its assigned confirmation directory.')
    frozen = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if (resolved != frozen or resolved['evaluation_protocol'] != VERSION or resolved['run_test'] is not False
            or resolved['init_ckpt_path'] is not None or resolved.get('evaluation') or resolved.get('evaluation_file')
            or resolved['random_seed'] != SEED or resolved['cifar10dvs_stem'] != VARIANT):
        raise ValueError('The worker configuration differs from the frozen validation-only plan.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume must use this run’s last checkpoint.')
    with patch.object(training, 'MLPSNN', screen.DTHWithSpatialStem):
        training.main(cfg)


def build_plan():
    pooled, = screen.build_plans((VARIANT,))
    pooled_result = screen.read_completion(pooled)
    baseline, = (plan for plan in shift_models.build_plans(MODEL) if plan['seed'] == SEED)
    if shift_models.inspect_plan(baseline) != 'complete':
        raise ValueError(f'The verified two-pixel DTH run is required for seed {SEED}.')
    receipt_path = baseline['directory'] / shift_models.spatial.RESULT
    receipt = read_json(receipt_path)
    control = baseline['config']
    manifest_sha = control['dataset']['manifest_sha256']
    deviations = pooled['config']['paper_baseline_deviations']
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, screen.LAUNCHER, shift_models.LAUNCHER,
        'scripts/run_cifar10dvs_spatial_shift.py', 'scripts/run_cifar10dvs_dropout.py',
        'datasets/cifar10dvs_spatial_shift.py',
    ))
    with pilot_protocol(manifest_sha, version=VERSION, seeds=(SEED,), source_sha=source_sha):
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': shift_models.spatial.DATA_TARGET,
            'dataset.augmentation_seed': SEED,
            'dataset.max_shift': shift_models.spatial.MAX_SHIFT,
            'run_test': False,
            'paper_baseline_deviations': deviations,
            'launcher_script': LAUNCHER,
            'cifar10dvs_screen_variant': VARIANT,
            'cifar10dvs_stem': VARIANT,
        })
        plan = runner.build_plan(MODEL, seeds=(SEED,), datasets=(DATASET,), inspect_existing=False)[0]
    run_metadata = dict(logdir=DESTINATION, launcher_logdir=OUTPUT, launcher_script=LAUNCHER,
                        evaluation_protocol=VERSION, cifar10dvs_pilot_source_sha256=source_sha)
    expected = deepcopy(pooled['config'])
    expected.update(**run_metadata, random_seed=SEED)
    expected['dataset']['augmentation_seed'] = SEED
    matched = dict(control, **run_metadata, paper_baseline_deviations=deviations,
                   cifar10dvs_stem=VARIANT, cifar10dvs_screen_variant=VARIANT)
    if plan['config'] != expected or plan['config'] != matched or expected['init_ckpt_path'] is not None:
        raise ValueError('The confirmation differs from the screened configuration or matched seed-42 baseline.')
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(DESTINATION)}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    plan['identity'] = dict(
        study=VERSION, variant=VARIANT, model=MODEL, seed=SEED, max_shift=shift_models.spatial.MAX_SHIFT,
        completed_epochs=expected['n_epochs'], manifest_sha256=manifest_sha,
        spatial_reference=dict(path=portable_path(receipt_path), sha256=sha256(receipt_path),
                               validation_accuracy=receipt['validation_accuracy']),
        pooled_screen_reference=dict(path=pooled_result['receipt'], sha256=pooled_result['receipt_sha256'],
                                     seed=pooled_result['seed'], validation_accuracy=pooled_result['validation_accuracy']),
    )
    return plan


def train(plan, status):
    if status == 'complete':
        return
    directory, config = plan['directory'], plan['config']
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'FULL_RUN_CONFIG.json'
    if not config_path.exists():
        atomic_json(config_path, config)
    overrides = list(plan['overrides'])
    if status == 'resume':
        if len(validation_rows(directory, config)) == config['n_epochs']:
            shift_models.publish_result(plan)
            return
        overrides.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    write_provenance(directory, ROOT)
    subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_dth_pooled_confirmation', '--worker', *overrides],
                   cwd=ROOT, check=True)
    shift_models.publish_result(plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        plan = build_plan()
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        if args.check_only:
            status = shift_models.inspect_plan(plan)
            baseline = plan['identity']['spatial_reference']['validation_accuracy']
            pooled = plan['identity']['pooled_screen_reference']['validation_accuracy']
            print(f'{DESTINATION} | {status} | seed-42 baseline {baseline:.2%} | seed-123 pooled {pooled:.2%}')
            print('Matched validation configuration and data cache verified.')
            return
        with study_lock(local_path(OUTPUT)):
            status = shift_models.inspect_plan(plan)
            print(f'{DESTINATION} | {status}', flush=True)
            train(plan, status)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        run_worker()
    else:
        main()
