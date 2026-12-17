"""Screen training-only flip and Cutout on DTH seed 123 with two-pixel shifts."""

import argparse
from copy import deepcopy
import json
import subprocess

import torch

import runner
from datasets.cifar10dvs import sha256
from extended_seed_study import study_lock
from project_paths import local_path, portable_path
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, pilot_protocol, source_identity


VERSION = 'cifar10dvs_flip_cutout_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_flip_cutout.py'
MODEL = shift_models.MODELS['DTH']
SEED = 123
DATASET_CHANGES = dict(
    _target_='datasets.cifar10dvs_flip_cutout.FlipCutoutCIFAR10DVS',
    flip_probability=0.5,
    cutout_probability=0.5,
    cutout_size=6,
)


def build_plan():
    reference, = (plan for plan in shift_models.build_plans(MODEL) if plan['seed'] == SEED)
    if shift_models.inspect_plan(reference) != 'complete':
        raise ValueError(f'The verified two-pixel DTH run is required for seed {SEED}.')
    receipt_path = reference['directory'] / shift_models.spatial.RESULT
    receipt = read_json(receipt_path)
    control = reference['config']
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, 'datasets/cifar10dvs_flip_cutout.py', shift_models.LAUNCHER,
        'scripts/run_cifar10dvs_spatial_shift.py', 'scripts/run_cifar10dvs_dropout.py', 'datasets/cifar10dvs_spatial_shift.py',
    ))
    deviations = [*control['paper_baseline_deviations'], 'train-only horizontal flip and 6x6 Cutout, each with probability 0.5']
    with pilot_protocol(manifest_sha, version=VERSION, seeds=(SEED,), source_sha=source_sha):
        runner.PROTOCOL[DATASET].update({
            **{f'dataset.{key}': value for key, value in DATASET_CHANGES.items()},
            'dataset.augmentation_seed': SEED,
            'dataset.max_shift': shift_models.spatial.MAX_SHIFT,
            'run_test': False,
            'paper_baseline_deviations': deviations,
            'launcher_script': LAUNCHER,
        })
        plan = runner.build_plan(MODEL, seeds=(SEED,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected.update(logdir=f'{OUTPUT}/{MODEL}/{DATASET}/seed_{SEED}', launcher_logdir=OUTPUT,
                    launcher_script=LAUNCHER, evaluation_protocol=VERSION,
                    paper_baseline_deviations=deviations, cifar10dvs_pilot_source_sha256=source_sha)
    expected['dataset'].update(DATASET_CHANGES)
    config = plan['config']
    if config != expected or config['run_test'] is not False or config['init_ckpt_path'] is not None:
        raise ValueError(f'DTH seed {SEED} differs from its matched two-pixel configuration.')
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(config["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    plan['identity'] = dict(
        study=VERSION, model=MODEL, seed=SEED, max_shift=shift_models.spatial.MAX_SHIFT,
        manifest_sha256=manifest_sha, augmentation=DATASET_CHANGES,
        spatial_reference=dict(path=portable_path(receipt_path), sha256=sha256(receipt_path),
                               validation_accuracy=receipt['validation_accuracy']),
    )
    return plan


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
            reference = plan['identity']['spatial_reference']['validation_accuracy']
            print(f'{portable_path(plan["directory"])} | {status} | two-pixel reference {reference:.2%}')
            print('Matched cache and validation-only DTH configuration verified.')
            return
        with study_lock(local_path(OUTPUT)):
            status = shift_models.inspect_plan(plan)
            print(f'{portable_path(plan["directory"])} | {status}', flush=True)
            shift_models.train(plan, status)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
