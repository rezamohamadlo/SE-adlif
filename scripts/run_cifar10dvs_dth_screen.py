"""Screen six DTH configurations on one seed using three sequential queues."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch
from torch import nn

import run as training
import runner
from datasets.cifar10dvs import sha256
from extended_seed_study import atomic_json, read_provenance, study_lock, validation_rows, write_provenance
from models.ours.label_smoothing import OBJECTIVE as LABEL_SMOOTHING_OBJECTIVE
from models.pl_module import MLPSNN
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, atomic_text, pilot_protocol, source_identity


VERSION = 'cifar10dvs_dth_screen_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_dth_screen.py'
MODEL = shift_models.MODELS['DTH']
SEED = 123
TARGET = 0.60
STEMS = {
    'single': 'one 3x3 convolution, stride 2, 8 output channels',
    'stacked': 'two 3x3 convolutions, stride 2 in both, 16 then 32 output channels',
    'pooled': 'two 3x3 convolutions, strides 2 and 1, 16 then 32 output channels, then 2x2 max pooling',
}
COSINE = {'scheduler': 'cosine', 'scheduler_min_lr': 0.0003}
LABEL_SMOOTHING = {'training_objective': LABEL_SMOOTHING_OBJECTIVE, 'label_smoothing_epsilon': 0.1}
VARIANTS = {
    **{stem: {'cifar10dvs_stem': stem} for stem in STEMS},
    'cosine': COSINE,
    'label_smoothing': LABEL_SMOOTHING,
    'cosine_label_smoothing': {**COSINE, **LABEL_SMOOTHING},
}
QUEUES = {
    1: ('single', 'cosine'),
    2: ('stacked', 'label_smoothing'),
    3: ('pooled', 'cosine_label_smoothing'),
}


def build_stem(name):
    if name not in STEMS:
        raise ValueError(f'Unknown DTH stem: {name}')
    if name == 'single':
        layers = [nn.Conv2d(2, 8, 3, stride=2, padding=1, bias=False), nn.ReLU(inplace=True)]
    else:
        stride = 2 if name == 'stacked' else 1
        layers = [nn.Conv2d(2, 16, 3, stride=2, padding=1, bias=False), nn.ReLU(inplace=True),
                  nn.Conv2d(16, 32, 3, stride=stride, padding=1, bias=False), nn.ReLU(inplace=True)]
        if name == 'pooled':
            layers.append(nn.MaxPool2d(2))
    for layer in layers:
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
    return nn.Sequential(*layers)


class DTHWithSpatialStem(MLPSNN):
    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.dataset.spatial_size != 32 or cfg.l1.input_size != 2048:
            raise ValueError('The stem requires the matched 32x32 input and 2,048 DTH features.')
        # Preserve the original DTH initialization and the random stream after model construction.
        with torch.random.fork_rng(devices=[]):
            self.spatial_stem = build_stem(cfg.cifar10dvs_stem)

    def forward(self, inputs):
        batch, timesteps, _ = inputs.shape
        frames = inputs.reshape(batch * timesteps, 2, 32, 32)
        features = self.spatial_stem(frames).reshape(batch, timesteps, 2048)
        return super().forward(features)


def result_directory(variant):
    return local_path(f'{OUTPUT}/{variant}/{MODEL}/{DATASET}/seed_{SEED}')


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    variant = resolved['cifar10dvs_screen_variant']
    if variant not in VARIANTS:
        raise ValueError(f'Unknown screen variant: {variant}')
    directory = result_directory(variant)
    if local_path(resolved['logdir']) != directory or Path.cwd().resolve() != directory:
        raise ValueError('The worker can only write to its assigned run directory.')
    frozen = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if (resolved != frozen or resolved['run_test'] is not False or resolved['init_ckpt_path'] is not None
            or resolved.get('evaluation') or resolved.get('evaluation_file')
            or any(resolved.get(key) != value for key, value in VARIANTS[variant].items())):
        raise ValueError('The worker configuration differs from the frozen validation-only plan.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume must use this run’s last checkpoint.')
    if variant in STEMS:
        with patch.object(training, 'MLPSNN', DTHWithSpatialStem):
            training.main(cfg)
    else:
        training.main(cfg)


def build_plans(variants):
    reference, = (plan for plan in shift_models.build_plans(MODEL) if plan['seed'] == SEED)
    directory = reference['directory']
    config_path = directory / 'FULL_RUN_CONFIG.json'
    receipt_path = directory / shift_models.spatial.RESULT
    receipt = read_json(receipt_path)
    control = reference['config']
    if (read_json(config_path) != control or sha256(config_path) != receipt['hashes']['FULL_RUN_CONFIG.json']
            or any(receipt.get(key) != value for key, value in reference['identity'].items())
            or not 0 <= receipt['validation_accuracy'] <= 1):
        raise ValueError('The matched two-pixel DTH result and configuration are required.')
    spatial_reference = dict(path=portable_path(receipt_path), sha256=sha256(receipt_path),
                             validation_accuracy=receipt['validation_accuracy'])
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, shift_models.LAUNCHER,
        'scripts/run_cifar10dvs_spatial_shift.py', 'scripts/run_cifar10dvs_dropout.py',
        'datasets/cifar10dvs_spatial_shift.py', 'models/ours/label_smoothing.py',
    ))
    plans = []
    for variant in variants:
        changes = VARIANTS[variant]
        deviations = [*control['paper_baseline_deviations']]
        if variant in STEMS:
            deviations.append(f'framewise spatial stem: {STEMS[variant]}')
        if 'scheduler' in changes:
            deviations.append('cosine LR decay to 0.0003')
        variant_root = f'{OUTPUT}/{variant}'
        with pilot_protocol(manifest_sha, version=VERSION, seeds=(SEED,), source_sha=source_sha):
            runner.RUN_LOGDIR = variant_root
            runner.PROTOCOL[DATASET].update({
                'dataset._target_': shift_models.spatial.DATA_TARGET,
                'dataset.augmentation_seed': SEED,
                'dataset.max_shift': shift_models.spatial.MAX_SHIFT,
                'run_test': False,
                'paper_baseline_deviations': deviations,
                'launcher_script': LAUNCHER,
                'cifar10dvs_screen_variant': variant,
                **changes,
            })
            plan = runner.build_plan(MODEL, seeds=(SEED,), datasets=(DATASET,), inspect_existing=False)[0]
        config = plan['config']
        expected = deepcopy(control)
        objective = changes.get('training_objective')
        expected.update(logdir=portable_path(result_directory(variant)), launcher_logdir=variant_root,
                        launcher_script=LAUNCHER, evaluation_protocol=f'{VERSION}_{objective}' if objective else VERSION,
                        paper_baseline_deviations=config['paper_baseline_deviations'],
                        cifar10dvs_pilot_source_sha256=source_sha, cifar10dvs_screen_variant=variant, **changes)
        if (config != expected or config['run_test'] is not False or config['init_ckpt_path'] is not None
                or config['paper_baseline_deviations'][:len(deviations)] != deviations):
            raise ValueError(f'{variant} differs from its declared changes to the matched DTH configuration.')
        plan['overrides'] = [
            f'hydra.run.dir={json.dumps(config["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
            for arg in plan['overrides']
        ]
        plan['identity'] = dict(
            study=VERSION, variant=variant, model=MODEL, seed=SEED, max_shift=shift_models.spatial.MAX_SHIFT,
            completed_epochs=config['n_epochs'], manifest_sha256=manifest_sha, spatial_reference=spatial_reference,
        )
        plans.append(plan)
    return plans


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
    subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_dth_screen', '--worker', *overrides],
                   cwd=ROOT, check=True)
    shift_models.publish_result(plan)


def read_completion(plan):
    directory = plan['directory']
    receipt_path = directory / shift_models.spatial.RESULT
    if not receipt_path.is_file():
        raise ValueError(f'Completion receipt unavailable: {receipt_path}')
    receipt = read_json(receipt_path)
    config_path = directory / 'FULL_RUN_CONFIG.json'
    environment_path = directory / 'LAUNCH_ENVIRONMENTS.json'
    if (read_json(config_path) != plan['config']
            or any(receipt.get(key) != value for key, value in plan['identity'].items())
            or not 0 <= receipt['validation_accuracy'] <= 1
            or not 0 <= receipt['selected_epoch'] < plan['config']['n_epochs']
            or not math.isfinite(receipt['validation_ce']) or receipt['validation_ce'] < 0
            or sha256(config_path) != receipt['hashes'][config_path.name]
            or sha256(environment_path) != receipt['hashes'][environment_path.name]):
        raise ValueError(f'Completion receipt disagrees with the matched plan: {receipt_path}')
    read_provenance(directory)
    best = local_path(receipt['best_checkpoint'])
    if best.parent != directory / 'ckpt':
        raise ValueError(f'Checkpoint belongs to another run: {best}')
    full_artifacts = all(path.is_file() for path in (best, directory / 'ckpt/last.ckpt', directory / METRICS))
    if full_artifacts and shift_models.inspect_plan(plan) != 'complete':
        raise ValueError(f'Full run verification failed: {directory}')
    return dict(variant=receipt['variant'], seed=receipt['seed'], validation_accuracy=receipt['validation_accuracy'],
                validation_ce=receipt['validation_ce'], selected_epoch=receipt['selected_epoch'],
                paired_gain_pp=100 * (receipt['validation_accuracy'] - receipt['spatial_reference']['validation_accuracy']),
                receipt=portable_path(receipt_path), receipt_sha256=sha256(receipt_path), full_artifacts=full_artifacts)


def write_report(plans):
    records = sorted((read_completion(plan) for plan in plans),
                     key=lambda row: (-row['validation_accuracy'], row['variant']))
    reference = plans[0]['identity']['spatial_reference']
    lines = [
        '# CIFAR10-DVS single-seed DTH screen', '',
        f'Seed {SEED}. Matched two-pixel baseline accuracy {reference["validation_accuracy"]:.2%}. '
        f'Exploratory validation target above {TARGET:.0%}. Results use the best validation epoch.', '',
        '| Configuration | Validation accuracy | Gain vs. baseline (pp) | Validation CE | Selected epoch | Evidence |',
        '|---|---:|---:|---:|---:|---|',
    ]
    for row in records:
        evidence = 'Local checkpoints and metrics verified' if row['full_artifacts'] else 'Git completion record verified'
        lines.append(f'| {row["variant"]} | {row["validation_accuracy"]:.2%} | {row["paired_gain_pp"]:+.2f} | '
                     f'{row["validation_ce"]:.4f} | {row["selected_epoch"] + 1} | {evidence} |')
    output = local_path(OUTPUT)
    atomic_json(output / 'SUMMARY.json', dict(study=VERSION, spatial_reference=reference, target=TARGET, runs=records))
    atomic_text(output / 'SUMMARY.md', '\n'.join(lines) + '\n')
    print(f'Saved {portable_path(output / "SUMMARY.md")}.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pc', type=int, choices=QUEUES)
    mode.add_argument('--report-only', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if args.report_only and args.check_only:
        parser.error('--check-only requires --pc.')
    try:
        plans = build_plans(VARIANTS if args.report_only else QUEUES[args.pc])
        if args.report_only:
            with study_lock(local_path(OUTPUT)):
                write_report(plans)
            return
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        if args.check_only:
            for plan in plans:
                status = shift_models.inspect_plan(plan)
                print(f'{portable_path(plan["directory"])} | {status}')
            print(f'Matched validation configurations verified on {torch.cuda.get_device_name(0)}.')
            return
        for plan in plans:
            with study_lock(plan['directory'].parents[2]):
                status = shift_models.inspect_plan(plan)
                print(f'{portable_path(plan["directory"])} | {status}', flush=True)
                train(plan, status)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        run_worker()
    else:
        main()
