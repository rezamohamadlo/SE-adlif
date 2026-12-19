"""Screen wider, deeper and residual spatial stems with matched DTH training."""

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
from torch import nn
from torch.nn import functional as F

import run as training
import runner
from extended_seed_study import atomic_json, study_lock, validation_rows, write_provenance
from models.pl_module import MLPSNN
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import run_cifar10dvs_dth_channel_dropout as pilot
from scripts import run_cifar10dvs_dth_pooled_refinement as refinement
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, atomic_text, pilot_protocol, source_identity


VERSION = 'cifar10dvs_dth_architecture_screen_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_dth_architecture_screen.py'
MODEL = pilot.MODEL
SEED = pilot.SEED
VARIANTS = {
    'wide': '32/64-channel convolutions, max pooling and a 1x1 projection to 32 channels',
    'deep': 'third 3x3 convolution at 8x8 resolution after the pooled stem',
    'residual': 'two 3x3 convolutions in a residual block at 8x8 resolution after the pooled stem',
}
QUEUES = {1: 'wide', 2: 'deep', 3: 'residual'}


def conv(in_channels, out_channels, kernel_size=3, stride=1):
    layer = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=kernel_size // 2, bias=False)
    nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
    return layer


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(conv(32, 32), nn.ReLU(), conv(32, 32))

    def forward(self, inputs):
        return F.relu(inputs + self.branch(inputs))


def build_stem(variant):
    if variant == 'wide':
        return nn.Sequential(
            conv(2, 32, stride=2), nn.ReLU(),
            conv(32, 64), nn.ReLU(), nn.MaxPool2d(2),
            conv(64, 32, kernel_size=1), nn.ReLU(),
        )
    stem = pilot.screen.build_stem('pooled')
    if variant == 'deep':
        stem.append(conv(32, 32))
        stem.append(nn.ReLU())
    elif variant == 'residual':
        stem.append(ResidualBlock())
    else:
        raise ValueError(f'Unknown architecture: {variant}')
    return stem


class ArchitectureDTH(MLPSNN):
    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.dataset.spatial_size != 32 or cfg.l1.input_size != 2048:
            raise ValueError('The architecture screen requires 32x32 frames and 2,048 DTH features.')
        with torch.random.fork_rng(devices=[]):
            self.spatial_stem = build_stem(cfg.cifar10dvs_architecture_variant)

    def forward(self, inputs):
        batch, timesteps, _ = inputs.shape
        frames = inputs.reshape(batch * timesteps, 2, 32, 32)
        features = self.spatial_stem[1](self.spatial_stem[0](frames))
        if self.training:
            channels, height, width = features.shape[1:]
            features = features.reshape(batch, timesteps, channels, height, width)
            mask = features.new_ones((batch, 1, channels, 1, 1))
            mask = F.dropout(mask, p=self.hparams.cfg.cifar10dvs_channel_dropout, training=True)
            features = (features * mask).flatten(0, 1)
        features = self.spatial_stem[2:](features)
        return super().forward(features.reshape(batch, timesteps, 2048))


def result_directory(variant):
    return local_path(f'{OUTPUT}/{variant}/{MODEL}/{DATASET}/seed_{SEED}')


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    variant = resolved['cifar10dvs_architecture_variant']
    if variant not in VARIANTS:
        raise ValueError(f'Unknown architecture: {variant}')
    directory = result_directory(variant)
    if local_path(resolved['logdir']) != directory or Path.cwd().resolve() != directory:
        raise ValueError('The worker can only write to its assigned architecture directory.')
    frozen = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if (resolved != frozen or resolved['evaluation_protocol'] != VERSION or resolved['run_test'] is not False
            or resolved['init_ckpt_path'] is not None or resolved.get('evaluation') or resolved.get('evaluation_file')
            or resolved['random_seed'] != SEED or resolved['cifar10dvs_channel_dropout'] != pilot.DROPOUT):
        raise ValueError('The worker configuration differs from the frozen validation-only plan.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume must use this run’s last checkpoint.')
    with patch.object(training, 'MLPSNN', ArchitectureDTH):
        training.main(cfg)


def build_plans(variants):
    reference = pilot.build_plan()
    evidence = refinement.read_completion(reference)
    control = reference['config']
    baseline = {key: evidence[key] for key in ('path', 'sha256', 'validation_accuracy')}
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, pilot.LAUNCHER, pilot.screen.LAUNCHER,
        refinement.LAUNCHER, shift_models.LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'datasets/cifar10dvs_spatial_shift.py',
    ))
    plans = []
    for variant in variants:
        deviations = [*control['paper_baseline_deviations'], VARIANTS[variant]]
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
                'cifar10dvs_screen_variant': pilot.VARIANT,
                'cifar10dvs_stem': pilot.VARIANT,
                'cifar10dvs_channel_dropout': pilot.DROPOUT,
                'cifar10dvs_architecture_variant': variant,
            })
            plan = runner.build_plan(MODEL, seeds=(SEED,), datasets=(DATASET,), inspect_existing=False)[0]
        expected = deepcopy(control)
        expected.update(logdir=portable_path(result_directory(variant)), launcher_logdir=variant_root,
                        launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                        cifar10dvs_pilot_source_sha256=source_sha, cifar10dvs_architecture_variant=variant)
        if plan['config'] != expected or expected['run_test'] is not False or expected['init_ckpt_path'] is not None:
            raise ValueError(f'{variant} differs from its declared changes to the matched reference.')
        plan['overrides'] = [
            f'hydra.run.dir={json.dumps(expected["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
            for arg in plan['overrides']
        ]
        plan['identity'] = dict(
            study=VERSION, variant=variant, model=MODEL, seed=SEED, max_shift=shift_models.spatial.MAX_SHIFT,
            completed_epochs=expected['n_epochs'], manifest_sha256=manifest_sha,
            channel_dropout=pilot.DROPOUT, pooled_dropout_reference=baseline,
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
    subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_dth_architecture_screen', '--worker', *overrides],
                   cwd=ROOT, check=True)
    shift_models.publish_result(plan)


def write_report(plans):
    reference = plans[0]['identity']['pooled_dropout_reference']
    baseline = reference['validation_accuracy']
    rows = []
    for plan in plans:
        result = refinement.read_completion(plan)
        rows.append(dict(**result, variant=plan['identity']['variant'],
                         paired_gain_pp=100 * (result['validation_accuracy'] - baseline)))
    rows.sort(key=lambda row: (-row['validation_accuracy'], row['variant']))
    lines = [
        '# CIFAR10-DVS DTH spatial architecture screen', '',
        f'Seed {SEED}, 40 epochs, matched pooled dropout baseline {baseline:.2%}. '
        'Accuracy and CE are from the validation-selected epoch.', '',
        '| Architecture | Validation accuracy | Gain (pp) | Validation CE | Selected epoch | Evidence |',
        '|---|---:|---:|---:|---:|---|',
    ]
    for row in rows:
        evidence = 'Local checkpoints and metrics verified' if row['full_artifacts'] else 'Git completion record verified'
        lines.append(f'| {row["variant"]} | {row["validation_accuracy"]:.2%} | {row["paired_gain_pp"]:+.2f} | '
                     f'{row["validation_ce"]:.4f} | {row["selected_epoch"] + 1} | {evidence} |')
    output = local_path(OUTPUT)
    atomic_json(output / 'SUMMARY.json', dict(study=VERSION, seed=SEED, reference=reference, runs=rows))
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
        plans = build_plans(VARIANTS if args.report_only else (QUEUES[args.pc],))
        if args.report_only:
            with study_lock(local_path(OUTPUT)):
                write_report(plans)
            return
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        plan, = plans
        if args.check_only:
            print(f'{portable_path(plan["directory"])} | {shift_models.inspect_plan(plan)}')
            print(f'Matched validation configuration verified on {torch.cuda.get_device_name(0)}.')
            return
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
