"""Screen six refinements of the pooled DTH model on CIFAR10-DVS seed 123."""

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
from torch.nn import functional as F

import run as training
import runner
from datasets.cifar10dvs import sha256
from extended_seed_study import atomic_json, read_provenance, study_lock, validation_rows, write_provenance
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import run_cifar10dvs_dth_channel_dropout as pilot
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, atomic_text, pilot_protocol, source_identity


VERSION = 'cifar10dvs_dth_pooled_refinement_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_dth_pooled_refinement.py'
MODEL = pilot.MODEL
SEED = pilot.SEED
STEM = pilot.VARIANT
FLIP_SOURCE = 'datasets/cifar10dvs_flip_cutout.py'

LATE_DROP = {'cifar10dvs_lr_drop_epoch': 25, 'cifar10dvs_lr_drop_factor': 0.3}
VARIANTS = {
    'channel_dropout_20': ({'cifar10dvs_channel_dropout': 0.2}, 'train-only first-stem channel dropout increased to 0.2'),
    'late_lr_drop': (LATE_DROP, 'learning rate multiplied by 0.3 after epoch 25'),
    'group_norm': ({'cifar10dvs_stem_group_norm': True}, 'framewise GroupNorm before each stem ReLU, without affine parameters'),
    'horizontal_flip': ({
        'dataset._target_': 'datasets.cifar10dvs_flip_cutout.FlipCutoutCIFAR10DVS',
        'dataset.flip_probability': 0.5, 'dataset.cutout_probability': 0.0, 'dataset.cutout_size': 6,
    }, 'train-only recording-wise horizontal flip with probability 0.5 after the two-pixel shift'),
    'mixed_pool': ({'cifar10dvs_stem_mixed_pool': True}, 'equal-weight mean of 2x2 max and average pooling'),
    'late_lr_drop_60': ({**LATE_DROP, 'n_epochs': 60}, '60 epochs with learning rate multiplied by 0.3 after epoch 25'),
}
QUEUES = {
    1: ('channel_dropout_20', 'late_lr_drop'),
    2: ('group_norm', 'horizontal_flip'),
    3: ('mixed_pool', 'late_lr_drop_60'),
}


class MixedPool(nn.Module):
    def forward(self, features):
        return (F.max_pool2d(features, 2) + F.avg_pool2d(features, 2)) * 0.5


class RefinedPooledDTH(pilot.DTHWithChannelDropout):
    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.get('cifar10dvs_stem_group_norm'):
            self.spatial_stem[1] = nn.Sequential(nn.GroupNorm(4, 16, affine=False), self.spatial_stem[1])
            self.spatial_stem[3] = nn.Sequential(nn.GroupNorm(8, 32, affine=False), self.spatial_stem[3])
        if cfg.get('cifar10dvs_stem_mixed_pool'):
            self.spatial_stem[4] = MixedPool()

    def configure_optimizers(self):
        optimizers = super().configure_optimizers()
        cfg = self.hparams.cfg
        milestone = cfg.get('cifar10dvs_lr_drop_epoch')
        if milestone is None:
            return optimizers
        optimizer = optimizers['optimizer']
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[milestone],
                                                         gamma=cfg.cifar10dvs_lr_drop_factor)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}


def result_directory(variant):
    return local_path(f'{OUTPUT}/{variant}/{MODEL}/{DATASET}/seed_{SEED}')


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    variant = resolved['cifar10dvs_refinement_variant']
    if variant not in VARIANTS:
        raise ValueError(f'Unknown DTH refinement: {variant}')
    directory = result_directory(variant)
    if local_path(resolved['logdir']) != directory or Path.cwd().resolve() != directory:
        raise ValueError('The worker can only write to its assigned refinement directory.')
    frozen = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if (resolved != frozen or resolved['evaluation_protocol'] != VERSION or resolved['run_test'] is not False
            or resolved['init_ckpt_path'] is not None or resolved.get('evaluation') or resolved.get('evaluation_file')
            or resolved['random_seed'] != SEED or resolved['cifar10dvs_stem'] != STEM):
        raise ValueError('The worker configuration differs from the frozen validation-only plan.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume must use this run’s last checkpoint.')
    with patch.object(training, 'MLPSNN', RefinedPooledDTH):
        training.main(cfg)


def read_completion(plan):
    """Authenticate a local run or the small records received through Git."""
    directory = plan['directory']
    result_path = directory / shift_models.spatial.RESULT
    config_path = directory / 'FULL_RUN_CONFIG.json'
    environment_path = directory / 'LAUNCH_ENVIRONMENTS.json'
    receipt = read_json(result_path)
    accuracy = receipt['validation_accuracy']
    loss = receipt['validation_ce']
    if (read_json(config_path) != plan['config']
            or any(receipt.get(key) != value for key, value in plan['identity'].items())
            or not 0 <= accuracy <= 1 or not math.isfinite(loss) or loss < 0
            or not 0 <= receipt['selected_epoch'] < plan['config']['n_epochs']
            or any(sha256(path) != receipt['hashes'][path.name] for path in (config_path, environment_path))):
        raise ValueError(f'Completion receipt disagrees with the matched plan: {result_path}')
    read_provenance(directory)
    best = local_path(receipt['best_checkpoint'])
    if best.parent != directory / 'ckpt':
        raise ValueError(f'Checkpoint belongs to another run: {best}')
    full_artifacts = all(path.is_file() for path in (best, directory / 'ckpt/last.ckpt', directory / METRICS))
    if full_artifacts and shift_models.inspect_plan(plan) != 'complete':
        raise ValueError(f'Full run verification failed: {directory}')
    return dict(validation_accuracy=accuracy, validation_ce=loss, selected_epoch=receipt['selected_epoch'],
                path=portable_path(result_path), sha256=sha256(result_path), full_artifacts=full_artifacts)


def build_plans(variants):
    reference = pilot.build_plan()
    evidence = read_completion(reference)
    control = reference['config']
    manifest_sha = control['dataset']['manifest_sha256']
    baseline = {key: evidence[key] for key in ('path', 'sha256', 'validation_accuracy')}
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, pilot.LAUNCHER, pilot.screen.LAUNCHER, shift_models.LAUNCHER,
        'scripts/run_cifar10dvs_spatial_shift.py', 'scripts/run_cifar10dvs_dropout.py',
        'datasets/cifar10dvs_spatial_shift.py', FLIP_SOURCE,
    ))
    plans = []
    for variant in variants:
        changes, description = VARIANTS[variant]
        deviations = [*control['paper_baseline_deviations'], description]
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
                'cifar10dvs_screen_variant': STEM,
                'cifar10dvs_stem': STEM,
                'cifar10dvs_channel_dropout': pilot.DROPOUT,
                'cifar10dvs_refinement_variant': variant,
                **changes,
            })
            plan = runner.build_plan(MODEL, seeds=(SEED,), datasets=(DATASET,), inspect_existing=False)[0]
        expected = deepcopy(control)
        expected.update(logdir=portable_path(result_directory(variant)), launcher_logdir=variant_root,
                        launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                        cifar10dvs_pilot_source_sha256=source_sha, cifar10dvs_refinement_variant=variant)
        for key, value in changes.items():
            if key.startswith('dataset.'):
                expected['dataset'][key.removeprefix('dataset.')] = value
            else:
                expected[key] = value
        if plan['config'] != expected or expected['run_test'] is not False or expected['init_ckpt_path'] is not None:
            raise ValueError(f'{variant} differs from its declared changes to the matched reference.')
        plan['overrides'] = [
            f'hydra.run.dir={json.dumps(expected["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
            for arg in plan['overrides']
        ]
        plan['identity'] = dict(
            study=VERSION, variant=variant, model=MODEL, seed=SEED, max_shift=shift_models.spatial.MAX_SHIFT,
            completed_epochs=expected['n_epochs'], manifest_sha256=manifest_sha,
            channel_dropout=expected['cifar10dvs_channel_dropout'], pooled_dropout_reference=baseline,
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
    subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_dth_pooled_refinement', '--worker', *overrides],
                   cwd=ROOT, check=True)
    shift_models.publish_result(plan)


def write_report(plans):
    reference = plans[0]['identity']['pooled_dropout_reference']
    baseline = reference['validation_accuracy']
    records = []
    for plan in plans:
        result = read_completion(plan)
        records.append(dict(**result, variant=plan['identity']['variant'], epochs=plan['config']['n_epochs'],
                            paired_gain_pp=100 * (result['validation_accuracy'] - baseline)))
    records.sort(key=lambda result: (-result['validation_accuracy'], result['variant']))
    lines = [
        '# CIFAR10-DVS pooled DTH refinement screen', '',
        f'Seed {SEED}. Matched pooled DTH with 10% channel dropout: {baseline:.2%} validation accuracy. '
        f'Exploratory target: above {pilot.screen.TARGET:.0%}. Each score uses the best validation epoch.', '',
        '| Configuration | Budget | Selected epoch | Validation accuracy | Gain (pp) | Validation CE | Evidence |',
        '|---|---:|---:|---:|---:|---:|---|',
    ]
    for row in records:
        evidence = 'Local checkpoints and metrics verified' if row['full_artifacts'] else 'Git completion record verified'
        lines.append(f'| {row["variant"]} | {row["epochs"]} | {row["selected_epoch"] + 1} | '
                     f'{row["validation_accuracy"]:.2%} | {row["paired_gain_pp"]:+.2f} | {row["validation_ce"]:.4f} | {evidence} |')
    output = local_path(OUTPUT)
    atomic_json(output / 'SUMMARY.json', dict(study=VERSION, seed=SEED, reference=reference, runs=records))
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
        for plan in plans:
            if args.check_only:
                print(f'{portable_path(plan["directory"])} | {shift_models.inspect_plan(plan)}')
                continue
            with study_lock(plan['directory'].parents[2]):
                status = shift_models.inspect_plan(plan)
                print(f'{portable_path(plan["directory"])} | {status}', flush=True)
                train(plan, status)
        if args.check_only:
            print(f'Matched validation configurations verified on {torch.cuda.get_device_name(0)}.')
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        run_worker()
    else:
        main()
