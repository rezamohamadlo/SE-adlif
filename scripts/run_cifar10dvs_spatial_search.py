"""PC1 validation-only search with isolated spatial stems and matched DTH training."""

import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch
from torch import nn

import run as training
import runner
from extended_seed_study import atomic_json, load_run_checkpoint, study_lock, validation_rows, write_provenance
from models.pl_module import MLPSNN
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import run_cifar10dvs_dth_architecture_screen as architecture
from scripts import run_cifar10dvs_dth_channel_dropout as pilot
from scripts import run_cifar10dvs_dth_pooled_refinement as refinement
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, pilot_protocol, source_identity


VERSION = 'cifar10dvs_search_spatial_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_spatial_search.py'
MODEL = pilot.MODEL
SEED = pilot.SEED
VARIANTS = {
    'delayed_pool': '3x3 convolution 2->16 stride 1 at 32x32, ReLU, recording channel dropout, '
                    '2x2 max pool, 3x3 convolution 16->32 stride 1, ReLU, 2x2 max pool',
    'large_kernel': '5x5 convolution 2->16 stride 2, ReLU, recording channel dropout, '
                    '5x5 convolution 16->32 stride 1, ReLU, 2x2 max pool',
    'space_to_depth': '2x2 pixel unshuffle followed by 3x3 convolution 8->16 stride 1, ReLU, '
                      'recording channel dropout, 3x3 convolution 16->32 stride 1, ReLU, 2x2 max pool',
    'learned_pool': '3x3 convolution 2->16 stride 2, ReLU, recording channel dropout, '
                    '3x3 convolution 16->32 stride 1, ReLU, depthwise 3x3 stride 2 convolution, ReLU',
}


def build_stem(variant):
    conv = architecture.conv
    if variant == 'delayed_pool':
        return nn.Sequential(conv(2, 16), nn.ReLU(), nn.MaxPool2d(2),
                             conv(16, 32), nn.ReLU(), nn.MaxPool2d(2))
    if variant == 'large_kernel':
        return nn.Sequential(conv(2, 16, 5, 2), nn.ReLU(),
                             conv(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2))
    if variant == 'space_to_depth':
        return nn.Sequential(nn.Sequential(nn.PixelUnshuffle(2), conv(8, 16)), nn.ReLU(),
                             conv(16, 32), nn.ReLU(), nn.MaxPool2d(2))
    if variant == 'learned_pool':
        downsample = nn.Conv2d(32, 32, 3, stride=2, padding=1, groups=32, bias=False)
        nn.init.kaiming_normal_(downsample.weight, nonlinearity='relu')
        return nn.Sequential(conv(2, 16, stride=2), nn.ReLU(), conv(16, 32),
                             nn.ReLU(), downsample, nn.ReLU())
    raise ValueError(f'Unknown spatial architecture: {variant}')


class SpatialSearchDTH(architecture.ArchitectureDTH):
    def __init__(self, cfg):
        MLPSNN.__init__(self, cfg)
        if cfg.dataset.spatial_size != 32 or cfg.l1.input_size != 2048:
            raise ValueError('Expected 32x32 frames and 2,048 DTH features.')
        with torch.random.fork_rng(devices=[]):
            self.spatial_stem = build_stem(cfg.cifar10dvs_spatial_search_variant)


def result_directory(variant):
    return local_path(f'{OUTPUT}/{variant}/{MODEL}/{DATASET}/seed_{SEED}')


def scientific_config(config):
    excluded = {'logdir', 'launcher_logdir', 'launcher_script', 'device', 'datadir', 'cachedir',
                'evaluation_protocol', 'paper_baseline_deviations', 'cifar10dvs_pilot_source_sha256'}
    scientific = deepcopy({key: value for key, value in config.items() if key not in excluded})
    scientific['dataset'].pop('data_path', None)
    return scientific


def build_plan(variant):
    reference = pilot.build_plan()
    evidence = refinement.read_completion(reference)
    control = reference['config']
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, architecture.LAUNCHER, pilot.LAUNCHER,
        pilot.screen.LAUNCHER, refinement.LAUNCHER, shift_models.LAUNCHER,
        'scripts/run_cifar10dvs_spatial_shift.py', 'scripts/run_cifar10dvs_dropout.py',
        'datasets/cifar10dvs_spatial_shift.py',
    ))
    deviations = [*control['paper_baseline_deviations'], 'Replace pooled spatial stem: ' + VARIANTS[variant]]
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
            'cifar10dvs_spatial_search_variant': variant,
        })
        plan = runner.build_plan(MODEL, seeds=(SEED,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected.update(logdir=portable_path(result_directory(variant)), launcher_logdir=variant_root,
                    launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha, cifar10dvs_spatial_search_variant=variant)
    if plan['config'] != expected or expected['run_test'] is not False or expected['init_ckpt_path'] is not None:
        raise ValueError('Candidate differs from the declared spatial changes.')
    plan['overrides'] = [f'hydra.run.dir={json.dumps(expected["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
                         for arg in plan['overrides']]
    scientific = scientific_config(expected)
    scientific['spatial_stem_definition'] = VARIANTS[variant]
    identity = hashlib.sha256(json.dumps(scientific, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    plan['identity'] = dict(study=VERSION, variant=variant, model=MODEL, seed=SEED,
                            max_shift=shift_models.spatial.MAX_SHIFT, manifest_sha256=manifest_sha,
                            completed_epochs=expected['n_epochs'], channel_dropout=pilot.DROPOUT,
                            scientific_sha256=identity,
                            pooled_dropout_reference={key: evidence[key] for key in ('path', 'sha256', 'validation_accuracy')})
    plan['scientific'] = scientific
    return plan


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    variant = resolved['cifar10dvs_spatial_search_variant']
    directory = result_directory(variant)
    if variant not in VARIANTS or local_path(resolved['logdir']) != directory or Path.cwd().resolve() != directory:
        raise ValueError('Worker must write to its assigned spatial directory.')
    frozen = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if (resolved != frozen or resolved['evaluation_protocol'] != VERSION or resolved['run_test'] is not False
            or resolved['init_ckpt_path'] is not None or resolved.get('evaluation') or resolved.get('evaluation_file')
            or resolved['random_seed'] != SEED):
        raise ValueError('Worker differs from the frozen validation-only configuration.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume must use this run’s last checkpoint.')
    with patch.object(training, 'MLPSNN', SpatialSearchDTH):
        training.main(cfg)


def register(plan):
    path = local_path(OUTPUT) / 'registered' / (plan['identity']['variant'] + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(identity=plan['identity'], scientific=plan['scientific'], config=plan['config'])
    if path.exists() and read_json(path) != record:
        raise ValueError(f'Frozen plan differs: {path}')
    if not path.exists():
        atomic_json(path, record)
    return path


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
        overrides.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    attempt_path = directory.parent.parent.parent / 'ATTEMPTS.json'
    attempts = read_json(attempt_path) if attempt_path.exists() else []
    attempt = dict(mode=status, start_unix=time.time(), status='running')
    attempts.append(attempt)
    atomic_json(attempt_path, attempts)
    try:
        if status != 'resume' or len(validation_rows(directory, config)) < config['n_epochs']:
            write_provenance(directory, ROOT)
            subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_spatial_search', '--worker', *overrides],
                           cwd=ROOT, check=True)
        shift_models.publish_result(plan)
        if shift_models.inspect_plan(plan) != 'complete':
            raise ValueError('Completion verification failed.')
        result = read_json(directory / shift_models.spatial.RESULT)
        with (directory / METRICS).open(newline='', encoding='utf-8-sig') as stream:
            row, = (row for row in csv.DictReader(stream)
                    if row.get('train_acc_epoch') and int(row['epoch']) == result['selected_epoch'])
        checkpoint = load_run_checkpoint(result['best_checkpoint'], config)
        model = SpatialSearchDTH(OmegaConf.create(config))
        model.load_state_dict(checkpoint['state_dict'])
        result.update(train_accuracy=float(row['train_acc_epoch']), train_ce=float(row['train_loss_epoch']),
                      parameters=sum(p.numel() for p in model.parameters()),
                      runtime_seconds=sum(a.get('elapsed_seconds', 0) for a in attempts[:-1]) + time.time() - attempt['start_unix'],
                      delta_matched_pp=100 * (result['validation_accuracy'] - plan['identity']['pooled_dropout_reference']['validation_accuracy']),
                      status='verified')
        atomic_json(directory / 'SPATIAL_SEARCH_RESULT.json', result)
        attempt['status'] = 'verified'
    except BaseException:
        attempt['status'] = 'failed_or_interrupted'
        raise
    finally:
        attempt['elapsed_seconds'] = time.time() - attempt['start_unix']
        atomic_json(attempt_path, attempts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', required=True, choices=VARIANTS)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--register', action='store_true')
    args = parser.parse_args(argv)
    plan = build_plan(args.variant)
    if not torch.cuda.is_available():
        raise ValueError('CUDA required.')
    if args.check_only:
        print(f'{portable_path(plan["directory"])} | {shift_models.inspect_plan(plan)}')
        if args.register:
            print(f'Registered {portable_path(register(plan))}')
        print(f'Matched configuration and cache verified on {torch.cuda.get_device_name(0)}.')
        return
    with study_lock(local_path(OUTPUT)):
        path = register(plan)
        if not path.is_file():
            raise ValueError('Missing candidate registration.')
        status = shift_models.inspect_plan(plan)
        print(f'{portable_path(plan["directory"])} | {status}', flush=True)
        train(plan, status)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        run_worker()
    else:
        main()
