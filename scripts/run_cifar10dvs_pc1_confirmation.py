"""Confirm the frozen PC2 leading configuration on an independent training seed."""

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

import run as training
import runner
from extended_seed_study import atomic_json, load_run_checkpoint, study_lock, validation_rows, write_provenance
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import cifar10dvs_pc2_frozen_272e34bc as frozen_pc2
from scripts import run_cifar10dvs_dth_channel_dropout as pilot
from scripts import run_cifar10dvs_dth_pooled_refinement as refinement
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, pilot_protocol, source_identity
from scripts.run_cifar10dvs_spatial_search import scientific_config

VERSION = 'cifar10dvs_search_combined_v1'
OUTPUT = f'results/experiments/{VERSION}'
VARIANT = 'pc2_adamw002_ls005_confirmation'
LAUNCHER = 'scripts/run_cifar10dvs_pc1_confirmation.py'
FROZEN_SOURCE = 'scripts/cifar10dvs_pc2_frozen_272e34bc.py'
FROZEN_HASH = '248bd58951bd16876da26750efe58064695d8606dfad4a6ac26f37bad49ee380'
MODEL = pilot.MODEL
SEED = 42


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_bytes(path, expected):
    data = path.read_bytes()
    lf = data.replace(b'\r\n', b'\n')
    if expected not in {sha(data), sha(lf), sha(lf.replace(b'\n', b'\r\n'))}:
        raise ValueError(f'Contributor hash mismatch: {path}')


def directory():
    return local_path(f'{OUTPUT}/{VARIANT}/{MODEL}/{DATASET}/seed_{SEED}')


def build_plan():
    reference = pilot.build_plan()
    refinement.read_completion(reference)
    control = reference['config']
    contributor = local_path(f'{OUTPUT}/contributors/pc2_ls005')
    receipt = read_json(contributor / 'OPTIMIZATION_RESULT.json')
    for name in ('FULL_RUN_CONFIG.json', 'LAUNCH_ENVIRONMENTS.json'):
        validate_bytes(contributor / name, receipt['hashes'][name])
    validate_bytes(contributor / 'SPATIAL_SHIFT_RESULT.json', receipt['verification']['sha256'])
    validate_bytes(ROOT / FROZEN_SOURCE, FROZEN_HASH)
    parent = read_json(contributor / 'FULL_RUN_CONFIG.json')
    changes = {key: parent[key] for key in (frozen_pc2.OPTIMIZATION, frozen_pc2.SMOOTHING)}
    parent_scientific = scientific_config(parent)
    for key in ('cifar10dvs_optimization_trial', 'cifar10dvs_trial_sha256'):
        parent_scientific.pop(key)
    if parent_scientific != dict(scientific_config(control), **changes) or receipt['seed'] != 123:
        raise ValueError('Frozen PC2 candidate differs outside the declared optimizer and smoothing changes.')
    control42_dir = local_path('results/experiments/cifar10dvs_dth_channel_dropout_confirmation_v1/'
                               'DTH_SE_adLIF/CIFAR10DVS/seed_42')
    control42_path = control42_dir / 'SPATIAL_SHIFT_RESULT.json'
    control42_receipt = read_json(control42_path)
    validate_bytes(control42_dir / 'FULL_RUN_CONFIG.json', control42_receipt['hashes']['FULL_RUN_CONFIG.json'])
    control42 = read_json(control42_dir / 'FULL_RUN_CONFIG.json')
    expected42 = scientific_config(control)
    expected42['random_seed'] = SEED
    expected42['dataset']['augmentation_seed'] = SEED
    if scientific_config(control42) != expected42:
        raise ValueError('Seed-42 control differs scientifically from the common reference.')
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, FROZEN_SOURCE, pilot.LAUNCHER, pilot.screen.LAUNCHER,
        refinement.LAUNCHER, shift_models.LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'datasets/cifar10dvs_spatial_shift.py', 'models/ours/label_smoothing.py',
    ))
    deviations = parent['paper_baseline_deviations']
    variant_root = f'{OUTPUT}/{VARIANT}'
    with pilot_protocol(manifest_sha, version=VERSION, seeds=(SEED,), source_sha=source_sha):
        runner.RUN_LOGDIR = variant_root
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': control['dataset']['_target_'], 'dataset.augmentation_seed': SEED,
            'dataset.max_shift': control['dataset']['max_shift'], 'run_test': False,
            'paper_baseline_deviations': deviations, 'launcher_script': LAUNCHER,
            'cifar10dvs_screen_variant': pilot.VARIANT, 'cifar10dvs_stem': pilot.VARIANT,
            'cifar10dvs_channel_dropout': pilot.DROPOUT, 'cifar10dvs_confirmation_variant': VARIANT,
            frozen_pc2.SMOOTHING: changes[frozen_pc2.SMOOTHING],
            **{f'{frozen_pc2.OPTIMIZATION}.{key}': value for key, value in changes[frozen_pc2.OPTIMIZATION].items()},
        })
        plan = runner.build_plan(MODEL, seeds=(SEED,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected['dataset']['augmentation_seed'] = SEED
    expected.update(logdir=portable_path(directory()), launcher_logdir=variant_root, launcher_script=LAUNCHER,
                    evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha, cifar10dvs_confirmation_variant=VARIANT,
                    random_seed=SEED, **changes)
    if plan['config'] != expected or expected['run_test'] or expected['init_ckpt_path']:
        raise ValueError('Resolved confirmation differs from the frozen candidate and seed change.')
    plan['overrides'] = [f'hydra.run.dir={json.dumps(expected["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
                         for arg in plan['overrides']]
    scientific = scientific_config(expected)
    scientific.pop('cifar10dvs_confirmation_variant')
    plan['identity'] = dict(study=VERSION, variant=VARIANT, model=MODEL, seed=SEED, max_shift=2,
                            manifest_sha256=manifest_sha, completed_epochs=expected['n_epochs'],
                            scientific_sha256=sha(json.dumps(scientific, sort_keys=True, separators=(',', ':')).encode()),
                            matched_reference=dict(path=portable_path(control42_path), sha256=sha(control42_path.read_bytes()),
                                                   validation_accuracy=control42_receipt['validation_accuracy']),
                            frozen_seed123=dict(receipt=portable_path(contributor / 'OPTIMIZATION_RESULT.json'),
                                                git_commit='272e34bcf81705d940261b0ea8bd532879e00640',
                                                source_sha256=FROZEN_HASH, validation_accuracy=receipt['validation_accuracy']))
    return plan


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    destination = directory()
    if resolved['random_seed'] != SEED or Path.cwd().resolve() != destination or local_path(resolved['logdir']) != destination:
        raise ValueError('Worker must write to its assigned seed-42 directory.')
    frozen = read_json(destination / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if resolved != frozen or resolved['evaluation_protocol'] != VERSION or resolved['run_test'] or resolved['init_ckpt_path']:
        raise ValueError('Worker differs from frozen validation-only configuration.')
    if resume and local_path(resume, must_exist=True) != destination / 'ckpt/last.ckpt':
        raise ValueError('Resume must use this run’s last checkpoint.')
    with patch.object(training, 'MLPSNN', frozen_pc2.LabelSmoothedPooledDTH):
        training.main(cfg)


def register(plan):
    path = local_path(OUTPUT) / 'registered' / f'{VARIANT}_seed_{SEED}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(identity=plan['identity'], config=plan['config'])
    if path.exists() and read_json(path) != record:
        raise ValueError('Frozen confirmation plan changed.')
    if not path.exists():
        atomic_json(path, record)
    return path


def execute(plan, status):
    destination, config = plan['directory'], plan['config']
    if status == 'complete':
        return
    destination.mkdir(parents=True, exist_ok=True)
    if not (destination / 'FULL_RUN_CONFIG.json').exists():
        atomic_json(destination / 'FULL_RUN_CONFIG.json', config)
    overrides = list(plan['overrides'])
    if status == 'resume':
        overrides.append(f'ckpt_path={json.dumps(portable_path(destination / "ckpt/last.ckpt"))}')
    attempt_path = destination.parents[2] / 'ATTEMPTS_seed_42.json'
    attempts = read_json(attempt_path) if attempt_path.exists() else []
    attempt = dict(mode=status, start_unix=time.time(), status='running')
    attempts.append(attempt)
    atomic_json(attempt_path, attempts)
    try:
        if status != 'resume' or len(validation_rows(destination, config)) < config['n_epochs']:
            write_provenance(destination, ROOT)
            subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_pc1_confirmation', '--worker', *overrides],
                           cwd=ROOT, check=True)
        shift_models.publish_result(plan)
        if shift_models.inspect_plan(plan) != 'complete':
            raise ValueError('Confirmation verification failed.')
        result = read_json(destination / shift_models.spatial.RESULT)
        with (destination / METRICS).open(newline='', encoding='utf-8-sig') as stream:
            rows = [r for r in csv.DictReader(stream) if r.get('epoch') and int(r['epoch']) == result['selected_epoch']]
        row, = (r for r in rows if r.get('train_acc_epoch'))
        hard_ce, = (float(r['train_hard_ce']) for r in rows if r.get('train_hard_ce'))
        checkpoint = load_run_checkpoint(result['best_checkpoint'], config)
        model = frozen_pc2.LabelSmoothedPooledDTH(OmegaConf.create(config))
        model.load_state_dict(checkpoint['state_dict'])
        result.update(train_accuracy=float(row['train_acc_epoch']), train_ce=float(row['train_loss_epoch']),
                      train_hard_ce=hard_ce, parameters=sum(p.numel() for p in model.parameters()),
                      runtime_seconds=sum(a.get('elapsed_seconds', 0) for a in attempts[:-1]) + time.time() - attempt['start_unix'],
                      delta_matched_pp=100 * (result['validation_accuracy'] - plan['identity']['matched_reference']['validation_accuracy']),
                      status='verified')
        atomic_json(destination / 'CONFIRMATION_RESULT.json', result)
        attempt['status'] = 'verified'
    except BaseException:
        attempt['status'] = 'failed_or_interrupted'
        raise
    finally:
        attempt['elapsed_seconds'] = time.time() - attempt['start_unix']
        atomic_json(attempt_path, attempts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--register', action='store_true')
    args = parser.parse_args(argv)
    plan = build_plan()
    if not torch.cuda.is_available():
        raise ValueError('CUDA required.')
    if args.check_only:
        print(f'{portable_path(plan["directory"])} | {shift_models.inspect_plan(plan)}')
        if args.register:
            print(f'Registered {portable_path(register(plan))}')
        return
    with study_lock(local_path(OUTPUT)):
        register(plan)
        execute(plan, shift_models.inspect_plan(plan))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        run_worker()
    else:
        main()
