"""Combine the independently verified PC2 kernel decay and PC3 recording Mixup."""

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
from scripts import cifar10dvs_pc3_frozen_0a4113e8 as frozen_pc3
from scripts import run_cifar10dvs_dth_channel_dropout as pilot
from scripts import run_cifar10dvs_dth_pooled_refinement as refinement
from scripts import run_cifar10dvs_optimization_search as optimization
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_combined_search import read_contributor
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pc1_confirmation import validate_bytes
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, pilot_protocol, source_identity
from scripts.run_cifar10dvs_spatial_search import scientific_config

VERSION = 'cifar10dvs_search_combined_v1'
OUTPUT = f'results/experiments/{VERSION}'
VARIANT = 'adamw002_mixup01'
LAUNCHER = 'scripts/run_cifar10dvs_mixup_combined.py'
FROZEN_SOURCE = 'scripts/cifar10dvs_pc3_frozen_0a4113e8.py'
FROZEN_HASH = '9af7b0aeaa17b2df94e9d26dc34b4eefd4121b0f78e95c5375d30dfb45a7cb00'
MODEL = pilot.MODEL


class AdamWMixupDTH(frozen_pc3.DTHWithMixup, optimization.OptimizedPooledDTH):
    """Use PC3's weighted training step and PC2's optimizer without modifying either."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def result_directory(seed):
    return local_path(f'{OUTPUT}/{VARIANT}/{MODEL}/{DATASET}/seed_{seed}')


def build_plan(seed):
    reference = pilot.build_plan()
    evidence = refinement.read_completion(reference)
    control = reference['config']
    pc2, pc2_evidence = read_contributor('pc2')
    contributor = local_path(f'{OUTPUT}/contributors/pc3_mixup01')
    receipt = read_json(contributor / 'SPATIAL_SHIFT_RESULT.json')
    for name in ('FULL_RUN_CONFIG.json', 'LAUNCH_ENVIRONMENTS.json'):
        validate_bytes(contributor / name, receipt['hashes'][name])
    validate_bytes(ROOT / FROZEN_SOURCE, FROZEN_HASH)
    pc3 = read_json(contributor / 'FULL_RUN_CONFIG.json')
    options = pc2['cifar10dvs_optimization']
    alpha = pc3['cifar10dvs_mixup_alpha']
    pc2_scientific = scientific_config(pc2)
    for key in ('cifar10dvs_optimization_trial', 'cifar10dvs_trial_sha256'):
        pc2_scientific.pop(key)
    pc3_scientific = scientific_config(pc3)
    pc3_scientific.pop('cifar10dvs_input_variant')
    if (pc2_scientific != dict(scientific_config(control), cifar10dvs_optimization=options)
            or pc3_scientific != dict(scientific_config(control), cifar10dvs_mixup_alpha=alpha)
            or receipt['seed'] != 123 or receipt['completed_epochs'] != 40):
        raise ValueError('Contributor scientific settings differ outside their declared changes.')
    manifest_sha = control['dataset']['manifest_sha256']
    deviations = [*control['paper_baseline_deviations'], pc2['paper_baseline_deviations'][-1],
                  pc3['paper_baseline_deviations'][-1]]
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, FROZEN_SOURCE, pilot.LAUNCHER, pilot.screen.LAUNCHER,
        refinement.LAUNCHER, shift_models.LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'datasets/cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_optimization_search.py', 'scripts/run_cifar10dvs_combined_search.py',
        'scripts/run_cifar10dvs_pc1_confirmation.py', 'scripts/run_cifar10dvs_spatial_search.py',
    ))
    variant_root = f'{OUTPUT}/{VARIANT}'
    with pilot_protocol(manifest_sha, version=VERSION, seeds=(seed,), source_sha=source_sha):
        runner.RUN_LOGDIR = variant_root
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': control['dataset']['_target_'], 'dataset.augmentation_seed': seed,
            'dataset.max_shift': 2, 'run_test': False, 'paper_baseline_deviations': deviations,
            'launcher_script': LAUNCHER, 'cifar10dvs_screen_variant': pilot.VARIANT,
            'cifar10dvs_stem': pilot.VARIANT, 'cifar10dvs_channel_dropout': pilot.DROPOUT,
            'cifar10dvs_combined_variant': VARIANT, 'cifar10dvs_mixup_alpha': alpha,
            **{f'cifar10dvs_optimization.{key}': value for key, value in options.items()},
        })
        plan = runner.build_plan(MODEL, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected['dataset']['augmentation_seed'] = seed
    expected.update(logdir=portable_path(result_directory(seed)), launcher_logdir=variant_root, launcher_script=LAUNCHER,
                    evaluation_protocol=VERSION, paper_baseline_deviations=deviations, random_seed=seed,
                    cifar10dvs_pilot_source_sha256=source_sha, cifar10dvs_combined_variant=VARIANT,
                    cifar10dvs_optimization=options, cifar10dvs_mixup_alpha=alpha)
    if plan['config'] != expected or expected['run_test'] or expected['init_ckpt_path']:
        raise ValueError('Resolved combination differs from registered scientific settings.')
    plan['overrides'] = [f'hydra.run.dir={json.dumps(expected["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
                         for arg in plan['overrides']]
    scientific = scientific_config(expected)
    scientific.pop('cifar10dvs_combined_variant')
    baseline = {key: evidence[key] for key in ('path', 'sha256', 'validation_accuracy')}
    if seed == 42:
        path = local_path('results/experiments/cifar10dvs_dth_channel_dropout_confirmation_v1/'
                          'DTH_SE_adLIF/CIFAR10DVS/seed_42/SPATIAL_SHIFT_RESULT.json', must_exist=True)
        baseline = dict(path=portable_path(path), sha256=sha(path.read_bytes()),
                        validation_accuracy=read_json(path)['validation_accuracy'])
    plan['identity'] = dict(study=VERSION, variant=VARIANT, model=MODEL, seed=seed, max_shift=2,
                            manifest_sha256=manifest_sha, completed_epochs=expected['n_epochs'],
                            scientific_sha256=sha(json.dumps(scientific, sort_keys=True, separators=(',', ':')).encode()),
                            matched_reference=baseline, contributors={'pc2': pc2_evidence, 'pc3': {
                                'git_commit': '0a4113e8483db67ef17534261aa80c2cc92a53f5',
                                'source': FROZEN_SOURCE, 'source_sha256': FROZEN_HASH,
                                'receipt': portable_path(contributor / 'SPATIAL_SHIFT_RESULT.json'),
                                'validation_accuracy': receipt['validation_accuracy'], 'validation_ce': receipt['validation_ce'],
                                'selected_epoch': receipt['selected_epoch'], 'evidence': 'Git-published locally verified receipt',
                            }})
    return plan


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    seed = resolved['random_seed']
    directory = result_directory(seed)
    if seed not in (123, 42) or Path.cwd().resolve() != directory or local_path(resolved['logdir']) != directory:
        raise ValueError('Worker must write to its assigned combination directory.')
    frozen = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if resolved != frozen or resolved['evaluation_protocol'] != VERSION or resolved['run_test'] or resolved['init_ckpt_path']:
        raise ValueError('Worker differs from frozen validation-only configuration.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume must use this run’s last checkpoint.')
    with patch.object(training, 'MLPSNN', AdamWMixupDTH):
        training.main(cfg)


def register(plan):
    path = local_path(OUTPUT) / 'registered' / f'{VARIANT}_seed_{plan["seed"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(identity=plan['identity'], config=plan['config'])
    if path.exists() and read_json(path) != record:
        raise ValueError('Registered combination changed.')
    if not path.exists():
        atomic_json(path, record)
    return path


def execute(plan, status):
    directory, config = plan['directory'], plan['config']
    if status == 'complete':
        return
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / 'FULL_RUN_CONFIG.json').exists():
        atomic_json(directory / 'FULL_RUN_CONFIG.json', config)
    overrides = list(plan['overrides'])
    if status == 'resume':
        overrides.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    attempt_path = directory.parents[2] / f'ATTEMPTS_seed_{plan["seed"]}.json'
    attempts = read_json(attempt_path) if attempt_path.exists() else []
    attempt = dict(mode=status, start_unix=time.time(), status='running')
    attempts.append(attempt)
    atomic_json(attempt_path, attempts)
    try:
        if status != 'resume' or len(validation_rows(directory, config)) < config['n_epochs']:
            write_provenance(directory, ROOT)
            subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_mixup_combined', '--worker', *overrides],
                           cwd=ROOT, check=True)
        shift_models.publish_result(plan)
        if shift_models.inspect_plan(plan) != 'complete':
            raise ValueError('Combined run verification failed.')
        result = read_json(directory / shift_models.spatial.RESULT)
        with (directory / METRICS).open(newline='', encoding='utf-8-sig') as stream:
            row, = (r for r in csv.DictReader(stream) if r.get('train_acc_epoch') and int(r['epoch']) == result['selected_epoch'])
        checkpoint = load_run_checkpoint(result['best_checkpoint'], config)
        model = AdamWMixupDTH(OmegaConf.create(config))
        model.load_state_dict(checkpoint['state_dict'])
        result.update(train_accuracy=float(row['train_acc_epoch']), train_ce=float(row['train_loss_epoch']),
                      train_accuracy_definition='Mean target-weighted correctness on mixed training recordings',
                      train_ce_definition='Mean weighted two-hard-target CE on mixed training recordings',
                      parameters=sum(p.numel() for p in model.parameters()),
                      runtime_seconds=sum(a.get('elapsed_seconds', 0) for a in attempts[:-1]) + time.time() - attempt['start_unix'],
                      delta_matched_pp=100 * (result['validation_accuracy'] - plan['identity']['matched_reference']['validation_accuracy']),
                      status='verified')
        atomic_json(directory / 'COMBINED_SEARCH_RESULT.json', result)
        attempt['status'] = 'verified'
    except BaseException:
        attempt['status'] = 'failed_or_interrupted'
        raise
    finally:
        attempt['elapsed_seconds'] = time.time() - attempt['start_unix']
        atomic_json(attempt_path, attempts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(123, 42), default=123)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--register', action='store_true')
    args = parser.parse_args(argv)
    plan = build_plan(args.seed)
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
