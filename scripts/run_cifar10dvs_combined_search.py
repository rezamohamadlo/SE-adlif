"""PC1 combination of the verified PC2 optimizer and PC3 input candidates."""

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
from scripts import run_cifar10dvs_dth_channel_dropout as pilot
from scripts import run_cifar10dvs_dth_pooled_refinement as refinement
from scripts import run_cifar10dvs_optimization_search as optimization
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, pilot_protocol, source_identity
from scripts.run_cifar10dvs_spatial_search import scientific_config

VERSION = 'cifar10dvs_search_combined_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_combined_search.py'
VARIANT = 'adamw002_scale10'
MODEL = pilot.MODEL
CONTRIBUTORS = {
    'pc2': ('e1124861', 'OPTIMIZATION_RESULT.json', 'scripts/run_cifar10dvs_optimization_search.py',
            'aba983ab3659f7c2af01cc03465858b27458a7a061d1140f7b475611f8e62281'),
    'pc3': ('d4410ce0', 'SPATIAL_SHIFT_RESULT.json', 'datasets/cifar10dvs_input_search.py',
            '77b1ac53fce430d63ca7e8d505ad083f4198e1c46e60af20f74b0b203cc2dc74'),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_contributor(track):
    directory = local_path(f'{OUTPUT}/contributors/{track}')
    commit, receipt_name, source, source_hash = CONTRIBUTORS[track]
    receipt = read_json(directory / receipt_name)
    for name in ('FULL_RUN_CONFIG.json', 'LAUNCH_ENVIRONMENTS.json'):
        data = (directory / name).read_bytes()
        lf = data.replace(b'\r\n', b'\n')
        if receipt['hashes'][name] not in {sha(data), sha(lf), sha(lf.replace(b'\n', b'\r\n'))}:
            raise ValueError(f'Contributor record hash mismatch: {track}/{name}')
    if sha((ROOT / source).read_bytes().replace(b'\r\n', b'\n')) != source_hash:
        raise ValueError(f'Contributor implementation changed: {source}')
    if receipt['seed'] != 123 or receipt['completed_epochs'] != 40:
        raise ValueError('Contributor does not use matched seed and budget.')
    return read_json(directory / 'FULL_RUN_CONFIG.json'), dict(
        git_commit=commit, source=source, source_sha256=source_hash, receipt=portable_path(directory / receipt_name),
        validation_accuracy=receipt['validation_accuracy'], validation_ce=receipt['validation_ce'],
        selected_epoch=receipt['selected_epoch'], evidence='Git-published locally verified receipt')


def result_directory(seed):
    return local_path(f'{OUTPUT}/{VARIANT}/{MODEL}/{DATASET}/seed_{seed}')


def build_plan(seed):
    reference = pilot.build_plan()
    evidence = refinement.read_completion(reference)
    control = reference['config']
    pc2, pc2_evidence = read_contributor('pc2')
    pc3, pc3_evidence = read_contributor('pc3')
    options = pc2['cifar10dvs_optimization']
    input_settings = {key: pc3['dataset'][key] for key in ('_target_', 'rotation_degrees', 'scale_fraction')}
    expected_pc2 = scientific_config(control)
    expected_pc2['cifar10dvs_optimization'] = options
    scientific_pc2 = scientific_config(pc2)
    for key in ('cifar10dvs_optimization_trial', 'cifar10dvs_trial_sha256'):
        scientific_pc2.pop(key)
    expected_pc3 = scientific_config(control)
    expected_pc3['dataset'].update(input_settings)
    scientific_pc3 = scientific_config(pc3)
    scientific_pc3.pop('cifar10dvs_input_variant')
    if scientific_pc2 != expected_pc2 or scientific_pc3 != expected_pc3:
        raise ValueError('Contributing candidates differ outside their declared scientific changes.')
    deviations = [*control['paper_baseline_deviations'], pc2['paper_baseline_deviations'][-1],
                  pc3['paper_baseline_deviations'][-1]]
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, pilot.LAUNCHER, pilot.screen.LAUNCHER,
        refinement.LAUNCHER, shift_models.LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'datasets/cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_spatial_search.py', *(record[2] for record in CONTRIBUTORS.values()),
    ))
    variant_root = f'{OUTPUT}/{VARIANT}'
    with pilot_protocol(manifest_sha, version=VERSION, seeds=(seed,), source_sha=source_sha):
        runner.RUN_LOGDIR = variant_root
        runner.PROTOCOL[DATASET].update({
            'dataset.augmentation_seed': seed, 'dataset.max_shift': shift_models.spatial.MAX_SHIFT,
            **{f'dataset.{key}': value for key, value in input_settings.items()},
            **{f'cifar10dvs_optimization.{key}': value for key, value in options.items()},
            'run_test': False, 'paper_baseline_deviations': deviations, 'launcher_script': LAUNCHER,
            'cifar10dvs_screen_variant': pilot.VARIANT, 'cifar10dvs_stem': pilot.VARIANT,
            'cifar10dvs_channel_dropout': pilot.DROPOUT, 'cifar10dvs_combined_variant': VARIANT,
        })
        plan = runner.build_plan(MODEL, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected['dataset'].update(input_settings, augmentation_seed=seed)
    expected.update(logdir=portable_path(result_directory(seed)), launcher_logdir=variant_root,
                    launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha, cifar10dvs_combined_variant=VARIANT,
                    cifar10dvs_optimization=options, random_seed=seed)
    if plan['config'] != expected or expected['run_test'] or expected['init_ckpt_path']:
        raise ValueError('Combined configuration differs from the frozen changes.')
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
                            matched_reference=baseline, contributors={'pc2': pc2_evidence, 'pc3': pc3_evidence})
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
    with patch.object(training, 'MLPSNN', optimization.OptimizedPooledDTH):
        training.main(cfg)


def register(plan):
    path = local_path(OUTPUT) / 'registered' / f'{VARIANT}_seed_{plan["seed"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(identity=plan['identity'], config=plan['config'])
    if path.exists() and read_json(path) != record:
        raise ValueError('Frozen registered combination changed.')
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
            subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_combined_search', '--worker', *overrides],
                           cwd=ROOT, check=True)
        shift_models.publish_result(plan)
        if shift_models.inspect_plan(plan) != 'complete':
            raise ValueError('Combined run verification failed.')
        result = read_json(directory / shift_models.spatial.RESULT)
        with (directory / METRICS).open(newline='', encoding='utf-8-sig') as stream:
            row, = (r for r in csv.DictReader(stream) if r.get('train_acc_epoch') and int(r['epoch']) == result['selected_epoch'])
        checkpoint = load_run_checkpoint(result['best_checkpoint'], config)
        model = optimization.OptimizedPooledDTH(OmegaConf.create(config))
        model.load_state_dict(checkpoint['state_dict'])
        result.update(train_accuracy=float(row['train_acc_epoch']), train_ce=float(row['train_loss_epoch']),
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
