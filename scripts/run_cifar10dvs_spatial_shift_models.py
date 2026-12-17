"""Extend the two-pixel CIFAR10-DVS augmentation to MT and DTH on two seeds."""

import argparse
from copy import deepcopy
import json
import math
import subprocess
import sys

import torch

import runner
from datasets.cifar10dvs import read_manifest, sha256
from extended_seed_study import (
    atomic_json, checkpoint_selection, load_run_checkpoint,
    study_lock, validation_rows, write_provenance,
)
from project_paths import ROOT, local_path, portable_path
from scripts import run_cifar10dvs_full as baseline
from scripts import run_cifar10dvs_spatial_shift as spatial
from scripts.run_cifar10dvs_dropout import fingerprint_files, selected_metrics
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, pilot_protocol, pilot_settings, source_identity


VERSION = 'cifar10dvs_spatial_shift_models_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_spatial_shift_models.py'
MODELS = {'MT': 'MT_SE_adLIF', 'DTH': 'DTH_SE_adLIF'}


def build_plans(model):
    transfer = read_json(ROOT / baseline.TRANSFER)
    data_root, settings = pilot_settings()
    _, manifest_sha, _ = read_manifest(data_root, settings, transfer['data_manifest_sha256'], verify_frames=True)
    summary = read_json(local_path(f'{baseline.OUTPUT}/SUMMARY.json', must_exist=True))
    if summary['status'] != 'complete' or summary['data_manifest_sha256'] != manifest_sha:
        raise ValueError('The completed matched CIFAR10-DVS baseline is required.')
    controls = {row['seed']: row for row in summary['runs'] if row['model'] == model}

    source_sha = source_identity(normalized=True, extra=(
        *baseline.SOURCES, LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'datasets/cifar10dvs_spatial_shift.py',
    ))
    plans = []
    with pilot_protocol(manifest_sha, version=VERSION, seeds=spatial.SEEDS, source_sha=source_sha):
        for seed in spatial.SEEDS:
            control_dir = local_path(f'{baseline.OUTPUT}/{model}/{DATASET}/seed_{seed}', must_exist=True)
            control_path = control_dir / 'TEST_RESULTS.json'
            control = read_json(control_path)
            control_config = control_dir / 'FULL_RUN_CONFIG.json'
            if (control != controls.get(seed) or control['status'] != 'complete'
                    or control['dataset'] != DATASET or control['manifest_sha256'] != manifest_sha
                    or sha256(control_config) != control['config_sha256']):
                raise ValueError(f'Incompatible unaugmented validation reference: {control_dir}')

            anchor_dir = local_path(f'{spatial.OUTPUT}/{spatial.MODEL}/{DATASET}/seed_{seed}', must_exist=True)
            anchor_path = anchor_dir / spatial.RESULT
            anchor = read_json(anchor_path)
            anchor_config = anchor_dir / 'FULL_RUN_CONFIG.json'
            if (anchor['study'] != spatial.VERSION or anchor['seed'] != seed
                    or anchor['manifest_sha256'] != manifest_sha or anchor['max_shift'] != spatial.MAX_SHIFT
                    or sha256(anchor_config) != anchor['hashes']['FULL_RUN_CONFIG.json']):
                raise ValueError(f'Incompatible augmented SE-adLIF reference: {anchor_dir}')
            reference = read_json(anchor_config)
            deviations = [f'model_variant={model}', *reference['paper_baseline_deviations']]
            runner.PROTOCOL[DATASET].update({
                'dataset._target_': spatial.DATA_TARGET,
                'dataset.augmentation_seed': seed,
                'dataset.max_shift': spatial.MAX_SHIFT,
                'run_test': False,
                'paper_baseline_deviations': deviations,
                'launcher_script': LAUNCHER,
            })
            plan = runner.build_plan(model, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
            config = plan['config']
            expected = read_json(control_config)
            expected.update(logdir=f'{OUTPUT}/{model}/{DATASET}/seed_{seed}', launcher_logdir=OUTPUT,
                            launcher_script=LAUNCHER, evaluation_protocol=VERSION, run_test=False,
                            paper_baseline_deviations=deviations, cifar10dvs_pilot_source_sha256=source_sha)
            expected['dataset'].update(_target_=spatial.DATA_TARGET, augmentation_seed=seed, max_shift=spatial.MAX_SHIFT)
            if config != expected or config['run_test'] is not False or config['init_ckpt_path'] is not None:
                raise ValueError(f'{model}, seed {seed} differs from its unaugmented configuration.')

            # Keep all shared settings and layer dimensions the same as the augmented SE-adLIF runs.
            shared = deepcopy(reference)
            model_fields = ('exp_name', 'model_variant', 'run_mode', 'logdir', 'launcher_logdir', 'launcher_script',
                            'evaluation_protocol', 'paper_baseline_deviations', 'cifar10dvs_pilot_source_sha256')
            shared.update({key: config[key] for key in model_fields})
            for layer in ('l1', 'l2'):
                shared[layer]['cell'] = config[layer]['cell']
                shared[layer].update({key: value for key, value in config[layer].items() if key not in shared[layer]})
            if shared != config:
                raise ValueError(f'{model}, seed {seed} differs from the shared two-pixel configuration.')
            plan['overrides'] = [
                f'hydra.run.dir={json.dumps(config["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
                for arg in plan['overrides']
            ]
            plan['identity'] = dict(
                study=VERSION, model=model, seed=seed, max_shift=spatial.MAX_SHIFT, manifest_sha256=manifest_sha,
                unaugmented_reference=dict(path=portable_path(control_path), sha256=sha256(control_path),
                                           validation_accuracy=control['val_acc']),
                augmented_se_adlif_reference=dict(path=portable_path(anchor_path), sha256=sha256(anchor_path),
                                                   validation_accuracy=anchor['validation_accuracy']),
            )
            plans.append(plan)
    return plans


def inspect_plan(plan):
    status = spatial.inspect_plan(plan)
    if status == 'complete':
        path = plan['directory'] / spatial.RESULT
        record = read_json(path)
        if any(record.get(key) != value for key, value in plan['identity'].items()):
            raise ValueError(f'Result identity changed: {path}')
    return status


def publish_result(plan):
    directory, config = plan['directory'], plan['config']
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
    best, score = checkpoint_selection(last, directory)
    epoch = load_run_checkpoint(best, config)['epoch']
    accuracy, loss, maximum = selected_metrics(directory, config, epoch)
    if last['epoch'] + 1 != config['n_epochs'] or accuracy != maximum or not math.isclose(accuracy, score, abs_tol=1e-7):
        raise ValueError(f'Checkpoints disagree with the complete validation history: {directory}')
    atomic_json(directory / spatial.RESULT, dict(
        **plan['identity'], validation_accuracy=accuracy, validation_ce=loss, selected_epoch=epoch,
        best_checkpoint=portable_path(best), hashes=fingerprint_files(directory, best),
    ))
    print(f'{config["model_variant"]} seed {plan["seed"]}: validation accuracy {accuracy:.2%}.')


def train(plan, status):
    directory, config = plan['directory'], plan['config']
    if status == 'complete':
        return
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'FULL_RUN_CONFIG.json'
    if not config_path.exists():
        atomic_json(config_path, config)
    if status == 'resume' and len(validation_rows(directory, config)) == config['n_epochs']:
        publish_result(plan)
        return
    overrides = list(plan['overrides'])
    if status == 'resume':
        overrides.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    write_provenance(directory, ROOT)
    subprocess.run([sys.executable, str(ROOT / 'run.py'), *overrides], cwd=ROOT, check=True)
    publish_result(plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    model = MODELS[args.model]
    try:
        plans = build_plans(model)
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        if args.check_only:
            for plan in plans:
                print(f'{portable_path(plan["directory"])} | {inspect_plan(plan)}')
            print(f'Cache and matched configurations verified. CUDA device: {torch.cuda.get_device_name(0)}.')
            return
        with study_lock(local_path(OUTPUT) / model):
            statuses = [inspect_plan(plan) for plan in plans]
            for plan, status in zip(plans, statuses):
                print(f'{portable_path(plan["directory"])} | {status}', flush=True)
                train(plan, status)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
