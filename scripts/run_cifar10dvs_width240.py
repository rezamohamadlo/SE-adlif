"""Screen a narrower two-layer SE-adLIF against matched 360-neuron runs."""

import argparse
from copy import deepcopy
import json
import math
import re
import subprocess
import sys

import torch

import runner
from datasets.cifar10dvs import sha256
from extended_seed_study import (
    atomic_json, checkpoint_selection, load_run_checkpoint,
    read_provenance, study_lock, validation_rows, write_provenance,
)
from project_paths import ROOT, local_path, portable_path
from scripts import run_cifar10dvs_spatial_shift as spatial
from scripts.run_cifar10dvs_dropout import fingerprint_files, selected_metrics
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, pilot_protocol, source_identity


VERSION = 'cifar10dvs_width240_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_width240.py'
WIDTH = 240


def build_plan(seed):
    reference = spatial.build_plan(seed)
    if spatial.inspect_plan(reference) != 'complete':
        raise ValueError(f'The verified 360-neuron run is required for seed {seed}.')
    receipt = reference['directory'] / spatial.RESULT
    control = reference['config']
    if (control['l1']['n_neurons'], control['l2']['n_neurons']) != (360, 360):
        raise ValueError('The width pilot requires the frozen 360-neuron reference.')
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py', 'datasets/cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'extended_seed_study.py', 'evaluation_protocol.py',
    ))
    deviations = [*control['paper_baseline_deviations'], 'both recurrent hidden layers use 240 neurons']
    with pilot_protocol(manifest_sha, version=VERSION, seeds=spatial.SEEDS, source_sha=source_sha):
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': spatial.DATA_TARGET,
            'dataset.augmentation_seed': seed,
            'dataset.max_shift': spatial.MAX_SHIFT,
            'l1.n_neurons': WIDTH,
            'l2.n_neurons': WIDTH,
            'run_test': False,
            'paper_baseline_deviations': deviations,
            'launcher_script': LAUNCHER,
        })
        plan = runner.build_plan(spatial.MODEL, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected.update(logdir=f'{OUTPUT}/{spatial.MODEL}/{DATASET}/seed_{seed}', launcher_logdir=OUTPUT,
                    launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha)
    expected['l1']['n_neurons'] = WIDTH
    expected['l2'].update(input_size=WIDTH, n_neurons=WIDTH)
    expected['l_out']['input_size'] = WIDTH
    config = plan['config']
    if config != expected or config['run_test'] is not False:
        different = sorted(key for key in expected.keys() | config.keys() if expected.get(key) != config.get(key))
        raise ValueError(f'Unexpected differences from the spatial-only run: {different}')
    plan['baseline_validation_accuracy'] = reference['baseline_validation_accuracy']
    plan['width360_reference'] = dict(path=portable_path(receipt), sha256=sha256(receipt),
                                     validation_accuracy=read_json(receipt)['validation_accuracy'])
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(config["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    return plan


def parameter_counts(directory):
    summary = directory / 'TRAINING_SUMMARY.md'
    text = summary.read_text(encoding='utf-8')
    values = {}
    for label, key in (('Total parameters', 'total'), ('Trainable parameters', 'trainable')):
        match = re.search(rf'^\| {label} \| \*\*([\d,]+)\*\* \|$', text, flags=re.MULTILINE)
        if not match:
            raise ValueError(f'Missing {label.lower()}: {summary}')
        values[key] = int(match[1].replace(',', ''))
    return values


def publish_result(plan):
    directory, config = plan['directory'], plan['config']
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
    best, score = checkpoint_selection(last, directory)
    epoch = load_run_checkpoint(best, config)['epoch']
    accuracy, loss, maximum = selected_metrics(directory, config, epoch)
    if last['epoch'] + 1 != config['n_epochs'] or accuracy != maximum or not math.isclose(accuracy, score, abs_tol=1e-7):
        raise ValueError(f'Checkpoints disagree with the complete validation history: {directory}')
    parameters = parameter_counts(directory)
    reference = plan['width360_reference']
    reference_directory = local_path(reference['path'], must_exist=True).parent
    reference_parameters = parameter_counts(reference_directory)
    if not 0 < parameters['trainable'] <= parameters['total'] < reference_parameters['total']:
        raise ValueError(f'The saved parameter counts do not show the expected reduction: {directory}')
    # Keep the canonical spatial receipt fields compatible with its artifact verifier.
    atomic_json(directory / spatial.RESULT, dict(
        study=VERSION, seed=plan['seed'], max_shift=spatial.MAX_SHIFT, hidden_width=WIDTH,
        manifest_sha256=config['dataset']['manifest_sha256'],
        validation_accuracy=accuracy, validation_ce=loss, selected_epoch=epoch,
        baseline_validation_accuracy=plan['baseline_validation_accuracy'], width360_reference=reference,
        best_checkpoint=portable_path(best), hashes=fingerprint_files(directory, best),
        parameters=parameters, parameter_summary_sha256=sha256(directory / 'TRAINING_SUMMARY.md'),
        reference_parameters=reference_parameters,
    ))
    print(f'Seed {plan["seed"]}: validation accuracy {accuracy:.2%}, {parameters["total"]:,} parameters.')


def inspect_plan(plan):
    status = spatial.inspect_plan(plan)
    if status == 'complete':
        directory = plan['directory']
        record = read_json(directory / spatial.RESULT)
        if (record['study'] != VERSION or record['hidden_width'] != WIDTH
                or record['width360_reference'] != plan['width360_reference']
                or record['parameter_summary_sha256'] != sha256(directory / 'TRAINING_SUMMARY.md')
                or record['parameters'] != parameter_counts(directory)):
            raise ValueError(f'Width result disagrees with its reference or parameter evidence: {directory}')
    return status


def train(plan):
    directory, config = plan['directory'], plan['config']
    status = inspect_plan(plan)
    print(f'{portable_path(directory)} | {status}', flush=True)
    if status == 'complete':
        return
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'FULL_RUN_CONFIG.json'
    if not config_path.exists():
        atomic_json(config_path, config)
    if (directory / 'LAUNCH_ENVIRONMENTS.json').exists():
        read_provenance(directory, ROOT)
    overrides = list(plan['overrides'])
    if status == 'resume':
        if len(validation_rows(directory, config)) == config['n_epochs']:
            publish_result(plan)
            return
        overrides.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    write_provenance(directory, ROOT)
    subprocess.run([sys.executable, str(ROOT / 'run.py'), *overrides], cwd=ROOT, check=True)
    publish_result(plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=spatial.SEEDS, help='Omit to run both seeds sequentially.')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        plans = [build_plan(seed) for seed in ((args.seed,) if args.seed is not None else spatial.SEEDS)]
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        if args.check_only:
            for plan in plans:
                status = inspect_plan(plan)
                control = plan['width360_reference']['validation_accuracy']
                print(f'{portable_path(plan["directory"])} | {status} | 360-neuron reference {control:.2%}')
            print('Two 240-neuron hidden layers. Two-pixel training shifts. Test disabled.')
            return
        with study_lock(local_path(OUTPUT)):
            for plan in plans:
                train(plan)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
