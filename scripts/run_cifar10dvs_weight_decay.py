"""Screen selective Adam weight decay against matched spatial-only runs."""

import argparse
from copy import deepcopy
import json
import math
import subprocess
import sys
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch

import run as training
import runner
from datasets.cifar10dvs import sha256
from extended_seed_study import (
    atomic_json, checkpoint_selection, load_run_checkpoint,
    read_provenance, study_lock, validation_rows, write_provenance,
)
from models.pl_module import MLPSNN
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import run_cifar10dvs_spatial_shift as spatial
from scripts.run_cifar10dvs_dropout import fingerprint_files, selected_metrics
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, pilot_protocol, source_identity


VERSION = 'cifar10dvs_weight_decay_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_weight_decay.py'
DECAY = 1e-4
REGULARIZED = ('l1.weight', 'l1.recurrent', 'l2.weight', 'l2.recurrent')


class WeightDecaySEAdLIF(MLPSNN):
    def configure_optimizers(self):
        cfg = self.hparams.cfg
        if cfg.scheduler != 'plateau' or tuple(cfg.weight_decay_parameters) != REGULARIZED:
            raise ValueError('The pilot requires the matched scheduler and four hidden weight matrices.')
        parameters = dict(self.named_parameters())
        decayed = [parameters[name] for name in REGULARIZED]
        if any(parameter.ndim != 2 or not parameter.requires_grad for parameter in decayed):
            raise ValueError('Weight decay applies only to the declared trainable matrices.')
        other = [parameter for name, parameter in parameters.items() if name not in REGULARIZED]
        optimizer = torch.optim.Adam([
            {'params': decayed, 'weight_decay': float(cfg.hidden_weight_decay)},
            {'params': other, 'weight_decay': 0.0},
        ], lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer, mode=self.tracking_mode, factor=self.factor, patience=self.patience,
        )
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'monitor': self.tracking_metric}}


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    directory = local_path(resolved['logdir'], must_exist=True)
    if not directory.is_relative_to(local_path(OUTPUT)):
        raise ValueError('The worker can only write inside the weight-decay study.')
    matched = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path', None)
    matched.pop('ckpt_path', None)
    if (resolved != matched or resolved['run_test'] is not False or resolved.get('evaluation')
            or resolved.get('evaluation_file') or resolved['hidden_weight_decay'] != DECAY
            or resolved['evaluation_protocol'] != VERSION):
        raise ValueError('The worker configuration differs from the frozen validation-only plan.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume must use this run’s last checkpoint.')
    # Inject the optimizer subclass in this process only. The shared training entry point is unchanged.
    with patch.object(training, 'MLPSNN', WeightDecaySEAdLIF):
        training.main(cfg)


def build_plan(seed):
    reference = spatial.build_plan(seed)
    if spatial.inspect_plan(reference) != 'complete':
        raise ValueError(f'The verified spatial-only run is required for seed {seed}.')
    receipt = reference['directory'] / spatial.RESULT
    control = reference['config']
    if control['scheduler'] != 'plateau' or (control['l1']['n_neurons'], control['l2']['n_neurons']) != (360, 360):
        raise ValueError('The pilot requires the frozen 360-neuron reference.')
    manifest_sha = control['dataset']['manifest_sha256']
    source_sha = source_identity(normalized=True, extra=(
        LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py', 'datasets/cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'extended_seed_study.py', 'evaluation_protocol.py',
    ))
    deviations = [*control['paper_baseline_deviations'], 'Adam weight decay 0.0001 on the hidden weight matrices']
    with pilot_protocol(manifest_sha, version=VERSION, seeds=spatial.SEEDS, source_sha=source_sha):
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': spatial.DATA_TARGET,
            'dataset.augmentation_seed': seed,
            'dataset.max_shift': spatial.MAX_SHIFT,
            'run_test': False,
            'hidden_weight_decay': DECAY,
            'weight_decay_parameters': list(REGULARIZED),
            'paper_baseline_deviations': deviations,
            'launcher_script': LAUNCHER,
        })
        plan = runner.build_plan(spatial.MODEL, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected.update(logdir=f'{OUTPUT}/{spatial.MODEL}/{DATASET}/seed_{seed}', launcher_logdir=OUTPUT,
                    launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha, hidden_weight_decay=DECAY,
                    weight_decay_parameters=list(REGULARIZED))
    config = plan['config']
    if config != expected or config['run_test'] is not False:
        different = sorted(key for key in expected.keys() | config.keys() if expected.get(key) != config.get(key))
        raise ValueError(f'Unexpected differences from the spatial-only run: {different}')
    plan['baseline_validation_accuracy'] = reference['baseline_validation_accuracy']
    plan['spatial_reference'] = dict(path=portable_path(receipt), sha256=sha256(receipt),
                                    validation_accuracy=read_json(receipt)['validation_accuracy'])
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(config["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    return plan


def publish_result(plan):
    directory, config = plan['directory'], plan['config']
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
    best, score = checkpoint_selection(last, directory)
    epoch = load_run_checkpoint(best, config)['epoch']
    accuracy, loss, maximum = selected_metrics(directory, config, epoch)
    groups = last['optimizer_states'][0]['param_groups']
    if ([group['weight_decay'] for group in groups] != [DECAY, 0.0]
            or len(groups[0]['params']) != len(REGULARIZED)):
        raise ValueError(f'The saved Adam state disagrees with selective weight decay: {directory}')
    if last['epoch'] + 1 != config['n_epochs'] or accuracy != maximum or not math.isclose(accuracy, score, abs_tol=1e-7):
        raise ValueError(f'Checkpoints disagree with the complete validation history: {directory}')
    atomic_json(directory / spatial.RESULT, dict(
        study=VERSION, seed=plan['seed'], max_shift=spatial.MAX_SHIFT,
        weight_decay=DECAY, weight_decay_parameters=list(REGULARIZED),
        manifest_sha256=config['dataset']['manifest_sha256'],
        validation_accuracy=accuracy, validation_ce=loss, selected_epoch=epoch,
        baseline_validation_accuracy=plan['baseline_validation_accuracy'], spatial_reference=plan['spatial_reference'],
        best_checkpoint=portable_path(best), hashes=fingerprint_files(directory, best),
    ))
    print(f'Seed {plan["seed"]}: validation accuracy {accuracy:.2%}. Saved {portable_path(directory / spatial.RESULT)}.')


def inspect_plan(plan):
    status = spatial.inspect_plan(plan)
    if status == 'complete':
        result = read_json(plan['directory'] / spatial.RESULT)
        if (result['study'] != VERSION or result['weight_decay'] != DECAY
                or result['weight_decay_parameters'] != list(REGULARIZED)
                or result['spatial_reference'] != plan['spatial_reference']):
            raise ValueError(f'The weight-decay result disagrees with the matched plan: {plan["directory"]}')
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
    subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_weight_decay', '--worker', *overrides],
                   cwd=ROOT, check=True)
    publish_result(plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=spatial.SEEDS)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.seed)
        if not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        if args.check_only:
            status = inspect_plan(plan)
            control = plan['spatial_reference']['validation_accuracy']
            print(f'{portable_path(plan["directory"])} | {status} | spatial-only reference {control:.2%}')
            print(f'Adam decay {DECAY:g} on four hidden weight matrices. Test disabled.')
            return
        with study_lock(local_path(OUTPUT)):
            train(plan)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        run_worker()
    else:
        main()
