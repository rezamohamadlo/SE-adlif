"""Run one registered, validation-only CIFAR10-DVS optimization trial."""

import argparse
from copy import deepcopy
from datetime import datetime
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch

import run as training
import runner
from datasets.cifar10dvs import sha256
from extended_seed_study import atomic_json, study_lock, validation_rows, write_provenance
from models.ours.label_smoothing import TrainingOnlyLabelSmoothingLoss
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import run_cifar10dvs_dth_pooled_refinement as refinement
from scripts import run_cifar10dvs_dth_channel_dropout as pilot
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, pilot_protocol, source_identity


VERSION = 'cifar10dvs_search_optimization_v1'
OUTPUT = f'results/experiments/{VERSION}'
MODULE = 'scripts.run_cifar10dvs_optimization_search'
LAUNCHER = MODULE.replace('.', '/') + '.py'
RESULT = refinement.shift_models.spatial.RESULT
MODEL, SEED = pilot.MODEL, pilot.SEED
OPTIMIZATION = 'cifar10dvs_optimization'
SMOOTHING = 'cifar10dvs_optimization_label_smoothing'
NONSCIENTIFIC = {
    'logdir', 'launcher_logdir', 'launcher_script', 'evaluation_protocol', 'datadir', 'cachedir',
    'device', 'paper_baseline', 'paper_baseline_deviations', 'cifar10dvs_pilot_source_sha256',
    'cifar10dvs_refinement_variant', 'cifar10dvs_optimization_trial', 'cifar10dvs_trial_sha256',
}
DEFAULT_OPTIMIZATION = dict(warmup_epochs=0, decay_epoch=None, decay_factor=1.0, stem_weight_decay=0.0)


class OptimizedPooledDTH(pilot.DTHWithChannelDropout):
    def configure_optimizers(self):
        setup = super().configure_optimizers()
        options = self.hparams.cfg[OPTIMIZATION]
        optimizer = setup['optimizer']
        if options.stem_weight_decay:
            kernels = [self.spatial_stem[index].weight for index in (0, 2)]
            kernel_ids = {id(parameter) for parameter in kernels}
            remainder = [parameter for parameter in self.parameters() if id(parameter) not in kernel_ids]
            optimizer = torch.optim.AdamW([
                {'params': kernels, 'weight_decay': options.stem_weight_decay},
                {'params': remainder, 'weight_decay': 0.0},
            ], **setup['optimizer'].defaults)
            setup['optimizer'] = optimizer
            setup['lr_scheduler']['scheduler'] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode=self.tracking_mode, factor=self.factor, patience=self.patience,
            )
        if options.warmup_epochs or options.decay_epoch is not None:
            def lr_scale(epoch):
                warmup = min(1.0, (epoch + 1) / options.warmup_epochs) if options.warmup_epochs else 1.0
                decay = options.decay_factor if options.decay_epoch is not None and epoch >= options.decay_epoch else 1.0
                return warmup * decay

            setup['lr_scheduler'] = {
                'scheduler': torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale), 'interval': 'epoch',
            }
        return setup


class LabelSmoothedPooledDTH(OptimizedPooledDTH):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.loss = TrainingOnlyLabelSmoothingLoss(cfg[SMOOTHING], self.ignore_target_idx)

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        self.log('train_hard_ce', self.loss.last_hard_ce, on_step=False, on_epoch=True,
                 batch_size=batch[0].shape[0])
        return loss


def directory_for(name):
    if not re.fullmatch(r'[a-z0-9_]+', name):
        raise ValueError(f'Invalid trial name: {name}')
    return local_path(f'{OUTPUT}/{name}/{MODEL}/{DATASET}/seed_{SEED}')


def scientific_identity(config):
    scientific = {key: value for key, value in deepcopy(config).items() if key not in NONSCIENTIFIC}
    scientific['dataset'].pop('data_path', None)
    if 'cifar10dvs_lr_drop_epoch' in scientific:
        scientific[OPTIMIZATION] = {
            **DEFAULT_OPTIMIZATION, 'decay_epoch': scientific.pop('cifar10dvs_lr_drop_epoch'),
            'decay_factor': scientific.pop('cifar10dvs_lr_drop_factor'),
        }
    scientific.setdefault(OPTIMIZATION, DEFAULT_OPTIMIZATION)
    return hashlib.sha256(json.dumps(scientific, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def build_plan(name, trial, *, frozen_source=None):
    reference = pilot.build_plan()
    evidence = refinement.read_completion(reference)
    control = reference['config']
    manifest_sha = control['dataset']['manifest_sha256']
    directory = directory_for(name)
    changes = {key: trial[key] for key in ('lr', 'n_epochs') if key in trial}
    options = {**DEFAULT_OPTIMIZATION, **trial.get('optimization', {})}
    epochs = changes.get('n_epochs', control['n_epochs'])
    lr = changes.get('lr', control['lr'])
    decay_epoch = options['decay_epoch']
    if (set(options) != set(DEFAULT_OPTIMIZATION) or type(epochs) is not int or epochs < 1
            or not math.isfinite(lr) or lr <= 0
            or type(options['warmup_epochs']) is not int or not 0 <= options['warmup_epochs'] < epochs
            or not 0 < options['decay_factor'] <= 1
            or (decay_epoch is None and options['decay_factor'] != 1)
            or (decay_epoch is not None and (type(decay_epoch) is not int
                or not max(1, options['warmup_epochs']) <= decay_epoch < epochs or options['decay_factor'] == 1))
            or not math.isfinite(options['stem_weight_decay']) or options['stem_weight_decay'] < 0):
        raise ValueError(f'Invalid optimizer or schedule in {name}')
    changes.update({OPTIMIZATION: options})
    smoothing = trial.get('label_smoothing')
    if smoothing is not None:
        if type(smoothing) not in (int, float) or not math.isfinite(smoothing) or not 0 < smoothing < 1:
            raise ValueError(f'Invalid train-only label smoothing in {name}')
        changes[SMOOTHING] = smoothing
    identifier = scientific_identity({**control, **changes})
    if identifier == scientific_identity(control):
        raise ValueError('This trial duplicates the matched reference.')
    source_sha = frozen_source or source_identity(normalized=True, extra=(
        *refinement.shift_models.baseline.SOURCES, LAUNCHER, pilot.LAUNCHER, pilot.screen.LAUNCHER,
        refinement.shift_models.LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'datasets/cifar10dvs_spatial_shift.py',
        'models/ours/label_smoothing.py',
    ))
    deviations = [*control['paper_baseline_deviations'], trial['deviation']]
    variant_root = f'{OUTPUT}/{name}'
    settings = {'cifar10dvs_optimization_trial': name, 'cifar10dvs_trial_sha256': identifier, **changes}
    overrides = {key: value for key, value in settings.items() if key != OPTIMIZATION}
    overrides.update({f'{OPTIMIZATION}.{key}': value for key, value in options.items()})
    with pilot_protocol(manifest_sha, version=VERSION, seeds=(SEED,), source_sha=source_sha):
        runner.RUN_LOGDIR = variant_root
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': control['dataset']['_target_'],
            'dataset.augmentation_seed': control['dataset']['augmentation_seed'],
            'dataset.max_shift': control['dataset']['max_shift'],
            'run_test': False, 'paper_baseline_deviations': deviations, 'launcher_script': LAUNCHER,
            'cifar10dvs_screen_variant': pilot.VARIANT, 'cifar10dvs_stem': pilot.VARIANT,
            'cifar10dvs_channel_dropout': pilot.DROPOUT, **overrides,
        })
        plan = runner.build_plan(MODEL, seeds=(SEED,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = dict(control, logdir=portable_path(directory), launcher_logdir=variant_root,
                    launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha, **settings)
    if plan['config'] != expected or scientific_identity(expected) != identifier:
        raise ValueError('Resolved configuration differs from the declared optimization change.')
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(expected["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    plan['identity'] = dict(
        study=VERSION, variant=name, scientific_config_sha256=identifier, model=MODEL, seed=SEED,
        completed_epochs=epochs, manifest_sha256=manifest_sha, channel_dropout=pilot.DROPOUT,
        pooled_dropout_reference={key: evidence[key] for key in ('path', 'sha256', 'validation_accuracy')},
    )
    return plan


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    directory = directory_for(resolved['cifar10dvs_optimization_trial'])
    if local_path(resolved['logdir']) != directory or Path.cwd().resolve() != directory:
        raise ValueError('The worker can only write to its registered directory.')
    frozen = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if (resolved != frozen or resolved['evaluation_protocol'] != VERSION or resolved['run_test'] is not False
            or resolved['init_ckpt_path'] is not None or resolved.get('evaluation') or resolved.get('evaluation_file')
            or resolved['random_seed'] != SEED or resolved['cifar10dvs_stem'] != pilot.VARIANT):
        raise ValueError('The worker configuration differs from the frozen validation-only plan.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume must use the current trial’s own last checkpoint.')
    model_class = LabelSmoothedPooledDTH if cfg.get(SMOOTHING) else OptimizedPooledDTH
    with patch.object(training, 'MLPSNN', model_class):
        training.main(cfg)


def check_duplicates(plan):
    config = plan['config']
    identifier = plan['identity']['scientific_config_sha256']
    experiment_root = local_path('results/experiments')
    for path in experiment_root.glob('cifar10dvs*/**/FULL_RUN_CONFIG.json'):
        if path.parent != plan['directory'] and scientific_identity(read_json(path)) == identifier:
            raise ValueError(f'Trial duplicates {portable_path(path)}')
    for path in experiment_root.glob('cifar10dvs*/REGISTERED_PLANS/*.json'):
        other = read_json(path)['config']
        if other['logdir'] != config['logdir'] and scientific_identity(other) == identifier:
            raise ValueError(f'Trial duplicates {portable_path(path)}')


def inspect_plan(plan):
    directory = plan['directory']
    if directory.exists() and not (directory / 'ckpt/last.ckpt').exists() and not (directory / RESULT).exists():
        existing = {path.name for path in directory.iterdir()}
        if existing <= {'FULL_RUN_CONFIG.json', 'LAUNCH_ENVIRONMENTS.json', 'ATTEMPTS.json', 'attempt_logs'}:
            frozen = directory / 'FULL_RUN_CONFIG.json'
            if frozen.exists() and read_json(frozen) != plan['config']:
                raise ValueError('The saved trial configuration differs from the registered configuration.')
            return 'new'
    return refinement.shift_models.inspect_plan(plan)


def register(plan, trial, path):
    check_duplicates(plan)
    record = dict(config=plan['config'], identity=plan['identity'], rationale=trial['rationale'],
                  estimate_minutes=trial['estimate_minutes'],
                  authorization='Task-specific PC2 request authorizes training, analysis, commits and pushes.')
    if path.exists() and read_json(path) != record:
        raise ValueError(f'Registration changed: {portable_path(path)}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, record)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def run_attempt(plan, status, registration):
    directory = plan['directory']
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'FULL_RUN_CONFIG.json'
    if not config_path.exists():
        atomic_json(config_path, plan['config'])
    overrides = list(plan['overrides'])
    if status == 'resume':
        if len(validation_rows(directory, plan['config'])) == plan['config']['n_epochs']:
            return
        overrides.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    write_provenance(directory, ROOT)
    path = directory / 'ATTEMPTS.json'
    attempts = read_json(path) if path.exists() else []
    if any(entry['status'] == 'running' for entry in attempts):
        raise ValueError('An unclosed attempt requires process and checkpoint inspection before resuming.')
    log = directory / 'attempt_logs' / f'attempt_{len(attempts) + 1:02d}.log'
    log.parent.mkdir(exist_ok=True)
    attempt = dict(started_at=timestamp(), ended_at=None, elapsed_seconds=None, status='running',
                   mode='full_resume' if status == 'resume' else 'fresh', dataset=DATASET, model=MODEL, seed=SEED,
                   gpu=torch.cuda.get_device_name(0), estimated_minutes=read_json(registration)['estimate_minutes'],
                   launcher_pid=os.getpid(), log=portable_path(log))
    attempts.append(attempt)
    atomic_json(path, attempts)
    started = perf_counter()
    try:
        with log.open('xb') as stream:
            process = subprocess.Popen([sys.executable, '-u', '-m', MODULE, '--worker', *overrides],
                                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            attempt['worker_pid'] = process.pid
            atomic_json(path, attempts)
            code = process.wait()
        attempt['exit_code'] = code
        if code:
            raise RuntimeError(f'Training worker exited with code {code}. See {portable_path(log)}.')
        attempt['status'] = 'completed'
    finally:
        if attempt['status'] == 'running':
            attempt['status'] = 'failed'
        attempt.update(ended_at=timestamp(), elapsed_seconds=round(perf_counter() - started, 3))
        atomic_json(path, attempts)


def summarize(plan):
    directory = plan['directory']
    receipt = read_json(directory / RESULT)
    epoch = receipt['selected_epoch']
    with (directory / METRICS).open(encoding='utf-8', newline='') as stream:
        selected = [row for row in csv.DictReader(stream) if row.get('epoch') and float(row['epoch']) == epoch]
    matches = [row for row in selected if row.get('train_acc_epoch')]
    if len(matches) != 1:
        raise ValueError('Could not identify one training metric row for the selected epoch.')
    smoothing_metrics = {}
    if plan['config'].get(SMOOTHING):
        hard_ce = [float(row['train_hard_ce']) for row in selected if row.get('train_hard_ce')]
        if len(hard_ce) != 1 or not math.isfinite(hard_ce[0]):
            raise ValueError('Missing selected-epoch hard-label CE for the label smoothing trial.')
        smoothing_metrics = {'train_hard_ce': hard_ce[0], 'training_label_smoothing': plan['config'][SMOOTHING]}
    summary = directory / 'TRAINING_SUMMARY.md'
    parameters = re.search(r'\| Total parameters \| \*\*([\d,]+)\*\* \|', summary.read_text(encoding='utf-8'))
    if not parameters:
        raise ValueError('Training summary lacks the total parameter count.')
    attempts = read_json(directory / 'ATTEMPTS.json')
    validated = refinement.read_completion(plan)
    prior = local_path(f'{refinement.OUTPUT}/late_lr_drop_60/{MODEL}/{DATASET}/seed_{SEED}/{RESULT}', must_exist=True)
    best_prior = read_json(prior)
    validation_accuracy = validated['validation_accuracy']
    atomic_json(directory / 'OPTIMIZATION_RESULT.json', dict(
        **receipt, verification=dict(path=validated['path'], sha256=validated['sha256'],
                                    full_artifacts=validated['full_artifacts'], training_summary_sha256=sha256(summary)),
        train_accuracy=float(matches[0]['train_acc_epoch']), train_ce=float(matches[0]['train_loss_epoch']),
        parameters=int(parameters[1].replace(',', '')), training_elapsed_seconds=sum(
            attempt['elapsed_seconds'] for attempt in attempts if attempt['elapsed_seconds'] is not None),
        gain_vs_matched_pp=100 * (validation_accuracy - receipt['pooled_dropout_reference']['validation_accuracy']),
        prior_best=dict(path=portable_path(prior), sha256=sha256(prior), epochs=best_prior['completed_epochs'],
                        accuracy=best_prior['validation_accuracy']),
        gain_vs_prior_best_pp=100 * (validation_accuracy - best_prior['validation_accuracy']), **smoothing_metrics,
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--register', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        trial = read_json(local_path(f'{OUTPUT}/TRIALS.json'))[args.trial]
        registration = local_path(f'{OUTPUT}/REGISTERED_PLANS/{args.trial}.json')
        registered = read_json(registration) if args.verify_only else None
        frozen_source = registered['config']['cifar10dvs_pilot_source_sha256'] if registered else None
        plan = build_plan(args.trial, trial, frozen_source=frozen_source)
        if args.register:
            register(plan, trial, registration)
        elif args.verify_only:
            if registered['config'] != plan['config'] or registered['identity'] != plan['identity']:
                raise ValueError('The completed run disagrees with its original registration.')
            if inspect_plan(plan) != 'complete':
                raise ValueError('No completed local run to verify.')
            summarize(plan)
        elif args.check_only:
            check_duplicates(plan)
            print(f'{portable_path(plan["directory"])} | {inspect_plan(plan)} | '
                  f'{plan["identity"]["scientific_config_sha256"]}', flush=True)
            print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable"}')
        else:
            if not torch.cuda.is_available():
                raise ValueError('A CUDA device is required.')
            with study_lock(local_path(OUTPUT)):
                if not registration.exists() or read_json(registration)['config'] != plan['config']:
                    raise ValueError('Register this resolved configuration before launch.')
                check_duplicates(plan)
                status = inspect_plan(plan)
                if status != 'complete':
                    print(f'{portable_path(plan["directory"])} | {status}', flush=True)
                    run_attempt(plan, status, registration)
                    refinement.shift_models.publish_result(plan)
                summarize(plan)
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        run_worker()
    else:
        main()
