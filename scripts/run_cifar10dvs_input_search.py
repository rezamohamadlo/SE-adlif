"""PC3 validation-only search with the pooled DTH channel-dropout control."""

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

import run as training
import runner
from extended_seed_study import atomic_json, study_lock, validation_rows, write_provenance
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts import run_cifar10dvs_dth_channel_dropout as pilot
from scripts import run_cifar10dvs_dth_pooled_refinement as refinement
from scripts import run_cifar10dvs_spatial_shift_models as shift_models
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, pilot_protocol, source_identity


VERSION = 'cifar10dvs_search_input_v1'
OUTPUT = f'results/experiments/{VERSION}'
LAUNCHER = 'scripts/run_cifar10dvs_input_search.py'
AFFINE_TARGET = 'datasets.cifar10dvs_input_search.AffineCIFAR10DVS'
SURFACE_TARGET = 'datasets.cifar10dvs_input_search.TemporalSurfaceCIFAR10DVS'
RATE_TARGET = 'datasets.cifar10dvs_input_search.TemporalRateCIFAR10DVS'
AFFINE_VARIANTS = {
    'rotate10': (10.0, 0.0),
    'scale10': (0.0, 0.1),
    'scale20': (0.0, 0.2),
    'rotate_scale10': (10.0, 0.1),
}
SURFACE_VARIANTS = {'surface50': 0.5}
RATE_VARIANTS = {'timewarp10': 0.1}
MIXUP_VARIANTS = {'mixup02': 0.2, 'mixup01': 0.1, 'mixup005': 0.05}
VARIANTS = {**AFFINE_VARIANTS, **SURFACE_VARIANTS, **RATE_VARIANTS, **MIXUP_VARIANTS}
METADATA = {'logdir', 'launcher_logdir', 'launcher_script', 'evaluation_protocol',
            'paper_baseline_deviations', 'cifar10dvs_pilot_source_sha256',
            'cifar10dvs_input_variant', 'cifar10dvs_screen_variant',
            'cifar10dvs_refinement_variant', 'ckpt_path', 'device', 'datadir', 'cachedir'}


def scientific_identity(config):
    settings = deepcopy({key: value for key, value in config.items() if key not in METADATA})
    settings['dataset'].pop('data_path', None)
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def mixup_batch(inputs, targets, alpha, seed, epoch, batch_idx):
    """Mix complete paired recordings using an RNG independent of model dropout."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, batch_idx]))
    weight = float(rng.beta(alpha, alpha))
    weight = max(weight, 1 - weight)
    permutation = torch.as_tensor(rng.permutation(inputs.shape[0]), device=inputs.device)
    return weight * inputs + (1 - weight) * inputs[permutation], targets[permutation], weight


class DTHWithMixup(pilot.DTHWithChannelDropout):
    """The same model and optimizer, with weighted paired-target supervised CE."""

    def training_step(self, batch, batch_idx):
        inputs, targets, block_idx = batch
        if (targets.shape != (inputs.shape[0], 2) or not torch.all(targets[:, 0] == -1)
                or not torch.all(targets[:, 1] >= 0) or not torch.all(block_idx == 1)):
            raise ValueError('Mixup requires one full-record target and equal complete masks.')
        cfg = self.hparams.cfg
        mixed, paired_targets, weight = mixup_batch(inputs, targets, cfg.cifar10dvs_mixup_alpha,
                                                   cfg.random_seed, self.current_epoch, batch_idx)
        outputs, primary_loss, _ = self.process_predictions_and_compute_losses(self(mixed), targets, block_idx)
        # The collator prepends the ignored block-zero target. Use only block one.
        logits = outputs.reshape(len(inputs), 2, -1)[:, 1, :]
        paired_loss = self.loss(logits.float(), paired_targets[:, 1].long())
        loss = weight * primary_loss + (1 - weight) * paired_loss
        prediction = logits.argmax(dim=-1)
        primary_correct = (prediction == targets[:, 1]).float()
        paired_correct = (prediction == paired_targets[:, 1]).float()
        accuracy = (weight * primary_correct + (1 - weight) * paired_correct).mean()
        self.log('train_acc', accuracy, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(inputs))
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(inputs))
        return loss


def build_plan(variant):
    reference = pilot.build_plan()
    evidence = refinement.read_completion(reference)
    control = reference['config']
    if variant in AFFINE_VARIANTS:
        angle, scale = AFFINE_VARIANTS[variant]
        changes = {'dataset._target_': AFFINE_TARGET, 'dataset.rotation_degrees': angle,
                   'dataset.scale_fraction': scale}
        description = (f'train-only recording-coherent uniform rotation +/-{angle:g} degrees and '
                       f'isotropic scale in [{1-scale:g}, {1+scale:g}]; nearest-neighbor zero fill; '
                       'original two-pixel shift draws retained and applied after affine transform')
    elif variant in SURFACE_VARIANTS:
        decay = SURFACE_VARIANTS[variant]
        changes = {'dataset._target_': SURFACE_TARGET, 'dataset.surface_decay': decay}
        description = (f'training and validation causal occupancy surface: s[0]=x[0]; '
                       f's[t]=max(x[t], {decay:g}*s[t-1]) independently per pixel and polarity; '
                       'original 48 steps and two-pixel train-only shift')
    elif variant in RATE_VARIANTS:
        scale = RATE_VARIANTS[variant]
        changes = {'dataset._target_': RATE_TARGET, 'dataset.temporal_scale_fraction': scale}
        description = (f'train-only recording-coherent temporal scaling in [{1-scale:g}, {1+scale:g}] '
                       'about recording center; forward-map occupied bins with nearest rounding and OR collisions; '
                       'drop out-of-range bins, zero-fill empty bins, retain original 48 steps and two-pixel shift')
    else:
        alpha = MIXUP_VARIANTS[variant]
        changes = {'dataset._target_': control['dataset']['_target_'], 'cifar10dvs_mixup_alpha': alpha}
        description = (f'train-only recording Mixup: batch pairing, Beta({alpha:g},{alpha:g}) weight symmetrized '
                       'toward the primary recording; weighted two-target CE; original two-pixel shift; '
                       'ordinary hard-label validation CE and accuracy')
    deviations = [*control['paper_baseline_deviations'], description]
    source_sha = source_identity(normalized=True, extra=(
        *shift_models.baseline.SOURCES, LAUNCHER, pilot.LAUNCHER, pilot.screen.LAUNCHER,
        shift_models.LAUNCHER, 'scripts/run_cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_dropout.py', 'datasets/cifar10dvs_spatial_shift.py',
        'datasets/cifar10dvs_input_search.py',
    ))
    manifest_sha = control['dataset']['manifest_sha256']
    variant_root = f'{OUTPUT}/{variant}'
    with pilot_protocol(manifest_sha, version=VERSION, seeds=(pilot.SEED,), source_sha=source_sha):
        runner.RUN_LOGDIR = variant_root
        runner.PROTOCOL[DATASET].update({
            'dataset.augmentation_seed': pilot.SEED, 'dataset.max_shift': 2,
            'run_test': False, 'paper_baseline_deviations': deviations, 'launcher_script': LAUNCHER,
            'cifar10dvs_screen_variant': pilot.VARIANT, 'cifar10dvs_stem': pilot.VARIANT,
            'cifar10dvs_channel_dropout': pilot.DROPOUT, 'cifar10dvs_input_variant': variant,
            **changes,
        })
        plan = runner.build_plan(pilot.MODEL, seeds=(pilot.SEED,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(control)
    expected.update(logdir=portable_path(plan['directory']), launcher_logdir=variant_root,
                    launcher_script=LAUNCHER, evaluation_protocol=VERSION, paper_baseline_deviations=deviations,
                    cifar10dvs_pilot_source_sha256=source_sha, cifar10dvs_input_variant=variant)
    for key, value in changes.items():
        if key.startswith('dataset.'):
            expected['dataset'][key.removeprefix('dataset.')] = value
        else:
            expected[key] = value
    if expected != plan['config'] or expected['run_test'] or expected['init_ckpt_path']:
        raise ValueError('Candidate differs from the reference beyond the declared input changes.')
    if (plan['directory'] / shift_models.spatial.RESULT).is_file():
        # Completed candidates retain the source fingerprint used during execution.
        frozen = read_json(plan['directory'] / 'FULL_RUN_CONFIG.json')
        if {**frozen, 'cifar10dvs_pilot_source_sha256': source_sha} != expected:
            raise ValueError('Completed candidate has different scientific settings.')
        plan['config'] = frozen
    plan['overrides'] = [f'hydra.run.dir={json.dumps(expected["logdir"])}' if arg.startswith('hydra.run.dir=')
                         else arg for arg in plan['overrides']]
    plan['identity'] = dict(study=VERSION, variant=variant, model=pilot.MODEL, seed=pilot.SEED,
                            max_shift=2, completed_epochs=expected['n_epochs'], manifest_sha256=manifest_sha,
                            scientific_config_sha256=scientific_identity(expected),
                            matched_reference={key: evidence[key] for key in ('path', 'sha256', 'validation_accuracy')})
    return plan


def check_duplicates(plan):
    for path in (ROOT / 'results/experiments').glob('cifar10dvs*/**/FULL_RUN_CONFIG.json'):
        config = read_json(path)
        failed_root = local_path(OUTPUT) / 'failed_attempts'
        if (path.is_relative_to(failed_root) and (path.parent / 'STARTUP_FAILURE.json').is_file()
                and not (path.parent / 'ckpt/last.ckpt').is_file() and not validation_rows(path.parent, config)):
            continue
        if path.parent != plan['directory'] and scientific_identity(config) == plan['identity']['scientific_config_sha256']:
            raise ValueError(f'Scientific configuration already registered: {portable_path(path)}')


@hydra.main(config_path='../config', config_name='main', version_base=None)
def run_worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    variant = resolved['cifar10dvs_input_variant']
    if variant not in VARIANTS:
        raise ValueError('Unregistered input configuration.')
    directory = local_path(f'{OUTPUT}/{variant}/{pilot.MODEL}/{DATASET}/seed_{pilot.SEED}')
    frozen = read_json(directory / 'FULL_RUN_CONFIG.json')
    resume = resolved.pop('ckpt_path')
    frozen.pop('ckpt_path')
    if (resolved != frozen or local_path(resolved['logdir']) != directory or Path.cwd().resolve() != directory
            or resolved['evaluation_protocol'] != VERSION or resolved['run_test'] is not False
            or resolved['init_ckpt_path'] or resolved.get('evaluation') or resolved.get('evaluation_file')):
        raise ValueError('Worker configuration disagrees with frozen validation-only plan.')
    if resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt':
        raise ValueError('Resume is restricted to this candidate’s last checkpoint.')
    model_class = DTHWithMixup if variant in MIXUP_VARIANTS else pilot.DTHWithChannelDropout
    with patch.object(training, 'MLPSNN', model_class):
        training.main(cfg)


def publish_details(plan, runtime_path):
    directory = plan['directory']
    record = read_json(directory / shift_models.spatial.RESULT)
    epoch = record['selected_epoch']
    with (directory / METRICS).open(newline='', encoding='utf-8') as stream:
        rows = [row for row in csv.DictReader(stream) if row.get('train_acc_epoch') and int(row['epoch']) == epoch]
    train, = rows
    # Instantiate only to count parameters; no model forward or training.
    model = pilot.DTHWithChannelDropout(OmegaConf.create(plan['config']))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    del model
    record.update(train_accuracy=float(train['train_acc_epoch']), train_ce=float(train['train_loss_epoch']),
                  total_parameters=parameter_count,
                  runtime_seconds=sum(row['elapsed_seconds'] for row in read_json(runtime_path)),
                  delta_reference_pp=100 * (record['validation_accuracy'] - record['matched_reference']['validation_accuracy']),
                  status='verified', epoch_index_base=0)
    if plan['identity']['variant'] in MIXUP_VARIANTS:
        record['train_accuracy_definition'] = 'mean target-weighted correctness on mixed training recordings'
        record['train_ce_definition'] = 'mean weighted two-hard-target CE on mixed training recordings'
    atomic_json(directory / shift_models.spatial.RESULT, record)


def train(plan, status):
    directory, config = plan['directory'], plan['config']
    runtime_path = directory.parents[2] / 'RUNTIME.json'
    if status != 'complete':
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / 'FULL_RUN_CONFIG.json'
        if not config_path.exists():
            atomic_json(config_path, config)
        overrides = list(plan['overrides'])
        if status == 'resume':
            overrides.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
        if len(validation_rows(directory, config)) < config['n_epochs']:
            write_provenance(directory, ROOT)
            started = datetime.now(timezone.utc).isoformat()
            t0 = time.monotonic()
            exit_code = None
            try:
                result = subprocess.run([sys.executable, '-m', 'scripts.run_cifar10dvs_input_search', '--worker', *overrides], cwd=ROOT)
                exit_code = result.returncode
                result.check_returncode()
            finally:
                sessions = read_json(runtime_path) if runtime_path.exists() else []
                sessions.append(dict(started_utc=started, elapsed_seconds=time.monotonic()-t0, exit_code=exit_code))
                atomic_json(runtime_path, sessions)
        shift_models.publish_result(plan)
    if shift_models.inspect_plan(plan) != 'complete':
        raise ValueError('Completion verification failed.')
    if read_json(directory / shift_models.spatial.RESULT).get('status') == 'verified':
        return
    publish_details(plan, runtime_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', required=True, choices=VARIANTS)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    plan = build_plan(args.variant)
    check_duplicates(plan)
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required.')
    status = shift_models.inspect_plan(plan)
    print(f'{portable_path(plan["directory"])} | {status} | {plan["identity"]["scientific_config_sha256"]}', flush=True)
    if args.check_only:
        print(json.dumps(plan['config'], indent=2, sort_keys=True))
        return
    with study_lock(local_path(OUTPUT)):
        train(plan, shift_models.inspect_plan(plan))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        run_worker()
    else:
        main()
