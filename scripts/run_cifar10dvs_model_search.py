"""Time-limited, validation-only CIFAR10-DVS optimization for six models."""

import argparse
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean, stdev
import subprocess
import sys
import time
from unittest.mock import patch
import uuid

STARTED = time.time()

import hydra
from omegaconf import OmegaConf
import torch

import cifar10dvs_comparison as grid
import run as training
import runner
from datasets.cifar10dvs import read_manifest, sha256
from extended_seed_study import (
    atomic_json, checkpoint_selection, inspect_resume, load_run_checkpoint,
    read_provenance, reject_test_artifacts, study_lock, validation_rows, write_provenance,
)
from functional.temporal_consistency import temporal_js_loss
from models.pl_module import MLPSNN
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts.run_cifar10dvs_dropout import fingerprint_files, selected_metrics
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_input_search import DTHWithMixup
from scripts.run_cifar10dvs_optimization_search import DEFAULT_OPTIMIZATION, OptimizedPooledDTH
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, atomic_text, pilot_protocol, pilot_settings

VERSION = 'cifar10dvs_model_search_v1'
MODULE = 'scripts.run_cifar10dvs_model_search'
LAUNCHER = MODULE.replace('.', '/') + '.py'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
OUTPUT = f'results/experiments/{VERSION}'
SEEDS = (STUDY['screen_seed'], *STUDY['repeat_seeds'])
PAIRS = {1: ('AMT_SE_adLIF', 'LT_DTH_SE_adLIF'), 2: (grid.MT, grid.TC),
         3: (grid.REFERENCE, 'SA_MT_SE_adLIF')}
MODELS = tuple(m for pair in PAIRS.values() for m in pair)
LIMIT = 18 * 3600
DEADLINE_EXIT = 75
RESULT = 'RESULT.json'


def utc(timestamp=None):
    return datetime.fromtimestamp(time.time() if timestamp is None else timestamp, timezone.utc).isoformat()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=1)
def source_hash():
    sources = (LAUNCHER, DEFINITION, 'scripts/run_cifar10dvs_optimization_search.py',
               'scripts/run_cifar10dvs_dropout.py', 'scripts/run_cifar10dvs_pilot.py')
    return digest([grid.source_digest(), *[
        hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for name in sources]])


@lru_cache(maxsize=1)
def control():
    return grid.frozen_config()


def initial():
    ref = control()
    base = dict(lr=ref['lr'], dropout=ref['dropout'], channel=ref['cifar10dvs_channel_dropout'],
                mixup=ref['cifar10dvs_mixup_alpha'], stem_decay=0.0, epochs=ref['n_epochs'])
    return [{**base, **change} for change in STUDY['screen']]


def validate_recipe(recipe):
    if (set(recipe) != set(initial()[0]) or recipe['epochs'] not in (40, 60)
            or any(recipe[k] not in allowed for k, allowed in STUDY['neighborhood'].items())):
        raise ValueError(f'Unregistered search settings {recipe}')


def rank(record):
    return -record['validation_accuracy'], record['validation_ce'], record['trial']


def refine(records):
    """Two leaders, each with a fresh longer run and two untried nearby settings."""
    seen = {digest(row['recipe']) for row in records}
    if len(records) != 16 or len(seen) != 16:
        raise ValueError('Refinement needs all 16 unique screen results')
    extra = []
    for leader in sorted(records, key=rank)[:2]:
        base = leader['recipe']
        for fields in (('lr',), ('dropout', 'mixup', 'channel', 'stem_decay')):
            proposals = ({**base, key: x} for key in fields
                         for x in sorted(STUDY['neighborhood'][key], key=lambda v: (abs(v-base[key]), v)))
            candidate = next(p for p in proposals if digest(p) not in seen)
            extra.append(candidate)
            seen.add(digest(candidate))
        extra.append({**base, 'epochs': STUDY['extended_epochs']})
    return extra


def shortlist(records):
    # Always retain the PC3 control. Select the other three by screen-seed validation only.
    if len(records) != 22 or len({r['trial'] for r in records}) != 22:
        raise ValueError('All 22 candidates must finish before the repeat stage')
    return [records[0], *sorted(records[1:], key=rank)[:3]]


def build_plan(model, recipe, seed):
    if model not in MODELS or seed not in SEEDS:
        raise ValueError('Unregistered model or seed')
    validate_recipe(recipe)
    trial = digest(recipe)[:16]
    ref = control()
    manifest = ref['dataset']['manifest_sha256']
    overrides = dict(lr=recipe['lr'], dropout=recipe['dropout'], n_epochs=recipe['epochs'],
                     cifar10dvs_mixup_alpha=recipe['mixup'], cifar10dvs_channel_dropout=recipe['channel'],
                     cifar10dvs_optimization={**DEFAULT_OPTIMIZATION, 'stem_weight_decay': recipe['stem_decay']})
    deviations = [f'model_variant={model}', 'Validation tuning only, no test or warm start',
                  'PC3 pooled stem and two-pixel shift', f"lr={recipe['lr']}, epochs={recipe['epochs']}",
                  f"hidden dropout={recipe['dropout']}, channel dropout={recipe['channel']}",
                  f"training recording Mixup alpha={recipe['mixup']} (zero disables)",
                  f"AdamW stem-only decay={recipe['stem_decay']}" if recipe['stem_decay'] else 'Adam']
    with pilot_protocol(manifest, version=VERSION, seeds=SEEDS, source_sha=source_hash()):
        runner.RUN_LOGDIR = f'{OUTPUT}/{trial}'
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': ref['dataset']['_target_'], 'dataset.augmentation_seed': seed,
            'dataset.max_shift': ref['dataset']['max_shift'], 'cifar10dvs_stem': ref['cifar10dvs_stem'],
            'run_test': False, 'launcher_script': LAUNCHER, 'paper_baseline_deviations': deviations,
            'search_trial': trial, 'selection_config_sha256': grid.PC3_CONFIG_SHA,
            **{k: v for k, v in overrides.items() if k != 'cifar10dvs_optimization'},
            **{f'cifar10dvs_optimization.{k}': v for k, v in overrides['cifar10dvs_optimization'].items()},
        })
        plan, = runner.build_plan(model, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)
    cfg = plan['config']
    # Compare against the authenticated PC3 config, allowing only registered changes.
    expected = {**ref, **overrides, 'dataset': {**ref['dataset'], 'augmentation_seed': seed},
                'random_seed': seed, 'run_test': False, 'cifar10dvs_pilot_source_sha256': source_hash()}
    for key in ('batch_size', 'loss_agg', 'scheduler', 'early_stopping', 'init_ckpt_path', 'ckpt_path',
                'dataset', 'random_seed', 'run_test', 'tracking_metric', 'tracking_mode', 'gradient_clip_val',
                'paper_baseline', 'cifar10dvs_stem', 'cifar10dvs_pilot_source_sha256', *overrides):
        if cfg[key] != expected[key]:
            raise ValueError(f'Unexpected setting {key} for {model} {trial}')
    if (cfg['logdir'] != f'{OUTPUT}/{trial}/{model}/{DATASET}/seed_{seed}'
            or cfg['model_variant'] != model or cfg['search_trial'] != trial
            or cfg.get('training_objective', 'classification') != (
                'mt_temporal_consistency_v1' if model == grid.TC else 'classification')
            or cfg.get('temporal_consistency') != ({'weight': 0.1, 'window': 5} if model == grid.TC else None)
            or any(cfg[k]['cell'] != (grid.MT if model == grid.TC else model).lower() for k in ('l1','l2'))):
        raise ValueError('Model, output or objective mismatch')
    plan['overrides'] = [f'hydra.run.dir={json.dumps(cfg["logdir"])}' if arg.startswith('hydra.run.dir=')
                         else arg for arg in plan['overrides']]
    plan['identity'] = dict(study=VERSION, dataset=DATASET, trial=trial, model=model, seed=seed, recipe=recipe,
                            manifest_sha256=manifest, source_sha256=source_hash(),
                            selection_config_sha256=grid.PC3_CONFIG_SHA, completed_epochs=cfg['n_epochs'])
    return plan


class SearchModel(DTHWithMixup, OptimizedPooledDTH):
    """Shared PC3 Mixup and PC2 stem-only AdamW. Hidden cells come from the experiment config."""

    def training_step(self, batch, batch_idx):
        cfg = self.hparams.cfg
        def train():
            if cfg.cifar10dvs_mixup_alpha:
                return DTHWithMixup.training_step(self, batch, batch_idx)
            return MLPSNN.training_step(self, batch, batch_idx)

        if cfg.model_variant != grid.TC:
            return train()
        outputs = []
        with self.register_forward_hook(lambda module, args, value: outputs.append(value)):
            supervised = train()
        frames, = outputs
        _, targets, blocks = batch
        tc = cfg.temporal_consistency
        js = temporal_js_loss(frames, targets, blocks, tc.window, self.ignore_target_idx)
        total = supervised + tc.weight * js
        self.log('train_temporal_js', js, on_epoch=True, batch_size=len(targets))
        self.log('train_total_loss', total, on_epoch=True, batch_size=len(targets))
        return total


class DeadlineReached(Exception):
    pass


class BudgetCallback(training.pl.Callback):
    """No generic full-comparison resume instructions or test summaries in the tuning tree."""

    def __init__(self, checkpoint, cfg):
        self.deadline = float(os.environ['CIFAR_SEARCH_DEADLINE'])
        self.stop_at = time.monotonic() + self.deadline - time.time() - 60

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if time.monotonic() >= self.stop_at or time.time() >= self.deadline - 60:
            raise DeadlineReached()


@hydra.main(config_path='../config', config_name='main', version_base=None)
def worker(cfg):
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True), ROOT)
    directory = Path.cwd().resolve()
    resume = resolved['ckpt_path']
    resolved['ckpt_path'] = None
    if (directory != local_path(resolved['logdir']) or not directory.is_relative_to(local_path(OUTPUT))
            or resolved != read_json(directory/'FULL_RUN_CONFIG.json')
            or resolved['model_variant'] not in MODELS or resolved['random_seed'] not in SEEDS
            or resolved['cifar10dvs_pilot_source_sha256'] != source_hash()
            or resolved['selection_config_sha256'] != grid.PC3_CONFIG_SHA
            or resolved['run_test'] is not False or resolved.get('init_ckpt_path')
            or resolved.get('evaluation') or resolved.get('evaluation_file')
            or resolved['dataset']['_target_'] != control()['dataset']['_target_']
            or (resume and local_path(resume, must_exist=True) != directory/'ckpt/last.ckpt')):
        raise ValueError('Routing, validation-only guard or worker configuration changed')
    if time.time() >= float(os.environ['CIFAR_SEARCH_DEADLINE']) - 60:
        raise SystemExit(DEADLINE_EXIT)
    # Patches are confined to this validation worker and never alter the main runners on disk.
    with patch.object(training, 'build_training_model', lambda cfg, default_class=None: SearchModel(cfg)), \
         patch.object(training, 'TrainingSummaryCallback', BudgetCallback), \
         patch.object(training, 'TrustedLocalCheckpointIO', training.ValidationCheckpointIO):
        try:
            training.main(cfg)
        except DeadlineReached:
            raise SystemExit(DEADLINE_EXIT)


def verify_or_publish(plan, *, publish=False):
    """Use only the original best checkpoint and a complete validation history."""
    directory, cfg = plan['directory'], plan['config']
    reject_test_artifacts(directory)
    if read_json(directory/'FULL_RUN_CONFIG.json') != cfg:
        raise ValueError(f'Config mismatch: {directory}')
    read_provenance(directory)
    last = load_run_checkpoint(directory/'ckpt/last.ckpt', cfg)
    best, score = checkpoint_selection(last, directory)
    epoch = load_run_checkpoint(best, cfg)['epoch']
    accuracy, loss, maximum = selected_metrics(directory, cfg, epoch)
    if (last['epoch'] != cfg['n_epochs'] - 1 or accuracy != maximum
            or not math.isclose(score, accuracy, abs_tol=1e-7)):
        raise ValueError(f'Checkpoint selection disagrees with validation history: {directory}')
    with (directory/METRICS).open(encoding='utf-8-sig', newline='') as stream:
        row, = [r for r in csv.DictReader(stream) if r.get('train_acc_epoch') and int(r['epoch']) == epoch]
    train_acc, train_ce = float(row['train_acc_epoch']), float(row['train_loss_epoch'])
    if not 0 <= train_acc <= 1 or not math.isfinite(train_ce) or train_ce < 0:
        raise ValueError(f'Bad training metrics: {directory}')
    record = dict(**plan['identity'], status='verified', epoch_index_base=0, selected_epoch=epoch,
                  validation_accuracy=accuracy, validation_ce=loss, train_accuracy=train_acc, train_ce=train_ce,
                  train_targets='Mixup weighted' if cfg['cifar10dvs_mixup_alpha'] else 'hard labels',
                  best_checkpoint=portable_path(best), hashes=fingerprint_files(directory, best))
    receipt = directory/RESULT
    if publish and not receipt.exists():
        atomic_text(directory/'TRAINING_SUMMARY.md',
                    f"# {cfg['model_variant']} CIFAR10-DVS validation search\n\n"
                    f"Seed {plan['seed']}, epoch {epoch+1} of {cfg['n_epochs']}. No test evaluation.\n\n"
                    "| Training accuracy | Validation accuracy | Validation CE |\n"
                    "|---:|---:|---:|\n"
                    f"| {train_acc:.2%} | {accuracy:.2%} | {loss:.5f} |\n\n"
                    f"Training targets use {record['train_targets']}. "
                    "[Resolved configuration](FULL_RUN_CONFIG.json) · [Evidence](RESULT.json)\n")
        atomic_json(receipt, record)
    if read_json(receipt) != record:
        raise ValueError(f'Completion evidence changed: {directory}')
    return record


def inspect(plan):
    directory, cfg = plan['directory'], plan['config']
    if not directory.exists() or not any(directory.iterdir()):
        return 'new'
    reject_test_artifacts(directory)
    if not (directory/'FULL_RUN_CONFIG.json').is_file() or read_json(directory/'FULL_RUN_CONFIG.json') != cfg:
        raise ValueError(f'Unexpected directory or changed training settings: {directory}')
    if (directory/RESULT).exists():
        return 'complete'
    if (directory/'ckpt/last.ckpt').exists():
        inspect_resume(directory, cfg, ROOT)
        rows = validation_rows(directory, cfg)
        last = load_run_checkpoint(directory/'ckpt/last.ckpt', cfg)
        if [e for e, _ in rows] != list(range(last['epoch']+1)):
            raise ValueError(f'Interrupted history needs reconciliation: {directory}')
        return 'publish' if len(rows) == cfg['n_epochs'] else 'resume'
    if (any((directory/'ckpt').glob('*.ckpt')) or validation_rows(directory, cfg)
            or set(p.name for p in directory.iterdir()) - {'FULL_RUN_CONFIG.json', 'LAUNCH_ENVIRONMENTS.json', 'timing'}):
        raise ValueError(f'Preserve this startup without a resumable checkpoint separately before retry: {directory}')
    return 'new'


@contextmanager
def attempt(directory, **fields):
    now = time.monotonic()
    key = uuid.uuid4().hex
    path = directory/'timing'/f'{key}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(attempt=key, study=VERSION, dataset=DATASET, host=platform.node(), source_sha256=source_hash(),
                gpu=torch.cuda.get_device_name(0), started_utc=utc(), status='running', **fields)
    atomic_json(path, data)
    try:
        yield data
    except DeadlineReached:
        data['status'] = 'time_limit'
        raise
    except BaseException as exc:
        data.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                    error_type=type(exc).__name__)
        raise
    else:
        data['status'] = 'complete'
    finally:
        data.update(ended_utc=utc(), elapsed_seconds=time.monotonic()-now)
        atomic_json(path, data)


def open_budget(queue, models, start):
    path = queue/'BUDGET.json'
    identity = dict(study=VERSION, models=list(models), limit_seconds=LIMIT, source_sha256=source_hash())
    if not path.exists():
        if queue.exists() and any(queue.iterdir()):
            raise ValueError('Missing original queue budget')
        queue.mkdir(parents=True, exist_ok=True)
        atomic_json(path, dict(**identity, started_utc=utc(start), deadline_utc=utc(start + LIMIT)))
    saved = read_json(path)
    begin = datetime.fromisoformat(saved['started_utc']).timestamp()
    stop = datetime.fromisoformat(saved['deadline_utc']).timestamp()
    if (any(saved.get(k) != v for k, v in identity.items()) or abs(stop-begin-LIMIT) > .001
            or begin > time.time()+1):
        raise ValueError('Queue budget, models or sources changed')
    return stop


def run_trial(plan, deadline, estimate):
    directory, cfg = plan['directory'], plan['config']
    state = inspect(plan)
    if state in ('publish', 'complete'):
        return verify_or_publish(plan, publish=state=='publish')
    overrides = list(plan['overrides'])
    epochs = cfg['n_epochs']
    if state == 'resume':
        epochs -= len(validation_rows(directory, cfg))
        overrides.append(f'ckpt_path={json.dumps(portable_path(directory/"ckpt/last.ckpt"))}')
    if deadline - time.time() < estimate * epochs * 1.08 + 90:
        raise DeadlineReached()
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory/'FULL_RUN_CONFIG.json').exists():
        atomic_json(directory/'FULL_RUN_CONFIG.json', cfg)
    with attempt(directory, phase='training', model=cfg['model_variant'], seed=plan['seed'],
                 trial=cfg['search_trial'], mode=state, remaining_epochs=epochs,
                 estimated_seconds=estimate * epochs) as run:
        write_provenance(directory, ROOT)
        if time.time() >= deadline - 90:
            raise DeadlineReached()
        try:
            proc = subprocess.run([sys.executable, '-m', MODULE, '--worker', *overrides], cwd=ROOT,
                                  env={**os.environ, 'CIFAR_SEARCH_DEADLINE': str(deadline)},
                                  timeout=deadline-time.time()-10)
        except subprocess.TimeoutExpired as exc:
            raise DeadlineReached() from exc
        run['exit_code'] = proc.returncode
        if proc.returncode == DEADLINE_EXIT:
            raise DeadlineReached()
        proc.check_returncode()
        return verify_or_publish(plan, publish=True)


def freeze(path, obj):
    if path.exists():
        if read_json(path) != obj:
            raise ValueError(f'Frozen decision changed: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, obj)


def selection(model, finalists, repeats):
    summary = []
    for trial in finalists:
        rows = [r for r in repeats if r['trial'] == trial['trial']]
        if [r['seed'] for r in rows] != list(SEEDS[1:]) or any(r['model'] != model for r in rows):
            raise ValueError('Incomplete or mismatched repeat cohort')
        values = [r['validation_accuracy'] for r in rows]
        summary.append(dict(trial=trial['trial'], recipe=trial['recipe'], screen_accuracy=trial['validation_accuracy'],
                            repeats=[{k: row[k] for k in ('seed', 'validation_accuracy', 'validation_ce',
                                                         'selected_epoch', 'best_checkpoint')} for row in rows],
                            mean_accuracy=mean(values), sample_sd=stdev(values),
                            mean_ce=mean(r['validation_ce'] for r in rows)))
    ranked = sorted(summary, key=lambda r: (-r['mean_accuracy'], r['mean_ce'], r['trial']))
    return dict(study=VERSION, model=model, source_sha256=source_hash(), validation_only=True,
                reference_trial=finalists[0]['trial'], selected=ranked[0], ranking=ranked)


def run_queue(queue, models, deadline):
    screens = {model: [] for model in models}
    repeats = {model: [] for model in models}
    estimates = dict.fromkeys(models, 24.0)  # initial planning allowance, seconds per epoch
    results = local_path(OUTPUT)/'decisions'
    status = dict(study=VERSION, models=list(models), deadline_utc=utc(deadline), max_jobs=60,
                  source_sha256=source_hash(), completed=[], state='running')
    progress = queue/'PROGRESS.json'

    def process(phase, model, recipe, seed):
        if time.time() >= deadline - 10:
            raise DeadlineReached()
        plan = build_plan(model, recipe, seed)
        status['current'] = dict(phase=phase, model=model, seed=seed, trial=plan['identity']['trial'],
                                 directory=portable_path(plan['directory']))
        atomic_json(progress, status)
        print(f"[{len(status['completed'])+1}/60] {phase} {model} seed {seed} {recipe} | "
              f"{(deadline-time.time())/3600:.2f} h remaining", flush=True)
        record = run_trial(plan, deadline, estimates[model])
        for path in sorted((plan['directory']/'timing').glob('*.json')):
            timing = read_json(path)
            if timing['status'] == 'complete' and timing['mode'] == 'new':
                estimates[model] = timing['elapsed_seconds']/timing['remaining_epochs']
        print(f"Verified epoch {record['selected_epoch']+1}, validation {record['validation_accuracy']:.2%}, "
              f"CE {record['validation_ce']:.5f}", flush=True)
        status['completed'].append({**status.pop('current'), 'validation_accuracy': record['validation_accuracy'],
                                    'validation_ce': record['validation_ce'],
                                    'result_sha256': sha256(plan['directory']/RESULT)})
        atomic_json(progress, status)
        return record

    try:
        for recipe in initial():
            for model in models:
                screens[model].append(process('screen', model, recipe, SEEDS[0]))
        extra = {m: refine(screens[m]) for m in models}
        for m in models:
            freeze(results/m/'REFINEMENT.json', dict(screen=screens[m], recipes=extra[m]))
        for i in range(6):
            for m in models:
                screens[m].append(process('refine', m, extra[m][i], SEEDS[0]))
        finalists = {m: shortlist(screens[m]) for m in models}
        for m in models:
            freeze(results/m/'FINALISTS.json', dict(screen=screens[m], candidates=finalists[m]))
        for seed in SEEDS[1:]:
            for i in range(4):
                for m in models:
                    repeats[m].append(process('repeat', m, finalists[m][i]['recipe'], seed))
        for m in models:
            result = selection(m, finalists[m], repeats[m])
            freeze(results/m/'SELECTION.json', result)
            win = result['selected']
            lines = [f'# {m} validation tuning', '',
                     'Mean and sample SD use only the two repeat seeds. All values are validation accuracy.',
                     'The screening seed is shown separately. No test evaluation was performed.', '',
                     '| Candidate | Screen 2027 | Repeat 3037 | Repeat 4049 | n | Mean ± sample SD |',
                     '|---|---:|---:|---:|---:|---:|']
            for entry in result['ranking']:
                label = entry['trial'] + (' (PC3 settings)' if entry['trial'] == result['reference_trial'] else '')
                first, second = entry['repeats']
                lines.append(f"| {label} | {entry['screen_accuracy']:.2%} | {first['validation_accuracy']:.2%} | "
                             f"{second['validation_accuracy']:.2%} | 2 | {entry['mean_accuracy']:.2%} ± "
                             f"{entry['sample_sd']:.2%} |")
            lines += ['', f"Selected settings for further evaluation: `{json.dumps(win['recipe'], sort_keys=True)}`.",
                      '', '[Full decision and seed records](SELECTION.json)']
            atomic_text(results/m/'SUMMARY.md', '\n'.join(lines)+'\n')
            print(f"{m} selected {win['recipe']}, two-seed validation mean {win['mean_accuracy']:.2%}", flush=True)
        status['state'] = 'complete'
    except DeadlineReached:
        status['state'] = 'time_limit'
        raise
    except BaseException as exc:
        status['state'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        raise
    finally:
        status['updated_utc'] = utc()
        atomic_json(progress, status)


def check_processes():
    """Catch active old queues and orphaned workers without touching any process."""
    if os.name == 'nt':
        query = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" "
                 "-ErrorAction Stop | Select-Object -ExpandProperty CommandLine")
        lines = subprocess.check_output(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', query],
                                        errors='replace', text=True).splitlines()
    else:
        lines = []
        for path in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                line = path.read_bytes().replace(b'\0', b' ').decode(errors='replace')
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                continue
            if 'python' in line.split(' ', 1)[0].lower():
                lines.append(line)
    for line in lines:
        if '--cfg' in line.split() or '--dry-run' in line.split() or '--check-only' in line.split():
            continue
        if '--cifar10dvs-pc' in line or grid.VERSION in line or f'{MODULE} --worker' in line:
            raise ValueError('Another CIFAR10-DVS queue or worker is active. Check its terminal before switching.')


def preflight(models, queue):
    if (STUDY['version'] != VERSION or STUDY['hours']*3600 != LIMIT or SEEDS != (2027, 3037, 4049)
            or set(SEEDS).intersection(grid.SEEDS) or set(MODELS) != set(grid.MODELS)-{grid.DTH}
            or len(MODELS) != 6 or len(initial()) != 16 or len({digest(r) for r in initial()}) != 16
            or STUDY['screen'][0] or STUDY['extended_epochs'] != 60):
        raise ValueError('Invalid search registration')
    check_processes()
    if not torch.cuda.is_available():
        raise ValueError('CUDA required')
    root, encoding = pilot_settings()
    read_manifest(root, encoding, control()['dataset']['manifest_sha256'], verify_frames=True)
    print(f"Verified data and PC3 config | {torch.cuda.get_device_name(0)} | {source_hash()}", flush=True)
    for model in models:
        for recipe in initial():
            plan = build_plan(model, recipe, SEEDS[0])
            inspect(plan)
        # Representative long-run and repeat plans. Refinement depends on actual screen outcomes.
        for seed in SEEDS[1:]:
            build_plan(model, {**initial()[0], 'epochs': STUDY['extended_epochs']}, seed)
        print(f'{model} | 16 screen plans, 6 adaptive trials, 8 repeats | test disabled', flush=True)
    if (queue/'BUDGET.json').exists():
        print(f'Existing window ends {utc(open_budget(queue, models, STARTED))}', flush=True)
    print(f'Output {portable_path(queue)} | up to 18 h, 60 jobs', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pc', type=int, required=True, choices=PAIRS)
    parser.add_argument('--check-only', '--dry-run', action='store_true')
    args = parser.parse_args(argv)
    models = PAIRS[args.pc]
    root = local_path(OUTPUT)
    queue = root/'queues'/digest(sorted(models))[:16]
    try:
        preflight(models, queue)
        if args.check_only:
            return
        with ExitStack() as locks:
            old = local_path(grid.OUTPUT)
            if old.is_dir():
                locks.enter_context(study_lock(old))
            locks.enter_context(study_lock(root))
            deadline = open_budget(queue, models, STARTED)
            if deadline <= time.time():
                print('Original 18-hour window has ended. Existing evidence preserved.')
                return
            with attempt(queue, phase='queue', pc=args.pc, models=list(models), deadline_utc=utc(deadline)):
                run_queue(queue, models, deadline)
            print('Search completed. See per-model decisions under', portable_path(root/'decisions'))
    except DeadlineReached:
        print('Time budget reached or insufficient time for another trial. Partial evidence preserved.')
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Same command resumes within the original time window.\n')
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        worker()
    else:
        main()
