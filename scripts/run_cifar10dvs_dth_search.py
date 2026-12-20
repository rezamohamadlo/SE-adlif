"""Three independent DTH validation queues, followed by a training-free joint report."""

import argparse
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from itertools import product
import subprocess
import sys
import time
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path, portable_path
from scripts import run_cifar10dvs_model_search as engine
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import atomic_text

VERSION = 'cifar10dvs_dth_search_v1'
MODULE = 'scripts.run_cifar10dvs_dth_search'
LAUNCHER = MODULE.replace('.', '/') + '.py'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
OUTPUT = f'results/experiments/{VERSION}'
MODEL = engine.grid.DTH
SEEDS = (STUDY['screen_seed'], *STUDY['repeat_seeds'])
ASSIGNMENTS = {1: 80, 2: 60, 3: 40}
JOBS = 27


@lru_cache(maxsize=1)
def source_hash():
    return engine.digest([engine.grid.source_digest(), *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for path in (LAUNCHER, DEFINITION, 'scripts/run_cifar10dvs_model_search.py',
                     'config/studies/cifar10dvs_model_search_v1.yaml',
                     'scripts/run_cifar10dvs_dropout.py', 'scripts/run_cifar10dvs_spatial_shift.py')]])


def screen(epochs):
    ref = engine.control()
    if epochs not in STUDY['budgets']:
        raise ValueError('Unregistered epoch budget')
    return [dict(lr=lr, dropout=ref['dropout'], channel=ref['cifar10dvs_channel_dropout'],
                 mixup=alpha, stem_decay=0.0, epochs=epochs)
            for lr, alpha in product(STUDY['learning_rates'], STUDY['mixup'])]


def variants(recipe):
    return [{**recipe, **change} for change in STUDY['refinements']]


def validate_recipe(recipe):
    if not any(recipe in [base, *variants(base)] for base in screen(recipe['epochs'])):
        raise ValueError(f'Unregistered DTH recipe: {recipe}')


@contextmanager
def study_context():
    """Scope the existing validation worker, plan and evidence guards to this CLI only."""
    with patch.multiple(engine, VERSION=VERSION, MODULE=MODULE, LAUNCHER=LAUNCHER,
                        OUTPUT=OUTPUT, MODELS=(MODEL,), SEEDS=SEEDS,
                        source_hash=source_hash, validate_recipe=validate_recipe):
        yield


@hydra.main(config_path='../config', config_name='main', version_base=None)
def worker(cfg):
    # Hydra must resolve the config relative to the launching file.
    engine.worker.__wrapped__(cfg)


def plan_for(recipe, seed):
    plan = engine.build_plan(MODEL, recipe, seed)
    cfg = plan['config']
    ref = engine.control()
    if (cfg['evaluation_protocol'] != VERSION or cfg['launcher_script'] != LAUNCHER
            or cfg['dataset']['split_seed'] != 42 or cfg['early_stopping']
            or any(cfg[k] != ref[k] for k in ('l1', 'l2', 'paper_baseline_version',
                                               'paper_baseline_dataset', 'patience', 'factor'))):
        raise ValueError('DTH control, baseline or protocol changed')
    return plan


def check_cohort(records, recipes, seed):
    if len(records) != len(recipes):
        raise ValueError('Incomplete DTH cohort')
    for record, recipe in zip(records, recipes):
        if (record['trial'] != engine.digest(recipe)[:16] or record['recipe'] != recipe
                or record['seed'] != seed or record['model'] != MODEL
                or record['status'] != 'verified' or record['study'] != VERSION
                or record['source_sha256'] != source_hash()):
            raise ValueError('Mismatched DTH cohort')


def refine(epochs, records):
    check_cohort(records, screen(epochs), SEEDS[0])
    return [candidate for leader in sorted(records, key=engine.rank)[:2]
            for candidate in variants(leader['recipe'])]


def shortlist(epochs, records):
    initial = screen(epochs)
    extra = refine(epochs, records[:len(initial)])
    check_cohort(records, initial + extra, SEEDS[0])
    # The first candidate always holds the PC3 settings at this budget.
    return [records[0], *sorted(records[1:], key=engine.rank)[:2]]


def queue_path(epochs):
    return local_path(OUTPUT) / 'queues' / f'epochs_{epochs}'


def registered_jobs(queue, initial, report):
    """Read frozen choices without computing a ranking during preflight."""
    jobs = [(r, SEEDS[0]) for r in initial]
    refinement = queue / 'REFINEMENT.json'
    finalists = queue / 'FINALISTS.json'
    if report or refinement.exists():
        extra = read_json(refinement)['recipes']
        allowed = [r for base in initial for r in variants(base)]
        if len(extra) != 6 or any(r not in allowed for r in extra):
            raise ValueError('Invalid frozen refinements')
        jobs += [(r, SEEDS[0]) for r in extra]
    if report or finalists.exists():
        candidates = [c['recipe'] for c in read_json(finalists)['candidates']]
        if (len(candidates) != 3 or candidates[0] != initial[0]
                or any((r, SEEDS[0]) not in jobs for r in candidates)):
            raise ValueError('Invalid frozen shortlist')
        jobs += [(r, seed) for seed in SEEDS[1:] for r in candidates]
    if len({(engine.digest(r), seed) for r, seed in jobs}) != len(jobs):
        raise ValueError('Duplicate registered job')
    return jobs


def preflight(budgets, report=False):
    ref = engine.control()
    if (STUDY['version'] != VERSION or STUDY['budgets'] != sorted(ASSIGNMENTS.values())
            or SEEDS != (2027, 3037, 4049, 5051) or set(SEEDS).intersection(engine.grid.SEEDS)
            or STUDY['learning_rates'] != [ref['lr'], 0.004, 0.005]
            or STUDY['mixup'] != [ref['cifar10dvs_mixup_alpha'], 0.025, 0.10, 0.20]
            or STUDY['refinements'] != [{'channel': 0.05}, {'channel': 0.15}, {'stem_decay': 0.02}]
            or ref['n_epochs'] != 40 or ref['cifar10dvs_channel_dropout'] != 0.1
            or screen(40)[0] != engine.grid.selections()[MODEL]['recipe']):
        raise ValueError('Unexpected DTH registration or control')
    engine.check_processes()
    if not torch.cuda.is_available():
        raise ValueError('CUDA required for the study environment')
    data, encoding = engine.pilot_settings()
    engine.read_manifest(data, encoding, ref['dataset']['manifest_sha256'], verify_frames=True)
    print(f'DTH | {torch.cuda.get_device_name(0)} | source {source_hash()}', flush=True)
    for epochs in budgets:
        initial = screen(epochs)
        options = [r for base in initial for r in [base, *variants(base)]]
        if len({engine.digest(r)[:16] for r in options}) != 48:
            raise ValueError('Duplicate trial')
        queue = queue_path(epochs)
        if (queue / 'REGISTRATION.json').exists():
            engine.freeze(queue / 'REGISTRATION.json', registration(epochs))
        elif queue.exists() and any(queue.iterdir()):
            raise ValueError('Missing queue registration')
        checks = registered_jobs(queue, initial, report)
        if not (queue / 'REFINEMENT.json').exists():
            checks += [(r, SEEDS[0]) for r in variants(initial[0])]
        if not (queue / 'FINALISTS.json').exists():
            checks += [(initial[0], seed) for seed in SEEDS[1:]]
        for recipe, seed in checks:
            plan = plan_for(recipe, seed)
            state = engine.inspect(plan)
            if report and state != 'complete':
                raise ValueError(f'Missing completed run: {portable_path(plan["directory"])}')
            if state == 'complete':
                directory = plan['directory']
                record = read_json(directory / engine.RESULT)
                best = local_path(record['best_checkpoint'], must_exist=True)
                if (best.parent != directory / 'ckpt'
                        or any(record[k] != v for k, v in plan['identity'].items())
                        or record['hashes'] != engine.fingerprint_files(directory, best)):
                    raise ValueError(f'Changed job artifacts: {portable_path(directory)}')
        if report and not (queue / 'SELECTION.json').is_file():
            raise ValueError(f'Missing queue decision: {portable_path(queue)}')
        print(f'{epochs} epochs | {len(checks)} plans checked | 12 screen + 6 refine + 9 repeats | '
              f'test disabled | {portable_path(queue)}', flush=True)


def registration(epochs):
    return dict(study=VERSION, model=MODEL, epochs=epochs, seeds=list(SEEDS),
                source_sha256=source_hash(), screen=screen(epochs), jobs=JOBS)


def process_queue(epochs, *, report=False):
    """Report mode replays the frozen decisions and cannot start or resume workers."""
    queue = queue_path(epochs)
    status = dict(**registration(epochs), completed=[], state='running')
    estimate = 24.0

    def save_status():
        if not report:
            status['updated_utc'] = engine.utc()
            atomic_json(queue / 'PROGRESS.json', status)

    def decision(name, value):
        path = queue / name
        if report:
            if read_json(path) != value:
                raise ValueError(f'Inconsistent queue decision: {portable_path(path)}')
        else:
            engine.freeze(path, value)

    def process(phase, recipe, seed):
        nonlocal estimate
        plan = plan_for(recipe, seed)
        directory = plan['directory']
        status['current'] = dict(phase=phase, trial=plan['identity']['trial'], seed=seed,
                                 directory=portable_path(directory))
        save_status()
        print(f"[{len(status['completed'])+1}/{JOBS}] {phase} seed {seed} {recipe}", flush=True)
        if report:
            record = engine.verify_or_publish(plan, publish=False)
        else:
            # One hung-worker safeguard per attempt, no shared queue deadline.
            record = engine.run_trial(plan, time.time() + 24 * 3600, estimate)
            for path in sorted((directory / 'timing').glob('*.json')):
                attempt = read_json(path)
                if attempt['status'] == 'complete' and attempt['mode'] == 'new':
                    estimate = attempt['elapsed_seconds'] / attempt['remaining_epochs']
        print(f"Verified epoch {record['selected_epoch']+1}, validation "
              f"{record['validation_accuracy']:.2%}, CE {record['validation_ce']:.5f}", flush=True)
        status['completed'].append({**status.pop('current'), 'result_sha256': engine.sha256(directory / engine.RESULT),
                                    'validation_accuracy': record['validation_accuracy']})
        save_status()
        return record

    try:
        decision('REGISTRATION.json', registration(epochs))
        records = [process('screen', r, SEEDS[0]) for r in screen(epochs)]
        extra = refine(epochs, records)
        decision('REFINEMENT.json', dict(screen=records, recipes=extra))
        records.extend(process('refine', r, SEEDS[0]) for r in extra)
        finalists = shortlist(epochs, records)
        decision('FINALISTS.json', dict(screen=records, candidates=finalists))
        repeats = []
        recipes = [f['recipe'] for f in finalists]
        for seed in SEEDS[1:]:
            cohort = [process('repeat', r, seed) for r in recipes]
            check_cohort(cohort, recipes, seed)
            repeats.extend(cohort)
        result = engine.selection(MODEL, finalists, repeats)
        decision('SELECTION.json', result)
        status['state'] = 'complete'
        return result
    except BaseException as exc:
        status['state'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        raise
    finally:
        save_status()


def joint_report(results):
    if (set(results) != set(STUDY['budgets'])
            or any(len(result['ranking']) != 3 for result in results.values())):
        raise ValueError('All three budget decisions are required')
    ranked = sorted([entry for result in results.values() for entry in result['ranking']],
                    key=lambda r: (-r['mean_accuracy'], r['mean_ce'], r['trial']))
    if len({r['trial'] for r in ranked}) != 9:
        raise ValueError('Duplicate finalist')
    root = local_path(OUTPUT)
    controls = [result['reference_trial'] for result in results.values()]
    engine.freeze(root / 'SELECTION.json', dict(
        study=VERSION, model=MODEL, validation_only=True, source_sha256=source_hash(),
        jobs_verified=JOBS * len(results), repeat_seeds=list(SEEDS[1:]), controls=controls,
        selected=ranked[0], ranking=ranked))
    lines = ['# DTH validation search on CIFAR10-DVS', '',
             'Each mean and sample SD uses three repeat seeds. The screen seed is excluded. '
             'The first row is the validation selection. No test scores were used.', '',
             'Controls use the original Mixup settings at each epoch budget. '
             'Each budget ran on a separate machine, so hardware and budget may both affect the results.', '',
             '| Trial | Epochs | LR | Mixup | Channel dropout | Stem decay | 3037 | 4049 | 5051 | Mean ± SD |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for entry in ranked:
        r = entry['recipe']
        label = entry['trial'] + (' (control)' if entry['trial'] in controls else '')
        scores = ' | '.join(f"{row['validation_accuracy']:.2%}" for row in entry['repeats'])
        lines.append(f"| {label} | {r['epochs']} | {r['lr']} | {r['mixup']} | {r['channel']} | "
                     f"{r['stem_decay']} | {scores} | {entry['mean_accuracy']:.2%} ± {entry['sample_sd']:.2%} |")
    lines += ['', '[Selection and checkpoint paths](SELECTION.json)']
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')
    print('Validation selection:', ranked[0]['recipe'], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pc', type=int, choices=ASSIGNMENTS)
    mode.add_argument('--report', action='store_true', help='Verify all 81 completed jobs and select without training')
    parser.add_argument('--check-only', '--dry-run', action='store_true')
    args = parser.parse_args(argv)
    budgets = STUDY['budgets'] if args.report else [ASSIGNMENTS[args.pc]]
    root = local_path(OUTPUT)
    try:
        with study_context():
            preflight(budgets, args.report)
            if args.check_only:
                return
            with study_lock(root):
                if args.report:
                    with engine.attempt(root, phase='report', model=MODEL, seeds=list(SEEDS)):
                        joint_report({e: process_queue(e, report=True) for e in budgets})
                else:
                    epochs, = budgets
                    queue = queue_path(epochs)
                    engine.freeze(queue / 'REGISTRATION.json', registration(epochs))
                    with engine.attempt(queue, phase='queue', model=MODEL, pc=args.pc,
                                        seeds=list(SEEDS), epochs=epochs):
                        result = process_queue(epochs)
                    print('Budget selection:', result['selected']['recipe'], flush=True)
    except engine.DeadlineReached:
        parser.exit(1, 'Worker time limit reached. Inspect the saved attempt before resuming.\n')
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Repeat the command to resume a consistent checkpoint.\n')
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        with study_context():
            worker()
    else:
        main()
