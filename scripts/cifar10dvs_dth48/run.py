"""Launch a single DTH rotation, prepare count frames, or verify all nine results."""

import argparse
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import time
from unittest.mock import patch

STARTED = time.time()

import hydra
from omegaconf import OmegaConf
import torch

from extended_seed_study import atomic_json, read_provenance, reject_test_artifacts, study_lock
from project_paths import local_path, portable_config, portable_path
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import atomic_text
from .data import Count48Data, ORIGINAL, open_cache, prepare
from .model import DTH48
from .study import (
    EPOCHS, MANIFEST, MODEL, MODULE, OUTPUT, RECIPES, SEEDS, STUDY, TARGET, TRACKS, VERSION,
    adaptive, assignments, engine, evidence, plan_for, queue_path, source_hash, study_context,
    validate_config,
)


@hydra.main(config_path='../../config', config_name='main', version_base=None)
def worker(cfg):
    frozen = portable_config(OmegaConf.to_container(cfg, resolve=True))
    validate_config(frozen)
    directory = Path.cwd().resolve()
    resume = frozen['ckpt_path']
    frozen['ckpt_path'] = None
    deadline = float(os.environ['CIFAR_SEARCH_DEADLINE'])
    if (int(os.environ['ADAPTIVE_TARGET']) != EPOCHS or not frozen['dataset']['cache_sha256']
            or directory != local_path(frozen['logdir']) or not directory.is_relative_to(local_path(OUTPUT))
            or frozen != read_json(directory / 'FULL_RUN_CONFIG.json')
            or (resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt')):
        raise ValueError('Unsafe DTH worker route or resume checkpoint')
    plan = dict(directory=directory, config=frozen, seed=frozen['random_seed'])
    try:
        if time.time() >= deadline - 60:
            raise engine.DeadlineReached()
        if os.environ['ADAPTIVE_FIT'] == '1':
            with engine.attempt(directory, phase='training', target=EPOCHS, model=MODEL,
                                seed=plan['seed'], trial=frozen['search_trial'], resume=bool(resume)), \
                 patch.multiple(engine.training, build_training_model=lambda cfg, default_class=None: DTH48(cfg),
                                TrainingSummaryCallback=engine.BudgetCallback,
                                TrustedLocalCheckpointIO=engine.training.ValidationCheckpointIO):
                engine.training.main(cfg)
        with patch.object(engine, 'control', return_value={'dataset': {'_target_': TARGET}}), \
             patch.multiple(evidence, AdaptiveModel=DTH48, SpatialShiftCIFAR10DVS=Count48Data):
            evidence.measure(plan, EPOCHS, deadline)
    except engine.DeadlineReached:
        raise SystemExit(engine.DEADLINE_EXIT)


def receipt(plan):
    return evidence.stage_dir(plan['directory'], EPOCHS) / 'RESULT.json'


def completed(plan):
    return dict(trial=plan['identity']['trial'], seed=plan['seed'], receipt_sha256=engine.sha256(receipt(plan)))


def inspect_plan(plan, report, deadline):
    folder = plan['directory']
    if report:
        reject_test_artifacts(folder)
        read_provenance(folder)
        if read_json(folder / 'FULL_RUN_CONFIG.json') != plan['config']:
            raise ValueError(f'Changed settings for {portable_path(folder)}')
    elif engine.inspect(plan) != 'new' and deadline is None:
        raise ValueError('Refusing to reuse results without the original budget')
    path = receipt(plan)
    if report or path.is_file():
        row = read_json(path)
        if (row['status'] != 'verified' or any(row[k] != v for k, v in plan['identity'].items())
                or set(row['hashes']) != {*evidence.SNAPSHOT_FILES, 'config'}):
            raise ValueError(f'Unexpected identity for {portable_path(folder)}')
        for key, digest in row['hashes'].items():
            file = folder / 'FULL_RUN_CONFIG.json' if key == 'config' else path.parent / key
            if engine.sha256(file) != digest:
                raise ValueError(f'Changed evidence at {portable_path(file)}')


def inputs():
    if not torch.cuda.is_available():
        raise ValueError('CUDA required')
    root, settings = engine.pilot_settings()
    if settings != ORIGINAL:
        raise ValueError('Changed original data settings')
    print(f'{VERSION} | {torch.cuda.get_device_name(0)} | source {source_hash()}', flush=True)
    return root, engine.read_manifest(root, settings, MANIFEST, verify_frames=True)


def preflight(tracks, *, report=False, plans_only=False):
    root, _ = inputs()
    cache = None if plans_only else open_cache(root, MANIFEST)[1]
    if cache:
        print(f'Verified count cache {cache}', flush=True)
    queues = {}
    seen = set()
    for track in tracks:
        deadline = adaptive.budget(track)
        input_path = queue_path(track) / 'INPUT.json'
        if not plans_only and (input_path.exists() or report):
            if read_json(input_path) != dict(cache_sha256=cache, manifest_sha256=MANIFEST):
                raise ValueError(f'Input cache changed for {track}')
        plans = [plan_for(name, seed, cache) for name, seed in assignments(track)]
        for plan in plans:
            if plan['directory'] in seen:
                raise ValueError('Duplicate output directory')
            seen.add(plan['directory'])
            if not plans_only:
                inspect_plan(plan, report, deadline)
        if report:
            progress = read_json(queue_path(track) / 'PROGRESS.json')
            if (not deadline or progress['state'] != 'complete' or progress['cache_sha256'] != cache
                    or progress['track'] != track or progress['source_sha256'] != source_hash()
                    or progress['completed'] != [completed(plan) for plan in plans]):
                raise ValueError(f'Incomplete or changed queue {track}')
        queues[track] = plans
        jobs = ', '.join(f'{name}/{seed}' for name, seed in assignments(track))
        print(f'{track} | {jobs} | 900 epochs | test disabled | '
              f'{engine.utc(deadline) if deadline else "24 h on launch"}', flush=True)
    if plans_only:
        print('Plans only. Count cache and resume readiness remain unchecked.')
    return queues


def run_queue(track, plans, deadline):
    queue = queue_path(track)
    cache = plans[0]['identity']['cache_sha256']
    engine.freeze(queue / 'INPUT.json', dict(cache_sha256=cache, manifest_sha256=MANIFEST))
    progress = dict(study=VERSION, track=track, model=MODEL, cache_sha256=cache, source_sha256=source_hash(),
                    total=len(plans), completed=[], state='running', deadline_utc=engine.utc(deadline))
    estimate = 45.  # Initial admission estimate only. Later jobs use actual elapsed time.

    def save():
        progress['updated_utc'] = engine.utc()
        atomic_json(queue / 'PROGRESS.json', progress)

    try:
        for i, plan in enumerate(plans, 1):
            folder = plan['directory']
            name, seed = plan['identity']['trial'], plan['seed']
            progress['current'] = dict(trial=name, seed=seed, directory=portable_path(folder),
                                       estimated_seconds_per_epoch=estimate)
            save()
            print(f'[{i}/{len(plans)}] {name} seed {seed} | deadline {engine.utc(deadline)}', flush=True)
            row = adaptive.train_stage(plan, EPOCHS, deadline, estimate)
            for path in (folder / 'timing').glob('*.json'):
                attempt = read_json(path)
                if (attempt['phase'] == 'stage' and attempt['status'] == 'complete'
                        and attempt['remaining_epochs'] >= 10):
                    estimate = attempt['elapsed_seconds'] / attempt['remaining_epochs']
            print(f"Validation {row['validation_accuracy']:.2%}, clean training {row['clean_train_accuracy']:.2%}, "
                  f"gap {row['gap_pp']:+.2f} pp", flush=True)
            progress['completed'].append(completed(plan))
            progress.pop('current')
            save()
        progress['state'] = 'complete'
    except engine.DeadlineReached:
        progress['state'] = 'time_limit'
        raise
    except BaseException as exc:
        progress['state'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        raise
    finally:
        save()


def rank(rows):
    by_key = {(r['trial'], r['seed']): r for r in rows}
    if (len(rows) != 9 or set(by_key) != {(name, seed) for name in RECIPES for seed in SEEDS}
            or len({r['cache_sha256'] for r in rows}) != 1
            or any(r['model'] != MODEL or r['completed_epochs'] != EPOCHS or r['status'] != 'verified'
                   or r['source_sha256'] != source_hash() for r in rows)):
        raise ValueError('Need nine verified runs on the same input and revision')
    results = []
    for name in RECIPES:
        cohort = [by_key[name, seed] for seed in SEEDS]
        stats = {}
        for key in ('validation_accuracy', 'validation_ce', 'clean_train_accuracy', 'gap_pp'):
            values = [r[key] for r in cohort]
            stats[key] = dict(mean=mean(values), sample_sd=stdev(values))
        results.append(dict(name=name, stats=stats, runs=cohort))
    return sorted(results, key=lambda x: (-x['stats']['validation_accuracy']['mean'],
                                           x['stats']['validation_ce']['mean'], x['name']))


def target_status(score):
    low, high = STUDY['validation_target']
    if score < low:
        return 'below'
    return 'above' if score > high else 'within'


def publish(queues):
    results = rank([evidence.verify_stage(plan, EPOCHS) for plans in queues.values() for plan in plans])
    best = results[0]
    low, high = STUDY['validation_target']
    score = best['stats']['validation_accuracy']['mean']
    status = target_status(score)
    root = local_path(OUTPUT)
    selected = next(p for plans in queues.values() for p in plans if p['identity']['trial'] == best['name'])
    engine.freeze(root / 'SELECTION.json', dict(study=VERSION, selected=best['name'], ranking=results,
                  example_config=selected['config'], validation_target=[low, high],
                  target_status=status, goal_reached=score >= low,
                  transfer_status='pending review', test_evaluated=False))
    lines = ['# DTH validation pilot', '', 'Mean ± sample SD across three matched training seeds. '
             'Clean training and validation use the same validation-selected weights. No test evaluation.',
             '', '| Recipe | Clean training (%) | Validation (%) | Gap (pp) |',
             '|---|---:|---:|---:|']
    for item in results:
        cells = []
        for key, scale in [('clean_train_accuracy', 100), ('validation_accuracy', 100), ('gap_pp', 1)]:
            stat = item['stats'][key]
            cells.append(f"{scale*stat['mean']:.2f} ± {scale*stat['sample_sd']:.2f}")
        lines.append('| ' + ' | '.join([item['name'], *cells]) + ' |')
    lines += ['', f"Selected {best['name']} with {score:.2%} mean validation accuracy, "
              f"{status} the {low:.0%}–{high:.0%} target. Transfer to six other models awaits review.",
              '', '[Selection, configuration and evidence](SELECTION.json)']
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pc', type=int, choices=(1, 2, 3))
    mode.add_argument('--prepare-data', action='store_true')
    mode.add_argument('--report', action='store_true')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--plans-only', action='store_true')
    checks.add_argument('--check-only', '--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.plans_only and not args.pc:
        parser.error('Use --plans-only with --pc')
    root = local_path(OUTPUT)
    try:
        for module in (engine.MODULE, 'scripts.run_cifar10dvs_dth_search', 'scripts.run_cifar10dvs_seven_search',
                       adaptive.MODULE, 'scripts.cifar10dvs_eventmix.run', MODULE):
            with patch.object(engine, 'MODULE', module):
                engine.check_processes()
        with study_context(), patch.object(adaptive, 'STARTED', STARTED):
            if args.prepare_data:
                data, original = inputs()
                if args.check_only:
                    prepare(data, *original, check_only=True)
                    return
                with study_lock(root), study_lock(data), engine.attempt(
                        root, phase='prepare_data', model=MODEL, seeds=list(SEEDS)):
                    prepare(data, *original)
                return
            tracks = TRACKS if args.report else (TRACKS[args.pc - 1],)
            queues = preflight(tracks, report=args.report, plans_only=args.plans_only)
            if args.plans_only or args.check_only:
                return
            with study_lock(root):
                if args.report:
                    with engine.attempt(root, phase='report', model=MODEL, seeds=list(SEEDS)):
                        publish(queues)
                    return
                track, = tracks
                deadline = adaptive.budget(track, create=True)
                if time.time() >= deadline:
                    parser.exit(2, 'The original 24-hour window has ended.\n')
                with engine.attempt(queue_path(track), phase='queue', track=track, model=MODEL,
                                    seeds=list(SEEDS), pc=args.pc, deadline_utc=engine.utc(deadline)):
                    run_queue(track, queues[track], deadline)
    except engine.DeadlineReached:
        parser.exit(2, 'Insufficient time remaining. Partial evidence is preserved.\n')
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Repeat within the original time window to resume.\n')
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, ImportError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        with study_context():
            worker()
    else:
        main()
