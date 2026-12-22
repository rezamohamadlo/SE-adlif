"""Run one 48-hour DTH search track or verify and compare the three completed tracks."""

import argparse
from fractions import Fraction
from statistics import mean, stdev
import subprocess
import sys
import time
from unittest.mock import patch

STARTED = time.time()

import hydra

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts.cifar10dvs_dth48.data import open_cache
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import atomic_text
from .study import (
    CACHE, EPOCHS, MANIFEST, MINIMUM, MODEL, MODULE, OUTPUT, RECIPES, REPEATS, SCREEN, SEEDS,
    STUDY, TRACKS, VERSION, adaptive, candidates, control_job, engine, evidence, pilot, plan_for,
    queue_path, source_hash, study_context, validate_study,
)


@hydra.main(config_path='../../config', config_name='main', version_base=None)
def worker(cfg):
    pilot.worker.__wrapped__(cfg)


def screen_jobs(track):
    return [(name, SCREEN) for name in candidates(track)]


def confirm_jobs(selected):
    return [(name, seed) for name in selected for seed in REPEATS]


def screen_decision(track, rows):
    if ([(r['trial'], r['seed']) for r in rows] != screen_jobs(track)
            or any(r['status'] != 'verified' or r['completed_epochs'] != EPOCHS for r in rows)):
        raise ValueError('Incomplete or misrouted screen')
    ordered = sorted(rows, key=lambda r: (-r['tail_mean'], r['tail_ce'], r['trial']))
    ranking = [{key: r[key] for key in ('trial', 'seed', 'tail_mean', 'tail_ce')} for r in ordered]
    return dict(track=track, study=VERSION, source_sha256=source_hash(), ranking=ranking,
                selected=[r['trial'] for r in ordered[:STUDY['finalists_per_track']]])


def preflight(tracks, report):
    validate_study()
    root, _ = pilot.inputs()
    open_cache(root, MANIFEST, CACHE)
    print(f'Verified count cache {CACHE} | minimum mean validation {MINIMUM:.0%}', flush=True)
    plans = {}
    paths = set()
    for track in tracks:
        folder = queue_path(track)
        deadline = adaptive.budget(track)
        identity = folder / 'INPUT.json'
        if (report or identity.exists()) and read_json(identity) != dict(cache_sha256=CACHE, manifest_sha256=MANIFEST):
            raise ValueError('Different cache on this track')
        decision = folder / 'SCREEN.json'
        selected = read_json(decision)['selected'] if report or decision.exists() else []
        if decision.exists() and (len(set(selected)) != 2 or len(selected) != 2
                                  or not set(selected) <= set(candidates(track))):
            raise ValueError('Invalid shortlist')
        scheduled = [control_job(track), *screen_jobs(track), *confirm_jobs(selected)]
        # Compose all potential promotions, even on PCs that have not yet made a selection.
        for job in [control_job(track), *screen_jobs(track), *confirm_jobs(candidates(track))]:
            plan = plan_for(*job)
            path = plan['directory']
            if path in paths or not path.is_relative_to(local_path(OUTPUT)):
                raise ValueError('Overlapping or unexpected outputs')
            paths.add(path)
            plans[job] = plan
            if job in scheduled:
                pilot.inspect_plan(plan, report, deadline)
            elif path.exists():
                raise ValueError(f'Unselected confirmation exists at {portable_path(path)}')
        if decision.exists() and not all(pilot.receipt(plans[job]).exists() for job in screen_jobs(track)):
            raise ValueError('Frozen selection without all nine screen receipts')
        if report:
            saved = read_json(folder / 'PROGRESS.json')
            if (not deadline or saved['state'] != 'complete' or saved['source_sha256'] != source_hash()
                    or saved['track'] != track or saved['cache_sha256'] != CACHE
                    or saved['completed'] != [pilot.completed(plans[job]) for job in scheduled]):
                raise ValueError(f'Incomplete or changed track {track}')
        print(f'{track} | 37 possible plans | 16 scheduled runs | test disabled | '
              f'{engine.utc(deadline) if deadline else "48 h on first launch"}', flush=True)
    return plans


def run_track(track, plans, *, report=False, deadline=None):
    root = queue_path(track)
    progress = dict(study=VERSION, source_sha256=source_hash(), cache_sha256=CACHE, track=track,
                    model=MODEL, total=16, completed=[], state='running',
                    deadline_utc=engine.utc(deadline) if deadline else None)
    estimate = 25.  # Seconds per epoch for initial admission, replaced by measured stage timing.

    def save():
        if not report:
            progress['updated_utc'] = engine.utc()
            atomic_json(root / 'PROGRESS.json', progress)

    def run(job, phase):
        nonlocal estimate
        plan = plans[job]
        if report:
            return evidence.verify_stage(plan, EPOCHS)
        folder = plan['directory']
        progress['current'] = dict(trial=job[0], seed=job[1], phase=phase,
                                   directory=portable_path(folder), estimated_seconds_per_epoch=estimate)
        save()
        print(f"[{len(progress['completed'])+1}/16] {track} {phase} {job[0]} seed {job[1]} "
              f"deadline {engine.utc(deadline)}", flush=True)
        row = adaptive.train_stage(plan, EPOCHS, deadline, estimate)
        for path in (folder / 'timing').glob('*.json'):
            attempt = read_json(path)
            if (attempt['phase'] == 'stage' and attempt['status'] == 'complete'
                    and attempt['remaining_epochs'] >= 10):
                estimate = attempt['elapsed_seconds'] / attempt['remaining_epochs']
        progress['completed'].append(pilot.completed(plan))
        progress.pop('current')
        save()
        print(f"Validation {row['validation_accuracy']:.2%}, clean training {row['clean_train_accuracy']:.2%}, "
              f"gap {row['gap_pp']:+.2f} pp", flush=True)
        return row

    if not report:
        engine.freeze(root / 'INPUT.json', dict(cache_sha256=CACHE, manifest_sha256=MANIFEST))
    try:
        control = run(control_job(track), 'control')
        screens = [run(job, 'screen') for job in screen_jobs(track)]
        decision = screen_decision(track, screens)
        path = root / 'SCREEN.json'
        if report:
            if read_json(path) != decision:
                raise ValueError('Cannot reproduce frozen screening decision')
        else:
            engine.freeze(path, decision)
        confirmations = [run(job, 'confirmation') for job in confirm_jobs(decision['selected'])]
        progress['state'] = 'complete'
        return dict(control=control, decision=decision, confirmations=confirmations)
    except engine.DeadlineReached:
        progress['state'] = 'time_limit'
        raise
    except BaseException as exc:
        progress['state'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        raise
    finally:
        save()


def summarize(name, rows):
    if ([r['seed'] for r in rows] != list(REPEATS)
            or any(r['trial'] != name or r['recipe'] != RECIPES[name] or r['status'] != 'verified'
                   or r['model'] != MODEL or r['completed_epochs'] != EPOCHS
                   or r['source_sha256'] != source_hash() or r['cache_sha256'] != CACHE for r in rows)):
        raise ValueError('Confirmation requires three fresh matched DTH runs')
    # The sealed validation split has 1,800 records. Recover integer hits to avoid
    # float32 rounding at the exact 85% boundary and when breaking ties.
    hits = [round(r['validation_accuracy'] * 1800) for r in rows]
    if any(abs(h / 1800 - r['validation_accuracy']) > 1e-7 for h, r in zip(hits, rows)):
        raise ValueError('Accuracy incompatible with the validation cohort')
    stats = {}
    for key in ('validation_accuracy', 'validation_ce', 'clean_train_accuracy', 'gap_pp'):
        values = [h / 1800 for h in hits] if key == 'validation_accuracy' else [r[key] for r in rows]
        stats[key] = dict(mean=mean(values), sample_sd=stdev(values))
    reached = Fraction(sum(hits), 1800 * len(rows)) >= Fraction(str(MINIMUM))
    return dict(name=name, stats=stats, runs=rows, total_correct=sum(hits), reached_minimum=reached)


def publish(tracks, plans):
    control = summarize('control', [tracks[t]['control'] for t in TRACKS])
    entries = [control]
    for track in TRACKS:
        items = tracks[track]
        for name in items['decision']['selected']:
            rows = [r for r in items['confirmations'] if r['trial'] == name]
            entries.append(summarize(name, rows))
    entries.sort(key=lambda e: (-e['total_correct'], e['stats']['validation_ce']['mean'], e['name']))
    best = entries[0]
    root = local_path(OUTPUT)
    result = dict(study=VERSION, source_sha256=source_hash(), cache_sha256=CACHE,
                  minimum_validation=MINIMUM, selected=best['name'], reached_minimum=best['reached_minimum'],
                  selected_config=plans[best['name'], REPEATS[0]]['config'], ranking=entries,
                  screens={t: tracks[t]['decision'] for t in TRACKS}, test_evaluated=False)
    engine.freeze(root / 'SELECTION.json', result)
    lines = ['# DTH confirmation on CIFAR10-DVS', '',
             'Mean ± sample SD over three matched fresh seeds. Training accuracy uses the clean training '
             'split at the selected validation checkpoint. The screening seed is excluded. No test evaluation.',
             '', '| Recipe | Clean training (%) | Validation (%) | Gap (pp) | Δ control (pp) |',
             '|---|---:|---:|---:|---:|']
    for entry in entries:
        cells = []
        for key, scale in [('clean_train_accuracy', 100), ('validation_accuracy', 100), ('gap_pp', 1)]:
            stat = entry['stats'][key]
            cells.append(f"{scale*stat['mean']:.2f} ± {scale*stat['sample_sd']:.2f}")
        delta = 100 * (entry['total_correct'] - control['total_correct']) / (1800 * len(REPEATS))
        lines.append('| ' + ' | '.join([entry['name'], *cells, f'{delta:+.2f}']) + ' |')
    lines += ['', f"Selected {best['name']}. The {MINIMUM:.0%} mean validation minimum was "
              f"{'met' if best['reached_minimum'] else 'missed'}.",
              'Δ control is the validation difference from the fresh pilot control. '
              'All selections reuse the same validation records. Transfer requires separate review.',
              '', '[Configuration and verified evidence](SELECTION.json)']
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pc', type=int, choices=(1, 2, 3))
    mode.add_argument('--report', action='store_true')
    parser.add_argument('--check-only', '--dry-run', action='store_true')
    args = parser.parse_args(argv)
    tracks = TRACKS if args.report else (TRACKS[args.pc - 1],)
    root = local_path(OUTPUT)
    try:
        for module in (engine.MODULE, 'scripts.run_cifar10dvs_dth_search', 'scripts.run_cifar10dvs_seven_search',
                       adaptive.MODULE, 'scripts.cifar10dvs_eventmix.run', pilot.MODULE, MODULE):
            with patch.object(engine, 'MODULE', module):
                engine.check_processes()
        with study_context(STARTED):
            plans = preflight(tracks, args.report)
            if args.check_only:
                return
            with study_lock(root):
                if args.report:
                    with engine.attempt(root, phase='report', model=MODEL, seeds=list(SEEDS)):
                        publish({t: run_track(t, plans, report=True) for t in tracks}, plans)
                    return
                track, = tracks
                deadline = adaptive.budget(track, create=True)
                if time.time() >= deadline:
                    parser.exit(2, 'The original 48-hour window has ended.\n')
                with engine.attempt(queue_path(track), phase='queue', track=track, model=MODEL,
                                    seeds=list(SEEDS), pc=args.pc, deadline_utc=engine.utc(deadline)):
                    run_track(track, plans, deadline=deadline)
    except engine.DeadlineReached:
        parser.exit(2, 'Insufficient time remaining. Partial evidence is preserved.\n')
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Repeat within the original time window to resume.\n')
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, ImportError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        with study_context(STARTED):
            worker()
    else:
        main()
