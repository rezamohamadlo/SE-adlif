"""Run one EventMix comparison or authenticate and summarize all three."""

import argparse
import hashlib
from importlib.metadata import version
from statistics import mean, stdev
import subprocess
import sys
import time
from unittest.mock import patch

STARTED = time.time()

import hydra
from omegaconf import OmegaConf
import torch

from datasets.cifar10dvs_event_counts import CACHE, EventCountSpatialShiftCIFAR10DVS, open_counts
from extended_seed_study import atomic_json, read_provenance, reject_test_artifacts, study_lock
from project_paths import local_path, portable_config, portable_path
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import atomic_text
from .model import EventMixModel
from .study import (
    COUNT_TARGET, MODELS, MODULE, OUTPUT, REPEATS, SCREENS, SEEDS, STUDY, TRACKS, VERSION,
    adaptive, control, engine, evidence, plan_for, queue_path, recipes, source_hash, study_context,
    validate_study,
)


def worker_recipe(frozen):
    """Check routing without initializing another Hydra instance inside the worker."""
    model, track = frozen['model_variant'], frozen['adaptive']['comparison']
    candidates = [control(model, track), *recipes(model, track)]
    recipe, = [r for r in candidates if engine.digest(r)[:16] == frozen['search_trial']]
    seed = frozen['random_seed']
    expected = f"{OUTPUT}/{frozen['search_trial']}/{model}/{engine.DATASET}/seed_{seed}"
    if (frozen['logdir'] != expected or frozen['launcher_script'] != MODULE.replace('.', '/') + '.py'
            or frozen['run_test'] is not False or frozen['n_epochs'] != 60
            or seed not in (REPEATS if recipe['variant'] == 'control' else SEEDS)
            or any(frozen['adaptive'][k] != recipe[k] for k in frozen['adaptive'] if k in recipe)
            or frozen['dataset'].get('count_manifest_sha256') != (
                STUDY['count_manifest_sha256'] if recipe['counts'] else None)
            or frozen['dataset']['_target_'] != (COUNT_TARGET if recipe['counts']
                                                 else engine.control()['dataset']['_target_'])):
        raise ValueError('Worker differs from the registered validation-only plan')
    return recipe


@hydra.main(config_path='../../config', config_name='main', version_base=None)
def worker(cfg):
    # The inherited worker also compares the full config with FULL_RUN_CONFIG.json
    # and enforces the source, working directory and last-checkpoint guards.
    recipe = worker_recipe(portable_config(OmegaConf.to_container(cfg, resolve=True)))
    # Bind both the worker target guard and unaugmented measurement to the same loader.
    ref = engine.control()
    loader = evidence.SpatialShiftCIFAR10DVS
    if recipe['counts']:
        ref = dict(ref, dataset=dict(ref['dataset'], _target_=COUNT_TARGET))
        loader = EventCountSpatialShiftCIFAR10DVS
    with patch.object(engine, 'control', return_value=ref), \
         patch.object(adaptive, 'AdaptiveModel', EventMixModel), \
         patch.multiple(evidence, AdaptiveModel=EventMixModel, SpatialShiftCIFAR10DVS=loader):
        adaptive.worker.__wrapped__(cfg)


def count_input(data, encoding, manifest, *, build):
    expected = STUDY['count_manifest_sha256']
    if (data / CACHE).exists():
        open_counts(data, encoding, manifest['digest'], expected, verify_frames=True)
        print('Verified training and validation count cache.', flush=True)
        return
    archive = data / 'CIFAR10DVS.zip'
    if not archive.is_file():
        raise ValueError('PC1 needs data/CIFAR10DVS/event_counts_v1 or CIFAR10DVS.zip. '
                         'See docs/experiments/cifar10dvs-eventmix-v1.md. No binary substitution.')
    try:
        version('aedat')
    except ImportError as exc:
        raise ValueError('Install aedat==2.2.0 in the PC1 environment to decode the archive') from exc
    if not build:
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'md5').hexdigest() != manifest['source_md5']:
                raise ValueError('Incorrect raw archive')
        print('Verified archive. First launch will build and authenticate the count cache.')
        return
    from scripts.prepare_cifar10dvs_event_counts import prepare_counts
    with study_lock(data):
        if prepare_counts(data, encoding, manifest['digest']) != expected:
            raise ValueError('Rebuilt count cache differs from the registered count manifest')


def count_jobs(track):
    return len(MODELS) * (len(STUDY['tracks'][track]) * len(SCREENS) + 2 * len(REPEATS))


def inspect_plan(plan, report, deadline):
    folder, cfg = plan['directory'], plan['config']
    stage = evidence.stage_dir(folder, 60)
    if report:
        reject_test_artifacts(folder)
        read_provenance(folder)
        if read_json(folder / 'FULL_RUN_CONFIG.json') != cfg:
            raise ValueError(f'Changed settings for {portable_path(folder)}')
    else:
        status = engine.inspect(plan)
        if status != 'new' and deadline is None:
            raise ValueError('Refusing to reuse results without the original budget')
    path = stage / 'RESULT.json'
    if report or path.is_file():
        row = read_json(path)
        if (row['status'] != 'verified' or any(row[k] != v for k, v in plan['identity'].items())
                or set(row['hashes']) != {*evidence.SNAPSHOT_FILES, 'config'}):
            raise ValueError(f'Unexpected identity for {portable_path(folder)}')
        for key, digest in row['hashes'].items():
            file = folder / 'FULL_RUN_CONFIG.json' if key == 'config' else stage / key
            if engine.sha256(file) != digest:
                raise ValueError(f'Changed evidence at {portable_path(file)}')


def preflight(tracks, *, report=False, plans_only=False):
    validate_study()
    if not torch.cuda.is_available():
        raise ValueError('CUDA required')
    data, encoding = engine.pilot_settings()
    expected = engine.control()['dataset']['manifest_sha256']
    manifest, digest, _ = engine.read_manifest(data, encoding, expected, verify_frames=True)
    print(f'{VERSION} | {torch.cuda.get_device_name(0)} | source {source_hash()}', flush=True)
    for track in tracks:
        deadline = adaptive.budget(track)
        if report:
            progress = read_json(queue_path(track) / 'PROGRESS.json')
            if (not deadline or progress['state'] != 'complete' or len(progress['completed']) != count_jobs(track)
                    or not (queue_path(track) / 'TRACK.json').exists()):
                raise ValueError(f'Incomplete queue {track}')
        paths = set()
        for model in MODELS:
            choices = recipes(model, track)
            decision = queue_path(track) / model / 'SCREEN.json'
            selected = read_json(decision)['selected'] if report or decision.exists() else None
            if selected is not None and selected not in choices:
                raise ValueError('Unexpected frozen finalist')
            # Validate every possible promotion before the first training job.
            for recipe in [control(model, track), *choices]:
                seeds = REPEATS if recipe['variant'] == 'control' else SEEDS
                for seed in seeds:
                    plan = plan_for(model, recipe, seed)
                    worker_recipe(plan['config'])
                    folder = plan['directory']
                    if folder in paths:
                        raise ValueError('Collision between study jobs')
                    paths.add(folder)
                    if seed in REPEATS and recipe['variant'] != 'control' and recipe != selected:
                        if folder.exists():
                            raise ValueError(f'Unselected repeat directory: {portable_path(folder)}')
                        continue
                    inspect_plan(plan, report, deadline)
        n = count_jobs(track)
        print(f'{track} | {len(paths)} possible plans | {n} scheduled runs | {60*n} epochs | '
              f'no test | {engine.utc(deadline) if deadline else "24 h on launch"}', flush=True)
    if 'input' in tracks and not report:
        if plans_only:
            print('Plans only. PC1 count data readiness NOT checked.')
        else:
            count_input(data, encoding, dict(digest=digest, source_md5=manifest['source_md5']), build=False)


def summarize(model, recipe, rows, seeds):
    if ([r['seed'] for r in rows] != list(seeds) or any(
            r['model'] != model or r['recipe'] != recipe or r['completed_epochs'] != 60
            or r['trial'] != engine.digest(recipe)[:16] or r['status'] != 'verified' for r in rows)):
        raise ValueError('Incomplete or mismatched cohort')
    stats = {}
    for key in ('tail_mean', 'tail_ce', 'clean_train_accuracy', 'validation_accuracy', 'validation_ce', 'gap_pp'):
        values = [r[key] for r in rows]
        stats[key] = dict(mean=mean(values), sample_sd=stdev(values))
    return dict(recipe=recipe, stats=stats, runs=rows, trial=rows[0]['trial'])


def screen(model, track, rows):
    choices = recipes(model, track)
    if len(rows) != len(choices):
        raise ValueError('Complete both screening seeds for every candidate')
    entries = [summarize(model, r, values, SCREENS) for r, values in zip(choices, rows)]
    entries.sort(key=lambda e: (-e['stats']['tail_mean']['mean'], e['stats']['tail_ce']['mean'], e['trial']))
    return dict(ranking=entries, selected=entries[0]['recipe'])


def compare(finalist, baseline):
    pairs = list(zip(finalist['runs'], baseline['runs']))
    if (len(pairs) != len(REPEATS) or [a['seed'] for a, _ in pairs] != list(REPEATS)
            or any(a['model'] != b['model'] or a['seed'] != b['seed'] for a, b in pairs)):
        raise ValueError('Unmatched confirmation seeds')
    changes = [100 * (a['validation_accuracy'] - b['validation_accuracy']) for a, b in pairs]
    gaps = [a['gap_pp'] - b['gap_pp'] for a, b in pairs]
    return dict(finalist=finalist, control=baseline, validation_delta_pp=mean(changes),
                gap_delta_pp=mean(gaps), higher_validation=mean(changes) > 0,
                improved_both=mean(changes) > 0 and mean(gaps) < 0)

def run_track(track, *, report, deadline=None):
    queue = queue_path(track)
    progress = dict(study=VERSION, track=track, source_sha256=source_hash(), total=count_jobs(track),
                    completed=[], state='running', deadline_utc=engine.utc(deadline) if deadline else None)
    estimates = dict.fromkeys(MODELS, 24.)

    def save():
        if not report:
            progress['updated_utc'] = engine.utc()
            atomic_json(queue / 'PROGRESS.json', progress)

    def decision(path, value):
        if report:
            if read_json(path) != value:
                raise ValueError(f'Cannot replay frozen decision {portable_path(path)}')
        else:
            engine.freeze(path, value)

    def process(model, recipe, seed, phase):
        plan = plan_for(model, recipe, seed)
        folder = plan['directory']
        progress['current'] = dict(model=model, phase=phase, trial=plan['identity']['trial'],
                                   seed=seed, target=60, directory=portable_path(folder))
        save()
        print(f"[{len(progress['completed'])+1}/{progress['total']}] {track} {model} {phase} "
              f"seed {seed} | {plan['identity']['trial']}", flush=True)
        if report:
            row = evidence.verify_stage(plan, 60)
        else:
            if time.time() >= deadline - 10:
                raise engine.DeadlineReached()
            row = adaptive.train_stage(plan, 60, deadline, estimates[model])
            for path in (folder / 'timing').glob('*.json'):
                attempt = read_json(path)
                if (attempt['phase'] == 'stage' and attempt['status'] == 'complete'
                        and attempt['remaining_epochs'] >= 10):
                    estimates[model] = attempt['elapsed_seconds'] / attempt['remaining_epochs']
        print(f"Validation {row['validation_accuracy']:.2%}, clean training {row['clean_train_accuracy']:.2%}, "
              f"gap {row['gap_pp']:+.2f} pp", flush=True)
        progress['completed'].append({**progress.pop('current'),
                                      'receipt_sha256': engine.sha256(evidence.stage_dir(folder, 60) / 'RESULT.json')})
        save()
        return row

    try:
        candidates = {m: recipes(m, track) for m in MODELS}
        screens = {m: [[] for _ in candidates[m]] for m in MODELS}
        for seed in SCREENS:
            for i in range(len(STUDY['tracks'][track])):
                for m in MODELS:
                    screens[m][i].append(process(m, candidates[m][i], seed, 'screen'))
        chosen = {}
        for m in MODELS:
            pick = screen(m, track, screens[m])
            decision(queue / m / 'SCREEN.json', pick)
            chosen[m] = pick['selected']
        controls, repeats = ({m: [] for m in MODELS} for _ in range(2))
        for seed in REPEATS:
            for m in MODELS:
                controls[m].append(process(m, control(m, track), seed, 'control'))
                repeats[m].append(process(m, chosen[m], seed, 'repeat'))
        result = dict(study=VERSION, source_sha256=source_hash(), track=track, models={})
        for m in MODELS:
            result['models'][m] = compare(summarize(m, chosen[m], repeats[m], REPEATS),
                                          summarize(m, control(m, track), controls[m], REPEATS))
        if len(progress['completed']) != count_jobs(track):
            raise ValueError('Unexpected job count')
        if report:
            decision(queue / 'PROGRESS.json', dict(read_json(queue / 'PROGRESS.json'),
                                                   completed=progress['completed'], track=track,
                                                   study=VERSION, source_sha256=source_hash()))
        decision(queue / 'TRACK.json', result)
        progress['state'] = 'complete'
        return result
    except engine.DeadlineReached:
        progress['state'] = 'time_limit'
        raise
    except BaseException as exc:
        progress['state'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        raise
    finally:
        save()


def publish(tracks):
    root = local_path(OUTPUT)
    if set(tracks) != set(TRACKS):
        raise ValueError('Three completed comparisons required')
    engine.freeze(root / 'COMPARISONS.json', dict(study=VERSION, tracks=tracks, repeat_seeds=list(REPEATS),
                                                  validation_only=True, source_sha256=source_hash()))
    lines = ['# EventMix follow-up on CIFAR10-DVS', '',
             'Each comparison uses the same three new training seeds for the finalist and its control. '
             'Values are mean ± sample SD. Training accuracy uses clean recordings at the validation-selected '
             'checkpoint. Gap is clean training minus validation. Changes are finalist minus matched control. '
             'Repeated control seeds across tracks are dependent. No official test evaluation.', '',
             '| Model | Track | Clean train (%) | Validation (%) | Control val. (%) | Change (pp) | Gap (pp) | Gap change (pp) |',
             '|---|---|---:|---:|---:|---:|---:|---:|']

    def fmt(entry, key, scale=100):
        v = entry['stats'][key]
        return f"{scale*v['mean']:.2f} ± {scale*v['sample_sd']:.2f}"

    for model in MODELS:
        for track in TRACKS:
            row = tracks[track]['models'][model]
            item = row['finalist']
            lines.append(f"| {engine.grid.MODELS[model]} | {track} | {fmt(item, 'clean_train_accuracy')} | "
                         f"{fmt(item, 'validation_accuracy')} | {fmt(row['control'], 'validation_accuracy')} | "
                         f"{row['validation_delta_pp']:+.2f} | {fmt(item, 'gap_pp', 1)} | {row['gap_delta_pp']:+.2f} |")
    lines += ['', '[Recipes, controls, seed records and verified evidence](COMPARISONS.json)']
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pc', type=int, choices=(1, 2, 3))
    mode.add_argument('--report', action='store_true')
    check = parser.add_mutually_exclusive_group()
    check.add_argument('--check-only', '--dry-run', action='store_true')
    check.add_argument('--plans-only', action='store_true', help='Check plans without reading count data')
    args = parser.parse_args(argv)
    if args.report and args.plans_only:
        parser.error('Use --report --check-only to check report inputs')
    tracks = TRACKS if args.report else (TRACKS[args.pc-1],)
    root = local_path(OUTPUT)
    try:
        for module in (engine.MODULE, 'scripts.run_cifar10dvs_dth_search',
                       'scripts.run_cifar10dvs_seven_search', adaptive.MODULE, MODULE):
            with patch.object(engine, 'MODULE', module):
                engine.check_processes()
        with study_context(), patch.object(adaptive, 'STARTED', STARTED):
            preflight(tracks, report=args.report, plans_only=args.plans_only)
            if args.check_only or args.plans_only:
                return
            with study_lock(root):
                if args.report:
                    with engine.attempt(root, phase='report', models=list(MODELS), seeds=list(SEEDS)):
                        publish({t: run_track(t, report=True) for t in tracks})
                    return
                track, = tracks
                deadline = adaptive.budget(track, create=True)
                if time.time() >= deadline:
                    parser.exit(2, 'The original 24-hour window has ended. Evidence is preserved.\n')
                if track == 'input':
                    data, encoding = engine.pilot_settings()
                    if not (data / CACHE).exists():
                        with engine.attempt(root, phase='prepare_counts', models=list(MODELS), seeds=list(SEEDS)):
                            count_input(data, encoding, dict(digest=engine.control()['dataset']['manifest_sha256']),
                                        build=True)
                print(f'{track} deadline {engine.utc(deadline)}', flush=True)
                with engine.attempt(queue_path(track), phase='queue', track=track, models=list(MODELS),
                                    seeds=list(SEEDS), pc=args.pc, deadline_utc=engine.utc(deadline)):
                    run_track(track, report=False, deadline=deadline)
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
