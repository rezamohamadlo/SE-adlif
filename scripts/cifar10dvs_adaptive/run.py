"""Run one 24-hour adaptive track, or verify and combine three completed tracks."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

STARTED = time.time()

import hydra
from omegaconf import OmegaConf
import torch

from extended_seed_study import atomic_json, read_provenance, reject_test_artifacts, study_lock, write_provenance
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import atomic_text
from .evidence import SNAPSHOT_FILES, check_start, measure, stage_dir, verify_stage
from .model import AdaptiveModel
from .study import (
    LIMIT, MODELS, MODULE, OUTPUT, SEEDS, STAGES, TRACKS, VERSION, control, control_seed,
    engine, plan_for, promote, queue_path, rank, recipes, source_hash, study_context,
    summarize, validate_study,
)


class StageLimit(engine.BudgetCallback):
    def on_fit_start(self, trainer, pl_module):
        # The saved config and LR horizon stay at 60 even for the short stages.
        trainer.fit_loop.max_epochs = int(os.environ['ADAPTIVE_TARGET'])


@hydra.main(config_path='../../config', config_name='main', version_base=None)
def worker(cfg):
    target = int(os.environ['ADAPTIVE_TARGET'])
    deadline = float(os.environ['CIFAR_SEARCH_DEADLINE'])
    directory = Path.cwd().resolve()
    resolved = portable_config(OmegaConf.to_container(cfg, resolve=True))
    resume = resolved['ckpt_path']
    resolved['ckpt_path'] = None
    if (target not in STAGES or resolved['run_test'] is not False
            or resolved['cifar10dvs_pilot_source_sha256'] != source_hash()
            or directory != local_path(resolved['logdir']) or not directory.is_relative_to(local_path(OUTPUT))
            or resolved != read_json(directory / 'FULL_RUN_CONFIG.json')
            or resolved.get('init_ckpt_path') or resolved.get('evaluation') or resolved.get('evaluation_file')
            or (resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt')):
        raise ValueError('Unsafe adaptive worker configuration')
    plan = dict(directory=directory, config=resolved, seed=resolved['random_seed'])
    if os.environ['ADAPTIVE_FIT'] == '1':
        with engine.attempt(directory, phase='training', target=target, model=resolved['model_variant'],
                            seed=plan['seed'], trial=resolved['search_trial'], resume=bool(resume)):
            with patch.multiple(engine, SearchModel=AdaptiveModel, BudgetCallback=StageLimit):
                engine.worker.__wrapped__(cfg)
    try:
        measure(plan, target, deadline)
    except engine.DeadlineReached:
        raise SystemExit(engine.DEADLINE_EXIT)


def budget(track, *, create=False):
    queue = queue_path(track)
    path = queue / 'BUDGET.json'
    identity = dict(study=VERSION, track=track, models=list(MODELS), seeds=list(SEEDS),
                    limit_seconds=LIMIT, source_sha256=source_hash())
    if not path.exists():
        if queue.exists() and any(queue.iterdir()):
            raise ValueError('Missing original budget')
        if not create:
            return None
        queue.mkdir(parents=True, exist_ok=True)
        atomic_json(path, dict(**identity, started_utc=engine.utc(STARTED),
                               deadline_utc=engine.utc(STARTED + LIMIT)))
    saved = read_json(path)
    start = datetime.fromisoformat(saved['started_utc']).timestamp()
    stop = datetime.fromisoformat(saved['deadline_utc']).timestamp()
    if (any(saved.get(k) != v for k, v in identity.items()) or abs(stop-start-LIMIT) > .001
            or start > time.time()+1):
        raise ValueError('Changed registration or time window')
    return stop


def preflight(tracks, report):
    validate_study()
    if not torch.cuda.is_available():
        raise ValueError('CUDA required for the study environment')
    data, encoding = engine.pilot_settings()
    engine.read_manifest(data, encoding, engine.control()['dataset']['manifest_sha256'], verify_frames=True)
    print(f'{VERSION} | {torch.cuda.get_device_name(0)} | source {source_hash()}', flush=True)
    for track in tracks:
        deadline = budget(track)
        if report and (not deadline or not (queue_path(track) / 'TRACK.json').exists()):
            raise ValueError(f'No completed track: {track}')
        n = completed = 0
        for model in MODELS:
            choices = recipes(model, track)
            jobs = [(r, SEEDS[0]) for r in choices] + [(control(model), control_seed(track))]
            final = queue_path(track) / model / 'promote_60.json'
            selected = choices[0]
            if final.exists():
                selected, = read_json(final)['survivors']
                if selected not in choices:
                    raise ValueError('Invalid frozen finalist')
            jobs.extend((selected, seed) for seed in SEEDS[1:])
            for recipe, seed in jobs:
                plan = plan_for(model, recipe, seed)
                folder = plan['directory']
                receipts = list((folder / 'stages').glob('*/RESULT.json'))
                if report:
                    # Completed runs on other PCs must not be interpreted as local resumes.
                    reject_test_artifacts(folder)
                    read_provenance(folder)
                    if not receipts or read_json(folder / 'FULL_RUN_CONFIG.json') != plan['config']:
                        raise ValueError(f'Missing or changed run: {portable_path(folder)}')
                else:
                    state = engine.inspect(plan)
                    if not deadline and state != 'new':
                        raise ValueError('Existing jobs without their original 24-hour budget')
                for receipt in receipts:
                    record = read_json(receipt)
                    if (record['source_sha256'] != source_hash() or record['recipe'] != recipe
                            or record['model'] != model or record['seed'] != seed
                            or record['completed_epochs'] not in STAGES or record['status'] != 'verified'
                            or receipt.parent != stage_dir(folder, record['completed_epochs'])
                            or set(record['hashes']) != {*SNAPSHOT_FILES, 'config'}
                            or record['hashes']['config'] != engine.sha256(folder / 'FULL_RUN_CONFIG.json')):
                        raise ValueError(f'Unexpected stage identity: {portable_path(receipt)}')
                    for key, digest in record['hashes'].items():
                        if key != 'config' and engine.sha256(receipt.parent / key) != digest:
                            raise ValueError(f'Changed stage file: {key}')
                    completed += 1
                n += 1
        if report and completed != 105:
            raise ValueError(f'Expected 105 stage records for {track}, found {completed}')
        print(f'{track} | {n} plans | 105 stage evaluations | 3304 epochs | no test | '
              f'{engine.utc(deadline) if deadline else "24 h on first launch"}', flush=True)


def train_stage(plan, target, deadline, estimate):
    directory, cfg = plan['directory'], plan['config']
    snapshot = stage_dir(directory, target)
    if (snapshot / 'RESULT.json').exists():
        return verify_stage(plan, target)
    done = check_start(plan, target)
    remaining = target - done
    required = estimate * remaining * 1.08 + 120
    if time.time() + required >= deadline:
        raise engine.DeadlineReached()
    directory.mkdir(parents=True, exist_ok=True)
    engine.freeze(directory / 'FULL_RUN_CONFIG.json', cfg)
    args = list(plan['overrides'])
    if done:
        args.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    with engine.attempt(directory, phase='stage', target=target, model=cfg['model_variant'],
                        seed=plan['seed'], trial=cfg['search_trial'], start_epoch=done,
                        remaining_epochs=remaining, estimated_seconds=required-120) as attempt:
        write_provenance(directory, ROOT)
        env = dict(os.environ, ADAPTIVE_TARGET=str(target), ADAPTIVE_FIT=str(int(remaining > 0)),
                   CIFAR_SEARCH_DEADLINE=str(deadline))
        timeout = deadline - time.time() - 10
        if timeout <= 0:
            raise engine.DeadlineReached()
        try:
            proc = subprocess.run([sys.executable, '-m', MODULE, '--worker', *args], cwd=ROOT,
                                  env=env, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise engine.DeadlineReached() from exc
        attempt['exit_code'] = proc.returncode
        if proc.returncode == engine.DEADLINE_EXIT:
            raise engine.DeadlineReached()
        proc.check_returncode()
        return verify_stage(plan, target, publish=True)


def run_track(track, *, report, deadline=None):
    """Round-robin the seven models at each rung. Never fit a job during report replay."""
    queue = queue_path(track)
    progress = dict(study=VERSION, track=track, source_sha256=source_hash(), total=105,
                    completed=[], state='running', deadline_utc=engine.utc(deadline) if deadline else None)
    estimates = dict.fromkeys(MODELS, 24.)

    def save():
        if not report:
            progress['updated_utc'] = engine.utc()
            atomic_json(queue / 'PROGRESS.json', progress)

    def decision(path, value):
        if report:
            if read_json(path) != value:
                raise ValueError(f'Frozen decision changed: {portable_path(path)}')
        else:
            engine.freeze(path, value)

    def process(model, recipe, seed, target, phase):
        if not report and time.time() >= deadline - 10:
            raise engine.DeadlineReached()
        plan = plan_for(model, recipe, seed)
        folder = plan['directory']
        progress['current'] = dict(model=model, phase=phase, trial=plan['identity']['trial'],
                                   seed=seed, target=target, directory=portable_path(folder))
        save()
        print(f"[{len(progress['completed'])+1}/105] {track} {model} {phase} "
              f"seed {seed} through {target} | {plan['identity']['trial']}", flush=True)
        if report:
            row = verify_stage(plan, target)
        else:
            row = train_stage(plan, target, deadline, estimates[model])
            for path in sorted((folder / 'timing').glob('*.json')):
                saved = read_json(path)
                if (saved['phase'] == 'stage' and saved['status'] == 'complete'
                        and saved['target'] == target and saved['remaining_epochs'] >= 10):
                    estimates[model] = saved['elapsed_seconds'] / saved['remaining_epochs']
        print(f"Validation {row['validation_accuracy']:.2%}, clean training {row['clean_train_accuracy']:.2%}, "
              f"gap {row['gap_pp']:+.2f} pp, recent mean {row['tail_mean']:.2%}", flush=True)
        progress['completed'].append({**progress.pop('current'),
                                      'receipt_sha256': engine.sha256(stage_dir(folder, target) / 'RESULT.json')})
        save()
        return row

    try:
        candidates = {m: recipes(m, track) for m in MODELS}
        for target in STAGES:
            rows = {m: [] for m in MODELS}
            for i in range(len(candidates[MODELS[0]])):
                for model in MODELS:
                    rows[model].append(process(model, candidates[model][i], SEEDS[0], target, 'search'))
            for model in MODELS:
                keep = promote(model, track, target, candidates[model], rows[model])
                decision(queue / model / f'promote_{target}.json', dict(records=rows[model], survivors=keep))
                candidates[model] = keep
        controls = {m: process(m, control(m), control_seed(track), 60, 'control') for m in MODELS}
        repeats = {m: [] for m in MODELS}
        for seed in SEEDS[1:]:
            for model in MODELS:
                repeats[model].append(process(model, candidates[model][0], seed, 60, 'repeat'))
        result = dict(study=VERSION, source_sha256=source_hash(), track=track, controls=controls,
                      finalists={m: summarize(m, candidates[m][0], repeats[m]) for m in MODELS})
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


def combine(results):
    if set(results) != set(TRACKS) or any(
            result['track'] != track or result['study'] != VERSION or result['source_sha256'] != source_hash()
            for track, result in results.items()):
        raise ValueError('All three complete tracks are required')
    models = {}
    for model in MODELS:
        baseline = summarize(model, control(model), [results[t]['controls'][model] for t in TRACKS])
        options = [dict(baseline, track='control')]
        for track in TRACKS:
            entry = results[track]['finalists'][model]
            if (entry['recipe'] not in recipes(model, track)
                    or entry != summarize(model, entry['recipe'], entry['repeats'])):
                raise ValueError('Incorrect or incomplete finalist')
            options.append(dict(entry, track=track))
        options.sort(key=rank)
        models[model] = dict(selected=options[0], ranking=options)
    return dict(study=VERSION, source_sha256=source_hash(), validation_only=True, models=models,
                repeat_seeds=list(SEEDS[1:]), verified_stages=315)


def publish(summary):
    root = local_path(OUTPUT)
    engine.freeze(root / 'SELECTION.json', summary)
    lines = ['# Adaptive CIFAR10-DVS validation search', '',
             'Each model uses three fresh repeat seeds. The best mean validation accuracy wins, '
             'then lower mean validation CE and trial ID. Training accuracy uses all 7,200 clean training '
             'recordings at the validation-selected checkpoint. Gap is clean training minus validation '
             'in percentage points. Values after ± are sample SD across training seeds.', '',
             'Each search track ran on one PC. Hardware and training choices may both affect these '
             'exploratory results. The screen seed is excluded. No test evaluation was performed.', '',
             '| Model | Selected | Train (%) | Validation (%) | Control validation (%) | Gap (pp) | Validation CE |',
             '|---|---|---:|---:|---:|---:|---:|']
    for model, result in summary['models'].items():
        entry = result['selected']
        stats = entry['stats']
        matched, = [r for r in result['ranking'] if r['track'] == 'control']

        def fmt(values, scale=100):
            return f"{scale*values['mean']:.2f} ± {scale*values['sample_sd']:.2f}"

        lines.append(f"| {engine.grid.MODELS[model]} | {entry['track']} | {fmt(stats['clean_train_accuracy'])} | "
                     f"{fmt(stats['validation_accuracy'])} | {fmt(matched['stats']['validation_accuracy'])} | "
                     f"{fmt(stats['gap_pp'], 1)} | {fmt(stats['validation_ce'], 1)} |")
    lines += ['', '[All recipes, individual seeds, late validation stability and evidence](SELECTION.json)']
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pc', type=int, choices=(1, 2, 3))
    mode.add_argument('--report', action='store_true', help='Verify every stage without starting workers')
    parser.add_argument('--check-only', '--dry-run', action='store_true')
    args = parser.parse_args(argv)
    tracks = TRACKS if args.report else (TRACKS[args.pc-1],)
    root = local_path(OUTPUT)
    try:
        for module in (engine.MODULE, 'scripts.run_cifar10dvs_dth_search',
                       'scripts.run_cifar10dvs_seven_search', MODULE):
            with patch.object(engine, 'MODULE', module):
                engine.check_processes()
        with study_context():
            preflight(tracks, args.report)
            if args.check_only:
                return
            with study_lock(root):
                if args.report:
                    with engine.attempt(root, phase='report', models=list(MODELS), seeds=list(SEEDS)):
                        publish(combine({t: run_track(t, report=True) for t in tracks}))
                else:
                    track, = tracks
                    deadline = budget(track, create=True)
                    if time.time() >= deadline:
                        parser.exit(2, 'The original 24-hour window has ended. Evidence is preserved.\n')
                    print(f'{track} deadline {engine.utc(deadline)}', flush=True)
                    with engine.attempt(queue_path(track), phase='queue', track=track, models=list(MODELS),
                                        seeds=list(SEEDS), pc=args.pc, deadline_utc=engine.utc(deadline)):
                        run_track(track, report=False, deadline=deadline)
    except engine.DeadlineReached:
        parser.exit(2, 'Time limit or insufficient remaining time. Partial evidence is preserved.\n')
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Repeat the command within the original time window to resume.\n')
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        with study_context():
            worker()
    else:
        main()
