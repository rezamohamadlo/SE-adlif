"""Independent, validation-only CIFAR10-DVS search over seven models and three budgets."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import subprocess
import sys
import time
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path, portable_path
from scripts import run_cifar10dvs_dth_search as space
from scripts import run_cifar10dvs_model_search as engine
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import atomic_text

VERSION = 'cifar10dvs_seven_search_v1'
MODULE = 'scripts.run_cifar10dvs_seven_search'
LAUNCHER = MODULE.replace('.', '/') + '.py'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
OUTPUT = f'results/experiments/{VERSION}'
SEEDS = (STUDY['screen_seed'], *STUDY['repeat_seeds'])
MODELS = tuple(engine.grid.MODELS)
BUDGETS = (40, 60, 80)
PCS = (1, 2, 3)
JOBS = 27


@lru_cache(maxsize=1)
def source_hash():
    sources = (LAUNCHER, space.LAUNCHER, space.DEFINITION)
    # Scheduling can change without altering a model, budget, recipe or seed.
    science = {k: v for k, v in STUDY.items() if k != 'epochs_by_pc'}
    return engine.digest([space.source_hash(), science, *[
        hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for name in sources]])


@contextmanager
def study_context():
    """Bind the existing search worker and its completion guards only in this process."""
    with patch.multiple(engine, VERSION=VERSION, MODULE=MODULE, LAUNCHER=LAUNCHER,
                        OUTPUT=OUTPUT, MODELS=MODELS, SEEDS=SEEDS,
                        source_hash=source_hash, validate_recipe=space.validate_recipe):
        yield


@hydra.main(config_path='../config', config_name='main', version_base=None)
def worker(cfg):
    engine.worker.__wrapped__(cfg)


@lru_cache(maxsize=1)
def previous():
    return engine.grid.selections()


@dataclass(frozen=True)
class Block:
    model: str
    epochs: int

    @property
    def queue(self):
        return local_path(OUTPUT) / 'queues' / self.model / f'epochs_{self.epochs}'

    @property
    def control(self):
        return {**previous()[self.model]['recipe'], 'epochs': self.epochs}

    def registration(self):
        return dict(study=VERSION, model=self.model, epochs=self.epochs, jobs=JOBS,
                    source_sha256=source_hash(), screen=space.screen(self.epochs),
                    seeds=list(SEEDS), control=self.control,
                    original_epochs=previous()[self.model]['recipe']['epochs'])

    def plan(self, recipe, seed):
        if recipe['epochs'] != self.epochs:
            raise ValueError('Wrong epoch budget')
        plan = engine.build_plan(self.model, recipe, seed)
        cfg = plan['config']
        protocol = VERSION + ('_mt_temporal_consistency_v1' if self.model == engine.grid.TC else '')
        if (cfg['evaluation_protocol'] != protocol or cfg['launcher_script'] != LAUNCHER
                or cfg['dataset']['split_seed'] != 42 or cfg['early_stopping']
                or cfg['paper_baseline_dataset'] != engine.DATASET
                or cfg['paper_baseline_version'] != engine.control()['paper_baseline_version']):
            raise ValueError(f'Unexpected worker configuration for {self.model} at {self.epochs} epochs')
        return plan

    def validate(self, records, recipes, seed):
        if len(records) != len(recipes):
            raise ValueError('Incomplete cohort')
        for record, recipe in zip(records, recipes):
            if (record['trial'] != engine.digest(recipe)[:16] or record['recipe'] != recipe
                    or record['seed'] != seed or record['model'] != self.model
                    or record['study'] != VERSION or record['status'] != 'verified'
                    or record['source_sha256'] != source_hash()):
                raise ValueError('Mismatched cohort')

    def refine(self, records):
        initial = space.screen(self.epochs)
        self.validate(records, initial, SEEDS[0])
        extra = [r for leader in sorted(records, key=engine.rank)[:2]
                 for r in space.variants(leader['recipe'])]
        # MT's historical control uses AdamW. Reserve the sixth slot if needed.
        if self.control not in initial + extra:
            extra[-1] = self.control
        return extra

    def shortlist(self, records):
        initial = space.screen(self.epochs)
        self.validate(records, initial + self.refine(records[:len(initial)]), SEEDS[0])
        control, = [r for r in records if r['recipe'] == self.control]
        alternatives = [r for r in records if r['recipe'] != self.control]
        return [control, *sorted(alternatives, key=engine.rank)[:2]]

    def check_plans(self, report):
        """Read frozen choices on resume. Never rank or publish during preflight."""
        queue = self.queue
        registration = queue / 'REGISTRATION.json'
        if registration.exists():
            if read_json(registration) != self.registration():
                raise ValueError(f'Changed registration: {portable_path(queue)}')
        elif report or (queue.exists() and any(queue.iterdir())):
            raise ValueError(f'Missing registration: {portable_path(queue)}')
        initial = space.screen(self.epochs)
        extra = space.variants(initial[0])
        candidates = [self.control]
        if report or (queue / 'REFINEMENT.json').exists():
            extra = read_json(queue / 'REFINEMENT.json')['recipes']
            allowed = [v for base in initial for v in space.variants(base)]
            if (len(extra) != 6 or self.control not in initial + extra
                    or any(r not in allowed for r in extra)):
                raise ValueError('Invalid refinement settings')
        if report or (queue / 'FINALISTS.json').exists():
            candidates = [r['recipe'] for r in read_json(queue / 'FINALISTS.json')['candidates']]
            if (len(candidates) != 3 or candidates[0] != self.control
                    or any(r not in initial + extra for r in candidates)):
                raise ValueError('Invalid finalists')
        jobs = [(r, SEEDS[0]) for r in initial + extra]
        jobs += [(r, seed) for seed in SEEDS[1:] for r in candidates]
        if len({(engine.digest(r), seed) for r, seed in jobs}) != len(jobs):
            raise ValueError('Duplicate registered job')
        if report and (len(jobs) != JOBS or not (queue / 'SELECTION.json').is_file()):
            raise ValueError('Incomplete block')
        for recipe, seed in jobs:
            plan = self.plan(recipe, seed)
            state = engine.inspect(plan)
            directory = plan['directory']
            if report and state != 'complete':
                raise ValueError(f'Missing completion: {portable_path(directory)}')
            if state == 'complete':
                record = read_json(directory / engine.RESULT)
                best = local_path(record['best_checkpoint'], must_exist=True)
                if (best.parent != directory / 'ckpt' or record['status'] != 'verified'
                        or any(record[k] != v for k, v in plan['identity'].items())
                        or record['hashes'] != engine.fingerprint_files(directory, best)):
                    raise ValueError(f'Changed artifacts: {portable_path(directory)}')
        print(f'{self.model} | {self.epochs} epochs | {len(jobs)} plans checked | '
              f'{portable_path(queue)}', flush=True)


def schedule(pc=None):
    assignments = STUDY['epochs_by_pc']
    if (STUDY['version'] != VERSION or STUDY['space'] != space.VERSION
            or STUDY['controls'] != engine.grid.VERSION or set(assignments) != set(MODELS)
            or len(MODELS) != 7 or SEEDS != (6043, 7057, 8069, 9079)
            or set(SEEDS).intersection((*engine.grid.SEEDS, *space.SEEDS))
            or any(sorted(row) != list(BUDGETS) for row in assignments.values())
            or any(sum(row[i-1] for row in assignments.values()) != 420 for i in PCS)):
        raise ValueError('Invalid search registration or unbalanced schedule')
    if pc is None:
        return [Block(model, epochs) for model in MODELS for epochs in BUDGETS]
    if pc not in PCS:
        raise ValueError('Unknown PC')
    return [Block(model, row[pc-1]) for model, row in assignments.items()]


def preflight(blocks, report):
    if not torch.cuda.is_available():
        raise ValueError('CUDA required for the study environment')
    data, encoding = engine.pilot_settings()
    engine.read_manifest(data, encoding, engine.control()['dataset']['manifest_sha256'], verify_frames=True)
    if (space.STUDY['version'] != space.VERSION or space.STUDY['budgets'] != list(BUDGETS)
            or space.STUDY['learning_rates'] != [0.003, 0.004, 0.005]
            or space.STUDY['mixup'] != [0.05, 0.025, 0.10, 0.20]
            or space.STUDY['refinements'] != [{'channel': 0.05}, {'channel': 0.15}, {'stem_decay': 0.02}]):
        raise ValueError('The registered search space changed')
    print(f'{VERSION} | {torch.cuda.get_device_name(0)} | source {source_hash()}', flush=True)
    for block in blocks:
        space.validate_recipe(block.control)
        block.check_plans(report)
    print(f'{len(blocks) * JOBS} jobs | {sum(b.epochs for b in blocks) * JOBS} epochs | '
          'test disabled', flush=True)


def process_block(block, *, report):
    """Replay decisions from verified data. Report mode never calls run_trial."""
    queue = block.queue
    progress = dict(**block.registration(), completed=[], state='running')
    estimate = 24.0

    def save():
        if not report:
            progress['updated_utc'] = engine.utc()
            atomic_json(queue / 'PROGRESS.json', progress)

    def decision(name, value):
        if report:
            if read_json(queue / name) != value:
                raise ValueError(f'Changed decision: {portable_path(queue / name)}')
        else:
            engine.freeze(queue / name, value)

    def job(phase, recipe, seed):
        nonlocal estimate
        plan = block.plan(recipe, seed)
        directory = plan['directory']
        progress['current'] = dict(phase=phase, trial=plan['identity']['trial'], seed=seed,
                                   directory=portable_path(directory))
        save()
        print(f"[{len(progress['completed'])+1}/{JOBS}] {block.model} {phase} seed {seed} {recipe}", flush=True)
        if report:
            row = engine.verify_or_publish(plan, publish=False)
        else:
            row = engine.run_trial(plan, time.time() + 24 * 3600, estimate)
            for path in sorted((directory / 'timing').glob('*.json')):
                attempt = read_json(path)
                if attempt['status'] == 'complete' and attempt['mode'] == 'new':
                    estimate = attempt['elapsed_seconds'] / attempt['remaining_epochs']
        print(f"Verified epoch {row['selected_epoch']+1}, validation {row['validation_accuracy']:.2%}", flush=True)
        progress['completed'].append({**progress.pop('current'), 'result_sha256': engine.sha256(directory / engine.RESULT),
                                      'validation_accuracy': row['validation_accuracy']})
        save()
        return row

    try:
        decision('REGISTRATION.json', block.registration())
        rows = [job('screen', r, SEEDS[0]) for r in space.screen(block.epochs)]
        extra = block.refine(rows)
        decision('REFINEMENT.json', dict(screen=rows, recipes=extra))
        rows.extend(job('refine', r, SEEDS[0]) for r in extra)
        finalists = block.shortlist(rows)
        decision('FINALISTS.json', dict(screen=rows, candidates=finalists))
        repeats = []
        recipes = [f['recipe'] for f in finalists]
        for seed in SEEDS[1:]:
            cohort = [job('repeat', r, seed) for r in recipes]
            block.validate(cohort, recipes, seed)
            repeats.extend(cohort)
        result = engine.selection(block.model, finalists, repeats)
        decision('SELECTION.json', result)
        progress['state'] = 'complete'
        return result
    except BaseException as exc:
        progress['state'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        raise
    finally:
        save()


def combine(results):
    """Require every model and budget before ranking by repeat accuracy within each model."""
    if set(results) != set(schedule()):
        raise ValueError('All 21 model and budget decisions are required')
    models = {}
    for model in MODELS:
        ranking = []
        controls = []
        for epochs in BUDGETS:
            block = Block(model, epochs)
            result = results[block]
            control = engine.digest(block.control)[:16]
            entries = result['ranking']
            if (result['study'] != VERSION or result['model'] != model or not result['validation_only']
                    or result['source_sha256'] != source_hash() or result['reference_trial'] != control
                    or len(entries) != 3 or control not in {r['trial'] for r in entries}
                    or any(r['recipe']['epochs'] != epochs or r['trial'] != engine.digest(r['recipe'])[:16]
                           or [row['seed'] for row in r['repeats']] != list(SEEDS[1:]) for r in entries)):
                raise ValueError('Invalid budget decision')
            ranking.extend(entries)
            controls.append(control)
        if len({r['trial'] for r in ranking}) != 9:
            raise ValueError('Duplicate finalist')
        ranking.sort(key=lambda r: (-r['mean_accuracy'], r['mean_ce'], r['trial']))
        models[model] = dict(selected=ranking[0], control_trials=controls, ranking=ranking)
    return dict(study=VERSION, source_sha256=source_hash(), validation_only=True, models=models,
                jobs_verified=len(results) * JOBS, repeat_seeds=list(SEEDS[1:]))


def write_report(summary):
    root = local_path(OUTPUT)
    engine.freeze(root / 'SELECTION.json', summary)
    lines = ['# CIFAR10-DVS validation selections across seven models', '',
             'Each row shows the best of nine finalists for that model. Values are validation '
             'accuracy over three repeat seeds. Screening is excluded. No test scores were used.', '',
             'Epoch budget, training settings and machine can vary across selections. '
             'These estimates describe tuning and require fresh confirmation.', '',
             '| Model | Epochs | LR | Mixup | Channel dropout | Stem decay | 7057 | 8069 | 9079 | Mean ± sample SD |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model, result in summary['models'].items():
        row = result['selected']
        r = row['recipe']
        scores = ' | '.join(f"{item['validation_accuracy']:.2%}" for item in row['repeats'])
        lines.append(f"| {engine.grid.MODELS[model]} | {r['epochs']} | {r['lr']} | {r['mixup']} | "
                     f"{r['channel']} | {r['stem_decay']} | {scores} | "
                     f"{row['mean_accuracy']:.2%} ± {row['sample_sd']:.2%} |")
    lines += ['', 'Positive stem decay uses AdamW on the two convolution kernels. Zero uses Adam.',
              '', '[All finalists, controls and checkpoint paths](SELECTION.json)']
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')


def run_schedule(blocks, pc):
    root = local_path(OUTPUT)
    queue = root / 'schedules' / engine.digest(sorted((b.model, b.epochs) for b in blocks))[:16]
    status = dict(study=VERSION, source_sha256=source_hash(), jobs=JOBS * len(blocks),
                  blocks=[portable_path(b.queue) for b in blocks], completed=[], state='running')
    engine.freeze(queue / 'SCHEDULE.json', {k: status[k] for k in ('study', 'source_sha256', 'jobs', 'blocks')})
    with engine.attempt(queue, phase='schedule', pc=pc, models=list(MODELS), seeds=list(SEEDS)):
        try:
            for block in blocks:
                status['current'] = portable_path(block.queue)
                atomic_json(queue / 'PROGRESS.json', status)
                engine.freeze(block.queue / 'REGISTRATION.json', block.registration())
                with engine.attempt(block.queue, phase='queue', model=block.model, epochs=block.epochs,
                                    pc=pc, seeds=list(SEEDS)):
                    process_block(block, report=False)
                status['completed'].append(status.pop('current'))
            status['state'] = 'complete'
        except BaseException as exc:
            status['state'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            raise
        finally:
            atomic_json(queue / 'PROGRESS.json', status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pc', type=int, choices=PCS)
    mode.add_argument('--report', action='store_true', help='Verify 567 finished runs and select without training')
    parser.add_argument('--check-only', '--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        blocks = schedule(args.pc)
        root = local_path(OUTPUT)
        # Catch old and orphaned workers as well as this study's own processes.
        for module in (engine.MODULE, space.MODULE, MODULE):
            with patch.object(engine, 'MODULE', module):
                engine.check_processes()
        with study_context():
            preflight(blocks, args.report)
            if args.check_only:
                return
            with study_lock(root):
                if args.report:
                    with engine.attempt(root, phase='report', models=list(MODELS), seeds=list(SEEDS)):
                        write_report(combine({b: process_block(b, report=True) for b in blocks}))
                else:
                    run_schedule(blocks, args.pc)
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
