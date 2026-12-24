"""Run the matched DTH temporal resolution and label smoothing pilot."""

import argparse
from contextlib import contextmanager
from functools import lru_cache
import subprocess
import sys
import time
from unittest.mock import patch

import hydra
from omegaconf import OmegaConf
import torch.nn.functional as F

from extended_seed_study import study_lock
from project_paths import ROOT, local_path
from scripts.cifar10dvs_dth48 import data, model, run as pilot, study as base
from scripts.cifar10dvs_dth85 import model as search_model, study as prior
from scripts.run_cifar10dvs_full import read_json

STARTED = time.time()
VERSION = 'cifar10dvs_dth_followup_v1'
MODULE = 'scripts.run_cifar10dvs_dth_followup'
LAUNCHER = MODULE.replace('.', '/') + '.py'
DEFINITION = f'config/studies/{VERSION}.yaml'
OUTPUT = f'results/experiments/{VERSION}'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
TRIALS = STUDY['trials']
PC_TRIALS = tuple(STUDY['pc_trials'])
SEED = STUDY['seed']
EPOCHS, MODEL, MANIFEST = base.EPOCHS, base.MODEL, base.MANIFEST
adaptive, engine = base.adaptive, base.engine
SETTINGS = dict(data.SETTINGS)
EXPERIMENT = 'matched'


@lru_cache(maxsize=1)
def parent_recipe():
    path = local_path(f'{prior.OUTPUT}/SELECTION.json', must_exist=True)
    selection = read_json(path)
    name = STUDY['parent_recipe']
    options = prior.RECIPES[name]
    if (engine.sha256(path) != STUDY['parent_selection_sha256']
            or selection['selected'] != name or selection['source_sha256'] != prior.source_hash()
            or selection['selected_config']['dth48'] != options or options['tet']
            or selection['cache_sha256'] != prior.CACHE or selection['test_evaluated']):
        raise ValueError('The DTH85 control must match the verified selection')
    return options


@lru_cache(maxsize=1)
def source_hash():
    parent_recipe()
    return engine.digest([prior.source_hash(), STUDY['parent_selection_sha256'], *[
        (ROOT / path).read_text(encoding='utf-8') for path in (DEFINITION, LAUNCHER)]])


def recipe(name):
    return dict(parent_recipe(), name=name, label_smoothing=TRIALS[name]['label_smoothing'])


def objective(logits, labels, options):
    if options.label_smoothing:
        return F.cross_entropy(logits.mean(1), labels, label_smoothing=options.label_smoothing)
    return model.objective(logits, labels, options)


def queue_path(track):
    return local_path(OUTPUT) / 'queues' / track


@contextmanager
def resolution(frames):
    # Scope the frozen count reader, encoder and EventMix grid to one worker's length.
    settings = dict(SETTINGS, frames=frames)
    cache = 'dth48_v1' if frames == 10 else 'dth48_20bins_v1'
    with patch.multiple(data, STEPS=frames, SHAPE=(9000, frames, data.WIDTH), CACHE=cache,
                        SETTINGS=settings), patch.object(base, 'SETTINGS', settings), \
         patch.object(model, 'STEPS', frames), patch.multiple(search_model, STEPS=frames, objective=objective):
        yield


def validate_worker(config):
    base.validate_config(config)
    trial = config['search_trial']
    if config['dataset']['frames'] != TRIALS[trial]['frames']:
        raise ValueError('The worker frame count does not match the registered trial')


@contextmanager
def study_context():
    shared = dict(VERSION=VERSION, OUTPUT=OUTPUT, source_hash=source_hash)
    with patch.multiple(base, **shared, MODULE=MODULE, LAUNCHER=LAUNCHER, SEEDS=(SEED,),
                        RECIPES=tuple(TRIALS), recipe=recipe, queue_path=queue_path), \
         base.study_context(), patch.multiple(adaptive, STARTED=STARTED, LIMIT=3600 * STUDY['hours']), \
         patch.multiple(pilot, **shared, DTH48=search_model.SearchDTH, validate_config=validate_worker):
        yield


@hydra.main(config_path='../config', config_name='main', version_base=None)
def worker(cfg):
    frames = TRIALS[cfg.search_trial]['frames']
    with resolution(frames):
        pilot.worker.__wrapped__(cfg)


def check_schedule(track):
    conflicts = PC_TRIALS if track == EXPERIMENT else (EXPERIMENT,)
    if any((queue_path(name) / 'BUDGET.json').exists() for name in conflicts):
        raise ValueError('Resume with the original one-PC or three-PC schedule for this study folder')


def preflight(root, track, names, check_only):
    check_schedule(track)
    deadline = adaptive.budget(track)
    plans = []
    caches = {}
    for name in names:
        options = TRIALS[name]
        frames = options['frames']
        with resolution(frames):
            if frames not in caches:
                if frames == 20 and not (root / data.CACHE).exists():
                    if not check_only:
                        raise ValueError(f'Missing {data.CACHE}. Run this launcher with --prepare-data first.')
                    caches[frames] = None
                else:
                    expected = prior.CACHE if frames == 10 else None
                    caches[frames] = data.open_cache(root, MANIFEST, expected)[1]
            cache = caches[frames]
            plan = base.plan_for(name, SEED, cache)
            validate_worker(plan['config'])
        pilot.inspect_plan(plan, False, deadline)
        plans.append(plan)
        print(f"{name} | seed {SEED} | {frames} bins | smoothing {options['label_smoothing']} | "
              f"{EPOCHS} epochs | cache {cache or 'pending preparation'}", flush=True)
    return plans


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-data', action='store_true')
    modes.add_argument('--pc', type=int, choices=(1, 2, 3))
    args = parser.parse_args(argv)
    track = EXPERIMENT if args.pc is None else PC_TRIALS[args.pc - 1]
    names = tuple(TRIALS) if args.pc is None else (track,)
    output = local_path(OUTPUT)
    try:
        for module in (engine.MODULE, 'scripts.run_cifar10dvs_dth_search', 'scripts.run_cifar10dvs_seven_search',
                       adaptive.MODULE, 'scripts.cifar10dvs_eventmix.run', pilot.MODULE, prior.MODULE, MODULE):
            with patch.object(engine, 'MODULE', module):
                engine.check_processes()
        with study_context():
            root, original = pilot.inputs()
            if args.prepare_data:
                with resolution(20):
                    if args.check_only:
                        data.prepare(root, *original, check_only=True)
                        return
                    with study_lock(output), study_lock(root), engine.attempt(
                            output, phase='prepare_data', model=MODEL, seed=SEED, frames=20):
                        data.prepare(root, *original)
                return
            plans = preflight(root, track, names, args.check_only)
            if args.check_only:
                return
            with study_lock(output):
                check_schedule(track)
                deadline = adaptive.budget(track, create=True)
                with engine.attempt(queue_path(track), phase='queue', model=MODEL,
                                    seed=SEED, pc=args.pc, deadline_utc=engine.utc(deadline)):
                    pilot.run_queue(track, plans, deadline)
    except engine.DeadlineReached:
        parser.exit(2, 'The pilot ran out of time. Partial evidence is preserved.\n')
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
