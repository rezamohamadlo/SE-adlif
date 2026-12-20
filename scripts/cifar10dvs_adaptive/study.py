"""Frozen space, portable Hydra plans and validation-only decision rules."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from statistics import mean, stdev
from unittest.mock import patch

from omegaconf import OmegaConf

from project_paths import ROOT, local_path
from scripts import run_cifar10dvs_model_search as engine

VERSION = 'cifar10dvs_adaptive24_v1'
MODULE = 'scripts.cifar10dvs_adaptive.run'
LAUNCHER = MODULE.replace('.', '/') + '.py'
OUTPUT = f'results/experiments/{VERSION}'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
MODELS = tuple(engine.grid.MODELS)
TRACKS = ('augmentation', 'regularization', 'optimization')
SEEDS = (STUDY['screen_seed'], *STUDY['repeat_seeds'])
STAGES = tuple(STUDY['stages'])
WINDOW = STUDY['stability_window']
LIMIT = int(STUDY['hours'] * 3600)
EXTRA = dict(event_mix=0., event_drop=0., scale=0., smoothing=0., cosine=False, warmup=0, width=360)


@lru_cache(maxsize=1)
def source_hash():
    sources = (DEFINITION, 'scripts/run_cifar10dvs_model_search.py',
               'scripts/run_cifar10dvs_dropout.py', 'scripts/run_cifar10dvs_spatial_shift.py',
               *(f'scripts/cifar10dvs_adaptive/{name}.py' for name in
                 ('__init__', 'model', 'study', 'evidence', 'run')))
    return engine.digest([engine.grid.source_digest(), *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for path in sources]])


@lru_cache(maxsize=1)
def references():
    return engine.grid.selections()


def control(model):
    return {**references()[model]['recipe'], **EXTRA, 'epochs': STAGES[-1]}


def recipes(model, track):
    return [{**control(model), **change} for change in STUDY['tracks'][track]]


def validate_recipe(recipe):
    if (recipe['epochs'] != 60 or recipe['width'] not in (240, 288, 360)
            or not 0 < recipe['lr'] <= .005 or not 0 <= recipe['dropout'] <= .35
            or not 0 <= recipe['channel'] <= .25 or not 0 <= recipe['smoothing'] <= .1
            or not 0 <= recipe['mixup'] <= .20 or not 0 <= recipe['event_mix'] <= 1
            or bool(recipe['event_mix']) == bool(recipe['mixup'])
            or not 0 <= recipe['scale'] <= .1 or not 0 <= recipe['event_drop'] <= .1
            or recipe['stem_decay'] not in (0., .01, .02) or recipe['warmup'] not in (0, 3, 5)
            or (recipe['warmup'] and not recipe['cosine'])):
        raise ValueError(f'Invalid candidate {recipe}')


def validate_study():
    if (STUDY['version'] != VERSION or STUDY['controls'] != engine.grid.VERSION
            or set(STUDY['tracks']) != set(TRACKS) or LIMIT != 86400 or WINDOW != 5
            or SEEDS != (11003, 12007, 13009, 14011) or STAGES != (24, 40, 60)
            or STUDY['survivors'] != [3, 2, 1] or len(MODELS) != 7):
        raise ValueError('Invalid adaptive search registration')
    for model in MODELS:
        options = [control(model)]
        for track in TRACKS:
            candidates = recipes(model, track)
            if len(candidates) != 6:
                raise ValueError('Expected six initial candidates per track')
            options.extend(candidates)
        for option in options:
            validate_recipe(option)
        if len({engine.digest(r)[:16] for r in options}) != 19:
            raise ValueError(f'Duplicate settings for {model}')


@contextmanager
def study_context():
    with patch.multiple(engine, VERSION=VERSION, MODULE=MODULE, LAUNCHER=LAUNCHER, OUTPUT=OUTPUT,
                        MODELS=MODELS, SEEDS=SEEDS, source_hash=source_hash, validate_recipe=validate_recipe):
        yield


def plan_for(model, recipe, seed):
    if model not in MODELS or seed not in SEEDS:
        raise ValueError('Unknown model or seed')
    if recipe == control(model):
        if seed == SEEDS[0]:
            raise ValueError('The matched control runs only on repeat seeds')
    elif not any(recipe in recipes(model, track) for track in TRACKS):
        raise ValueError('Unregistered recipe for model')
    plan = engine.build_plan(model, recipe, seed)
    cfg = plan['config']
    protocol = VERSION + ('_mt_temporal_consistency_v1' if model == engine.grid.TC else '')
    if (cfg['evaluation_protocol'] != protocol or cfg['launcher_script'] != LAUNCHER
            or cfg['dataset']['split_seed'] != 42 or cfg['early_stopping']
            or cfg['paper_baseline_dataset'] != engine.DATASET or cfg['n_epochs'] != 60
            or cfg['dataset']['num_workers'] != 0 or cfg['loss_agg'] != 'mean_membrane_potentials'):
        raise ValueError('Incorrect search protocol')
    opts = {k: recipe[k] for k in EXTRA}
    cfg['adaptive'] = opts
    width = opts['width']
    cfg['l1']['n_neurons'] = width
    cfg['l2'].update(n_neurons=width, input_size=width)
    cfg['l_out']['input_size'] = width
    cfg['paper_baseline_deviations'].extend([
        'Adaptive staged training to 60 epochs, selection on validation only',
        'Training settings ' + ', '.join(f'{key}={value}' for key, value in opts.items())])
    if opts['cosine']:
        cfg['scheduler'] = 'cosine'
        cfg['scheduler_min_lr'] = cfg['lr'] * .05
    plan['overrides'] += [f'++adaptive.{k}={json.dumps(v)}' for k, v in opts.items()] + [
        f'++l1.n_neurons={width}', f'++l2.n_neurons={width}',
        f'++scheduler={cfg["scheduler"]}', f'++scheduler_min_lr={cfg["scheduler_min_lr"]}',
        f'++paper_baseline_deviations={json.dumps(cfg["paper_baseline_deviations"])}']
    if plan['directory'] != local_path(cfg['logdir']) or not plan['directory'].is_relative_to(local_path(OUTPUT)):
        raise ValueError('Unsafe output directory')
    return plan


def queue_path(track):
    return local_path(OUTPUT) / 'queues' / track


def control_seed(track):
    return SEEDS[1 + TRACKS.index(track)]


def promote(model, track, target, candidates, rows):
    index = STAGES.index(target)
    count = (6, 3, 2)[index]
    if (len(rows) != count or len(candidates) != count
            or len({engine.digest(r) for r in candidates}) != count):
        raise ValueError('Incomplete stage')
    for recipe, row in zip(candidates, rows):
        if (row['model'] != model or row['recipe'] != recipe or recipe not in recipes(model, track)
                or row['trial'] != engine.digest(recipe)[:16] or row['seed'] != SEEDS[0]
                or row['status'] != 'verified' or row['completed_epochs'] != target):
            raise ValueError('Mismatched promotion cohort')
    ranked = sorted(rows, key=lambda r: (-r['tail_mean'], r['tail_ce'], r['trial']))
    return [r['recipe'] for r in ranked[:STUDY['survivors'][index]]]


def summarize(model, recipe, rows):
    if ([r['seed'] for r in rows] != list(SEEDS[1:]) or any(
            r['model'] != model or r['recipe'] != recipe or r['completed_epochs'] != 60
            or r['status'] != 'verified' or r['trial'] != engine.digest(recipe)[:16] for r in rows)):
        raise ValueError('All three independent repeat records are required')
    fields = ('validation_accuracy', 'validation_ce', 'clean_train_accuracy', 'gap_pp',
              'tail_mean', 'tail_sd')
    stats = {}
    for key in fields:
        values = [r[key] for r in rows]
        stats[key] = dict(mean=mean(values), sample_sd=stdev(values))
    return dict(trial=rows[0]['trial'], recipe=recipe, stats=stats, repeats=rows)


def rank(entry):
    stats = entry['stats']
    return (-stats['validation_accuracy']['mean'], stats['validation_ce']['mean'], entry['trial'])
