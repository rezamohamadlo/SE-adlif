"""Portable registration and validation-only plans for the EventMix follow-up."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from unittest.mock import patch

from omegaconf import OmegaConf

from project_paths import ROOT, local_path
from scripts.cifar10dvs_adaptive import evidence, run as adaptive, study as parent
from scripts.run_cifar10dvs_full import read_json

engine = parent.engine
VERSION = 'cifar10dvs_eventmix_v1'
MODULE = 'scripts.cifar10dvs_eventmix.run'
LAUNCHER = MODULE.replace('.', '/') + '.py'
OUTPUT = f'results/experiments/{VERSION}'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
MODELS = tuple(STUDY['controls'])
TRACKS = ('input', 'encoder', 'temporal')
SCREENS = tuple(STUDY['screen_seeds'])
REPEATS = tuple(STUDY['repeat_seeds'])
SEEDS = SCREENS + REPEATS
COUNT_TARGET = 'datasets.cifar10dvs_event_counts.EventCountSpatialShiftCIFAR10DVS'
EXTRA = dict(counts=False, angle=0, zoom=0., flip=False, blocks=0, before_pool=False,
             ema=0., extra_js=0.)


@lru_cache(maxsize=1)
def source_hash():
    sources = (DEFINITION, 'datasets/cifar10dvs_event_counts.py', 'scripts/prepare_cifar10dvs_event_counts.py',
               *(f'scripts/cifar10dvs_eventmix/{name}.py' for name in ('__init__', 'model', 'study', 'run')))
    return engine.digest([parent.source_hash(), *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for path in sources]])


def queue_path(track):
    return local_path(OUTPUT) / 'queues' / track


def control(model, track):
    entry = STUDY['controls'][model]
    base = dict(parent.control(model), event_mix=entry['event_mix'], mixup=0.)
    if engine.digest(base)[:16] != entry['trial']:
        raise ValueError(f'Parent EventMix settings changed for {model}')
    # Independent matched controls belong to each scientific comparison, even if
    # a track moves to another PC. They are never pooled as additional seeds.
    return dict(base, **EXTRA, comparison=track, variant='control')


def recipes(model, track):
    return [dict(control(model, track), variant='candidate', **change)
            for change in STUDY['tracks'][track]]


def validate_recipe(recipe):
    parent.validate_recipe(recipe)
    if not any(recipe in [control(m, recipe['comparison']), *recipes(m, recipe['comparison'])]
               for m in MODELS):
        raise ValueError('Unregistered EventMix candidate')


def validate_study():
    if (STUDY['version'] != VERSION or STUDY['hours'] != 24 or tuple(STUDY['tracks']) != TRACKS
            or MODELS != ('SE_adLIF', 'DTH_SE_adLIF', 'MT_TC_SE_adLIF')
            or SEEDS != (15013, 16033, 17011, 18013, 19001)
            or tuple(len(STUDY['tracks'][t]) for t in TRACKS) != (5, 4, 5)):
        raise ValueError('Changed EventMix registration')
    path = local_path(STUDY['parent'])
    if path.exists():
        if engine.sha256(path) != STUDY['parent_sha256']:
            raise ValueError('Prior augmentation evidence changed')
        original = read_json(path)['finalists']
        for m in MODELS:
            if original[m]['trial'] != STUDY['controls'][m]['trial']:
                raise ValueError('Control does not match the previous EventMix finalist')
    for m in MODELS:
        for track in TRACKS:
            base = control(m, track)
            entries = recipes(m, track)
            if len({engine.digest(r)[:16] for r in entries}) != len(entries):
                raise ValueError('Duplicate candidate')
            for r in entries:
                validate_recipe(r)
                changed = {k for k in r if k != 'variant' and r[k] != base[k]}
                allowed = dict(input={'counts', 'angle', 'zoom', 'flip'}, encoder={'blocks', 'before_pool'},
                               temporal={'ema', 'extra_js', 'cosine', 'warmup'})
                if (not changed or not changed <= allowed[track] or r['blocks'] not in (0, 1, 2)
                        or r['ema'] not in (0., .99) or r['extra_js'] not in (0., .1)
                        or r['angle'] not in (0, 12) or r['zoom'] not in (0., .15)):
                    raise ValueError('Unregistered change to a matched control')


@contextmanager
def study_context():
    # Reuse the frozen per-stage process, timing, checkpoint and evidence code.
    # No changes to the earlier study or to ordinary classification workers.
    shared = dict(VERSION=VERSION, MODULE=MODULE, OUTPUT=OUTPUT, MODELS=MODELS,
                  SEEDS=SEEDS, source_hash=source_hash)
    with patch.multiple(engine, **shared, LAUNCHER=LAUNCHER, validate_recipe=validate_recipe), \
         patch.multiple(adaptive, **shared, STAGES=(60,), queue_path=queue_path), \
         patch.multiple(evidence, STAGES=(60,), SEEDS=SEEDS):
        yield


def plan_for(model, recipe, seed):
    track = recipe['comparison']
    if model not in MODELS or track not in TRACKS or seed not in SEEDS:
        raise ValueError('Unknown model, track or seed')
    if recipe == control(model, track):
        if seed not in REPEATS:
            raise ValueError('Controls require confirmation seeds')
    elif recipe not in recipes(model, track):
        raise ValueError('Invalid model-specific recipe')
    plan = engine.build_plan(model, recipe, seed)
    cfg = plan['config']
    protocol = VERSION + ('_mt_temporal_consistency_v1' if model == engine.grid.TC else '')
    if (cfg['evaluation_protocol'] != protocol or cfg['launcher_script'] != LAUNCHER
            or cfg['dataset']['split_seed'] != 42 or cfg['early_stopping'] or cfg['run_test']
            or cfg['n_epochs'] != 60 or cfg['batch_size'] != 128 or cfg['dataset']['num_workers']
            or cfg['loss_agg'] != 'mean_membrane_potentials' or cfg['cifar10dvs_stem'] != 'pooled'
            or cfg['paper_baseline_dataset'] != engine.DATASET
            or cfg['cifar10dvs_mixup_alpha'] or not plan['directory'].is_relative_to(local_path(OUTPUT))):
        raise ValueError('Unexpected effective protocol')
    changes = {}
    if recipe['counts']:
        cfg['dataset'].update(_target_=COUNT_TARGET, count_manifest_sha256=STUDY['count_manifest_sha256'])
        changes.update({'dataset.' + k: cfg['dataset'][k] for k in ('_target_', 'count_manifest_sha256')})
    if recipe['cosine']:
        cfg.update(scheduler='cosine', scheduler_min_lr=cfg['lr'] * .05)
        changes.update(scheduler=cfg['scheduler'], scheduler_min_lr=cfg['scheduler_min_lr'])
    opts = {k: recipe[k] for k in (*parent.EXTRA, *EXTRA, 'comparison', 'variant')}
    opts['parent_trial'] = STUDY['controls'][model]['trial']
    opts['parent_sha256'] = STUDY['parent_sha256']
    cfg['adaptive'] = opts
    changes.update({'adaptive.' + k: v for k, v in opts.items()})
    cfg['paper_baseline_deviations'].extend([
        'EventMix validation tuning with a fixed 60 epoch horizon and no warm start',
        ', '.join(f'{key}={value}' for key, value in opts.items())])
    changes['paper_baseline_deviations'] = cfg['paper_baseline_deviations']
    plan['overrides'] += [f'++{key}={json.dumps(value)}' for key, value in changes.items()]
    return plan
