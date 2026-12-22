"""Matched 48-hour DTH tracks. Inherit the immutable 48x48 pilot and its Hydra guards."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
from unittest.mock import patch

from omegaconf import OmegaConf

from project_paths import ROOT, local_path
from scripts.cifar10dvs_dth48 import run as pilot, study as base
from scripts.cifar10dvs_dth48.study import EPOCHS, MANIFEST, MODEL, adaptive, engine, evidence
from .model import SearchDTH

VERSION = 'cifar10dvs_dth85_v1'
MODULE = 'scripts.cifar10dvs_dth85.run'
OUTPUT = f'results/experiments/{VERSION}'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
TRACKS = tuple(STUDY['tracks'])
SCREEN = STUDY['screen_seed']
REPEATS = tuple(STUDY['confirm_seeds'])
SEEDS = (SCREEN, *REPEATS)
CACHE = STUDY['cache_sha256']
LIMIT = STUDY['hours'] * 3600
MINIMUM = STUDY['minimum_validation']
PILOT_HASH = base.source_hash
CONTROL = base.recipe('tet_eventmix')


@lru_cache(maxsize=1)
def source_hash():
    original = PILOT_HASH()
    if original != STUDY['pilot_source_sha256']:
        raise ValueError('The frozen DTH pilot or inherited implementation changed')
    files = [DEFINITION, *(f'scripts/cifar10dvs_dth85/{part}.py'
                           for part in ('__init__', 'study', 'model', 'run'))]
    return engine.digest([original, *[hashlib.sha256((ROOT / f).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                      for f in files]])


def queue_path(track):
    return local_path(OUTPUT) / 'queues' / track


def control_job(track):
    # Exactly one run of each confirmation seed across all three PCs.
    return 'control', REPEATS[TRACKS.index(track)]


def candidates(track):
    return [f'{prefix}_{policy}' for prefix in STUDY['tracks'][track] for policy in STUDY['policies']]


def build_recipes():
    defaults = dict(CONTROL, encoding='raw', geometry='none', residual=False, channel_drop=0.,
                    weight_decay=0., cutmix=0.)
    entries = {'control': dict(defaults, name='control', **STUDY['geometry']['none'])}
    for track in TRACKS:
        for prefix, overrides in STUDY['tracks'][track].items():
            for key, policy in STUDY['policies'].items():
                name = f'{prefix}_{key}'
                values = dict(defaults, name=name, geometry='mild')
                values.update(overrides)
                values.update(STUDY['geometry'][values['geometry']])
                values.update(policy)
                if not values['tet']:
                    values['mse_weight'] = 0.
                entries[name] = values
    return entries


RECIPES = build_recipes()


def validate_study():
    if (STUDY['version'] != VERSION or TRACKS != ('augmentation', 'input', 'encoder')
            or SEEDS != (31013, 32003, 33013, 34019) or LIMIT != 48 * 3600 or MINIMUM != .85
            or EPOCHS != 300 or STUDY['finalists_per_track'] != 2 or len(RECIPES) != 28
            or any(len(candidates(t)) != 9 for t in TRACKS)):
        raise ValueError('Invalid DTH search registration')
    identities = set()
    for name, opt in RECIPES.items():
        identity = engine.digest({k: v for k, v in opt.items() if k != 'name'})
        if (identity in identities or opt['name'] != name or not 0 <= opt['channel_drop'] < 1
                or not 0 <= opt['event_mix'] <= 1 - opt['cutmix'] <= 1
                or opt['encoding'] not in ('raw', 'sqrt', 'log', 'context')
                or opt['tet'] != bool(opt['mse_weight']) or opt['weight_decay'] < 0):
            raise ValueError(f'Duplicate or invalid candidate {name}')
        identities.add(identity)


def validate_worker(cfg):
    base.validate_config(cfg)
    if (cfg['dataset']['cache_sha256'] != CACHE or cfg['dropout'] != base.STUDY['dropout']
            or cfg['search_trial'] == 'control' and cfg['random_seed'] == SCREEN):
        raise ValueError('Unregistered data or training configuration')


def plan_for(name, seed):
    if name not in RECIPES or seed not in SEEDS or (name == 'control' and seed == SCREEN):
        raise ValueError('Unknown trial or seed')
    plan = base.plan_for(name, seed, CACHE)
    validate_worker(plan['config'])
    return plan


@contextmanager
def study_context(started):
    # The pilot lives unchanged on disk. Only this process uses the new registration,
    # worker model, timing window and output root. Clean evaluation uses the same model.
    shared = dict(VERSION=VERSION, OUTPUT=OUTPUT, source_hash=source_hash)
    with patch.multiple(base, **shared, MODULE=MODULE, LAUNCHER=MODULE.replace('.', '/') + '.py',
                        SEEDS=SEEDS, RECIPES=tuple(RECIPES), recipe=RECIPES.__getitem__, queue_path=queue_path), \
         base.study_context(), patch.multiple(adaptive, LIMIT=LIMIT, STARTED=started), \
         patch.multiple(pilot, **shared, DTH48=SearchDTH, validate_config=validate_worker):
        yield
