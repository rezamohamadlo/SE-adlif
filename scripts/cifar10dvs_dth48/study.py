"""Frozen DTH-only tuning registration and portable, matched Hydra plans."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from unittest.mock import patch

from omegaconf import OmegaConf

from project_paths import ROOT, local_path
from scripts.cifar10dvs_adaptive import evidence, run as adaptive, study as parent
from .data import SETTINGS

engine = parent.engine
VERSION = 'cifar10dvs_dth48_v1'
MODULE = 'scripts.cifar10dvs_dth48.run'
LAUNCHER = MODULE.replace('.', '/') + '.py'
TARGET = 'scripts.cifar10dvs_dth48.data.Count48Data'
OUTPUT = f'results/experiments/{VERSION}'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
MODEL = STUDY['model']
SEEDS = tuple(STUDY['seeds'])
EPOCHS = STUDY['epochs']
RECIPES = tuple(STUDY['recipes'])
TRACKS = ('rotation_a', 'rotation_b', 'rotation_c')
MANIFEST = STUDY['manifest_sha256']


@lru_cache(maxsize=1)
def source_hash():
    sources = (DEFINITION, 'scripts/prepare_cifar10dvs.py', 'scripts/prepare_cifar10dvs_event_counts.py',
               'datasets/cifar10dvs_event_counts.py', 'scripts/run_cifar10dvs_pilot.py',
               'extended_seed_study.py', 'config/main.yaml', 'config/paper_baseline.yaml',
               'config/comparison/common.yaml', 'config/comparison/CIFAR10DVS.yaml',
               'config/dataset/cifar10dvs.yaml', 'config/experiment/CIFAR10DVS_SE_adLIF.yaml',
               'config/experiment/CIFAR10DVS_DTH_SE_adLIF.yaml',
               *(f'scripts/cifar10dvs_dth48/{name}.py' for name in ('__init__', 'data', 'model', 'study', 'run')))
    return engine.digest([parent.source_hash(), *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for path in sources]])


def queue_path(track):
    return local_path(OUTPUT) / 'queues' / track


def assignments(track):
    if (STUDY['version'] != VERSION or MODEL != 'DTH_SE_adLIF' or EPOCHS != 300
            or STUDY['hours'] * 3600 != adaptive.LIMIT or STUDY['hours'] != 24
            or SEEDS != (21001, 22003, 23003) or RECIPES != ('mean_ce', 'tet', 'tet_eventmix')
            or STUDY['channels'] != [64, 128, 256, 256]):
        raise ValueError('Changed registration')
    offset = TRACKS.index(track)
    return [(RECIPES[(offset + i) % len(RECIPES)], seed) for i, seed in enumerate(SEEDS)]


@contextmanager
def study_context():
    # Keep process, deadline, resume and checkpoint evidence handling identical to the earlier queues.
    shared = dict(VERSION=VERSION, MODULE=MODULE, OUTPUT=OUTPUT, MODELS=(MODEL,),
                  SEEDS=SEEDS, source_hash=source_hash)
    with patch.multiple(engine, **shared, LAUNCHER=LAUNCHER), \
         patch.multiple(adaptive, **shared, STAGES=(EPOCHS,), queue_path=queue_path), \
         patch.multiple(evidence, STAGES=(EPOCHS,), SEEDS=SEEDS):
        yield


def recipe(name):
    common = {k: STUDY[k] for k in ('channels', 'current_gain', 'roll', 'flip')}
    return dict(name=name, **common, **STUDY['recipes'][name])


def validate_config(cfg):
    name, seed = cfg['search_trial'], cfg['random_seed']
    data = cfg['dataset']
    if (seed not in SEEDS or name not in RECIPES or cfg['dth48'] != recipe(name)
            or cfg['logdir'] != f'{OUTPUT}/{name}/{MODEL}/CIFAR10DVS/seed_{seed}'
            or cfg['launcher_script'] != LAUNCHER or cfg['evaluation_protocol'] != VERSION
            or cfg['cifar10dvs_pilot_source_sha256'] != source_hash()
            or cfg['paper_baseline_dataset'] != 'CIFAR10DVS' or not cfg['paper_baseline_version']
            or cfg['model_variant'] != MODEL or not cfg['two_layers']
            or any(cfg[k]['cell'] != MODEL.lower() or cfg[k]['n_neurons'] != 360 for k in ('l1', 'l2'))
            or cfg['l1']['input_size'] != 2304 or data['_target_'] != TARGET or data['num_workers']
            or any(data[k] != v for k, v in SETTINGS.items()) or data['manifest_sha256'] != MANIFEST
            or data['batch_size'] != cfg['batch_size'] or cfg['batch_size'] != 32
            or cfg['lr'] != .001 or cfg['scheduler'] != 'cosine' or cfg['scheduler_min_lr'] != 0
            or cfg['n_epochs'] != EPOCHS or cfg['loss_agg'] != 'mean_membrane_potentials'
            or cfg['tracking_metric'] != 'val_acc' or cfg['tracking_mode'] != 'max'
            or cfg['early_stopping'] or cfg['run_test'] is not False or cfg['init_ckpt_path']
            or cfg.get('evaluation') or cfg.get('evaluation_file')):
        raise ValueError('Unexpected effective DTH pilot configuration')


def plan_for(name, seed, cache_sha):
    opt = recipe(name)
    changes = {'dataset._target_': TARGET, 'dataset.cache_sha256': cache_sha,
               'dataset.spatial_size': SETTINGS['spatial_size'], 'dataset.frames': SETTINGS['frames'],
               'dataset.num_workers': 0, 'l1.input_size': 9 * opt['channels'][-1],
               'scheduler': 'cosine', 'scheduler_min_lr': 0., 'n_epochs': EPOCHS,
               'lr': STUDY['lr'], 'batch_size': STUDY['batch_size'], 'dropout': STUDY['dropout'],
               'run_test': False, 'early_stopping': False,
               **{f'dth48.{k}': v for k, v in opt.items()}}
    deviations = ['DTH validation tuning from scratch with raw count input',
                  'Eight Conv-BN-LIF layers, normalized DTH currents and per-frame linear readout',
                  *[f'{k}={v}' for k, v in changes.items()]]
    with engine.pilot_protocol(MANIFEST, version=VERSION, seeds=SEEDS, source_sha=source_hash()):
        runner = engine.runner
        runner.RUN_LOGDIR = f'{OUTPUT}/{name}'
        runner.PROTOCOL[engine.DATASET].update(changes, launcher_script=LAUNCHER,
                                               search_trial=name, paper_baseline_deviations=deviations)
        plan, = runner.build_plan(MODEL, seeds=(seed,), datasets=(engine.DATASET,), inspect_existing=False)
    cfg = plan['config']
    validate_config(cfg)
    if cfg['ckpt_path'] or cfg['dataset']['cache_sha256'] != cache_sha or plan['directory'] != local_path(cfg['logdir']):
        raise ValueError('Unexpected initial weights, cache identity or output path')
    plan['overrides'] = [f'hydra.run.dir={json.dumps(cfg["logdir"])}' if arg.startswith('hydra.run.dir=')
                         else arg for arg in plan['overrides']]
    plan['identity'] = dict(study=VERSION, dataset=engine.DATASET, trial=name, model=MODEL, seed=seed,
                            recipe=opt, manifest_sha256=MANIFEST, cache_sha256=cache_sha,
                            source_sha256=source_hash(), completed_epochs=EPOCHS)
    return plan
