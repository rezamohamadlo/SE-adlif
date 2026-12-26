"""Extend the eight-step within-animal loss screen to 96 and 128 spatial bins."""

import argparse
import hashlib
from contextlib import contextmanager
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import run as parent
from . import spatial_confirmation as confirmation
from . import spatial_detail as detail
from . import visual_transfer as visual

VERSION = 'cifar10dvs_dth_fine_resolution_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
SIDES = (96, 128)


@contextmanager
def resolution(side):
    settings = dict(detail.SETTINGS, spatial_size=side)
    shape = (9000, 8, 2 * side**2)
    with patch.multiple(detail, SIDE=side, SHAPE=shape, SETTINGS=settings, CACHE=f'dth{side}_equal_events8_v1'), \
         detail.cache_context(), patch.object(detail.counts, 'encode_counts', detail.encode):
        yield


def prepare(root, side):
    archive, original = detail.read_original()
    with resolution(side), study_lock(archive), ENGINE.attempt(root, phase='prepare_counts', spatial_size=side):
        detail.cache_source.prepare(archive, *original)
        _, digest = detail.cache_source.open_cache(archive, parent.MANIFEST)
        ENGINE.freeze(root / f'INPUT_{side}.json', dict(spatial_size=side, cache_sha256=digest, split=parent.MANIFEST))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--prepare', action='store_true')
    args = parser.parse_args(argv)
    winner, cfg, source, receipt = confirmation.load_screen(local_path(detail.OUTPUT))
    if winner != 'detail64_fine':
        raise ValueError('This extension requires the 64-bin within-animal loss configuration')
    scripts = ('spatial_detail', 'spatial_confirmation', 'visual_transfer', 'fine_resolution')
    paths = [visual.DEFINITION] + [f'scripts/cifar10dvs_dth_arch_search/{name}.py' for name in scripts]
    fingerprint = ENGINE.digest([source, ENGINE.sha256(receipt), *[
        hashlib.sha256(local_path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in paths]])
    trials = {f'detail{side}_fine': dict(cfg['recipe'], input_side=side, spatial_size=side) for side in SIDES}
    root = local_path(OUTPUT)
    if args.check_only:
        print(f'{VERSION} | {len(trials)} recipes | source {fingerprint}')
        return
    layers = dict(zip(('l1', 'l2'), cfg['dth']), baseline=cfg['paper_baseline'])
    freeze = ENGINE.freeze
    torch.set_float32_matmul_precision('high')

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = cfg['initial_weights']
        return freeze(path, payload)

    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION,
                                              SpikingVgg=detail.DetailedDTH, run_epoch=detail.run_epoch, TRIALS=trials), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='fine_resolution_prepare' if args.prepare else 'fine_resolution_queue',
                            cutoff=parent.STUDY['cutoff']):
            if args.prepare:
                for side in SIDES:
                    parent.check_time()
                    prepare(root, side)
                return
            screen = parent.STUDY['screen_seed']
            rows = []
            freeze(root / 'BASELINE.json', dict(receipt=portable_path(receipt), receipt_sha256=ENGINE.sha256(receipt)))
            for name, recipe in trials.items():
                parent.check_time()
                side = recipe['input_side']
                manifest = ENGINE.read_json(root / f'INPUT_{side}.json')
                with patch.object(parent, 'cache_context', lambda: resolution(side)):
                    data, cache = parent.datasets()
                if manifest['cache_sha256'] != cache or manifest['split'] != parent.MANIFEST:
                    raise ValueError(f'Prepared input identity changed for {side} bins')
                result = parent.train(name, screen, data, cache, layers, fingerprint)
                score = result['validation_accuracy']
                rows.append(dict(trial=name, validation_accuracy=score))
                if score > parent.STUDY['minimum_mean_validation']:
                    seeds = parent.STUDY['confirmation_seeds']
                    hits = sum(parent.train(name, seed, data, cache, layers, fingerprint)['validation_correct']
                               for seed in seeds)
                    rows[-1]['confirmation_accuracy'] = hits / (1800 * len(seeds))
                atomic_json(root / 'RANKING.json', dict(screens=rows))
                print(f'{name} | {score:.2%} validation', flush=True)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
