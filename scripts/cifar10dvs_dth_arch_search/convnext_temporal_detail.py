"""Test the leading temporal ConvNeXt/DTH recipe at finer event-map resolution."""

import argparse
import hashlib
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_confirmation as verified
from . import convnext_detail as spatial_model
from . import fine_resolution
from . import run as parent
from . import spatial_detail as detail

VERSION = 'cifar10dvs_dth_convnext_temporal_detail_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
TRIAL = 'convnext_eight_temporal96'
SIDE = 96


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    receipt, baseline = verified.load_screen(verified.base.OUTPUT, 'convnext_eight_temporal')
    cfg = baseline['config']
    source, expected = verified.expected_identity(cfg)
    if cfg['source_sha256'] != source or cfg['recipe'] != expected or not expected['tet']:
        raise ValueError('The completed temporal reference differs from its registration')
    if ENGINE.sha256(local_path(verified.base.WEIGHTS, must_exist=True)) != verified.base.WEIGHTS_SHA256:
        raise ValueError('Pretrained ConvNeXt weight identity changed')
    recipe = dict(expected, input_side=SIDE)
    layers = dict(zip(('l1', 'l2'), cfg['dth']), baseline=cfg['paper_baseline'])
    input_path = local_path(f'{fine_resolution.OUTPUT}/INPUT_{SIDE}.json')
    inputs = ENGINE.read_json(input_path)
    scripts = ('convnext_temporal_detail', 'convnext_detail', 'fine_resolution', 'spatial_detail')
    fingerprint = ENGINE.digest([source, ENGINE.sha256(receipt), ENGINE.sha256(input_path), *[
        hashlib.sha256(local_path(f'scripts/cifar10dvs_dth_arch_search/{name}.py').read_bytes().replace(
            b'\r\n', b'\n')).hexdigest() for name in scripts]])
    conversion = parent.parent_recipe()
    augmentation = dict(conversion, cutout=round(conversion['cutout'] * SIDE / 48))
    if args.check_only:
        print(f'{VERSION} | {TRIAL} | source {fingerprint}')
        return
    root = local_path(OUTPUT)
    freeze = ENGINE.freeze
    torch.set_float32_matmul_precision('high')

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = cfg['initial_weights']
        return freeze(path, payload)

    try:
        parent.check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION,
                                              SpikingVgg=spatial_model.FineConvNeXtDTH, TRIALS={TRIAL: recipe},
                                              cache_context=lambda: fine_resolution.resolution(SIDE),
                                              crop_flip=lambda x, rng: detail.crop_flip(x, rng, SIDE),
                                              parent_recipe=lambda: augmentation), \
             patch.object(detail.augmentation, 'SIDE', SIDE), patch.object(detail.geometry, 'SIDE', SIDE), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='convnext_temporal_detail_queue', cutoff=parent.STUDY['cutoff']):
            data, cache = parent.datasets()
            if inputs['spatial_size'] != SIDE or inputs['cache_sha256'] != cache or inputs['split'] != parent.MANIFEST:
                raise ValueError('Prepared input identity changed')
            freeze(root / 'BASELINE.json', dict(receipt=portable_path(receipt), receipt_sha256=ENGINE.sha256(receipt)))
            score = parent.train(TRIAL, parent.STUDY['screen_seed'], data, cache, layers, fingerprint)['validation_accuracy']
            ranking = dict(trial=TRIAL, validation_accuracy=score)
            atomic_json(root / 'RANKING.json', ranking)
            print(f'{TRIAL} | {score:.2%} validation', flush=True)
            if score > parent.STUDY['minimum_mean_validation']:
                seeds = parent.STUDY['confirmation_seeds']
                hits = sum(parent.train(TRIAL, seed, data, cache, layers, fingerprint)['validation_correct']
                           for seed in seeds)
                count = 1800 * len(seeds)
                ranking['confirmation'] = dict(seeds=seeds, validation_accuracy=hits / count, correct=hits, count=count,
                                               above_target=hits > round(count * parent.STUDY['minimum_mean_validation']))
                atomic_json(root / 'RANKING.json', ranking)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
