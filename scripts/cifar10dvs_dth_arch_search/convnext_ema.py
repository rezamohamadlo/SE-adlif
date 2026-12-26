"""Screen exponential averaging of the 96-bin temporal ConvNeXt/DTH model."""

import argparse
from unittest.mock import patch

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_confirmation as verified
from . import convnext_temporal_detail as temporal
from . import run as parent

VERSION = 'cifar10dvs_dth_convnext_ema_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
TRIAL = 'convnext_eight_temporal96_ema'


class EmaConvNeXtDTH(nn.Module):
    def __init__(self, recipe, layers):
        super().__init__()
        self.net = temporal.spatial_model.FineConvNeXtDTH(recipe, layers)
        update = get_ema_multi_avg_fn(recipe['ema_decay'])

        def average(current, recent, step):
            if torch.is_floating_point(current[0]) or torch.is_complex(current[0]):
                update(current, recent, step)
            else:
                for target, source in zip(current, recent):
                    target.copy_(source)

        self.ema = AveragedModel(self.net, multi_avg_fn=average, use_buffers=True)
        self.ema.requires_grad_(False).eval()

    def forward(self, counts):
        return self.net(counts) if self.training else self.ema(counts)

    def apply_parameter_constraints(self):
        self.net.apply_parameter_constraints()
        self.ema.update_parameters(self.net)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    reference, result = verified.load_screen(temporal.OUTPUT, temporal.TRIAL)
    reference_from, base = verified.load_screen(verified.base.OUTPUT, 'convnext_eight_temporal')
    cfg = result['config']
    source, expected = verified.expected_identity(base['config'])
    input_path = local_path(f'{temporal.fine_resolution.OUTPUT}/INPUT_{temporal.SIDE}.json')
    inputs = ENGINE.read_json(input_path)
    script_names = ('convnext_temporal_detail', 'convnext_detail', 'fine_resolution', 'spatial_detail')
    temporal_fingerprint = ENGINE.digest([source, ENGINE.sha256(reference_from), ENGINE.sha256(input_path), *[
        verified.sha(name) for name in script_names]])
    if (cfg['source_sha256'] != temporal_fingerprint or cfg['recipe'] != dict(expected, input_side=temporal.SIDE)
            or cfg['cache_sha256'] != inputs['cache_sha256'] or inputs['split'] != parent.MANIFEST
            or ENGINE.sha256(local_path(verified.base.WEIGHTS, must_exist=True)) != verified.base.WEIGHTS_SHA256):
        raise ValueError('The completed 96-bin temporal reference differs from its registration')
    recipe = dict(cfg['recipe'], ema_decay=.995, ema_buffers='average_float_copy_integer')
    fingerprint = ENGINE.digest([temporal_fingerprint, ENGINE.sha256(reference), verified.sha('convnext_ema')])
    if args.check_only:
        print(f'{VERSION} | {TRIAL} | source {fingerprint}')
        return
    layers = dict(zip(('l1', 'l2'), cfg['dth']), baseline=cfg['paper_baseline'])
    raw_augmentation = parent.parent_recipe()
    augmentation = dict(raw_augmentation, cutout=round(raw_augmentation['cutout'] * temporal.SIDE / 48))
    freeze, build_optimizer = ENGINE.freeze, parent.build_optimizer
    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = cfg['initial_weights']
        return freeze(path, payload)

    try:
        parent.check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION,
                                              SpikingVgg=EmaConvNeXtDTH, TRIALS={TRIAL: recipe},
                                              build_optimizer=lambda net, r: build_optimizer(net.net, r),
                                              cache_context=lambda: temporal.fine_resolution.resolution(temporal.SIDE),
                                              crop_flip=lambda x, rng: temporal.detail.crop_flip(x, rng, temporal.SIDE),
                                              parent_recipe=lambda: augmentation), \
             patch.object(temporal.detail.augmentation, 'SIDE', temporal.SIDE), \
             patch.object(temporal.detail.geometry, 'SIDE', temporal.SIDE), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='convnext_ema_queue', cutoff=parent.STUDY['cutoff']):
            data, cache = parent.datasets()
            if cache != inputs['cache_sha256']:
                raise ValueError('The 96-bin input cache changed')
            freeze(root / 'BASELINE.json', dict(receipt=portable_path(reference), receipt_sha256=ENGINE.sha256(reference)))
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
