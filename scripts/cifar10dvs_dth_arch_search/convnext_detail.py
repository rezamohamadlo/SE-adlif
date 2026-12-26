"""Combine the leading ConvNeXt encoder with detailed event maps and within-animal CE."""

import argparse
import hashlib
from unittest.mock import patch

import torch
from torch.nn import functional as F

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_transfer as convnext
from . import fine_resolution
from . import run as parent
from . import spatial_confirmation as confirmation
from . import spatial_detail as detail

VERSION = 'cifar10dvs_dth_convnext_detail_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
TRIAL = 'convnext_detail96_fine'


class FineConvNeXtDTH(convnext.ConvNeXtDTH):
    def __init__(self, recipe, layers):
        super().__init__(recipe, layers)
        self.input_side = recipe['input_side']

    def forward(self, counts):
        side = self.input_side
        groups = counts.reshape(len(counts), self.groups, -1, 2, side, side).sum(dim=2)
        positive, negative = (groups.flatten(0, 1).log1p() / 4.).clamp(0, 1).unbind(1)
        images = torch.stack((positive, negative, .5 + .5 * (positive - negative)), dim=1)
        images = F.interpolate(images, (self.side, self.side), mode='bilinear', align_corners=False)
        images = ((images - self.image_mean) / self.image_sd).contiguous(memory_format=torch.channels_last)
        return self.dth(self.encoder(images).reshape(len(counts), self.groups, -1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    screen = parent.STUDY['screen_seed']
    base = local_path(convnext.OUTPUT) / 'convnext_eight' / 'CIFAR10DVS' / f'seed_{screen}' / 'RESULT.json'
    baseline = ENGINE.read_json(base)
    cfg = baseline['config']
    scripts = ('convnext_detail', 'convnext_transfer', 'fine_resolution', 'spatial_confirmation', 'spatial_detail')
    hashes = {name: hashlib.sha256(local_path(f'scripts/cifar10dvs_dth_arch_search/{name}.py').read_bytes().replace(
        b'\r\n', b'\n')).hexdigest() for name in scripts}
    expected_source = ENGINE.digest([parent.source_hash(), convnext.WEIGHTS_SHA256, hashes['convnext_transfer']])
    if (cfg['source_sha256'] != expected_source or cfg['recipe'] != convnext.TRIALS['convnext_eight']
            or cfg['seed'] != screen or cfg['manifest_sha256'] != parent.MANIFEST or cfg['test_evaluated']
            or baseline['status'] != 'complete'
            or ENGINE.sha256(local_path(convnext.WEIGHTS, must_exist=True)) != convnext.WEIGHTS_SHA256):
        raise ValueError('ConvNeXt screen or initialization evidence has changed')
    _, spatial, source, spatial_receipt = confirmation.load_screen(local_path(detail.OUTPUT))
    recipe = dict(cfg['recipe'], input_side=96, animal_labels=spatial['recipe']['animal_labels'],
                  fine_weight=spatial['recipe']['fine_weight'])
    layers = dict(zip(('l1', 'l2'), cfg['dth']), baseline=cfg['paper_baseline'])
    fingerprint = ENGINE.digest([source, expected_source, hashes, ENGINE.sha256(base), ENGINE.sha256(spatial_receipt)])
    inputs = ENGINE.read_json(local_path(f'{fine_resolution.OUTPUT}/INPUT_96.json'))
    if args.check_only:
        if inputs['spatial_size'] != recipe['input_side'] or inputs['split'] != parent.MANIFEST:
            raise ValueError('Unexpected 96-bin input registration')
        print(f'{VERSION} | {TRIAL} | source {fingerprint}')
        return
    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)
    freeze = ENGINE.freeze

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = cfg['initial_weights']
        return freeze(path, payload)

    try:
        parent.check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, SpikingVgg=FineConvNeXtDTH,
                                              run_epoch=detail.run_epoch, TRIALS={TRIAL: recipe}), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='convnext_detail_queue', cutoff=parent.STUDY['cutoff']):
            with patch.object(parent, 'cache_context', lambda: fine_resolution.resolution(96)):
                data, cache = parent.datasets()
            if inputs['cache_sha256'] != cache or inputs['split'] != parent.MANIFEST:
                raise ValueError('Prepared input identity changed')
            freeze(root / 'BASELINE.json', dict(receipt=portable_path(base), receipt_sha256=ENGINE.sha256(base),
                                                spatial_receipt=portable_path(spatial_receipt),
                                                spatial_receipt_sha256=ENGINE.sha256(spatial_receipt)))
            result = parent.train(TRIAL, screen, data, cache, layers, fingerprint)
            accuracy = result['validation_accuracy']
            ranking = dict(trial=TRIAL, validation_accuracy=accuracy)
            atomic_json(root / 'RANKING.json', ranking)
            print(f'{TRIAL} | {accuracy:.2%} validation', flush=True)
            if accuracy > parent.STUDY['minimum_mean_validation']:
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
