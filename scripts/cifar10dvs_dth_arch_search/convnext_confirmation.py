"""Confirm the strongest completed ConvNeXt/DTH screen on the registered seeds."""

import argparse
import hashlib
from contextlib import nullcontext
from statistics import mean, stdev
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_detail as enhanced
from . import convnext_transfer as base
from . import fine_resolution
from . import run as parent
from . import spatial_confirmation as spatial
from . import spatial_detail as detail
from . import visual_transfer as visual

ENGINE = parent.engine


def sha(name):
    script = local_path(f'scripts/cifar10dvs_dth_arch_search/{name}.py')
    return hashlib.sha256(script.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def load_screen(output, trial):
    path = local_path(output) / trial / 'CIFAR10DVS' / f'seed_{parent.STUDY["screen_seed"]}' / 'RESULT.json'
    if not path.is_file():
        return None
    result = ENGINE.read_json(path)
    cfg = result['config']
    if (result['status'] != 'complete' or cfg['trial'] != trial or cfg['test_evaluated']
            or cfg['manifest_sha256'] != parent.MANIFEST or cfg['seed'] != parent.STUDY['screen_seed']):
        raise ValueError(f'Invalid ConvNeXt result {portable_path(path)}')
    return path, result


def expected_identity(cfg):
    expected = ENGINE.digest([parent.source_hash(), base.WEIGHTS_SHA256, sha('convnext_transfer')])
    if cfg['study'] == base.VERSION:
        return expected, base.TRIALS[cfg['trial']]
    spatial_trial, spatial_cfg, spatial_source, spatial_path = spatial.load_screen(local_path(detail.OUTPUT))
    if spatial_trial != 'detail64_fine' or cfg['study'] != enhanced.VERSION or cfg['trial'] != enhanced.TRIAL:
        raise ValueError('The selected ConvNeXt configuration has an unexpected source')
    base_path, baseline = load_screen(base.OUTPUT, 'convnext_eight')
    hashes = {name: sha(name) for name in ('convnext_detail', 'convnext_transfer', 'fine_resolution',
                                          'spatial_confirmation', 'spatial_detail')}
    expected = ENGINE.digest([spatial_source, expected, hashes, ENGINE.sha256(base_path), ENGINE.sha256(spatial_path)])
    recipe = dict(baseline['config']['recipe'], input_side=96, animal_labels=spatial_cfg['recipe']['animal_labels'],
                  fine_weight=spatial_cfg['recipe']['fine_weight'])
    return expected, recipe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    candidates = [load_screen(base.OUTPUT, name) for name in base.TRIALS]
    candidates.append(load_screen(enhanced.OUTPUT, enhanced.TRIAL))
    rows = [row for row in candidates if row is not None]
    if not rows:
        raise ValueError('A completed ConvNeXt screen is required')
    receipt, result = min(rows, key=lambda row: (-row[1]['validation_accuracy'], row[1]['config']['trial']))
    cfg = result['config']
    fingerprint, recipe = expected_identity(cfg)
    if (cfg['source_sha256'] != fingerprint or cfg['recipe'] != recipe
            or ENGINE.sha256(local_path(base.WEIGHTS, must_exist=True)) != base.WEIGHTS_SHA256):
        raise ValueError('The source or saved configuration of the chosen screen changed')
    trial = cfg['trial']
    seeds = parent.STUDY['confirmation_seeds']
    if args.check_only:
        print(f'{trial} | {result["validation_accuracy"]:.2%} screening | fresh seeds {seeds}')
        return
    root = receipt.parents[3]
    layers = dict(zip(('l1', 'l2'), cfg['dth']), baseline=cfg['paper_baseline'])
    is_detailed = cfg['study'] == enhanced.VERSION
    model = enhanced.FineConvNeXtDTH if is_detailed else base.ConvNeXtDTH
    epoch = detail.run_epoch if is_detailed else parent.run_epoch
    cache_ctx = patch.object(parent, 'cache_context', lambda: fine_resolution.resolution(96)) if is_detailed else nullcontext()
    freeze = ENGINE.freeze
    torch.set_float32_matmul_precision('high')

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = cfg['initial_weights']
        return freeze(path, payload)

    try:
        parent.check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=portable_path(root), VERSION=cfg['study'],
                                              SpikingVgg=model, run_epoch=epoch, TRIALS={trial: recipe}), \
             patch.multiple(ENGINE, VERSION=cfg['study'], source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='convnext_confirmation', trial=trial, seeds=seeds):
            with cache_ctx:
                data, cache = visual.datasets_for(recipe['cache'])
            parent.train(trial, cfg['seed'], data, cache, layers, fingerprint)
            freeze(root / f'CONFIRMATION_PLAN_{trial}.json', dict(trial=trial, seeds=seeds, screen=portable_path(receipt),
                                                                screen_sha256=ENGINE.sha256(receipt)))
            runs = [parent.train(trial, seed, data, cache, layers, fingerprint) for seed in seeds]
            scores = [run['validation_accuracy'] for run in runs]
            hits = sum(run['validation_correct'] for run in runs)
            count = 1800 * len(seeds)
            atomic_json(root / f'CONFIRMATION_{trial}.json', dict(trial=trial, per_seed=scores, seeds=seeds,
                validation_accuracy=mean(scores), sd=stdev(scores), correct=hits, count=count,
                above_target=hits > round(count * parent.STUDY['minimum_mean_validation'])))
            print(f'{trial} | {mean(scores):.2%} validation on {len(seeds)} fresh seeds', flush=True)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
