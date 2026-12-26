"""Confirm the completed spatial-detail screen winner with the registered new seeds."""

import argparse
import hashlib
from statistics import mean, stdev
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path, portable_path
from . import run as parent
from . import spatial_detail as detail
from . import visual_transfer as visual

ENGINE = parent.engine
TRIALS = {'detail64': (64, 0.), 'detail64_fine': (64, .35), 'detail48_fine': (48, .35)}


def load_screen(root):
    seed = parent.STUDY['screen_seed']
    prescreen = ENGINE.read_json(root / 'RANKING.json')['screens']
    if {row['trial'] for row in prescreen} != TRIALS.keys():
        raise ValueError('Waiting for the three completed spatial-detail screens')
    chosen = min(prescreen, key=lambda row: (-row['validation_accuracy'], row['trial']))
    trial = chosen['trial']
    folder = root / trial / 'CIFAR10DVS' / f'seed_{seed}'
    record = ENGINE.read_json(folder / 'RESULT.json')
    cfg = record['config']
    script = ROOT / 'scripts/cifar10dvs_dth_arch_search/spatial_detail.py'
    source = ENGINE.digest([parent.source_hash(), visual.STUDY['weights_sha256'],
                            hashlib.sha256(script.read_bytes().replace(b'\r\n', b'\n')).hexdigest()])
    _, original = detail.read_original()
    labels = sorted({row['label'] for row in original[0]['samples']
                     if row['split'] == 'train' and row['id'].split('/')[0] in detail.ANIMAL_NAMES})
    side, weight = TRIALS[trial]
    recipe = dict(visual.build_trials()['transfer_eight'], animal_labels=labels, input_side=side, fine_weight=weight)
    if (len(labels) != 6 or cfg['source_sha256'] != source or cfg['recipe'] != recipe or cfg['seed'] != seed
            or cfg['test_evaluated'] or cfg['manifest_sha256'] != parent.MANIFEST
            or record['status'] != 'complete' or record['validation_accuracy'] != chosen['validation_accuracy']):
        raise ValueError('Selected spatial-detail screen does not match the original registration')
    return trial, cfg, source, folder / 'RESULT.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    root = local_path(detail.OUTPUT)
    trial, cfg, source, receipt = load_screen(root)
    recipe = cfg['recipe']
    layers = dict(zip(('l1', 'l2'), cfg['dth']), baseline=cfg['paper_baseline'])
    seeds = parent.STUDY['confirmation_seeds']
    if args.check_only:
        print(f'{trial} | spatial confirmation seeds {seeds}')
        return
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = cfg['initial_weights']
        return freeze(path, payload)

    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=detail.OUTPUT, VERSION=detail.VERSION,
                                              SpikingVgg=detail.DetailedDTH, TRIALS={trial: recipe},
                                              run_epoch=detail.run_epoch), \
             patch.multiple(ENGINE, VERSION=detail.VERSION, source_hash=lambda: source, freeze=freeze_config), \
             ENGINE.attempt(root, phase='spatial_confirmation', trial=trial, seeds=seeds):
            if recipe['input_side'] == 64:
                with patch.object(parent, 'cache_context', detail.cache_context):
                    datasets, cache = parent.datasets()
            else:
                datasets, cache = parent.datasets()
            parent.train(trial, cfg['seed'], datasets, cache, layers, source)
            freeze(root / 'CONFIRMATION_PLAN.json', dict(trial=trial, seeds=seeds, screen=portable_path(receipt),
                                                        screen_sha256=ENGINE.sha256(receipt), cutoff=parent.STUDY['cutoff']))
            rows = [parent.train(trial, seed, datasets, cache, layers, source) for seed in seeds]
            scores = [row['validation_accuracy'] for row in rows]
            hits = sum(row['validation_correct'] for row in rows)
            count = 1800 * len(seeds)
            atomic_json(root / 'CONFIRMATION.json', dict(trial=trial, seeds=seeds, per_seed=scores, mean=mean(scores),
                                                        sd=stdev(scores), correct=hits, count=count,
                                                        above_target=hits > round(count * parent.STUDY['minimum_mean_validation'])))
            print(f'{trial} | {mean(scores):.2%} validation across {len(seeds)} fresh seeds', flush=True)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
