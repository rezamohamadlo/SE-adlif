"""Combine the best completed encoder/readout rate trial with temporal jitter."""

import argparse
from datetime import datetime
import time
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_temporal_detail as temporal
from . import run as parent
from . import seven_head_rate_search as rate
from . import seven_head_temporal_search as jitter
from . import six_head_search as study

VERSION = 'cifar10dvs_convnext_seven_head_rate_jitter_search_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
TRIAL = 'selected_rates_jitter96'


def configuration(*, preview=False):
    base = rate.configuration()
    weights, evidence, candidates, cells, inherited = base
    completed = {} if preview else rate.records_from_disk(local_path(rate.OUTPUT), base)
    if not preview and set(completed) != set(candidates):
        raise ValueError('All 21 rate-screen trials must be verified before selecting the combined recipes')

    recipes, layers, selected = {}, {}, {}
    for model in rate.MODELS:
        names = [f'{model}/{variant}' for variant in rate.RATES]
        if preview:
            winner = names[0]
        else:
            winner = min(names, key=lambda name: (-completed[name]['validation_correct'],
                                                    completed[name]['validation_ce'], name))
            result_path = local_path(f'{rate.OUTPUT}/{winner}/CIFAR10DVS/seed_{rate.SEED}/RESULT.json')
            selected[model] = dict(trial=winner, receipt=portable_path(result_path),
                                   receipt_sha256=ENGINE.sha256(result_path),
                                   validation=completed[winner]['validation_accuracy'])
        trial = f'{model}/{TRIAL}'
        recipes[trial] = dict(candidates[winner], time_jitter=jitter.VARIANTS['jitter96']['time_jitter'])
        layers[trial] = cells[winner]
    fingerprint = ENGINE.digest([VERSION, inherited, selected, recipes,
                                 temporal.verified.sha('seven_head_rate_jitter_search')])
    return (weights, evidence, recipes, layers, fingerprint), selected


def records_from_disk(root, config):
    with patch.object(rate, 'VERSION', VERSION):
        return rate.records_from_disk(root, config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--models', nargs='+', choices=rate.MODELS, default=rate.MODELS)
    args = parser.parse_args(argv)
    models = tuple(dict.fromkeys(args.models))
    config, selection = configuration(preview=args.check_only)
    weights, evidence, recipes, layers, source = config
    animals = study.protected_inputs(recipes)
    if not torch.cuda.is_available():
        raise ValueError('This search requires CUDA')

    def build_model(recipe, layer_options):
        builder = temporal.spatial_model.FineConvNeXtDTH if recipe['head'] == 'DTH_SE_adLIF' else study.build_model
        model = builder(recipe, layer_options)
        model.encoder.load_state_dict(weights)
        return model

    if args.check_only:
        for model in models:
            trial = f'{model}/{TRIAL}'
            net = build_model(recipes[trial], layers[trial])
            rate.build_optimizer(net, recipes[trial])
        print(f'{len(models)} combined trial definitions passed using preview rates | {torch.cuda.get_device_name()}')
        return

    root = local_path(OUTPUT)
    deadline = datetime.fromisoformat(study.CUTOFF).timestamp()
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze

    def check_time():
        if time.time() >= deadline:
            raise parent.CutoffReached('Sunday 07:00 Tehran cutoff reached')

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = jitter.INITIAL
        return freeze(path, payload)

    try:
        check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=recipes,
                                              SpikingVgg=build_model, CUTOFF=deadline, check_time=check_time,
                                              build_optimizer=rate.build_optimizer, run_epoch=jitter.run_epoch_for(animals),
                                              cache_context=lambda: study.fine_resolution.resolution(96)), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source, freeze=freeze_config), \
             ENGINE.attempt(root, phase='combined_rate_jitter_search', cutoff=study.CUTOFF):
            rows = records_from_disk(root, config)
            data, cache = parent.datasets()
            if cache != study.CACHES[96]:
                raise ValueError('Verified count cache changed')
            freeze(root / 'ENCODER_SOURCE.json', evidence)
            freeze(root / 'RATE_SELECTION.json', dict(selection=selection, seed=rate.SEED, test_evaluated=False))
            for model in models:
                trial = f'{model}/{TRIAL}'
                rows[trial] = parent.train(trial, rate.SEED, data, cache, layers[trial], source)
                ranking = [dict(trial=name, validation=row['validation_accuracy'], seed=rate.SEED) for name, row in rows.items()]
                atomic_json(root / 'RANKING.json', dict(rows=ranking, test_evaluated=False))
                print(f'{trial}/{rate.SEED} | completed validation {rows[trial]["validation_accuracy"]:.2%}', flush=True)
    except parent.CutoffReached as exc:
        print(f'{exc}. Last completed epoch preserved.', flush=True)


if __name__ == '__main__':
    main()
