"""Search full-sensor event maps with the common seven-head ConvNeXt recipe."""

import argparse
from datetime import datetime
import time
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_temporal_detail as temporal
from . import run as parent
from . import seven_head_temporal_search as matched
from . import six_head_search as study

VERSION = 'cifar10dvs_convnext_seven_head_spatial_search_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
SEED = matched.SEED
SIDE = 128
VARIANTS = {'native128': {}, 'native128_animal': {'animal_weight': .35}, 'native128_light_mix': {'event_mix': .2}}


def configuration():
    weights, evidence, common, cells, inherited = matched.configuration()
    recipes, layers = {}, {}
    for model in matched.MODELS:
        original = f'{model}/jitter96'
        base = dict(common[original], input_side=SIDE)
        del base['time_jitter']
        for variant, options in VARIANTS.items():
            trial = f'{model}/{variant}'
            recipes[trial] = dict(base, **options)
            layers[trial] = cells[original]
    source = ENGINE.digest([VERSION, inherited, recipes, temporal.verified.sha('seven_head_spatial_search')])
    return weights, evidence, recipes, layers, source


def records_from_disk(root, config):
    _, _, recipes, layers, source = config
    rows = {}
    for path in sorted(root.glob('*/*/CIFAR10DVS/seed_*/RESULT.json')):
        record = ENGINE.read_json(path)
        cfg = record['config']
        trial = cfg['trial']
        checkpoint = local_path(record['best_checkpoint'], must_exist=True)
        if (record['status'] != 'complete' or cfg != ENGINE.read_json(path.parent / 'FULL_RUN_CONFIG.json')
                or cfg['study'] != VERSION or cfg['seed'] != SEED or cfg['source_sha256'] != source or cfg['test_evaluated']
                or cfg['recipe'] != recipes[trial] or cfg['dth'] != [layers[trial]['l1'], layers[trial]['l2']]
                or cfg['manifest_sha256'] != parent.MANIFEST or cfg['cache_sha256'] != study.CACHES[SIDE]
                or path.parent.name != f'seed_{SEED}' or path.parent.parent.parent != root / trial
                or record['completed_epochs'] != recipes[trial]['epochs']
                or abs(record['validation_correct'] / 1800 - record['validation_accuracy']) > 1e-10
                or ENGINE.sha256(path.parent / 'metrics.csv') != record['metrics_sha256']
                or checkpoint.parent != path.parent / 'ckpt' or ENGINE.sha256(checkpoint) != record['best_checkpoint_sha256']):
            raise ValueError(f'Unexpected completed spatial result: {portable_path(path)}')
        rows[trial] = record
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--prepare-data', action='store_true')
    args = parser.parse_args(argv)
    root = local_path(OUTPUT)
    deadline = datetime.fromisoformat(study.CUTOFF).timestamp()

    def check_time():
        if time.time() >= deadline:
            raise parent.CutoffReached('Sunday 07:00 Tehran cutoff reached')

    if args.prepare_data:
        check_time()
        with study_lock(root), patch.multiple(ENGINE, VERSION=VERSION, source_hash=parent.source_hash):
            study.fine_resolution.prepare(root, SIDE)
            prepared = ENGINE.read_json(root / f'INPUT_{SIDE}.json')
            if prepared['cache_sha256'] != study.CACHES[SIDE]:
                raise ValueError('Prepared cache does not match the other PCs')
        return
    config = configuration()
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
        trial = next(iter(recipes))
        build_model(recipes[trial], layers[trial])
        print(f'{len(recipes)} registered native-resolution trials | verified inputs | {torch.cuda.get_device_name()}')
        return
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = matched.INITIAL
        return freeze(path, payload)

    try:
        check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=recipes,
                                              SpikingVgg=build_model, CUTOFF=deadline, check_time=check_time,
                                              run_epoch=study.run_epoch_for(SIDE, animals),
                                              cache_context=lambda: study.fine_resolution.resolution(SIDE)), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source, freeze=freeze_config), \
             ENGINE.attempt(root, phase='seven_head_spatial_search', cutoff=study.CUTOFF):
            rows = records_from_disk(root, config)
            data, cache = parent.datasets()
            if cache != study.CACHES[SIDE]:
                raise ValueError('Verified count cache changed')
            freeze(root / 'ENCODER_SOURCE.json', evidence)
            for variant in VARIANTS:
                for model in matched.MODELS:
                    trial = f'{model}/{variant}'
                    rows[trial] = parent.train(trial, SEED, data, cache, layers[trial], source)
                    ranking = [dict(trial=name, validation=row['validation_accuracy'], seed=SEED) for name, row in rows.items()]
                    atomic_json(root / 'RANKING.json', dict(rows=ranking, test_evaluated=False))
                    print(f'{trial}/{SEED} | completed validation {rows[trial]["validation_accuracy"]:.2%}', flush=True)
    except parent.CutoffReached as exc:
        print(f'{exc}. Last completed epoch preserved.', flush=True)


if __name__ == '__main__':
    main()
