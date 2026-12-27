"""Transfer the CIFAR10-DVS-adapted DTH encoder to six fresh recurrent heads."""

import argparse
from datetime import datetime
import time
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_temporal_detail as teacher
from . import run as parent
from . import six_head_search as study

VERSION = 'cifar10dvs_convnext_six_head_encoder_transfer_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
TRIAL = 'dth_encoder96'
SEED = study.SCREEN_SEED


def load_encoder():
    receipt = local_path(teacher.OUTPUT) / teacher.TRIAL / 'CIFAR10DVS/seed_36007/RESULT.json'
    result = ENGINE.read_json(receipt)
    cfg = result['config']
    path = local_path(result['best_checkpoint'], must_exist=True)
    if (result['status'] != 'complete' or cfg['trial'] != teacher.TRIAL or cfg['seed'] != 36007
            or cfg['test_evaluated'] or cfg['manifest_sha256'] != parent.MANIFEST
            or cfg['cache_sha256'] != study.CACHES[96] or cfg['recipe']['input_side'] != 96
            or path.parent != receipt.parent / 'ckpt' or ENGINE.sha256(path) != result['best_checkpoint_sha256']
            or ENGINE.sha256(receipt.parent / 'metrics.csv') != result['metrics_sha256']):
        raise ValueError('The DTH encoder source differs from its completed validation evidence')
    saved = torch.load(path, weights_only=True, map_location='cpu')
    if saved['config'] != cfg or saved['best']['epoch'] != result['selected_epoch']:
        raise ValueError('DTH encoder checkpoint metadata differs from its receipt')
    prefix = 'encoder.'
    weights = {name.removeprefix(prefix): value for name, value in saved['model'].items() if name.startswith(prefix)}
    evidence = dict(checkpoint=portable_path(path), checkpoint_sha256=result['best_checkpoint_sha256'],
                    result=portable_path(receipt), result_sha256=ENGINE.sha256(receipt),
                    source_seed=cfg['seed'], source_validation_accuracy=result['validation_accuracy'])
    return weights, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    weights, evidence = load_encoder()
    templates, cells, source = study.study_config()
    recipes, layers = {}, {}
    for model in study.MODELS:
        name, base = f'{model}/{TRIAL}', f'{model}/maps96'
        recipes[name] = dict(templates[base], epochs=65, lr=.00008, warmup=4, encoder_source=evidence)
        layers[name] = cells[base]
    script = local_path('scripts/cifar10dvs_dth_arch_search/six_head_encoder_transfer.py')
    fingerprint = ENGINE.digest([VERSION, source, evidence, recipes, script.read_text(encoding='utf-8')])
    animals = study.protected_inputs(recipes)
    if not torch.cuda.is_available():
        raise ValueError('This search requires CUDA')

    def build_model(recipe, layer_options):
        model = study.build_model(recipe, layer_options)
        model.encoder.load_state_dict(weights)
        return model

    if args.check_only:
        first = next(iter(recipes))
        build_model(recipes[first], layers[first])
        print(f'{len(recipes)} new readout trials | verified DTH encoder source | seed {SEED}')
        return
    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)
    deadline = datetime.fromisoformat(study.CUTOFF).timestamp()
    freeze = ENGINE.freeze
    results = []

    def check_time():
        if time.time() >= deadline:
            raise parent.CutoffReached('Sunday 07:00 Tehran cutoff reached')

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = 'CIFAR10-DVS-adapted ConvNeXt-Tiny encoder from the selected DTH checkpoint with a fresh recurrent readout'
        return freeze(path, payload)

    try:
        check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=recipes,
                                              SpikingVgg=build_model, CUTOFF=deadline, check_time=check_time,
                                              run_epoch=study.run_epoch_for(96, animals),
                                              cache_context=lambda: study.fine_resolution.resolution(96)), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='encoder_transfer_queue', cutoff=study.CUTOFF):
            data, cache = parent.datasets()
            if cache != study.CACHES[96]:
                raise ValueError('Verified count cache changed')
            freeze(root / 'ENCODER_SOURCE.json', evidence)
            for name in recipes:
                result = parent.train(name, SEED, data, cache, layers[name], fingerprint)
                results.append(dict(model=recipes[name]['head'], trial=name, seed=SEED,
                                    validation_accuracy=result['validation_accuracy'],
                                    validation_correct=result['validation_correct'],
                                    above_target=result['validation_correct'] > study.TARGET_CORRECT))
                atomic_json(root / 'RANKING.json', dict(rows=results, source=evidence, test_evaluated=False))
                print(f'{name} | completed validation {result["validation_accuracy"]:.2%}', flush=True)
    except parent.CutoffReached as exc:
        print(f'{exc}. Last completed epoch preserved.', flush=True)


if __name__ == '__main__':
    main()
