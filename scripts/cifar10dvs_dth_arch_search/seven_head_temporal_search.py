"""Search training-only temporal jitter recipes across seven ConvNeXt readouts."""

import argparse
from datetime import datetime
import time
from unittest.mock import patch

import numpy as np
import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import convnext_temporal_detail as temporal
from . import run as parent
from . import six_head_encoder_transfer as transfer
from . import six_head_search as study

VERSION = 'cifar10dvs_convnext_seven_head_temporal_search_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
SEED = study.SCREEN_SEED
MODELS = study.pilot.MODELS
VARIANTS = {
    'jitter96': dict(time_jitter=.35),
    'jitter96_light_mix': dict(time_jitter=.35, event_mix=.2),
    'jitter96_animal_loss': dict(time_jitter=.35, animal_weight=.35),
    'jitter96_stronger': dict(time_jitter=.65),
}
INITIAL = 'CIFAR10-DVS-adapted ConvNeXt-Tiny encoder from the selected DTH checkpoint with a fresh recurrent readout'


def jitter(frames, offsets):
    """Shift fractional count mass to neighbors and retain it at each boundary."""
    shape = (len(frames),) + (1,) * (frames.ndim - 1)
    displacement = frames.new_tensor(offsets).reshape(shape)
    zero = torch.zeros_like(frames[:, :1])
    earlier = torch.cat((frames[:, 1:], zero), dim=1)
    later = torch.cat((zero, frames[:, :-1]), dim=1)
    earlier[:, 0] += frames[:, 0]
    later[:, -1] += frames[:, -1]
    displaced = torch.where(displacement >= 0, later, earlier)
    return torch.lerp(frames, displaced, displacement.abs())


def run_epoch_for(animals):
    ordinary = study.run_epoch_for(96, animals)
    crop_flip = study.detail.crop_flip

    def run_epoch(net, loader, recipe, *, optimizer=None, seed=0, epoch=0):
        if optimizer is None:
            return ordinary(net, loader, recipe, seed=seed, epoch=epoch)
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 913]))
        strength = recipe['time_jitter']

        def transformed(frames, geometry_rng, side):
            spatial = crop_flip(frames, geometry_rng, side)
            return jitter(spatial, rng.uniform(-strength, strength, size=len(spatial)))

        with patch.object(study.detail, 'crop_flip', transformed):
            return ordinary(net, loader, recipe, optimizer=optimizer, seed=seed, epoch=epoch)
    return run_epoch


def configuration():
    weights, evidence = transfer.load_encoder()
    base, cells = study.pilot.study_config()
    recipes, layers = {}, {}
    for model in MODELS:
        for variant, options in VARIANTS.items():
            trial = f'{model}/{variant}'
            recipes[trial] = dict(base[model], input_side=96, epochs=65, lr=.00008, warmup=4,
                                  encoder_source=evidence, **options)
            layers[trial] = cells[model]
    source = ENGINE.digest([VERSION, SEED, evidence, recipes, layers, study.study_config()[2],
                            *[temporal.verified.sha(name) for name in ('seven_head_temporal_search', 'six_head_encoder_transfer')]])
    return weights, evidence, recipes, layers, source


def records_from_disk(root, config):
    _, _, recipes, layers, source = config
    rows = {}
    for path in sorted(root.glob('*/*/CIFAR10DVS/seed_*/RESULT.json')):
        result = ENGINE.read_json(path)
        cfg = result['config']
        trial = cfg['trial']
        checkpoint = local_path(result['best_checkpoint'], must_exist=True)
        if (result['status'] != 'complete' or cfg != ENGINE.read_json(path.parent / 'FULL_RUN_CONFIG.json')
                or cfg['study'] != VERSION or cfg['seed'] != SEED or cfg['source_sha256'] != source or cfg['test_evaluated']
                or cfg['recipe'] != recipes[trial] or cfg['dth'] != [layers[trial]['l1'], layers[trial]['l2']]
                or cfg['manifest_sha256'] != parent.MANIFEST or cfg['cache_sha256'] != study.CACHES[96]
                or path.parent.name != f'seed_{SEED}' or path.parent.parent.parent != root / trial
                or result['completed_epochs'] != recipes[trial]['epochs']
                or abs(result['validation_correct'] / 1800 - result['validation_accuracy']) > 1e-10
                or ENGINE.sha256(path.parent / 'metrics.csv') != result['metrics_sha256']
                or checkpoint.parent != path.parent / 'ckpt' or ENGINE.sha256(checkpoint) != result['best_checkpoint_sha256']):
            raise ValueError(f'Unexpected completed jitter result: {portable_path(path)}')
        rows[trial] = result
    return rows


def publish(root, rows):
    ranking = []
    lines = ['# Seven-head temporal jitter search', '', f'Screening seed {SEED}. Cutoff {study.CUTOFF}.', '',
             '| Model | Best completed recipe | Validation |', '|---|---|---:|']
    for model in MODELS:
        options = [record for trial, record in rows.items() if trial.startswith(model + '/')]
        if not options:
            lines.append(f'| {model} | Pending | Pending |')
            continue
        best = min(options, key=lambda row: (-row['validation_correct'], row['validation_ce'], row['config']['trial']))
        trial = best['config']['trial']
        rank = dict(model=model, trial=trial, validation=best['validation_accuracy'], seed=SEED,
                    receipt=f'{OUTPUT}/{trial}/CIFAR10DVS/seed_{SEED}/RESULT.json')
        ranking.append(rank)
        lines.append(f'| {model} | {trial.split("/")[-1]} | {rank["validation"]:.2%} |')
    atomic_json(root / 'RANKING.json', dict(rows=ranking, completed_trials=len(rows), test_evaluated=False))
    atomic_text(root / 'RANKING.md', '\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    args = parser.parse_args(argv)
    models = tuple(dict.fromkeys(args.models))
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
        frames = torch.arange(24, dtype=torch.float32).reshape(3, 8, 1)
        shifted = jitter(frames, [-.35, 0., .35])
        torch.testing.assert_close(shifted.sum(dim=1), frames.sum(dim=1))
        for model in models:
            trial = f'{model}/jitter96'
            build_model(recipes[trial], layers[trial])
        print(f'{len(models)} heads verified | event-count conservation verified | seed {SEED}')
        return
    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)
    deadline = datetime.fromisoformat(study.CUTOFF).timestamp()
    freeze = ENGINE.freeze

    def check_time():
        if time.time() >= deadline:
            raise parent.CutoffReached('Sunday 07:00 Tehran cutoff reached')

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = INITIAL
        return freeze(path, payload)

    try:
        check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=recipes,
                                              SpikingVgg=build_model, CUTOFF=deadline, check_time=check_time,
                                              run_epoch=run_epoch_for(animals), cache_context=lambda: study.fine_resolution.resolution(96)), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source, freeze=freeze_config), \
             ENGINE.attempt(root, phase='seven_head_temporal_search', cutoff=study.CUTOFF, models=models):
            rows = records_from_disk(root, config)
            data, cache = parent.datasets()
            if cache != study.CACHES[96]:
                raise ValueError('Verified count cache changed')
            freeze(root / 'ENCODER_SOURCE.json', evidence)
            order = models
            for variant in VARIANTS:
                for model in order:
                    trial = f'{model}/{variant}'
                    rows[trial] = parent.train(trial, SEED, data, cache, layers[trial], source)
                    publish(root, rows)
                    print(f'{trial}/{SEED} | completed validation {rows[trial]["validation_accuracy"]:.2%}', flush=True)
                order = tuple(sorted(models, key=lambda model: (max(row['validation_accuracy'] for name, row in rows.items()
                                                                    if name.startswith(model + '/')), models.index(model))))
    except parent.CutoffReached as exc:
        print(f'{exc}. Last completed epoch preserved.', flush=True)


if __name__ == '__main__':
    main()
