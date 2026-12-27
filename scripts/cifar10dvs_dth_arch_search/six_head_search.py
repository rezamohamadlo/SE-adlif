"""Search for validation accuracy above 84% in the six non-DTH heads."""

import argparse
from contextlib import nullcontext
from datetime import datetime
import hashlib
from statistics import mean, stdev
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from extended_seed_study import atomic_json, study_lock
from functional.temporal_consistency import temporal_js_loss
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import convnext_detail as spatial_model
from . import fine_resolution
from . import run as parent
from . import seven_model_pilot as pilot
from . import spatial_detail as detail

VERSION = 'cifar10dvs_convnext_six_head_search_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
CUTOFF = '2026-12-27T07:00:00+03:30'
MODELS = ('SE_adLIF', 'MT_SE_adLIF', 'LT_DTH_SE_adLIF', 'MT_TC_SE_adLIF', 'AMT_SE_adLIF', 'SA_MT_SE_adLIF')
SCREEN_SEED = 41011
REPEAT_SEEDS = (46021, 47033)
TARGET_CORRECT = 1512
CACHES = {
    48: pilot.CACHE_SHA,
    96: 'b542eb1e7c0c95ee35288304082952c1ba154c136e22249632d6d7c6937727cc',
    128: '721eadebcbf151fd355c8f4442bd8128caed2013d88243c565d7c2360f8d531d',
}
VARIANTS = {
    'maps96': dict(input_side=96),
    'maps128': dict(input_side=128),
    'maps48': dict(input_side=48),
    'maps96_faster_membrane': dict(input_side=96, membrane_factor=.75),
    'maps96_animal_loss': dict(input_side=96, animal_weight=.35),
    'maps96_light_mix': dict(input_side=96, event_mix=.2),
    'maps96_lower_lr': dict(input_side=96, lr=.00015),
    'maps96_head_dropout': dict(input_side=96, dropout=.3),
}
INITIAL_WEIGHTS = 'ImageNet-1K ConvNeXt-Tiny with fresh recurrent readout'


def build_model(recipe, layers):
    with patch.object(pilot.backbone, 'DTHReadout', pilot.RecurrentReadout):
        return spatial_model.FineConvNeXtDTH(recipe, layers)


def study_config():
    base, cells = pilot.study_config()
    source_files = ('six_head_search', 'convnext_detail', 'fine_resolution', 'spatial_detail')
    hashes = [hashlib.sha256(local_path(f'scripts/cifar10dvs_dth_arch_search/{name}.py').read_bytes().replace(
        b'\r\n', b'\n')).hexdigest() for name in source_files]
    fingerprint = ENGINE.digest([VERSION, pilot.fingerprint(base, cells), CACHES, SCREEN_SEED, REPEAT_SEEDS, *hashes])
    recipes, layers = {}, {}
    for model in MODELS:
        for variant, changes in VARIANTS.items():
            trial = f'{model}/{variant}'
            recipe = dict(base[model], **changes)
            recipes[trial] = recipe
            layers[trial] = dict(cells[model])
            for name in ('l1', 'l2'):
                cell = cells[model][name]
                layers[trial][name] = dict(cell, tau_u_range=[value * recipe.get('membrane_factor', 1.)
                                                            for value in cell['tau_u_range']])
    return recipes, layers, fingerprint


def protected_inputs(recipes):
    pilot.verify_inputs()
    archive, original = parent.read_original()
    labels = sorted({row['label'] for row in original[0]['samples'] if row['split'] == 'train'
                     and row['id'].split('/')[0] in detail.ANIMAL_NAMES})
    if len(labels) != 6:
        raise ValueError('Unexpected animal labels in the sealed training cohort')
    for side in sorted({recipe['input_side'] for recipe in recipes.values()} - {48}):
        with fine_resolution.resolution(side):
            parent.source.open_cache(archive, parent.MANIFEST, CACHES[side])
    return labels


def run_epoch_for(side, animal_labels):
    original, options = parent.run_epoch, parent.parent_recipe()
    geometry = dict(options, cutout=round(options['cutout'] * side / 48))

    def run_epoch(net, loader, recipe, *, optimizer=None, seed=0, epoch=0):
        def loss(logits, targets, **kwargs):
            value = F.cross_entropy(logits, targets, **kwargs)
            if optimizer is None:
                return value
            if tc := recipe.get('temporal_consistency'):
                blocks = logits.new_zeros((len(logits), logits.shape[-1]), dtype=torch.long)
                value = value + tc['weight'] * temporal_js_loss(logits.transpose(1, 2), blocks[:, :1], blocks, tc['window'])
            if weight := recipe.get('animal_weight'):
                group = logits[:, animal_labels].log_softmax(1)
                value = value - weight * (group * targets[:, animal_labels]).sum(1).mean()
            return value

        with patch.multiple(parent, F=SimpleNamespace(cross_entropy=loss, one_hot=F.one_hot),
                            parent_recipe=lambda: geometry, crop_flip=lambda x, rng: detail.crop_flip(x, rng, side)), \
             patch.object(detail.augmentation, 'SIDE', side), patch.object(detail.geometry, 'SIDE', side):
            return original(net, loader, recipe, optimizer=optimizer, seed=seed, epoch=epoch)
    return run_epoch


def load_results(root, recipes, layers, fingerprint):
    records = {}
    for path in sorted(root.glob('*/*/CIFAR10DVS/seed_*/RESULT.json')):
        record = ENGINE.read_json(path)
        cfg = record['config']
        trial, seed = cfg['trial'], cfg['seed']
        checkpoint = local_path(record['best_checkpoint'], must_exist=True)
        expected = recipes[trial]
        if (record['status'] != 'complete' or cfg != ENGINE.read_json(path.parent / 'FULL_RUN_CONFIG.json')
                or cfg['study'] != VERSION or cfg['source_sha256'] != fingerprint or cfg['test_evaluated']
                or cfg['recipe'] != expected or cfg['manifest_sha256'] != parent.MANIFEST or cfg['split_seed'] != 42
                or cfg['cache_sha256'] != CACHES[expected['input_side']]
                or cfg['dth'] != [layers[trial]['l1'], layers[trial]['l2']]
                or path.parent.name != f'seed_{seed}' or path.parent.parent.parent != root / trial
                or seed not in (SCREEN_SEED, *REPEAT_SEEDS) or record['completed_epochs'] != expected['epochs']
                or abs(record['validation_correct'] / 1800 - record['validation_accuracy']) > 1e-10
                or ENGINE.sha256(path.parent / 'metrics.csv') != record['metrics_sha256']
                or checkpoint.parent != path.parent / 'ckpt' or ENGINE.sha256(checkpoint) != record['best_checkpoint_sha256']):
            raise ValueError(f'Unexpected completed run evidence at {portable_path(path)}')
        records[trial, seed] = record
    return records


def screens(records, model):
    return sorted(((trial, row) for (trial, seed), row in records.items()
                   if seed == SCREEN_SEED and trial.startswith(model + '/')),
                  key=lambda item: (-item[1]['validation_correct'], item[1]['validation_ce'], item[0]))


def report(root, records):
    rows = []
    lines = ['# CIFAR10-DVS six-head validation search', '', f'Cutoff {CUTOFF}. Target above 84% validation.', '',
             '| Model | Best screen | Validation | Above 84% | Fresh-seed validation |', '|---|---|---:|---|---:|']
    for model in MODELS:
        available = screens(records, model)
        if not available:
            lines.append(f'| {model} | Pending | Pending | Pending | Pending |')
            continue
        trial, best = available[0]
        repeats = [records[trial, seed] for seed in REPEAT_SEEDS if (trial, seed) in records]
        accuracy = best['validation_accuracy']
        above = best['validation_correct'] > TARGET_CORRECT
        values = [row['validation_accuracy'] for row in repeats]
        repeat = f'{mean(values):.2%} ({len(values)})' if values else 'Pending'
        if len(values) > 1:
            repeat += f' ± {100 * stdev(values):.2f} pp'
        variant = trial.split('/')[-1]
        rows.append(dict(model=model, variant=variant, screen_seed=SCREEN_SEED, validation=accuracy,
                         correct=best['validation_correct'], above_target=above,
                         fresh_validation=[dict(seed=row['config']['seed'], accuracy=row['validation_accuracy']) for row in repeats]))
        lines.append(f'| {model} | {variant} | {accuracy:.2%} | {"Yes" if above else "No"} | {repeat} |')
    atomic_json(root / 'SEARCH_RESULTS.json', dict(cutoff=CUTOFF, test_evaluated=False, rows=rows,
                                                   completed_runs=len(records)))
    atomic_text(root / 'SEARCH_RESULTS.md', '\n'.join(lines) + '\n')


def next_job(records, models):
    for model in models:
        trial = f'{model}/maps96'
        if (trial, SCREEN_SEED) not in records:
            return trial, SCREEN_SEED
    best = {model: screens(records, model)[0] for model in models}
    unsolved = [model for model in models if best[model][1]['validation_correct'] <= TARGET_CORRECT]
    for pool in (unsolved, models):
        proposals = []
        for model in pool:
            for variant in VARIANTS:
                trial = f'{model}/{variant}'
                if (trial, SCREEN_SEED) not in records:
                    proposals.append((len(screens(records, model)), models.index(model), trial))
                    break
        if pool == models or not proposals:
            for seed in REPEAT_SEEDS:
                for model in models:
                    trial, row = best[model]
                    if row['validation_correct'] > TARGET_CORRECT and (trial, seed) not in records:
                        return trial, seed
        if proposals:
            return min(proposals)[-1], SCREEN_SEED
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--summarize', action='store_true')
    args = parser.parse_args(argv)
    models = tuple(dict.fromkeys(args.models))
    recipes, layers, fingerprint = study_config()
    root = local_path(OUTPUT)
    if args.summarize:
        with study_lock(root):
            report(root, load_results(root, recipes, layers, fingerprint))
        return
    animals = protected_inputs(recipes)
    if not torch.cuda.is_available():
        raise ValueError('This search requires CUDA')
    if args.check_only:
        for model in models:
            trial = f'{model}/maps96'
            net = build_model(recipes[trial], layers[trial])
            print(f'{trial} | seed {SCREEN_SEED} | {sum(p.numel() for p in net.parameters()):,} parameters')
        return
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze
    deadline = datetime.fromisoformat(CUTOFF).timestamp()
    current_epoch = {side: run_epoch_for(side, animals) for side in CACHES}

    def check_time():
        if time.time() >= deadline:
            raise parent.CutoffReached('Sunday 07:00 Tehran cutoff reached')

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = INITIAL_WEIGHTS
        return freeze(path, payload)

    records = {}
    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=recipes,
                                             SpikingVgg=build_model, CUTOFF=deadline, check_time=check_time), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='six_head_search', models=models, cutoff=CUTOFF):
            records = load_results(root, recipes, layers, fingerprint)
            data_cache = {}
            while True:
                parent.check_time()
                job = next_job(records, models)
                if job is None:
                    break
                trial, seed = job
                side = recipes[trial]['input_side']
                if side not in data_cache:
                    cache_context = patch.object(parent, 'cache_context', lambda: fine_resolution.resolution(side)) if side != 48 else nullcontext()
                    with cache_context:
                        data, digest = parent.datasets()
                    if digest != CACHES[side]:
                        raise ValueError(f'Count cache identity changed for {side} bins')
                    data_cache[side] = data
                with patch.object(parent, 'run_epoch', current_epoch[side]):
                    records[job] = parent.train(trial, seed, data_cache[side], CACHES[side], layers[trial], fingerprint)
                print(f'{trial}/{seed} | completed validation {records[job]["validation_accuracy"]:.2%}', flush=True)
                report(root, records)
            report(root, records)
    except parent.CutoffReached as exc:
        with study_lock(root):
            report(root, records)
        print(f'{exc}. Last completed epoch preserved.', flush=True)


if __name__ == '__main__':
    main()
