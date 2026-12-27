"""Verify six-head search results and repeat qualifying encoder-transfer recipes."""

import argparse
from datetime import datetime
from statistics import mean, stdev
import time
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import run as parent
from . import six_head_encoder_transfer as transfer
from . import six_head_search as study

ENGINE = parent.engine
INITIAL = 'CIFAR10-DVS-adapted ConvNeXt-Tiny encoder from the selected DTH checkpoint with a fresh recurrent readout'


def transfer_config():
    weights, evidence = transfer.load_encoder()
    templates, cells, source = study.study_config()
    recipes, layers = {}, {}
    for model in study.MODELS:
        trial, base = f'{model}/{transfer.TRIAL}', f'{model}/maps96'
        recipes[trial] = dict(templates[base], epochs=65, lr=.00008, warmup=4, encoder_source=evidence)
        layers[trial] = cells[base]
    script = local_path('scripts/cifar10dvs_dth_arch_search/six_head_encoder_transfer.py')
    fingerprint = ENGINE.digest([transfer.VERSION, source, evidence, recipes, script.read_text(encoding='utf-8')])
    return (weights, evidence, recipes, layers, fingerprint), (templates, cells, source)


def transfer_results(config):
    weights, evidence, recipes, layers, fingerprint = config
    root = local_path(transfer.OUTPUT)
    records = {}
    for path in sorted(root.glob('*/*/CIFAR10DVS/seed_*/RESULT.json')):
        record = ENGINE.read_json(path)
        cfg = record['config']
        trial, seed = cfg['trial'], cfg['seed']
        expected = recipes[trial]
        checkpoint = local_path(record['best_checkpoint'], must_exist=True)
        if (record['status'] != 'complete' or cfg != ENGINE.read_json(path.parent / 'FULL_RUN_CONFIG.json')
                or cfg['study'] != transfer.VERSION or cfg['source_sha256'] != fingerprint or cfg['test_evaluated']
                or cfg['recipe'] != expected or cfg['manifest_sha256'] != parent.MANIFEST or cfg['split_seed'] != 42
                or cfg['cache_sha256'] != study.CACHES[96] or cfg['initial_weights'] != INITIAL
                or cfg['dth'] != [layers[trial]['l1'], layers[trial]['l2']]
                or path.parent.name != f'seed_{seed}' or path.parent.parent.parent != root / trial
                or seed not in (study.SCREEN_SEED, *study.REPEAT_SEEDS) or record['completed_epochs'] != expected['epochs']
                or not 0 <= record['validation_correct'] <= 1800
                or abs(record['validation_correct'] / 1800 - record['validation_accuracy']) > 1e-10
                or ENGINE.sha256(path.parent / 'metrics.csv') != record['metrics_sha256']
                or checkpoint.parent != path.parent / 'ckpt' or ENGINE.sha256(checkpoint) != record['best_checkpoint_sha256']):
            raise ValueError(f'Unexpected completed encoder-transfer evidence at {portable_path(path)}')
        records[trial, seed] = record
    return records


def report(transfer_records, search_records):
    root = local_path(study.OUTPUT)
    document = ['# CIFAR10-DVS six-head validation results', '',
                f'Cutoff {study.CUTOFF}. Scores use the 1,800-record validation set.', '',
                '| Model | Best ImageNet-initialized screen | DTH encoder transfer screen | Best single-seed validation | Fresh repeats of best screen |',
                '|---|---:|---:|---:|---:|']
    rows = []
    for model in study.MODELS:
        original = study.screens(search_records, model)
        adapted = study.screens(transfer_records, model)
        available = original[:1] + adapted[:1]
        if not available:
            document.append(f'| {model} | Pending | Pending | Pending | Pending |')
            continue
        trial, best = min(available, key=lambda item: (-item[1]['validation_correct'], item[1]['validation_ce'], item[0]))
        source = transfer_records if best['config']['study'] == transfer.VERSION else search_records
        repeats = [source[trial, seed] for seed in study.REPEAT_SEEDS if (trial, seed) in source]
        values = [row['validation_accuracy'] for row in repeats]
        repeated = f'{mean(values):.2%} ({len(values)})' if values else 'Pending'
        if len(values) > 1:
            repeated += f' ± {100 * stdev(values):.2f} pp'
        matches = [[dict(trial=name, accuracy=record['validation_accuracy']) for name, record in branch[:1]]
                   for branch in (original, adapted)]
        screen_values = [f'{branch[0]["accuracy"]:.2%}' if branch else 'Pending' for branch in matches]
        document.append(f'| {model} | {screen_values[0]} | {screen_values[1]} | {best["validation_accuracy"]:.2%} | {repeated} |')
        output = transfer.OUTPUT if source is transfer_records else study.OUTPUT
        rows.append(dict(model=model, trial=trial, validation=best['validation_accuracy'], correct=best['validation_correct'],
                         above_target=best['validation_correct'] > study.TARGET_CORRECT,
                         imagenet=matches[0], encoder_transfer=matches[1],
                         repeat_scores=[dict(seed=row['config']['seed'], validation=row['validation_accuracy']) for row in repeats],
                         receipt=f'{output}/{trial}/CIFAR10DVS/seed_{study.SCREEN_SEED}/RESULT.json'))
    atomic_json(root / 'COMBINED_RESULTS.json', dict(cutoff=study.CUTOFF, test_evaluated=False, rows=rows,
        models_above_target=sum(row['above_target'] for row in rows), completed_runs=len(transfer_records) + len(search_records)))
    atomic_text(root / 'COMBINED_RESULTS.md', '\n'.join(document) + '\n')


def confirm(config):
    weights, evidence, recipes, layers, fingerprint = config
    root = local_path(transfer.OUTPUT)
    deadline = datetime.fromisoformat(study.CUTOFF).timestamp()
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze
    animals = study.protected_inputs(recipes)

    def check_time():
        if time.time() >= deadline:
            raise parent.CutoffReached('Sunday 07:00 Tehran cutoff reached')

    def build_model(recipe, layer_options):
        model = study.build_model(recipe, layer_options)
        model.encoder.load_state_dict(weights)
        return model

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = INITIAL
        return freeze(path, payload)

    try:
        check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=transfer.OUTPUT, VERSION=transfer.VERSION, TRIALS=recipes,
                                              SpikingVgg=build_model, CUTOFF=deadline, check_time=check_time,
                                              run_epoch=study.run_epoch_for(96, animals),
                                              cache_context=lambda: study.fine_resolution.resolution(96)), \
             patch.multiple(ENGINE, VERSION=transfer.VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='encoder_transfer_confirmation', cutoff=study.CUTOFF):
            records = transfer_results(config)
            trials = [trial for trial in recipes if (trial, study.SCREEN_SEED) in records
                      and records[trial, study.SCREEN_SEED]['validation_correct'] > study.TARGET_CORRECT]
            if not trials:
                return
            data, cache = parent.datasets()
            if cache != study.CACHES[96]:
                raise ValueError('Verified count cache changed')
            for seed in study.REPEAT_SEEDS:
                for trial in trials:
                    result = parent.train(trial, seed, data, cache, layers[trial], fingerprint)
                    print(f'{trial}/{seed} | completed validation {result["validation_accuracy"]:.2%}', flush=True)
    except parent.CutoffReached as exc:
        print(f'{exc}. Last completed epoch preserved.', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--confirm-transfer', action='store_true')
    args = parser.parse_args(argv)
    config, registered = transfer_config()
    if args.confirm_transfer:
        confirm(config)
    root = local_path(study.OUTPUT)
    with study_lock(root / 'rollup'):
        report(transfer_results(config), study.load_results(root, *registered))


if __name__ == '__main__':
    main()
