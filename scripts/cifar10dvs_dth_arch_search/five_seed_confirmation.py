"""Confirm the seven overnight validation-selected CIFAR10-DVS recipes on five fresh seeds."""

import argparse
from contextlib import contextmanager
import csv
import json
from math import isfinite
from statistics import mean, stdev
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import convnext_temporal_detail as dth
from . import selected_search_test as selected_test
from . import seven_head_rate_search as rate
from . import seven_head_search_review as review
from . import seven_head_temporal_search as temporal
from . import seven_model_full as old_full
from . import seven_model_test as testing
from . import six_head_search as study

VERSION = 'cifar10dvs_convnext_five_seed_confirmation_v1'
OUTPUT = f'results/experiments/{VERSION}'
MODELS = temporal.MODELS
SEEDS = (42013, 43019, 44021, 45007, 48017)
JOBS = old_full.jobs(MODELS, SEEDS)
ASSIGNMENTS = {pc: JOBS[pc - 1::3] for pc in (1, 2, 3)}
PARENT = study.parent
ENGINE = PARENT.engine
SIDE = 96
INITIAL_WEIGHTS = temporal.INITIAL


def freeze_recipes(root):
    prior = local_path(f'{temporal.OUTPUT}/BEST_RESULTS.json', must_exist=True)
    closeout = local_path(f'{temporal.OUTPUT}/OVERNIGHT_CLOSEOUT.json', must_exist=True)
    best = ENGINE.read_json(prior)
    overnight = ENGINE.read_json(closeout)
    if best['test_used_for_selection'] or overnight['test_used_for_selection'] or best['completed_runs'] != overnight['completed_runs']:
        raise ValueError('The best recipes must come from the closed validation-only search')
    _, candidates, counts = review.collect()
    if counts != overnight['completed_runs']:
        raise ValueError('The overnight validation evidence changed')
    references = {row['model']: row for row in best['rows']}
    recipes = {}
    for model in MODELS:
        _, receipt, record = min(candidates[model], key=lambda item: (-item[2]['validation_correct'], item[2]['validation_ce'], item[1]))
        if receipt != references[model]['receipt'] or record['config']['seed'] != study.SCREEN_SEED:
            raise ValueError(f'The closed validation selection changed for {model}')
        path = local_path(receipt, must_exist=True)
        recipes[model] = dict(receipt=receipt, receipt_sha256=ENGINE.sha256(path),
                              validation=record['validation_accuracy'], config=record['config'])
    with study_lock(root):
        ENGINE.freeze(root / 'SELECTION.json', dict(study=VERSION, closeout_sha256=ENGINE.sha256(closeout),
                      seeds=SEEDS, split_seed=42, test_used_for_selection=False, models=recipes))


def specification(root):
    path = root / 'SELECTION.json'
    selection = ENGINE.read_json(path)
    sources = selection['models']
    if (selection['study'] != VERSION or selection['seeds'] != list(SEEDS) or selection['split_seed'] != 42
            or selection['test_used_for_selection'] or set(sources) != set(MODELS)
            or selection['closeout_sha256'] != ENGINE.sha256(local_path(f'{temporal.OUTPUT}/OVERNIGHT_CLOSEOUT.json', must_exist=True))):
        raise ValueError('Unexpected confirmation selection')
    recipes, layers = {}, {}
    for model, chosen in sources.items():
        receipt = local_path(chosen['receipt'], must_exist=True)
        record = ENGINE.read_json(receipt)
        cfg = chosen['config']
        recipe = cfg['recipe']
        if (ENGINE.sha256(receipt) != chosen['receipt_sha256'] or record['status'] != 'complete'
                or record['config'] != cfg or record['validation_accuracy'] != chosen['validation']
                or cfg['model'] != model or cfg['seed'] != study.SCREEN_SEED or cfg['test_evaluated']
                or cfg['initial_weights'] != INITIAL_WEIGHTS or cfg['manifest_sha256'] != PARENT.MANIFEST
                or cfg['cache_sha256'] != study.CACHES[SIDE] or recipe['head'] != model
                or recipe['input_side'] != SIDE or recipe['epochs'] != 65
                or (recipe['encoder_lr'], recipe['readout_lr']) not in rate.RATES.values()):
            raise ValueError(f'Unexpected selected configuration for {model}')
        recipes[model] = recipe
        layers[model] = dict(baseline=cfg['paper_baseline'], l1=cfg['dth'][0], l2=cfg['dth'][1])
    source = ENGINE.digest([VERSION, ENGINE.sha256(path), *[dth.verified.sha(name) for name in (
        'five_seed_confirmation', 'seven_head_rate_search', 'seven_head_temporal_search', 'six_head_search',
        'six_head_encoder_transfer', 'convnext_temporal_detail', 'fine_resolution', 'seven_model_test')]])
    return recipes, layers, source


def folder_for(root, model, seed):
    return root / model / 'CIFAR10DVS' / f'seed_{seed}'


def expected_config(model, seed, spec):
    recipes, layers, source = spec
    return dict(study=VERSION, trial=model, model=model, seed=seed, recipe=recipes[model],
                cache_sha256=study.CACHES[SIDE], manifest_sha256=PARENT.MANIFEST, split_seed=42, source_sha256=source,
                paper_baseline=layers[model]['baseline'], dth=[layers[model]['l1'], layers[model]['l2']],
                dtype='bfloat16_autocast_float32_dth', initial_weights=INITIAL_WEIGHTS, test_evaluated=False)


def verified_run(root, model, seed, spec):
    folder = folder_for(root, model, seed)
    path = folder / 'RESULT.json'
    if not path.is_file():
        return dict(model=model, seed=seed)
    run = ENGINE.read_json(path)
    expected = expected_config(model, seed, spec)
    checkpoint = local_path(run['best_checkpoint'], must_exist=True)
    if (run['config'] != expected or ENGINE.read_json(folder / 'FULL_RUN_CONFIG.json') != expected
            or run['status'] != 'complete' or run['completed_epochs'] != expected['recipe']['epochs']
            or not 1 <= run['selected_epoch'] <= run['completed_epochs']
            or run['validation_accuracy'] != run['validation_correct'] / 1800
            or not 0 <= run['clean_train_accuracy'] <= 1 or not isfinite(run['validation_ce'])
            or checkpoint.parent != folder / 'ckpt' or ENGINE.sha256(checkpoint) != run['best_checkpoint_sha256']
            or ENGINE.sha256(folder / 'metrics.csv') != run['metrics_sha256']):
        raise ValueError(f'Invalid confirmation receipt for {model} seed {seed}')
    return dict(model=model, seed=seed, receipt=portable_path(path), receipt_sha256=ENGINE.sha256(path),
                checkpoint=portable_path(checkpoint), checkpoint_sha256=run['best_checkpoint_sha256'],
                selected_epoch=run['selected_epoch'], train=run['clean_train_accuracy'],
                validation=run['validation_accuracy'], validation_ce=run['validation_ce'])


def inputs(recipes):
    weight_path = local_path(study.pilot.backbone.WEIGHTS, must_exist=True)
    if ENGINE.sha256(weight_path) != study.pilot.backbone.WEIGHTS_SHA256:
        raise ValueError('Changed ConvNeXt backbone file')
    archive, original = PARENT.read_original()
    labels = sorted({row['label'] for row in original[0]['samples'] if row['split'] == 'train'
                     and row['id'].split('/')[0] in study.detail.ANIMAL_NAMES})
    with study.fine_resolution.resolution(SIDE):
        PARENT.source.open_cache(archive, PARENT.MANIFEST, study.CACHES[SIDE])
    weights, evidence = temporal.transfer.load_encoder()
    if len(labels) != 6 or any(recipe['encoder_source'] != evidence for recipe in recipes.values()):
        raise ValueError('Changed training cohort or pretrained encoder source')
    if not torch.cuda.is_available():
        raise ValueError('The confirmation requires CUDA')
    return weights, labels


def make_model(weights):
    def build(recipe, layers):
        builder = dth.spatial_model.FineConvNeXtDTH if recipe['head'] == 'DTH_SE_adLIF' else study.build_model
        net = builder(recipe, layers)
        net.encoder.load_state_dict(weights)
        return net
    return build


@contextmanager
def execution(recipes, source, weights, labels):
    ordinary = study.run_epoch_for(SIDE, labels)
    jittered = temporal.run_epoch_for(labels)
    freeze, utc = ENGINE.freeze, ENGINE.utc
    no_deadline = object()

    def run_epoch(net, loader, recipe, **kwargs):
        epoch = jittered if 'time_jitter' in recipe else ordinary
        return epoch(net, loader, recipe, **kwargs)

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = INITIAL_WEIGHTS
        return freeze(path, payload)

    torch.set_float32_matmul_precision('high')
    with patch.multiple(PARENT, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=recipes, SpikingVgg=make_model(weights),
                        build_optimizer=rate.build_optimizer, run_epoch=run_epoch, CUTOFF=no_deadline,
                        check_time=lambda: None, cache_context=lambda: study.fine_resolution.resolution(SIDE)), \
         patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source, freeze=freeze_config,
                        utc=lambda timestamp=None: None if timestamp is no_deadline else utc(timestamp)):
        yield


def status(root, jobs, recipes):
    rows = []
    for model, seed in jobs:
        folder = folder_for(root, model, seed)
        metrics = folder / 'metrics.csv'
        item = dict(model=model, seed=seed, total_epochs=recipes[model]['epochs'],
                    state='complete' if (folder / 'RESULT.json').is_file() else 'pending')
        if metrics.is_file():
            with metrics.open(encoding='utf-8', newline='') as stream:
                history = list(csv.DictReader(stream))
            if history:
                item.update(epoch=int(history[-1]['epoch']), best_validation=max(float(row['validation_accuracy']) for row in history),
                            mean_epoch_seconds=mean(float(row['seconds']) for row in history[-10:]))
                if item['state'] == 'pending':
                    item['state'] = 'started'
        rows.append(item)
    print(json.dumps(rows))


def test_result(root, row, protocol_sha, cache_sha):
    path = testing.test_folder(root / 'test', row) / 'TEST_RESULTS.json'
    identity = {key: row[key] for key in ('model', 'seed', 'checkpoint_sha256', 'receipt_sha256', 'selected_epoch')}
    identity.update(protocol_sha256=protocol_sha, cache_sha256=cache_sha, test_evaluated=True, tta=False,
                    count=testing.SHAPE[0])
    if not path.is_file():
        return path, identity, None
    result = ENGINE.read_json(path)
    if (any(result.get(key) != value for key, value in identity.items())
            or not 0 <= result['correct'] <= testing.SHAPE[0]
            or result['test_accuracy'] != result['correct'] / testing.SHAPE[0]
            or not isfinite(result['test_ce'])):
        raise ValueError(f'Changed held-out test result at {portable_path(path)}')
    return path, identity, result


def evaluate(root, rows, source):
    if any('checkpoint' not in row for row in rows):
        raise ValueError('Complete and transfer all 35 training runs before evaluating the held-out split')
    if not torch.cuda.is_available():
        raise ValueError('The held-out evaluation requires CUDA')
    archive, _ = PARENT.read_original()
    torch.set_float32_matmul_precision('high')
    with study_lock(archive), patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source), \
         ENGINE.attempt(root, phase='five_seed_heldout_queue', jobs=JOBS):
        dataset, cache = testing.test_cache(side=SIDE)
        protocol_path = root / 'TEST_PROTOCOL.json'
        ENGINE.freeze(protocol_path, dict(study=VERSION, source_sha256=source, test_count=testing.SHAPE[0], tta=False,
                      cache_sha256=cache, manifest_sha256=PARENT.MANIFEST,
                      receipts=[row['receipt_sha256'] for row in rows]))
        checksum = ENGINE.sha256(protocol_path)
        for row in rows:
            path, identity, result = test_result(root, row, checksum, cache)
            if result is None:
                net, state, recipe = selected_test.load_selected(row)
                with ENGINE.attempt(path.parent, phase='heldout_test', model=row['model'], seed=row['seed']):
                    accuracy, ce = testing.evaluate_checkpoint(net, state, dataset, recipe)
                    result = dict(identity, test_accuracy=accuracy, test_ce=ce, correct=round(accuracy * len(dataset)))
                    atomic_json(path, result)
                del net, state
            print(f'{row["model"]}/{row["seed"]} | test {result["test_accuracy"]:.2%}', flush=True)


def summarize(root, rows, source):
    protocol = root / 'TEST_PROTOCOL.json'
    if protocol.is_file():
        settings = ENGINE.read_json(protocol)
        checksum = ENGINE.sha256(protocol)
        if (settings['study'] != VERSION or settings['source_sha256'] != source or settings['tta']
                or settings['receipts'] != [row.get('receipt_sha256') for row in rows]):
            raise ValueError('The test protocol no longer matches the complete confirmation cohort')
        for row in rows:
            _, _, result = test_result(root, row, checksum, settings['cache_sha256'])
            if result:
                row.update(test=result['test_accuracy'], test_ce=result['test_ce'])

    def score(subset, field, percent=True):
        values = [row[field] for row in subset if field in row]
        if len(values) != len(SEEDS):
            return f'Pending ({len(values)}/{len(SEEDS)})'
        return f'{mean(values):.2%} ± {stdev(values):.2%}' if percent else f'{mean(values):.4f} ± {stdev(values):.4f}'

    lines = ['# CIFAR10-DVS five-seed confirmation of selected recipes', '',
             'Mean ± sample SD across five fresh matched training seeds.',
             'The recipes were fixed by validation, and this held-out split was used in earlier experiments.', '',
             '| Model | Clean training accuracy | Validation accuracy | Test accuracy | Validation CE | Test CE |',
             '|---|---:|---:|---:|---:|---:|']
    for model in MODELS:
        subset = [row for row in rows if row['model'] == model]
        lines.append(f'| {model} | {score(subset, "train")} | {score(subset, "validation")} | {score(subset, "test")} | '
                     f'{score(subset, "validation_ce", False)} | {score(subset, "test_ce", False)} |')
    atomic_json(root / 'SUMMARY.json', dict(study=VERSION, seeds=SEEDS, split_seed=42, rows=rows))
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')
    print(f'{sum("validation" in row for row in rows)}/{len(JOBS)} training and '
          f'{sum("test" in row for row in rows)}/{len(JOBS)} test receipts verified')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pc', type=int, choices=ASSIGNMENTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--freeze-selection', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--status', action='store_true')
    mode.add_argument('--summarize', action='store_true')
    mode.add_argument('--evaluate-test', action='store_true')
    args = parser.parse_args(argv)
    if not any(vars(args).values()) or (args.pc and (args.freeze_selection or args.summarize or args.evaluate_test)):
        parser.error('Choose a PC queue, preflight, status, selection freeze, summary or held-out evaluation')
    root = local_path(OUTPUT)
    if args.freeze_selection:
        freeze_recipes(root)
        return
    spec = specification(root)
    recipes, layers, source = spec
    jobs = ASSIGNMENTS[args.pc] if args.pc else JOBS
    if args.status:
        status(root, jobs, recipes)
        return
    if args.summarize or args.evaluate_test:
        with study_lock(root):
            rows = [verified_run(root, model, seed, spec) for model, seed in JOBS]
            if args.evaluate_test:
                evaluate(root, rows, source)
            summarize(root, rows, source)
        return
    weights, labels = inputs(recipes)
    if args.check_only:
        build = make_model(weights)
        for model in dict.fromkeys(model for model, _ in jobs):
            build(recipes[model], layers[model])
        for model, seed in jobs:
            row = verified_run(root, model, seed, spec)
            print(f'{model} | seed {seed} | {"verified" if "receipt" in row else "ready"}')
        print(f'{len(jobs)} assigned trials | {torch.cuda.get_device_name()}')
        return
    with study_lock(root), execution(recipes, source, weights, labels), \
         ENGINE.attempt(root, phase='five_seed_confirmation_queue', pc=args.pc, jobs=jobs):
        data, cache = PARENT.datasets()
        if cache != study.CACHES[SIDE]:
            raise ValueError('Verified event-count cache changed')
        for model, seed in jobs:
            run = PARENT.train(model, seed, data, cache, layers[model], source)
            print(f'{model}/{seed} | completed validation {run["validation_accuracy"]:.2%}', flush=True)


if __name__ == '__main__':
    main()
