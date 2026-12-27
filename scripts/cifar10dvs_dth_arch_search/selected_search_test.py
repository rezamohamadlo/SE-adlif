"""Evaluate the seven validation-selected checkpoints from the closed search."""

import argparse
from math import isfinite
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import convnext_temporal_detail as dth
from . import seven_model_test as testing
from . import six_head_review as review

VERSION = 'cifar10dvs_convnext_selected_search_test_v1'
ENGINE = review.ENGINE
STUDY = review.study
OUTPUT = f'{STUDY.OUTPUT}/selected_test'
MODELS = STUDY.pilot.MODELS


def frozen_selection():
    root = local_path(STUDY.OUTPUT)
    closeout = root / 'CLOSEOUT.json'
    manifest = ENGINE.read_json(closeout)
    selected = {row['model']: row for row in manifest['rows']}
    if set(selected) != set(MODELS) or len(manifest['rows']) != len(MODELS) or manifest['test_evaluated']:
        raise ValueError('The closeout does not identify seven validation-selected runs')
    transfer_config, registered = review.transfer_config()
    transfer = review.transfer_results(transfer_config)
    fresh = STUDY.load_results(root, *registered)
    chosen = []
    dth_path, dth_record = dth.verified.load_screen(dth.OUTPUT, dth.TRIAL)
    anchor_path, anchor = dth.verified.load_screen(dth.verified.base.OUTPUT, 'convnext_eight_temporal')
    origin, expected = dth.verified.expected_identity(anchor['config'])
    input_path = local_path(f'{dth.fine_resolution.OUTPUT}/INPUT_{dth.SIDE}.json')
    scripts = ('convnext_temporal_detail', 'convnext_detail', 'fine_resolution', 'spatial_detail')
    dth_source = ENGINE.digest([origin, ENGINE.sha256(anchor_path), ENGINE.sha256(input_path), *[
        dth.verified.sha(name) for name in scripts]])
    dth_cfg = dth_record['config']
    if (dth_cfg['recipe'] != dict(expected, input_side=dth.SIDE) or dth_cfg['source_sha256'] != dth_source
            or dth_cfg['cache_sha256'] != STUDY.CACHES[dth.SIDE]
            or ENGINE.sha256(dth_path.parent / 'metrics.csv') != dth_record['metrics_sha256']):
        raise ValueError('The selected DTH source changed')
    records = {record['best_checkpoint']: record for record in [*fresh.values(), *transfer.values(), dth_record]}
    for model in MODELS:
        row = selected[model]
        path = local_path(row['receipt'], must_exist=True)
        record = ENGINE.read_json(path)
        cfg = record['config']
        checkpoint = local_path(record['best_checkpoint'], must_exist=True)
        if (record != records.get(record['best_checkpoint']) or cfg != ENGINE.read_json(path.parent / 'FULL_RUN_CONFIG.json')
                or cfg['seed'] != row['seed'] or cfg['test_evaluated'] or cfg['manifest_sha256'] != STUDY.parent.MANIFEST
                or (path != dth_path if model == 'DTH_SE_adLIF' else cfg['model'] != model)
                or checkpoint.parent != path.parent / 'ckpt' or ENGINE.sha256(checkpoint) != record['best_checkpoint_sha256']
                or record['validation_accuracy'] != row['validation'] or record['clean_train_accuracy'] != row['clean_train']
                or record['validation_correct'] <= STUDY.TARGET_CORRECT):
            raise ValueError(f'The closed validation selection changed for {model}')
        chosen.append(dict(row, receipt_sha256=ENGINE.sha256(path), checkpoint=portable_path(checkpoint),
                           checkpoint_sha256=record['best_checkpoint_sha256'], selected_epoch=record['selected_epoch']))
    return chosen, ENGINE.sha256(closeout)


def load_selected(row):
    path = local_path(row['checkpoint'], must_exist=True)
    if ENGINE.sha256(path) != row['checkpoint_sha256']:
        raise ValueError(f'Checkpoint changed for {row["model"]}')
    saved = torch.load(path, weights_only=True, map_location='cpu')
    config = saved['config']
    if (config != ENGINE.read_json(local_path(row['receipt']))['config'] or saved['best']['epoch'] != row['selected_epoch']):
        raise ValueError(f'Checkpoint metadata differs for {row["model"]}')
    recipe = config['recipe']
    layers = dict(zip(('l1', 'l2'), config['dth']))
    builder = dth.spatial_model.FineConvNeXtDTH if row['model'] == 'DTH_SE_adLIF' else STUDY.build_model
    return builder(recipe, layers), saved['model'], recipe


def write_summary(root, rows):
    atomic_json(root / 'SUMMARY.json', dict(study=VERSION, rows=rows))
    lines = ['# CIFAR10-DVS selected search test results', '',
             'These seven validation-selected single-seed checkpoints use their original configurations.',
             'Test results use 1,000 recordings with ordinary inference.', '',
             '| Model | Seed | Clean training accuracy | Validation accuracy | Test accuracy |', '|---|---:|---:|---:|---:|']
    for row in rows:
        score = f"{row['test_accuracy']:.2%}" if 'test_accuracy' in row else 'Pending'
        lines.append(f"| {row['model']} | {row['seed']} | {row['clean_train']:.2%} | {row['validation']:.2%} | {score} |")
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    rows, closeout_sha = frozen_selection()
    if ENGINE.sha256(local_path(STUDY.pilot.backbone.WEIGHTS, must_exist=True)) != STUDY.pilot.backbone.WEIGHTS_SHA256:
        raise ValueError('The registered ConvNeXt-Tiny weights changed')
    if not torch.cuda.is_available():
        raise ValueError('CUDA is required for ordinary checkpoint evaluation')
    archive, original = STUDY.parent.read_original()
    testing.counts.source.check_archive(archive, original[0])
    if args.check_only:
        for row in rows:
            net, state, recipe = load_selected(row)
            net.load_state_dict(state)
            print(f'{row["model"]} | seed {row["seed"]} | epoch {row["selected_epoch"]} | {recipe["input_side"]}x{recipe["input_side"]}')
        print('Seven selected checkpoints and original archive verified')
        return
    root = local_path(OUTPUT)
    source = ENGINE.digest([VERSION, closeout_sha, *[dth.verified.sha(name) for name in (
        'selected_search_test', 'seven_model_test', 'six_head_review', 'six_head_search', 'convnext_temporal_detail')]])
    torch.set_float32_matmul_precision('high')
    with study_lock(root), study_lock(archive), patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source), \
         ENGINE.attempt(root, phase='selected_checkpoint_test_queue'):
        protocol_path = root / 'TEST_PROTOCOL.json'
        ENGINE.freeze(protocol_path, dict(study=VERSION, source_sha256=source, closeout_sha256=closeout_sha,
                                          split_sha256=STUDY.parent.MANIFEST, test_count=1000, tta=False, selection=rows))
        protocol_sha = ENGINE.sha256(protocol_path)
        dataset, cache = testing.test_cache(side=96)
        for row in rows:
            output = testing.test_folder(root, row)
            path = output / 'TEST_RESULTS.json'
            identity = {k: row[k] for k in ('model', 'seed', 'checkpoint_sha256', 'receipt_sha256', 'selected_epoch')}
            identity.update(protocol_sha256=protocol_sha, cache_sha256=cache, test_evaluated=True, tta=False, count=len(dataset))
            if path.exists():
                result = ENGINE.read_json(path)
                if (any(result.get(k) != value for k, value in identity.items())
                        or not 0 <= result['correct'] <= len(dataset) or result['test_accuracy'] != result['correct'] / len(dataset)
                        or not isfinite(result['test_ce'])):
                    raise ValueError(f'Changed held-out evidence at {portable_path(path)}')
            else:
                net, state, recipe = load_selected(row)
                if recipe['input_side'] != 96:
                    raise ValueError('The selected checkpoint requires a different held-out cache')
                with ENGINE.attempt(output, phase='selected_checkpoint_test', model=row['model'], seed=row['seed']):
                    accuracy, ce = testing.evaluate_checkpoint(net, state, dataset, recipe)
                    result = dict(identity, test_accuracy=accuracy, correct=round(accuracy * len(dataset)), test_ce=ce)
                    atomic_json(path, result)
                del net, state
            row.update(test_accuracy=result['test_accuracy'], test_ce=result['test_ce'])
            write_summary(root, rows)
            print(f'{row["model"]} | test {row["test_accuracy"]:.2%}', flush=True)


if __name__ == '__main__':
    main()
