"""Evaluate the frozen rank-2 and rank-3 CIFAR10-DVS checkpoints as an exploratory test."""

import argparse
from math import isfinite
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import convnext_temporal_detail as dth
from . import selected_search_test as selected
from . import seven_head_search_review as review

ENGINE = selected.ENGINE
STUDY = selected.STUDY
TESTING = selected.testing
VERSION = 'cifar10dvs_convnext_runner_up_test_v1'
OUTPUT = f'results/experiments/{VERSION}'
SEARCH = review.temporal.OUTPUT
SEED = STUDY.SCREEN_SEED
RANKS = (2, 3)
SIDE = 96


def freeze_shortlist(root):
    closeout = local_path(f'{SEARCH}/OVERNIGHT_CLOSEOUT.json', must_exist=True)
    best = ENGINE.read_json(local_path(f'{SEARCH}/BEST_RESULTS.json', must_exist=True))
    overnight = ENGINE.read_json(closeout)
    _, candidates, counts = review.collect()
    if counts != overnight['completed_runs'] or best['test_used_for_selection']:
        raise ValueError('The completed evidence differs from the overnight closeout')

    winners = {row['model']: row['receipt'] for row in best['rows']}
    rows = []
    for model in selected.MODELS:
        unique = {run['best_checkpoint_sha256']: (branch, path, run)
                  for branch, path, run in candidates[model] if run['config']['seed'] == SEED}
        ranked = sorted(unique.values(), key=lambda item: (-item[2]['validation_correct'],
                                                           item[2]['validation_ce'], item[1]))
        if len(ranked) < 3 or ranked[0][1] != winners[model]:
            raise ValueError(f'The validated ranking differs for {model}')
        for rank, (branch, path, run) in zip(RANKS, ranked[1:3]):
            rows.append(dict(model=model, rank=rank, seed=SEED, branch=branch, trial=run['config']['trial'],
                             validation=run['validation_accuracy'], validation_ce=run['validation_ce'],
                             clean_train=run['clean_train_accuracy'], selected_epoch=run['selected_epoch'],
                             receipt=path, receipt_sha256=ENGINE.sha256(local_path(path, must_exist=True)),
                             checkpoint=run['best_checkpoint'], checkpoint_sha256=run['best_checkpoint_sha256']))
    with study_lock(root):
        ENGINE.freeze(root / 'SELECTION.json', dict(study=VERSION, closeout_sha256=ENGINE.sha256(closeout),
                      selection_metric='validation_accuracy_then_validation_cross_entropy',
                      test_used_for_selection=False, rows=rows))


def read_shortlist(path):
    shortlist = ENGINE.read_json(path)
    rows = shortlist['rows']
    if (shortlist['study'] != VERSION or shortlist['test_used_for_selection']
            or shortlist['closeout_sha256'] != ENGINE.sha256(local_path(f'{SEARCH}/OVERNIGHT_CLOSEOUT.json', must_exist=True))
            or [(row['model'], row['rank']) for row in rows] != [(model, rank) for model in selected.MODELS for rank in RANKS]
            or len({row['checkpoint_sha256'] for row in rows}) != len(rows)):
        raise ValueError('Invalid overnight runner-up roster')

    for row in rows:
        path = local_path(row['receipt'], must_exist=True)
        run = ENGINE.read_json(path)
        cfg = run['config']
        checkpoint = local_path(row['checkpoint'], must_exist=True)
        if (ENGINE.sha256(path) != row['receipt_sha256'] or run['status'] != 'complete'
                or cfg['model'] != row['model'] or cfg['trial'] != row['trial'] or cfg['seed'] != SEED or row['seed'] != SEED
                or cfg['test_evaluated'] or cfg['recipe']['input_side'] != SIDE or cfg['manifest_sha256'] != STUDY.parent.MANIFEST
                or run['best_checkpoint_sha256'] != row['checkpoint_sha256'] or run['best_checkpoint'] != row['checkpoint']
                or checkpoint.parent != path.parent / 'ckpt' or run['selected_epoch'] != row['selected_epoch']
                or run['validation_accuracy'] != row['validation'] or run['validation_ce'] != row['validation_ce']
                or run['clean_train_accuracy'] != row['clean_train']):
            raise ValueError(f'Changed runner-up evidence for {row["model"]} rank {row["rank"]}')
    return rows


def write_summary(root, rows):
    atomic_json(root / 'SUMMARY.json', dict(study=VERSION, exploratory=True, rows=rows))
    lines = ['# Exploratory test of CIFAR10-DVS validation runner-ups', '',
             'The 14 checkpoints were fixed by validation before this evaluation. Ordinary inference uses 1,000 held-out recordings.',
             'Comparisons on this split are exploratory. Independent confirmation requires fresh held-out data.', '',
             '| Model | Validation rank | Recipe | Validation accuracy | Test accuracy | Test CE |',
             '|---|---:|---|---:|---:|---:|']
    for row in rows:
        test = f'{row["test_accuracy"]:.2%}' if 'test_accuracy' in row else 'Pending'
        ce = f'{row["test_ce"]:.4f}' if 'test_ce' in row else 'Pending'
        lines.append(f'| {row["model"]} | {row["rank"]} | {row["trial"].split("/")[-1]} | {row["validation"]:.2%} | {test} | {ce} |')
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--freeze-shortlist', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    root = local_path(OUTPUT)
    if args.freeze_shortlist:
        freeze_shortlist(root)
        return

    shortlist_path = root / 'SELECTION.json'
    rows = read_shortlist(shortlist_path)
    if not torch.cuda.is_available():
        raise ValueError('CUDA is required for checkpoint evaluation')
    archive, original = STUDY.parent.read_original()
    TESTING.counts.source.check_archive(archive, original[0])
    for row in rows:
        net, state, _ = selected.load_selected(row)
        net.load_state_dict(state)
        del net, state
    if args.check_only:
        print(f'{len(rows)} validation-ranked checkpoints and original archive verified | {torch.cuda.get_device_name()}')
        return

    shortlist_sha = ENGINE.sha256(shortlist_path)
    source = ENGINE.digest([VERSION, shortlist_sha, *[dth.verified.sha(name) for name in (
        'runner_up_search_test', 'selected_search_test', 'seven_model_test', 'six_head_search', 'convnext_temporal_detail')]])
    torch.set_float32_matmul_precision('high')
    with study_lock(root), study_lock(archive), patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source), \
         ENGINE.attempt(root, phase='exploratory_runner_up_test_queue'):
        protocol_path = root / 'TEST_PROTOCOL.json'
        ENGINE.freeze(protocol_path, dict(study=VERSION, source_sha256=source, shortlist_sha256=shortlist_sha,
                      split_sha256=STUDY.parent.MANIFEST, test_count=TESTING.SHAPE[0], tta=False, exploratory=True))
        protocol_sha = ENGINE.sha256(protocol_path)
        dataset, cache = TESTING.test_cache(side=SIDE)
        for row in rows:
            model, rank, seed = row['model'], row['rank'], row['seed']
            output = TESTING.test_folder(root / f'rank_{rank:02}', row)
            path = output / 'TEST_RESULTS.json'
            identity = {key: row[key] for key in ('model', 'rank', 'seed', 'checkpoint_sha256', 'receipt_sha256', 'selected_epoch')}
            identity.update(protocol_sha256=protocol_sha, cache_sha256=cache, test_evaluated=True, tta=False, count=len(dataset))
            if path.exists():
                result = ENGINE.read_json(path)
                if (any(result.get(key) != value for key, value in identity.items())
                        or not 0 <= result['correct'] <= len(dataset) or result['test_accuracy'] != result['correct'] / len(dataset)
                        or not isfinite(result['test_ce'])):
                    raise ValueError(f'Changed exploratory test evidence at {portable_path(path)}')
            else:
                net, state, recipe = selected.load_selected(row)
                with ENGINE.attempt(output, phase='exploratory_runner_up_test', model=model, rank=rank, seed=seed):
                    accuracy, ce = TESTING.evaluate_checkpoint(net, state, dataset, recipe)
                    result = dict(identity, test_accuracy=accuracy, correct=round(accuracy * len(dataset)), test_ce=ce)
                    atomic_json(path, result)
                del net, state
            row.update(test_accuracy=result['test_accuracy'], test_ce=result['test_ce'])
            write_summary(root, rows)
            print(f'{model} | rank {rank} | test {result["test_accuracy"]:.2%}', flush=True)


if __name__ == '__main__':
    main()
