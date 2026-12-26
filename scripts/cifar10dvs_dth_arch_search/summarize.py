"""Summarize completed validation-only runs from the DTH search series."""

import argparse
from collections import defaultdict
from statistics import mean, stdev

from extended_seed_study import atomic_json
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import run as parent

ROOTS = (parent.OUTPUT, 'results/experiments/cifar10dvs_dth_distillation_v1',
         'results/experiments/cifar10dvs_dth_visual_transfer_v1', 'results/experiments/cifar10dvs_dth_refinement_v1',
         'results/experiments/cifar10dvs_dth_frozen_features_v1', 'results/experiments/cifar10dvs_dth_twenty_saliency_v1',
         'results/experiments/cifar10dvs_dth_cached_saliency_v1', 'results/experiments/cifar10dvs_dth_convnext_transfer_v1',
         'results/experiments/cifar10dvs_dth_spatial_detail_v1',
         'results/experiments/cifar10dvs_dth_temporal_context_v1',
         'results/experiments/cifar10dvs_dth_transfer_distill_v1',
         'results/experiments/cifar10dvs_dth_fine_resolution_v1',
         'results/experiments/cifar10dvs_dth_convnext_detail_v1',
         'results/experiments/cifar10dvs_dth_convnext_temporal_detail_v1',
         'results/experiments/cifar10dvs_dth_convnext_ema_v1',
         'results/experiments/cifar10dvs_dth_convnext_continuation_v1')
ENGINE = parent.engine
ENSEMBLE_RECEIPT = 'results/experiments/cifar10dvs_dth_ensemble_audit_v1/VALIDATION_ENSEMBLE.json'


def collect():
    groups = defaultdict(list)
    for output in ROOTS:
        root = local_path(output)
        for path in sorted(root.glob('*/CIFAR10DVS/seed_*/RESULT.json')):
            record = ENGINE.read_json(path)
            cfg = record['config']
            if (record['status'] != 'complete' or cfg['test_evaluated'] or cfg['manifest_sha256'] != parent.MANIFEST
                    or record['completed_epochs'] != cfg['recipe']['epochs'] or path.parent.name != f'seed_{cfg["seed"]}'
                    or path.parent.parent.parent.name != cfg['trial'] or not 0 <= record['validation_correct'] <= 1800
                    or abs(record['validation_correct'] / 1800 - record['validation_accuracy']) > 1e-10):
                raise ValueError(f'Unexpected completed run evidence at {portable_path(path)}')
            weights = local_path(record['best_checkpoint'], must_exist=True)
            if (weights.parent != path.parent / 'ckpt' or ENGINE.sha256(weights) != record['best_checkpoint_sha256']
                    or ENGINE.sha256(path.parent / 'metrics.csv') != record['metrics_sha256']
                    or ENGINE.read_json(path.parent / 'FULL_RUN_CONFIG.json') != cfg):
                raise ValueError(f'Changed metrics or checkpoint at {portable_path(path)}')
            record['receipt'] = portable_path(path)
            groups[(cfg['study'], cfg['trial'])].append(record)
    return groups


def render(groups):
    screening, confirmed = [], []
    seeds = set(parent.STUDY['confirmation_seeds'])
    for (study, trial), runs in groups.items():
        by_seed = {row['config']['seed']: row for row in runs}
        if len(by_seed) != len(runs):
            raise ValueError(f'Duplicate completed seed for {study}/{trial}')
        first = runs[0]['config']
        if any(row['config']['recipe'] != first['recipe'] or row['config']['source_sha256'] != first['source_sha256']
               or row['config']['cache_sha256'] != first['cache_sha256'] for row in runs):
            raise ValueError(f'Unmatched run configuration for {study}/{trial}')
        kind = ('DTH weights-only continuation' if first['recipe'].get('continuation_from') else
                'ImageNet frozen features, ' + first['model'] if first['recipe'].get('frozen_backbone') else
                'DTH with ImageNet initialization' if first['recipe'].get('pretrained') else
                'DTH with frozen-teacher distillation' if first['recipe'].get('teacher_weight') else
                'DTH with teacher-guided mixing' if first['recipe'].get('teacher') else first['model'])
        match = by_seed.get(parent.STUDY['screen_seed'])
        if match:
            screening.append(dict(study=study, trial=trial, kind=kind, accuracy=match['validation_accuracy'],
                                  clean_train=match['clean_train_accuracy'], receipt=match['receipt']))
        if seeds <= by_seed.keys():
            rows = [by_seed[seed] for seed in sorted(seeds)]
            hits = [row['validation_correct'] for row in rows]
            count = 1800 * len(hits)
            confirmed.append(dict(study=study, trial=trial, kind=kind, accuracy=sum(hits) / count,
                                  sd=stdev(hit / 1800 for hit in hits), clean_train=mean(row['clean_train_accuracy'] for row in rows),
                                  above_85=sum(hits) > round(count * parent.STUDY['minimum_mean_validation']),
                                  receipts=[row['receipt'] for row in rows]))
    screening.sort(key=lambda row: (-row['accuracy'], row['trial']))
    confirmed.sort(key=lambda row: (-row['accuracy'], row['trial']))
    summary = dict(screening=screening, confirmed=confirmed, cutoff=parent.STUDY['cutoff'], test_evaluated=False)
    receipt = local_path(ENSEMBLE_RECEIPT)
    if receipt.is_file():
        evidence = ENGINE.read_json(receipt)
        count = evidence['validation_count']
        correct = evidence['families']['convnext']['correct']
        if (count != 1800 or evidence['split_sha256'] != parent.MANIFEST or evidence['test_evaluated']
                or not evidence['exploratory'] or not 0 <= correct <= count):
            raise ValueError(f'Unexpected validation ensemble evidence at {ENSEMBLE_RECEIPT}')
        ensembles = [dict(correct=correct, count=count, accuracy=correct / count,
                          members=len(evidence['families']['convnext']['members']), receipt=ENSEMBLE_RECEIPT)]
        for size in (5, 6):
            extension = receipt.parent / f'VALIDATION_CONVNEXT_{size}.json'
            if not extension.is_file():
                continue
            data = ENGINE.read_json(extension)
            hits = data['validation_correct']
            if (data['validation_count'] != count or data['split_sha256'] != parent.MANIFEST
                    or data['validation_order_sha256'] != evidence['validation_order_sha256']
                    or data['baseline_sha256'] != ENGINE.sha256(receipt) or data['test_evaluated']
                    or not data['exploratory'] or not 0 <= hits <= count or len(data['members']) != size
                    or abs(data['validation_accuracy'] - hits / count) > 1e-10):
                raise ValueError(f'Unexpected validation ensemble evidence at {portable_path(extension)}')
            ensembles.append(dict(correct=hits, count=count, accuracy=hits / count, members=size,
                                  receipt=portable_path(extension)))
        summary['exploratory_ensembles'] = sorted(ensembles, key=lambda row: (-row['accuracy'], row['members']))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args(argv)
    summary = render(collect())
    lines = ['# DTH validation search results', '',
             f"Registered cutoff {summary['cutoff']}. The held-out test set was excluded.", '',
             '## Three-seed confirmation', '',
             '| Recipe | Model | Validation | Clean training | Above 85% |', '|---|---|---:|---:|---:|']
    for row in summary['confirmed']:
        lines.append(f"| {row['trial']} | {row['kind']} | {row['accuracy']:.2%} ± {100*row['sd']:.2f} pp | "
                     f"{row['clean_train']:.2%} | {'Yes' if row['above_85'] else 'No'} |")
    if not summary['confirmed']:
        lines += ['', 'Three-seed confirmation is pending.']
    if ensembles := summary.get('exploratory_ensembles'):
        lines += ['', '## Fixed ensemble validation', '',
                  'Each row is one exploratory ConvNeXt/DTH ensemble evaluation with equal-weight logits.', '',
                  '| Members | Correct | Validation | Evidence |', '|---:|---:|---:|---|']
        for row in ensembles:
            receipt = '../' + '/'.join(row['receipt'].split('/')[-2:])
            lines.append(f"| {row['members']} | {row['correct']}/{row['count']} | {row['accuracy']:.2%} | "
                         f"[Receipt]({receipt}) |")
    lines += ['', '## One-seed screening', '', '| Recipe | Model | Validation | Clean training |', '|---|---|---:|---:|']
    for row in summary['screening']:
        lines.append(f"| {row['trial']} | {row['kind']} | {row['accuracy']:.2%} | {row['clean_train']:.2%} |")
    if not summary['screening']:
        lines += ['', 'The first screening run is pending.']
    document = '\n'.join(lines) + '\n'
    if args.publish:
        root = local_path(parent.OUTPUT)
        atomic_json(root / 'SEARCH_RESULTS.json', summary)
        atomic_text(root / 'SEARCH_RESULTS.md', document)
    print(document)


if __name__ == '__main__':
    main()
