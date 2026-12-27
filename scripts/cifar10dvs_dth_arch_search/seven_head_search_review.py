"""Verify and report validation gains across the seven-head screening branches."""

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import seven_head_rate_jitter_search as combined
from . import seven_head_rate_search as rate
from . import seven_head_spatial_search as spatial
from . import seven_head_temporal_search as temporal
from . import six_head_review as review

ENGINE = review.ENGINE
STUDY = review.study


def collect():
    root = local_path(temporal.OUTPUT)
    transfer_config, search_config = review.transfer_config()
    transfer = review.transfer_results(transfer_config)
    fresh = STUDY.load_results(local_path(STUDY.OUTPUT), *search_config)
    jitter = temporal.records_from_disk(root, temporal.configuration())
    rate_root = local_path(rate.OUTPUT)
    rates = rate.records_from_disk(rate_root, rate.configuration()) if rate_root.is_dir() else {}
    spatial_root = local_path(spatial.OUTPUT)
    native_maps = spatial.records_from_disk(spatial_root, spatial.configuration()) if spatial_root.is_dir() else {}
    combined_root = local_path(combined.OUTPUT)
    combined_rates = {}
    if any(combined_root.glob('*/*/CIFAR10DVS/seed_*/RESULT.json')):
        combined_config, _ = combined.configuration()
        combined_rates = combined.records_from_disk(combined_root, combined_config)
    closeout = ENGINE.read_json(local_path(f'{STUDY.OUTPUT}/CLOSEOUT.json'))
    anchors = {row['model']: row for row in closeout['rows']}
    if closeout['test_evaluated'] or set(anchors) != set(temporal.MODELS):
        raise ValueError('Previous closeout must contain seven validation-selected runs')
    candidates = {model: [] for model in temporal.MODELS}
    for model, previous in anchors.items():
        path = local_path(previous['receipt'], must_exist=True)
        receipt = ENGINE.read_json(path)
        cfg = receipt['config']
        checkpoint = local_path(receipt['best_checkpoint'], must_exist=True)
        if (receipt['status'] != 'complete' or cfg['test_evaluated'] or cfg['manifest_sha256'] != STUDY.parent.MANIFEST
                or cfg['seed'] != previous['seed'] or receipt['validation_accuracy'] != previous['validation']
                or ENGINE.sha256(path.parent / 'metrics.csv') != receipt['metrics_sha256']
                or checkpoint.parent != path.parent / 'ckpt' or ENGINE.sha256(checkpoint) != receipt['best_checkpoint_sha256']):
            raise ValueError(f'Previous validation receipt changed: {portable_path(path)}')
        branch = 'DTH baseline' if model == 'DTH_SE_adLIF' else ('Encoder transfer' if cfg['study'] == review.transfer.VERSION else 'ImageNet')
        candidates[model].append((branch, portable_path(path), receipt))
    for branch, base, records in (
            ('ImageNet', STUDY.OUTPUT, [row for (_, seed), row in fresh.items() if seed == STUDY.SCREEN_SEED]),
            ('Encoder transfer', review.transfer.OUTPUT, [row for (_, seed), row in transfer.items() if seed == STUDY.SCREEN_SEED]),
            ('Temporal jitter', temporal.OUTPUT, jitter.values()),
            ('Encoder/readout learning rates', rate.OUTPUT, rates.values()),
            ('Selected learning rates and temporal jitter', combined.OUTPUT, combined_rates.values()),
            ('Native 128×128 event maps', spatial.OUTPUT, native_maps.values())):
        for row in records:
            cfg = row['config']
            receipt = f'{base}/{cfg["trial"]}/CIFAR10DVS/seed_{cfg["seed"]}/RESULT.json'
            candidates[cfg['model']].append((branch, receipt, row))
    return anchors, candidates, dict(temporal=len(jitter), imagenet=len(fresh), encoder_transfer=len(transfer),
                                     rates=len(rates), rates_with_jitter=len(combined_rates), spatial=len(native_maps))


def main():
    root = local_path(temporal.OUTPUT)
    anchors, candidates, counts = collect()
    rows = []
    lines = ['# Seven-head CIFAR10-DVS validation search', '',
             f'Cutoff {STUDY.CUTOFF}. The table shows the best completed screening checkpoint for each model.',
             'Change is measured from each model’s pre-continuation validation result. The original DTH screen used seed 36007.',
             'The new matched screens use seed 41011 and validation-based selection. Five-seed confirmation remains pending.', '',
             '| Model | Best recipe | Seed | Clean train | Validation | Change (pp) |', '|---|---|---:|---:|---:|---:|']
    for model in temporal.MODELS:
        branch, path, result = min(candidates[model], key=lambda item: (-item[2]['validation_correct'], item[2]['validation_ce'], item[1]))
        initial = anchors[model]['validation']
        score = result['validation_accuracy']
        cfg = result['config']
        change = 100 * (score - initial)
        variant = cfg['trial'].split('/')[-1]
        rows.append(dict(model=model, recipe=variant, branch=branch, seed=cfg['seed'], train=result['clean_train_accuracy'],
                         validation=score, previous_validation=initial, gain_pp=change, receipt=path))
        lines.append(f'| {model} | {variant} | {cfg["seed"]} | {result["clean_train_accuracy"]:.2%} | {score:.2%} | {change:+.2f} |')
    with study_lock(root / 'rollup'):
        atomic_json(root / 'BEST_RESULTS.json', dict(cutoff=STUDY.CUTOFF, rows=rows, test_used_for_selection=False,
            completed_runs=counts))
        atomic_text(root / 'BEST_RESULTS.md', '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
