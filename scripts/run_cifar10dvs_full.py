"""Extend the CIFAR10-DVS pilot to five matched seeds with the shared runner."""

import argparse
import json
import math
from statistics import mean, stdev

import torch

import runner
from datasets.cifar10dvs import read_manifest, sha256
from extended_seed_study import load_run_checkpoint, read_provenance, study_lock, write_provenance
from project_paths import ROOT, local_path, portable_path
from scripts.run_cifar10dvs_pilot import (
    DATASET, METRICS, MODELS, atomic_text, pilot_protocol, pilot_settings,
    recover_finished_test, result_record, saved_metrics, source_identity,
)


VERSION = 'cifar10dvs_full_v1'
OUTPUT = f'results/experiments/{VERSION}'
SEEDS = (42, 123, 456, 789, 1011)
TRANSFER = 'results/provenance/cifar10dvs-full-v1-data.json'
SOURCES = (
    'scripts/run_cifar10dvs_full.py', 'scripts/run_cifar10dvs_pilot.py',
    'config/main.yaml', 'config/paper_baseline.yaml', 'config/comparison/common.yaml',
    'config/comparison/CIFAR10DVS.yaml', 'config/dataset/cifar10dvs.yaml',
    *(f'config/experiment/{DATASET}_{model}.yaml' for model in MODELS),
    'evaluation_protocol.py', 'extended_seed_study.py', 'project_paths.py',
)


def build_plans(seeds):
    return [(model, plan) for model in MODELS
            for plan in runner.build_plan(model, seeds=seeds, datasets=(DATASET,))]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_result(model, plan):
    directory = plan['directory']
    record = read_json(directory / 'TEST_RESULTS.json')
    config_path = directory / 'FULL_RUN_CONFIG.json'
    config = plan['config']
    identities = (record['model'], record['seed'], record['dataset'], record['status'], record['manifest_sha256'])
    if identities != (model, plan['seed'], DATASET, 'complete', config['dataset']['manifest_sha256']):
        raise ValueError(f'Test record has an incompatible identity: {directory}')
    best = local_path(record['checkpoint'], must_exist=True)
    if best.parent != directory / 'ckpt' or read_json(config_path) != config:
        raise ValueError(f'Checkpoint path or resolved configuration changed: {directory}')
    for path, key in ((best, 'checkpoint_sha256'), (directory / 'ckpt/last.ckpt', 'last_checkpoint_sha256'),
                      (directory / METRICS, 'metrics_sha256'), (config_path, 'config_sha256'),
                      (directory / 'LAUNCH_ENVIRONMENTS.json', 'environment_sha256')):
        if sha256(path) != record[key]:
            raise ValueError(f'Checksum failed: {path}')
    validation, tests = saved_metrics(directory)
    epoch = record['best_epoch']
    expected_test = (config['n_epochs'], record['metrics']['test_acc'], record['metrics']['test_loss'])
    if (len(validation) != config['n_epochs'] or not 0 <= epoch < len(validation)
            or tests != [expected_test] or not math.isclose(validation[epoch], record['val_acc'], abs_tol=1e-7)
            or not math.isclose(max(validation), record['val_acc'], abs_tol=1e-7)):
        raise ValueError(f'Test record disagrees with training history: {directory}')
    return record


def publish_completed(model, plan):
    directory = plan['directory']
    path = directory / 'TEST_RESULTS.json'
    if not path.exists():
        validation, tests = saved_metrics(directory)
        last_path = directory / 'ckpt/last.ckpt'
        last = load_run_checkpoint(last_path, plan['config'])
        record = result_record(model, plan, validation, tests, last)
        record['last_checkpoint_sha256'] = sha256(last_path)
        record['environment_sha256'] = sha256(directory / 'LAUNCH_ENVIRONMENTS.json')
        atomic_text(path, json.dumps(record, indent=2) + '\n')
    return verify_result(model, plan)


def run_selected(planned):
    for model, plan in planned:
        directory = plan['directory']
        if plan['status'] != 'complete':
            recover_finished_test(model, plan)
            if not (directory / 'completed.txt').exists():
                try:
                    runner.run(model, seeds=(plan['seed'],), datasets=(DATASET,), measure_costs=False)
                finally:
                    if (directory / 'ckpt/last.ckpt').is_file():
                        write_provenance(directory, ROOT)
        if not (directory / 'completed.txt').exists():
            raise ValueError(f'Training did not complete: {directory}')
        publish_completed(model, plan)


def write_summary(records, manifest_sha):
    by_run = {(row['model'], row['seed']): row for row in records}
    sources = {
        entry['source_files_sha256']
        for row in records
        for entry in read_provenance(local_path(row['checkpoint']).parent.parent)
    }
    if len(sources) != 1:
        raise ValueError('The completed runs were produced with different source revisions.')
    lines = [
        '# CIFAR10-DVS five-seed comparison', '',
        'Each run used a validation-selected checkpoint and ordinary inference on the fixed test set.',
        'The split was also used for the pilot.', '',
        '| Model | Seed | Best validation accuracy | Test accuracy | Test cross-entropy |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in records:
        lines.append(f"| {MODELS[row['model']]} | {row['seed']} | {row['val_acc']:.2%} | "
                     f"{row['metrics']['test_acc']:.2%} | {row['metrics']['test_loss']:.6f} |")
    lines += [
        '', '## Across training seeds', '',
        'Values are mean ± sample SD. Paired differences are model minus reference within each seed. '
        'Positive accuracy and negative cross-entropy differences favor the model.', '',
        '| Model | n | Test accuracy (%) | Test cross-entropy | Paired accuracy difference (pp) | Paired cross-entropy difference |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    summaries = {}
    for model, label in MODELS.items():
        rows = [by_run[model, seed]['metrics'] for seed in SEEDS]
        reference = [by_run['SE_adLIF', seed]['metrics'] for seed in SEEDS]
        series = {
            'accuracy_percent': [100 * row['test_acc'] for row in rows],
            'cross_entropy': [row['test_loss'] for row in rows],
        }
        if model != 'SE_adLIF':
            series['paired_accuracy_pp'] = [100 * (row['test_acc'] - base['test_acc'])
                                            for row, base in zip(rows, reference, strict=True)]
            series['paired_cross_entropy'] = [row['test_loss'] - base['test_loss']
                                              for row, base in zip(rows, reference, strict=True)]
        stats = {name: {'mean': mean(values), 'sample_sd': stdev(values)} for name, values in series.items()}
        summaries[model] = stats
        columns = [f"{stat['mean']:.4f} ± {stat['sample_sd']:.4f}" for stat in stats.values()]
        if model == 'SE_adLIF':
            columns.extend(('—', '—'))
        lines.append(f"| {label} | {len(SEEDS)} | {' | '.join(columns)} |")
    output = local_path(OUTPUT)
    summary = dict(study=VERSION, status='complete', dataset=DATASET, training_seeds=SEEDS,
                   data_manifest_sha256=manifest_sha, source_files_sha256=sources.pop(),
                   runs=records, statistics=summaries)
    atomic_text(output / 'SUMMARY.md', '\n'.join(lines) + '\n')
    atomic_text(output / 'SUMMARY.json', json.dumps(summary, indent=2) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true', help='Authenticate data and preflight the selected jobs')
    modes.add_argument('--report-only', action='store_true', help='Verify all 15 completed runs and summarize them')
    args = parser.parse_args(argv)
    if args.report_only and args.seeds:
        parser.error('--report-only requires the full cohort. Omit --seeds.')
    if not args.report_only and not args.seeds:
        parser.error('Supply the seeds assigned to this computer.')
    try:
        transfer = read_json(ROOT / TRANSFER)
        root, settings = pilot_settings()
        _, manifest_sha, _ = read_manifest(root, settings, transfer['data_manifest_sha256'], verify_frames=True)
        source_sha = source_identity(normalized=True, extra=SOURCES)
        with pilot_protocol(manifest_sha, version=VERSION, seeds=SEEDS, source_sha=source_sha):
            selected = args.seeds or SEEDS
            if args.check_only:
                for model, plan in build_plans(selected):
                    print(f'{MODELS[model]} | seed {plan["seed"]} | {plan["status"]} | {portable_path(plan["directory"])}')
                if not torch.cuda.is_available():
                    raise ValueError('This study requires a CUDA device.')
                print(f'Data verified. CUDA device: {torch.cuda.get_device_name(0)}.')
                return
            with study_lock(local_path(OUTPUT)):
                planned = build_plans(selected)
                if args.report_only:
                    pending = [portable_path(plan['directory']) for _, plan in planned if plan['status'] != 'complete']
                    if pending:
                        raise ValueError('Incomplete runs: ' + ', '.join(pending))
                    write_summary([verify_result(model, plan) for model, plan in planned], manifest_sha)
                    print(f'Verified all 15 runs. Report: {OUTPUT}/SUMMARY.md')
                    return
                run_selected(planned)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
