"""Screen and confirm dropout on the fixed CIFAR10-DVS validation split."""

import argparse
import csv
import json
import math
from statistics import mean
import subprocess
import sys

import torch

import runner
from datasets.cifar10dvs import read_manifest, sha256
from extended_seed_study import (
    atomic_json, checkpoint_selection, inspect_resume, load_run_checkpoint,
    read_provenance, reject_test_artifacts, study_lock, validation_rows, write_provenance,
    source_identity as launch_source_identity,
)
from project_paths import ROOT, local_path, portable_path
from scripts.run_cifar10dvs_full import OUTPUT as BASELINE, TRANSFER, read_json
from scripts.run_cifar10dvs_pilot import DATASET, METRICS, atomic_text, pilot_protocol, pilot_settings


VERSION = 'cifar10dvs_dropout_v1'
OUTPUT = f'results/experiments/{VERSION}'
MODEL = 'SE_adLIF'
SCREEN = (42, 123, 456)
CONFIRM = (789, 1011)
SEEDS = (*SCREEN, *CONFIRM)
DROPOUTS = (0.25, 0.35, 0.45)
MIN_CONFIRMATION_GAIN_PP = 2.0
RESULT = 'DROPOUT_RESULT.json'
SELECTION = 'SELECTION.json'


def baseline_records(manifest_sha):
    summary = read_json(local_path(f'{BASELINE}/SUMMARY.json', must_exist=True))
    records = {row['seed']: row for row in summary['runs'] if row['model'] == MODEL}
    if (summary['status'] != 'complete' or summary['data_manifest_sha256'] != manifest_sha
            or set(records) != set(SEEDS)):
        raise ValueError('The completed matched CIFAR10-DVS baseline is required.')
    controls = {}
    for seed, row in records.items():
        directory = local_path(f'{BASELINE}/{MODEL}/{DATASET}/seed_{seed}', must_exist=True)
        path = directory / 'FULL_RUN_CONFIG.json'
        if (row['status'] != 'complete' or row['manifest_sha256'] != manifest_sha
                or read_json(directory / 'TEST_RESULTS.json') != row or sha256(path) != row['config_sha256']):
            raise ValueError(f'Baseline identity differs for seed {seed}.')
        controls[seed] = (row, read_json(path))
    return controls


def candidate_plan(phase, seed, dropout, controls, manifest_sha):
    base = controls[seed][1]
    with pilot_protocol(manifest_sha, version=VERSION, seeds=SEEDS,
                        source_sha=base['cifar10dvs_pilot_source_sha256']):
        runner.RUN_LOGDIR = f'{OUTPUT}/{phase}/dropout_{round(dropout * 100):02d}'
        deviations = [f'dropout={dropout:.2f} (baseline 0.15)', 'validation only; test disabled']
        runner.PROTOCOL[DATASET].update(dropout=dropout, run_test=False,
                                       paper_baseline_deviations=deviations,
                                       launcher_script='scripts/run_cifar10dvs_dropout.py',
                                       cifar10dvs_dropout_phase=phase)
        plan = runner.build_plan(MODEL, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
    config = plan['config']
    allowed = {'logdir', 'launcher_logdir', 'launcher_script', 'evaluation_protocol', 'dropout', 'run_test',
               'paper_baseline_deviations', 'cifar10dvs_dropout_phase'}
    changes = {key for key in base.keys() | config.keys() if base.get(key) != config.get(key)}
    if (base['dropout'] != 0.15 or not changes <= allowed or config['dropout'] != dropout
            or config['run_test'] is not False or config['init_ckpt_path'] is not None
            or config.get('evaluation') or config.get('evaluation_file')):
        raise ValueError(f'Candidate differs from the matched baseline: {changes - allowed}')
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(config["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    return plan


def fingerprint_files(directory, best):
    paths = {'FULL_RUN_CONFIG.json': directory / 'FULL_RUN_CONFIG.json',
             METRICS: directory / METRICS, 'LAUNCH_ENVIRONMENTS.json': directory / 'LAUNCH_ENVIRONMENTS.json',
             'best_checkpoint': best, 'last_checkpoint': directory / 'ckpt/last.ckpt'}
    return {name: sha256(path) for name, path in paths.items()}


def selected_metrics(directory, config, epoch):
    rows = validation_rows(directory, config)
    if [index for index, _ in rows] != list(range(config['n_epochs'])) or not 0 <= epoch < len(rows):
        raise ValueError(f'Incomplete validation history or invalid selected epoch: {directory}')
    with (directory / METRICS).open(newline='', encoding='utf-8') as stream:
        loss, = (float(row['val_loss']) for row in csv.DictReader(stream)
                 if row.get('val_acc') and int(row['epoch']) == epoch)
    if not math.isfinite(loss) or loss < 0:
        raise ValueError(f'Invalid selected validation loss: {directory}')
    return rows[epoch][1], loss, max(value for _, value in rows)


def read_candidate(plan):
    directory, config = plan['directory'], plan['config']
    reject_test_artifacts(directory)
    record = read_json(directory / RESULT)
    best = local_path(record['best_checkpoint'], must_exist=True)
    if (best.parent != directory / 'ckpt' or read_json(directory / 'FULL_RUN_CONFIG.json') != config
            or record['hashes'] != fingerprint_files(directory, best)
            or record['seed'] != plan['seed'] or record['dropout'] != config['dropout']
            or record['phase'] != config['cifar10dvs_dropout_phase']
            or record['manifest_sha256'] != config['dataset']['manifest_sha256']):
        raise ValueError(f'Incompatible validation record: {directory}')
    accuracy, loss, maximum = selected_metrics(directory, config, record['selected_epoch'])
    if (not math.isclose(accuracy, record['validation_accuracy'], abs_tol=1e-7)
            or not math.isclose(accuracy, maximum, abs_tol=1e-7) or loss != record['validation_ce']):
        raise ValueError(f'Validation record disagrees with saved metrics: {directory}')
    if {entry['source_files_sha256'] for entry in read_provenance(directory)} != {record['source_files_sha256']}:
        raise ValueError(f'Incompatible source provenance: {directory}')
    return record


def inspect_candidate(plan):
    directory, config = plan['directory'], plan['config']
    reject_test_artifacts(directory)
    if not directory.exists():
        return 'new'
    config_path = directory / 'FULL_RUN_CONFIG.json'
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError(f'Resolved configuration changed: {directory}')
    if (directory / RESULT).is_file():
        read_candidate(plan)
        return 'complete'
    if (directory / 'ckpt/last.ckpt').is_file():
        if not config_path.is_file():
            raise ValueError(f'Missing resolved configuration: {directory}')
        inspect_resume(directory, config, ROOT)
        return 'resume'
    if {path.name for path in directory.iterdir()} - {'FULL_RUN_CONFIG.json', 'LAUNCH_ENVIRONMENTS.json'}:
        raise ValueError(f'Unrecognized partial output without a checkpoint: {directory}')
    return 'new'


def publish_candidate(plan):
    directory, config = plan['directory'], plan['config']
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
    best, score = checkpoint_selection(last, directory)
    epoch = load_run_checkpoint(best, config)['epoch']
    accuracy, loss, maximum = selected_metrics(directory, config, epoch)
    if (last['epoch'] + 1 != config['n_epochs'] or not math.isclose(accuracy, maximum, abs_tol=1e-7)
            or not math.isclose(accuracy, score, abs_tol=1e-7)):
        raise ValueError(f'Checkpoint selection disagrees with validation history: {directory}')
    record = dict(seed=plan['seed'], dropout=config['dropout'], phase=config['cifar10dvs_dropout_phase'],
                  manifest_sha256=config['dataset']['manifest_sha256'],
                  selected_epoch=epoch, validation_accuracy=accuracy, validation_ce=loss,
                  best_checkpoint=portable_path(best), hashes=fingerprint_files(directory, best),
                  source_files_sha256=read_provenance(directory)[0]['source_files_sha256'])
    atomic_json(directory / RESULT, record)


def run_candidate(plan):
    directory = plan['directory']
    status = inspect_candidate(plan)
    print(f'{portable_path(directory)} | {status}', flush=True)
    if status == 'complete':
        return
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'FULL_RUN_CONFIG.json'
    if not config_path.exists():
        atomic_json(config_path, plan['config'])
    if (directory / 'LAUNCH_ENVIRONMENTS.json').exists():
        read_provenance(directory, ROOT)
    args = list(plan['overrides'])
    if status == 'resume':
        if len(validation_rows(directory, plan['config'])) == plan['config']['n_epochs']:
            publish_candidate(plan)
            return
        args.append(f'ckpt_path={json.dumps(portable_path(directory / "ckpt/last.ckpt"))}')
    write_provenance(directory, ROOT)
    try:
        result = subprocess.run([sys.executable, str(ROOT / 'run.py'), *args], cwd=ROOT, check=False)
    finally:
        summary = directory / 'TRAINING_SUMMARY.md'
        if summary.exists():
            lines = summary.read_text(encoding='utf-8').splitlines(keepends=True)
            heading = '## Resume command\n'
            if heading in lines:
                index = lines.index(heading)
                command = '.\\.venv\\Scripts\\python.exe -m scripts.run_cifar10dvs_dropout'
                phase = plan['config']['cifar10dvs_dropout_phase']
                lines[index + 3] = f'{command} --phase {phase} --seed {plan["seed"]}\n'
                atomic_text(summary, ''.join(lines))
    if result.returncode:
        raise ValueError(f'Training exited with status {result.returncode}: {directory}')
    publish_candidate(plan)


def rank_screen(records, controls):
    expected = {(seed, candidate) for seed in SCREEN for candidate in DROPOUTS}
    if len(records) != len(expected) or {(row['seed'], row['dropout']) for row in records} != expected:
        raise ValueError('All nine screening results are required.')
    if len({row['source_files_sha256'] for row in records}) != 1:
        raise ValueError('Screening results use different training sources.')
    ranking = []
    for dropout in DROPOUTS:
        group = [row for row in records if row['dropout'] == dropout]
        gains = [100 * (row['validation_accuracy'] - controls[row['seed']][0]['val_acc']) for row in group]
        ranking.append(dict(dropout=dropout, mean_gain_pp=mean(gains),
                            mean_validation_ce=mean(row['validation_ce'] for row in group)))
    return sorted(ranking, key=lambda group: (-group['mean_gain_pp'],
                                              group['mean_validation_ce'], group['dropout']))


def read_selection(controls, manifest_sha):
    selection = read_json(local_path(f'{OUTPUT}/{SELECTION}', must_exist=True))
    if selection['study'] != VERSION or selection['manifest_sha256'] != manifest_sha:
        raise ValueError('Screening selection belongs to a different study or split.')
    ranking = rank_screen(selection['records'], controls)
    if selection['ranking'] != ranking or selection['winner'] != ranking[0]['dropout']:
        raise ValueError('Screening selection disagrees with its evidence.')
    return selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--phase', choices=('screen', 'confirm'))
    actions.add_argument('--select', action='store_true', help='Rank all nine transferred screening runs.')
    actions.add_argument('--report-only', action='store_true', help='Review both completed confirmation seeds.')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if args.phase:
        allowed = SCREEN if args.phase == 'screen' else CONFIRM
        if args.seed not in allowed:
            parser.error(f'{args.phase} requires one of the assigned seeds {allowed}.')
    elif args.seed or args.check_only:
        parser.error('--seed and --check-only require --phase.')
    try:
        transfer = read_json(ROOT / TRANSFER)
        data, settings = pilot_settings()
        _, manifest_sha, _ = read_manifest(data, settings, transfer['data_manifest_sha256'], verify_frames=True)
        controls = baseline_records(manifest_sha)
        output = local_path(OUTPUT)
        if args.phase:
            choices = DROPOUTS
            if args.phase == 'confirm' and (not args.check_only or (output / SELECTION).exists()):
                selection = read_selection(controls, manifest_sha)
                if launch_source_identity(ROOT)['source_files_sha256'] != selection['records'][0]['source_files_sha256']:
                    raise ValueError('This checkout uses different source files from the screening runs.')
                choices = (selection['winner'],)
            plans = [candidate_plan(args.phase, args.seed, value, controls, manifest_sha) for value in choices]
            if args.check_only:
                for plan in plans:
                    print(f'{portable_path(plan["directory"])} | {inspect_candidate(plan)}')
                if not torch.cuda.is_available():
                    raise ValueError('A CUDA device is required.')
                print(f'Data verified. Test evaluation disabled. CUDA: {torch.cuda.get_device_name(0)}.')
                if args.phase == 'confirm' and len(choices) > 1:
                    print('Preview only. Transfer the frozen SELECTION.json before starting confirmation.')
                return
            with study_lock(output):
                for plan in plans:
                    run_candidate(plan)
        elif args.select:
            with study_lock(output):
                records = [read_candidate(candidate_plan('screen', seed, value, controls, manifest_sha))
                           for value in DROPOUTS for seed in SCREEN]
                ranking = rank_screen(records, controls)
                selection = dict(study=VERSION, manifest_sha256=manifest_sha,
                                 winner=ranking[0]['dropout'], ranking=ranking, records=records)
                path = output / SELECTION
                if path.exists() and read_json(path) != selection:
                    raise ValueError(f'Preserve the frozen screening decision: {path}')
                if not path.exists():
                    atomic_json(path, selection)
                print(f'Frozen dropout: {selection["winner"]:.2f}. Transfer {portable_path(path)} to PC2.')
        else:
            with study_lock(output):
                selection = read_selection(controls, manifest_sha)
                winner = selection['winner']
                records = [read_candidate(candidate_plan('confirm', seed, winner, controls, manifest_sha))
                           for seed in CONFIRM]
                if {row['source_files_sha256'] for row in records} != {selection['records'][0]['source_files_sha256']}:
                    raise ValueError('Confirmation sources differ from the screening runs.')
                gains = {row['seed']: 100 * (row['validation_accuracy'] - controls[row['seed']][0]['val_acc'])
                         for row in records}
                average = mean(gains.values())
                clears_threshold = (average >= MIN_CONFIRMATION_GAIN_PP
                                    or math.isclose(average, MIN_CONFIRMATION_GAIN_PP, abs_tol=1e-5))
                passed = all(value > 0 for value in gains.values()) and clears_threshold
                result = dict(study=VERSION, manifest_sha256=manifest_sha, dropout=winner,
                              paired_gains_pp=gains, mean_gain_pp=average,
                              threshold_pp=MIN_CONFIRMATION_GAIN_PP, criterion_met=passed, records=records)
                path = output / 'CONFIRMATION.json'
                atomic_json(path, result)
                print(f'Confirmation mean gain: {average:+.2f} pp. Criterion met: {passed}.')
                print(portable_path(path))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
