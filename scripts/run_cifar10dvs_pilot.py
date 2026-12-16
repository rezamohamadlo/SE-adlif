"""Prepare or launch the one-seed CIFAR10-DVS manuscript pilot."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import runner
from datasets.cifar10dvs import ENCODING, MANIFEST, read_manifest, sha256
from extended_seed_study import checkpoint_selection, load_run_checkpoint, study_lock
from project_paths import ROOT, local_path, portable_path
from scripts.prepare_cifar10dvs import prepare_data


VERSION = 'cifar10dvs_pilot_v1'
DATASET = 'CIFAR10DVS'
SEED = 42
MODELS = {'SE_adLIF': 'SE-adLIF', 'MT_SE_adLIF': 'MT', 'DTH_SE_adLIF': 'DTH'}
OUTPUT = f'results/experiments/{VERSION}'
METRICS = 'logs/mlp_snn/version_0/metrics.csv'


def pilot_settings():
    with initialize_config_dir(config_dir=str(ROOT / 'config'), version_base=None):
        cfg = compose(config_name='main', overrides=[f'experiment={DATASET}_SE_adLIF', f'+comparison={DATASET}'])
    dataset = cfg.dataset
    settings = dict(encoding=ENCODING, split_seed=dataset.split_seed, spatial_size=dataset.spatial_size,
                    frames=dataset.frames, duration_us=dataset.duration_us)
    if cfg.l1.input_size != 2 * dataset.spatial_size ** 2 or 128 % dataset.spatial_size:
        raise ValueError('The event encoding and configured input width disagree')
    return local_path(dataset.data_path), settings


def source_identity(*, normalized=False, extra=()):
    sources = (
        'run.py', 'runner.py', 'datasets/cifar10dvs.py', 'datasets/utils/pad_tensors.py',
        'models/alif.py', 'models/li.py', 'models/helpers.py', 'models/pl_module.py',
        'models/ours/mt_adlif.py', 'models/ours/dth_adlif.py',
    )
    payload = {}
    for name in (*sources, *extra):
        source = ROOT / name
        if normalized:
            payload[name] = hashlib.sha256(source.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        else:
            payload[name] = sha256(source)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@contextmanager
def pilot_protocol(manifest_sha, *, version=VERSION, seeds=None, source_sha=None):
    evaluation, protocol, output, previous_seeds = runner.EVALUATION, runner.PROTOCOL, runner.RUN_LOGDIR, runner.SEEDS
    settings = {**protocol, DATASET: {'dataset.manifest_sha256': manifest_sha,
                                     'cifar10dvs_pilot_source_sha256': source_sha or source_identity()}}
    runner.EVALUATION = {**evaluation, 'name': version, 'datasets': settings}
    runner.PROTOCOL = settings
    runner.RUN_LOGDIR = f'results/experiments/{version}'
    if seeds is not None:
        runner.SEEDS = seeds
    try:
        yield
    finally:
        runner.EVALUATION, runner.PROTOCOL, runner.RUN_LOGDIR = evaluation, protocol, output
        runner.SEEDS = previous_seeds


def plans():
    return {model: runner.build_plan(model, seeds=(SEED,), datasets=(DATASET,))[0] for model in MODELS}


def saved_metrics(directory):
    validation, tests = [], []
    with (directory / METRICS).open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row.get('val_acc'):
                epoch, accuracy = int(row['epoch']), float(row['val_acc'])
                if epoch != len(validation) or not 0 <= accuracy <= 1:
                    raise ValueError(f'Invalid or repeated validation row in {portable_path(directory)}')
                validation.append(accuracy)
            if row.get('test_acc'):
                tests.append((int(row['epoch']), float(row['test_acc']), float(row['test_loss'])))
    return validation, tests


def result_record(model, plan, validation, tests, last):
    directory, config = plan['directory'], plan['config']
    epochs = config['n_epochs']
    if len(validation) != epochs or last['epoch'] != epochs - 1 or len(tests) != 1:
        raise ValueError(f'Expected the full validation history and one final test: {portable_path(directory)}')
    test_epoch, accuracy, loss = tests[0]
    if test_epoch != epochs or not 0 <= accuracy <= 1 or not math.isfinite(loss) or loss < 0:
        raise ValueError(f'Invalid final test record: {portable_path(directory)}')
    best_path, score = checkpoint_selection(last, directory)
    best = load_run_checkpoint(best_path, config)
    if (not math.isclose(score, max(validation), abs_tol=1e-7)
            or not math.isclose(score, validation[best['epoch']], abs_tol=1e-7)):
        raise ValueError(f'Best checkpoint and validation history disagree: {portable_path(directory)}')
    return dict(model=model, seed=plan['seed'], dataset=DATASET, status='complete',
                checkpoint=portable_path(best_path), checkpoint_sha256=sha256(best_path),
                best_epoch=best['epoch'], val_acc=score, metrics={'test_acc': accuracy, 'test_loss': loss},
                manifest_sha256=config['dataset']['manifest_sha256'],
                metrics_sha256=sha256(directory / METRICS),
                config_sha256=sha256(directory / 'FULL_RUN_CONFIG.json'))


def recover_finished_test(model, plan):
    if plan['status'] != 'resume':
        return
    directory, config = plan['directory'], plan['config']
    validation, tests = saved_metrics(directory)
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', config)
    if len(validation) != last['epoch'] + 1:
        raise ValueError(f'Validation history and last checkpoint disagree: {portable_path(directory)}')
    if tests:
        result_record(model, plan, validation, tests, last)
        atomic_text(directory / 'completed.txt', 'Training and final test evaluation completed.\n')


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def write_report(run_plans, manifest_sha):
    records = []
    for model, plan in run_plans.items():
        if plan['status'] != 'complete':
            raise ValueError(f'{MODELS[model]} is {plan["status"]}. Complete all three runs before reporting.')
        directory = plan['directory']
        validation, tests = saved_metrics(directory)
        last = load_run_checkpoint(directory / 'ckpt/last.ckpt', plan['config'])
        records.append(result_record(model, plan, validation, tests, last))
    scores = [row['metrics']['test_acc'] for row in records]
    report = dict(study=VERSION, status='complete', dataset=DATASET, training_seed=SEED,
                  data_manifest_sha256=manifest_sha, runs=records,
                  test_accuracy_range_across_models=[min(scores), max(scores)])
    output = local_path(OUTPUT)
    for row, plan in zip(records, run_plans.values(), strict=True):
        atomic_text(plan['directory'] / 'TEST_RESULTS.json', json.dumps(row, indent=2) + '\n')
    lines = ['# CIFAR10-DVS accuracy pilot', '',
             f'Training seed {SEED}. Best checkpoint selected by validation accuracy for each model.', '',
             '| Model | Best validation accuracy | Test accuracy | Test cross-entropy |',
             '|---|---:|---:|---:|']
    for row in records:
        metrics = row['metrics']
        lines.append(f"| {MODELS[row['model']]} | {row['val_acc']:.2%} | {metrics['test_acc']:.2%} | {metrics['test_loss']:.6f} |")
    lines += ['', f'Test accuracy across these three models ranged from {min(scores):.2%} to {max(scores):.2%}.',
              'The range describes model outcomes under the single matched training seed.']
    atomic_text(output / 'SUMMARY.md', '\n'.join(lines) + '\n')
    atomic_text(output / 'SUMMARY.json', json.dumps(report, indent=2) + '\n')
    print('\n'.join(lines), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='Resolve the three jobs, even before data preparation')
    modes.add_argument('--check-only', action='store_true', help='Authenticate prepared data and resolve the three jobs')
    modes.add_argument('--prepare-data', action='store_true', help='Encode the verified local source archive')
    modes.add_argument('--report-only', action='store_true', help='Verify completed runs and regenerate the pilot summary')
    args = parser.parse_args(argv)
    root, settings = pilot_settings()
    try:
        if args.prepare_data:
            prepare_data(root, settings)
            return
        manifest_sha = None
        if (root / MANIFEST).is_file():
            _, manifest_sha, _ = read_manifest(root, settings, verify_frames=not args.dry_run)
        elif not args.dry_run:
            raise ValueError('The CIFAR10-DVS cache is pending. Run --prepare-data after the archive is available.')
        with pilot_protocol(manifest_sha):
            if args.dry_run or args.check_only:
                run_plans = plans()
                for model, plan in run_plans.items():
                    print(f'{MODELS[model]} | {DATASET} | seed {SEED} | {plan["status"]} | {portable_path(plan["directory"])}')
                cfg = run_plans['SE_adLIF']['config']
                print(f"Shared settings: split seed {settings['split_seed']}, {settings['frames']} frames, "
                      f"{cfg['n_epochs']} epochs, batch {cfg['batch_size']}, Adam LR {cfg['lr']}.")
                print('Prepared data verified.' if args.check_only else
                      'Configuration preview. Use --check-only to authenticate the prepared data.')
                return
            with study_lock(local_path(OUTPUT)):
                if not args.report_only:
                    for model, plan in plans().items():
                        recover_finished_test(model, plan)
                    runner.main(['--models', *MODELS, '--datasets', DATASET, '--seeds', str(SEED),
                                 '--logdir', OUTPUT, '--no-measure-costs'])
                write_report(plans(), manifest_sha)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
