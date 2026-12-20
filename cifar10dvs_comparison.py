"""Frozen CIFAR10-DVS fourth-dataset grid, invoked through runner.py."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import platform
from statistics import mean, stdev
import time
import uuid

from omegaconf import OmegaConf
import torch

from datasets.cifar10dvs import read_manifest, sha256
from extended_seed_study import (
    atomic_json, checkpoint_selection, inspect_resume, load_run_checkpoint, study_lock, write_provenance,
)
from project_paths import ROOT, local_path, portable_config, portable_path
from scripts.run_cifar10dvs_full import (
    SEEDS, SOURCES, publish_completed, read_json, verify_result,
)
from scripts.run_cifar10dvs_pilot import (
    DATASET, METRICS, atomic_text, pilot_settings, recover_finished_test, saved_metrics, source_identity,
)

VERSION = 'cifar10dvs_selected_v1'
DEFINITION = f'config/studies/{VERSION}.json'
DEFINITION_SHA = '4170d254abbc3973553306e272ef55e65959d595168f9943468832e8546c8153'
OUTPUT = f'results/experiments/{VERSION}'
TARGET = 'datasets.cifar10dvs_comparison.ComparisonCIFAR10DVS'
PC3 = ROOT / 'results/experiments/cifar10dvs_search_input_v1/mixup005/DTH_SE_adLIF/CIFAR10DVS/seed_123'
PC3_CONFIG_SHA = '7e5bb5ad5bfde648b9419b76ea07c5bc4c687aca4744b75f46445f68e066caa7'
REFERENCE = 'SE_adLIF'
MT = 'MT_SE_adLIF'
DTH = 'DTH_SE_adLIF'
TC = 'MT_TC_SE_adLIF'
MODELS = {REFERENCE: 'SE-adLIF', MT: 'MT', DTH: 'DTH', 'AMT_SE_adLIF': 'AMT',
          TC: 'MT-TC', 'SA_MT_SE_adLIF': 'SA-MT', 'LT_DTH_SE_adLIF': 'LT-DTH'}
PARENTS = {MT: REFERENCE, DTH: REFERENCE, 'AMT_SE_adLIF': MT, TC: MT,
           'SA_MT_SE_adLIF': MT, 'LT_DTH_SE_adLIF': DTH}


def assigned_pc(model, seed):
    # Keep the MT and DTH families paired within hardware for each training seed.
    if model not in MODELS:
        raise ValueError(f'Unregistered model {model}')
    slots = (3, 3, 3, 1, 2) if model in (DTH, 'LT_DTH_SE_adLIF') else (1, 2, 3, 1, 2)
    return slots[SEEDS.index(seed)]


def jobs(pc=None):
    return [(model, seed) for seed in SEEDS for model in MODELS
            if pc is None or assigned_pc(model, seed) == pc]


def source_digest():
    return source_identity(normalized=True, extra=(
        *SOURCES, DEFINITION, 'cifar10dvs_comparison.py', 'models/cifar10dvs_comparison.py',
        'scripts/run_cifar10dvs_optimization_search.py',
        'datasets/cifar10dvs_comparison.py', 'datasets/cifar10dvs_spatial_shift.py',
        'scripts/run_cifar10dvs_input_search.py', 'scripts/run_cifar10dvs_dth_channel_dropout.py',
        'scripts/run_cifar10dvs_dth_screen.py', 'models/ours/amt_adlif.py', 'models/ours/sa_mt_adlif.py',
        'models/ours/lt_dth_adlif.py', 'models/ours/mt_consistency.py', 'functional/temporal_consistency.py',
        'measure_reference_costs.py', 'measure_shd_costs.py', 'measure_run_costs.py', 'cost_records.py',
        *(f'config/experiment/{DATASET}_{model}.yaml' for model in MODELS),
    ))


def frozen_config():
    path = PC3 / 'FULL_RUN_CONFIG.json'
    # Git checkouts may use either LF or CRLF. Authenticate the original bytes.
    lf = path.read_bytes().replace(b'\r\n', b'\n')
    if PC3_CONFIG_SHA not in {hashlib.sha256(b).hexdigest() for b in (lf, lf.replace(b'\n', b'\r\n'))}:
        raise ValueError('PC3 mixup005 source config changed')
    return read_json(path)


def selections():
    path = ROOT / DEFINITION
    if hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != DEFINITION_SHA:
        raise ValueError('Frozen model selections changed. Register a new comparison version.')
    index = read_json(path)
    if (index['version'] != VERSION or index['dataset'] != DATASET or set(index['models']) != set(MODELS)
            or index['split_seed'] != 42 or index['manifest_sha256'] != frozen_config()['dataset']['manifest_sha256']):
        raise ValueError('Unexpected model roster or CIFAR10-DVS split')
    return index['models']


def selected_settings(model):
    from scripts.run_cifar10dvs_optimization_search import DEFAULT_OPTIMIZATION
    choice = selections()[model]
    recipe = choice['recipe']
    return dict(lr=recipe['lr'], n_epochs=recipe['epochs'], dropout=recipe['dropout'],
                cifar10dvs_mixup_alpha=recipe['mixup'], cifar10dvs_channel_dropout=recipe['channel'],
                cifar10dvs_optimization={**DEFAULT_OPTIMIZATION, 'stem_weight_decay': recipe['stem_decay']},
                cifar10dvs_selected_trial=choice['trial'],
                cifar10dvs_selection_record_sha256=choice['selection_record_sha256'],
                cifar10dvs_definition_sha256=DEFINITION_SHA)


@contextmanager
def protocol(runner, frozen):
    original = runner.SEEDS, runner.EVALUATION, runner.PROTOCOL, runner.RUN_LOGDIR
    settings = {'cifar10dvs_stem': frozen['cifar10dvs_stem']}
    settings.update({'dataset._target_': TARGET, 'dataset.max_shift': frozen['dataset']['max_shift'],
                     'dataset.manifest_sha256': frozen['dataset']['manifest_sha256'],
                     'cifar10dvs_comparison': VERSION, 'cifar10dvs_source_sha256': source_digest(),
                     'cifar10dvs_selection_config_sha256': PC3_CONFIG_SHA})
    runner.PROTOCOL = {DATASET: settings}
    runner.SEEDS, runner.RUN_LOGDIR = SEEDS, OUTPUT
    runner.EVALUATION = dict(name=VERSION, common={}, datasets=runner.PROTOCOL, seeds=list(SEEDS))
    try:
        yield settings
    finally:
        runner.SEEDS, runner.EVALUATION, runner.PROTOCOL, runner.RUN_LOGDIR = original


def validate_plan(config, frozen, model, seed):
    """Match the selected recipe and PC3's common data and architecture settings."""
    if model not in MODELS or seed not in SEEDS or config.get('cifar10dvs_comparison') != VERSION:
        raise ValueError('Unregistered CIFAR10-DVS job')
    ignored = {'logdir', 'launcher_logdir', 'launcher_script', 'model_variant', 'run_mode', 'exp_name',
               'paper_baseline_deviations', 'evaluation_protocol', 'cifar10dvs_pilot_source_sha256',
               'cifar10dvs_comparison', 'cifar10dvs_source_sha256', 'cifar10dvs_selection_config_sha256',
               'training_objective', 'temporal_consistency', 'l1', 'l2'}
    expected = {**frozen, **selected_settings(model), 'random_seed': seed, 'run_test': True,
                'dataset': {**frozen['dataset'], '_target_': TARGET, 'augmentation_seed': seed}}
    for key in ('cifar10dvs_input_variant', 'cifar10dvs_screen_variant'):
        expected.pop(key)
    if ({k: v for k, v in config.items() if k not in ignored}
            != {k: v for k, v in expected.items() if k not in ignored}):
        raise ValueError(f'Settings differ from the frozen selection for {model} seed {seed}')
    objective = 'mt_temporal_consistency_v1' if model == TC else 'classification'
    if (config.get('training_objective', 'classification') != objective
            or config.get('temporal_consistency') != ({'weight': 0.1, 'window': 5} if model == TC else None)
            or config['cifar10dvs_selection_config_sha256'] != PC3_CONFIG_SHA
            or config['model_variant'] != model or config['exp_name'] != f'{DATASET}_{model}'
            or config['logdir'] != f'{OUTPUT}/{model}/{DATASET}/seed_{seed}'
            or config['evaluation_protocol'] != (VERSION + '_' + objective if model == TC else VERSION)):
        raise ValueError('Unexpected model, objective or output identity')
    for key in ('l1', 'l2'):
        base = frozen[key]
        layer = config[key]
        cell = (MT if model == TC else model).lower()
        if (layer['cell'] != cell or (model == DTH and layer != base)
                or any(layer[k] != base[k] for k in ('n_neurons', 'input_size', 'q', 'c', 'dt',
                                                     'tau_u_range', 'tau_w_range', 'alpha'))):
            raise ValueError(f'Unexpected architecture for {model} {key}')


def plan_job(runner, settings, frozen, model, seed, *, inspect=True):
    # runner.run composes the job again. Keep its active settings identical to preflight.
    selected = selected_settings(model)
    options = selected.pop('cifar10dvs_optimization')
    settings.update(selected)
    settings.update({f'cifar10dvs_optimization.{key}': value for key, value in options.items()})
    settings['dataset.augmentation_seed'] = seed
    settings['paper_baseline_deviations'] = [
        f'model_variant={model}', f"Validation selection {selected['cifar10dvs_selected_trial']}",
        'DTH selected on seed 123' if model == DTH else 'Selected on repeat seeds 3037 and 4049',
        f"lr={selected['lr']}, epochs={selected['n_epochs']}, dropout={selected['dropout']}",
        'Pooled convolutional stem and training-only two-pixel shift',
        f"Channel dropout={selected['cifar10dvs_channel_dropout']}, recording Mixup alpha={selected['cifar10dvs_mixup_alpha']}",
        f"AdamW stem-only decay={options['stem_weight_decay']}" if options['stem_weight_decay'] else 'Adam',
        'Ordinary fixed-split test after validation selection, previously used in pilot studies',
    ]
    plan, = runner.build_plan(model, seeds=(seed,), datasets=(DATASET,), inspect_existing=inspect)
    validate_plan(plan['config'], frozen, model, seed)
    return plan


def check_worker(cfg):
    config = portable_config(OmegaConf.to_container(cfg, resolve=True))
    directory = local_path(config['logdir'])
    resume = config['ckpt_path']
    config['ckpt_path'] = None
    validate_plan(config, frozen_config(), config['model_variant'], config['random_seed'])
    if (Path.cwd().resolve() != directory or config != read_json(directory / 'FULL_RUN_CONFIG.json')
            or config['cifar10dvs_source_sha256'] != source_digest()
            or (resume and local_path(resume, must_exist=True) != directory / 'ckpt/last.ckpt')):
        raise ValueError('Worker config, source or resume path differs from the frozen runner plan')
    write_provenance(directory, ROOT)


@contextmanager
def timed(directory, phase, model, seed, **extra):
    attempt = uuid.uuid4().hex
    path = directory / 'timing' / f'{phase}_{attempt}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(study=VERSION, dataset=DATASET, model=model, seed=seed, phase=phase,
                  host=platform.node(), gpu=torch.cuda.get_device_name(0), attempt=attempt,
                  started_utc=datetime.now(timezone.utc).isoformat(), status='running', **extra)
    atomic_json(path, record)
    start = time.monotonic()
    try:
        yield
    except BaseException as exc:
        record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error_type=type(exc).__name__)
        raise
    else:
        record['status'] = 'complete'
    finally:
        record.update(ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-start)
        atomic_json(path, record)


def checked_test(directory):
    config = read_json(directory / 'FULL_RUN_CONFIG.json')
    model, seed = config['model_variant'], config['random_seed']
    validate_plan(config, frozen_config(), model, seed)
    if config['cifar10dvs_source_sha256'] != source_digest() or local_path(config['logdir']) != directory:
        raise ValueError('Cost source or directory mismatch')
    return verify_result(model, dict(directory=directory, config=config, seed=seed))


def check_existing(model, plan):
    directory = plan['directory']
    if plan['status'] == 'new':
        return
    if not (directory / 'FULL_RUN_CONFIG.json').is_file():
        raise ValueError(f'Missing run config in {directory}')
    if list(directory.glob('logs/**/metrics.csv')) != [directory / METRICS]:
        raise ValueError(f'Missing or ambiguous metrics history in {directory}')
    if plan['status'] == 'resume':
        _, tests = saved_metrics(directory)
        if not tests:
            inspect_resume(directory, plan['config'], ROOT)
    elif (directory / 'TEST_RESULTS.json').is_file():
        verify_result(model, plan)


class CostPending(RuntimeError):
    """Keep the other training jobs runnable if a standalone measurement fails."""


def run_job(runner, model, plan, queue):
    directory, seed = plan['directory'], plan['seed']
    if plan['status'] != 'complete':
        recover_finished_test(model, plan)
        if not (directory / 'completed.txt').exists():
            # Keep the outer attempt even if Hydra fails before fit or test begins.
            with timed(queue, 'worker', model, seed, mode=plan['status']):
                runner.run(model, seeds=(seed,), datasets=(DATASET,), measure_costs=False, defer_aggregate=True)
    if not (directory / 'completed.txt').is_file():
        raise ValueError(f'Incomplete run {directory}')
    publish_completed(model, plan)
    if not (directory / 'COST_RESULTS.json').exists():
        with timed(directory, 'cost', model, seed):
            runner.collect_costs(directory, DATASET)
            if not (directory / 'COST_RESULTS.json').exists():
                raise CostPending(f'Cost pending in {directory}. Rerun the same queue to retry without training.')
    return verify_job(model, plan)


def verify_job(model, plan):
    directory, cfg = plan['directory'], plan['config']
    result = verify_result(model, plan)
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', cfg)
    best, score = checkpoint_selection(last, directory)
    if (last['epoch'] != cfg['n_epochs'] - 1 or best != local_path(result['checkpoint'])
            or load_run_checkpoint(best, cfg)['epoch'] != result['best_epoch']
            or not math.isclose(score, result['val_acc'], abs_tol=1e-7)):
        raise ValueError(f'Validation checkpoint selection disagrees in {directory}')
    cost = read_json(directory / 'COST_RESULTS.json')
    metrics = cost['measurements']
    saved = {**cost['saved_config'], 'ckpt_path': None}
    if (cost['version'] != f'runner_test_costs_{VERSION}' or cost['status'] != 'complete'
            or cost['dataset'] != DATASET or cost['seed'] != plan['seed'] or saved != cfg
            or cost['checkpoint_sha256'] != result['checkpoint_sha256']
            or cost['checkpoint'] != result['checkpoint'] or cost['best_epoch'] != result['best_epoch']
            or not math.isclose(metrics['reproduced_test_acc'], result['metrics']['test_acc'], abs_tol=1e-6)):
        raise ValueError(f'Test and cost evidence disagree in {directory}')
    with (directory / METRICS).open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r.get('val_acc')]
    result['val_loss'] = float(rows[result['best_epoch']]['val_loss'])
    if not math.isfinite(result['val_loss']) or result['val_loss'] < 0:
        raise ValueError(f'Invalid selected validation loss in {directory}')
    for key in ('total_parameters', 'spikes_total_per_sample', 'synops_per_sample',
                'arithmetic_gflops_test_padded', 'forward_ms_per_sample'):
        result[key] = metrics[key]
    result['test_data_sha256'] = cost['data_sha256']
    result['cost_sha256'] = sha256(directory / 'COST_RESULTS.json')
    return result


def cell(stats, key):
    return f"{stats[key]['mean']:.5f} ± {stats[key]['sample_sd']:.5f}"


def write_summary(records, output, source, full):
    by_key = {(r['model'], r['seed']): r for r in records}
    if (len(by_key) != len(records) or (full and set(by_key) != set(jobs()))
            or len({r['test_data_sha256'] for r in records}) != 1):
        raise ValueError('Incomplete, repeated or mismatched comparison data')
    lines = ['# CIFAR10-DVS ' + ('five-seed comparison' if full else 'partial queue results'), '',
             'Fresh training with model-specific validation selections. DTH uses 40 epochs and the other '
             'models use 60. DTH selection used seed 123, which also appears in this grid. '
             'Differences reflect model and training choices together. '
             'Ordinary test after validation selection. Earlier pilots used this same test split. '
             'Timing is descriptive across GPUs.', '',
             '| Model | Seed | Best epoch (1-based) | Validation (%) | Validation CE | Test (%) | Test CE | Spikes/sample | Forward ms/sample |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {MODELS[r['model']]} | {r['seed']} | {r['best_epoch']+1} | {100*r['val_acc']:.3f} | "
                     f"{r['val_loss']:.5f} | {100*r['metrics']['test_acc']:.3f} | {r['metrics']['test_loss']:.5f} | "
                     f"{r['spikes_total_per_sample']:.2f} | {r['forward_ms_per_sample']:.5f} |")
    stats = {}
    if full:
        lines += ['', '## Mean ± sample SD across matched seeds', '',
                  'Paired test difference is model minus its direct parent in percentage points.', '',
                  '| Model | n | Validation (%) | Validation CE | Test (%) | Test CE | Parent | Paired test difference (pp) |',
                  '|---|---:|---:|---:|---:|---:|---|---:|']
        for model, label in MODELS.items():
            runs = [by_key[model, seed] for seed in SEEDS]
            parent = PARENTS.get(model)
            series = {'validation_percent': [100*r['val_acc'] for r in runs],
                      'validation_ce': [r['val_loss'] for r in runs],
                      'test_percent': [100*r['metrics']['test_acc'] for r in runs],
                      'test_ce': [r['metrics']['test_loss'] for r in runs]}
            if parent:
                series['paired_test_pp'] = [100*(r['metrics']['test_acc'] - by_key[parent, r['seed']]['metrics']['test_acc'])
                                            for r in runs]
            for key in ('total_parameters', 'spikes_total_per_sample', 'synops_per_sample',
                        'arithmetic_gflops_test_padded', 'forward_ms_per_sample'):
                series[key] = [r[key] for r in runs]
            stats[model] = {k: dict(mean=mean(v), sample_sd=stdev(v)) for k, v in series.items()}
            row = stats[model]
            lines.append(f"| {label} | {len(runs)} | {cell(row, 'validation_percent')} | {cell(row, 'validation_ce')} | "
                         f"{cell(row, 'test_percent')} | {cell(row, 'test_ce')} | {MODELS.get(parent, '—')} | "
                         f"{cell(row, 'paired_test_pp') if parent else '—'} |")
        lines += ['', '## Ordinary test activity and cost', '',
                  'Per recording. Convolutions and the first dense projection are included in arithmetic GFLOPs. '
                  'SynOps cover hidden-driven connections only. Timing varies with hardware.', '',
                  '| Model | Parameters | Hidden spikes | SynOps | Arithmetic GFLOPs | Forward ms |',
                  '|---|---:|---:|---:|---:|---:|']
        for model, row in stats.items():
            if row['total_parameters']['sample_sd'] != 0:
                raise ValueError(f'Parameter count varies across seeds for {model}')
            lines.append(f"| {MODELS[model]} | {row['total_parameters']['mean']:,} | "
                         f"{cell(row, 'spikes_total_per_sample')} | {cell(row, 'synops_per_sample')} | "
                         f"{cell(row, 'arithmetic_gflops_test_padded')} | {cell(row, 'forward_ms_per_sample')} |")
    output.mkdir(parents=True, exist_ok=True)
    atomic_text(output / 'SUMMARY.md', '\n'.join(lines) + '\n')
    atomic_json(output / 'SUMMARY.json', dict(study=VERSION, status='complete' if full else 'partial',
                                             source_sha256=source, selections=selections(),
                                             runs=records, statistics=stats))


def main(argv, runner):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cifar10dvs-pc', type=int, choices=(1, 2, 3))
    mode.add_argument('--cifar10dvs-report', action='store_true', help='Verify and aggregate all 35 local runs')
    parser.add_argument('--study', choices=(VERSION,), help='Pin the study on all PCs before the first launch')
    parser.add_argument('--dry-run', action='store_true', help='Check inputs and plans without execution or writes')
    args = parser.parse_args(argv)
    pc = args.cifar10dvs_pc
    selected = jobs(pc)
    root = local_path(OUTPUT)
    # Old checkouts reject --study. The standard runner resume hint omits it.
    if pc and not args.study and not args.dry_run and not (root / 'queues').is_dir():
        parser.error(f'Use --study {VERSION} for the first launch. The shared Mixup grid is discontinued.')
    try:
        frozen = frozen_config()
        if pc:
            from models.cifar10dvs_comparison import ComparisonModel
            from datasets.cifar10dvs_comparison import ComparisonCIFAR10DVS
            from measure_run_costs import TARGETS
            if TARGETS[DATASET] != TARGET or not torch.cuda.is_available():
                raise ValueError('The comparison requires cost support and CUDA')
            data, encoding = pilot_settings()
            read_manifest(data, encoding, frozen['dataset']['manifest_sha256'], verify_frames=True)
            print(f'PC{pc} | data verified | {torch.cuda.get_device_name(0)} | {len(selected)} jobs', flush=True)
        with protocol(runner, frozen) as settings:
            plans = []
            for model, seed in selected:
                plan = plan_job(runner, settings, frozen, model, seed)
                check_existing(model, plan)
                if not pc and plan['status'] != 'complete':
                    raise ValueError(f'Full report requires all completed seed directories including {plan["directory"]}')
                plans.append((model, plan))
                cfg = plan['config']
                print(f'{MODELS[model]} | {seed} | {plan["status"]} | epochs={cfg["n_epochs"]} '
                      f'lr={cfg["lr"]} mixup={cfg["cifar10dvs_mixup_alpha"]} '
                      f'stem_decay={cfg["cifar10dvs_optimization"]["stem_weight_decay"]} | '
                      f'{portable_path(plan["directory"])}', flush=True)
            source = settings['cifar10dvs_source_sha256']
            print(f'{VERSION} | {source}', flush=True)
            if args.dry_run:
                return
            with study_lock(root):
                if not pc:
                    records = [verify_job(model, plan) for model, plan in plans]
                    write_summary(records, root, source, full=True)
                else:
                    # Unique queue summaries transfer without collisions. Scientific paths have no PC identifier.
                    queue = root / 'queues' / uuid.uuid4().hex
                    with timed(queue, 'queue', None, None, pc=pc, jobs=selected):
                        records, pending = [], []
                        for model, seed in selected:
                            plan = plan_job(runner, settings, frozen, model, seed)
                            check_existing(model, plan)
                            try:
                                records.append(run_job(runner, model, plan, queue))
                            except CostPending as error:
                                pending.append(str(error))
                                continue
                            write_summary(records, queue, source, full=False)
                        if pending:
                            raise CostPending('\n'.join(pending))
                print(f'Verified {len(records)} runs. Summary in {portable_path(root if not pc else queue)}')
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
