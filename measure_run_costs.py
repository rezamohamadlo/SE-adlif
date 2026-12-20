"""Save test-set activity and compute measurements for one completed runner job."""
import argparse
from contextlib import redirect_stdout, contextmanager
from datetime import datetime, timezone
import io
import json
import platform
import importlib.metadata
from pathlib import Path

from omegaconf import OmegaConf
import torch

import measure_reference_costs as reference
import measure_shd_costs as shared
from models.pl_module import layer_map, build_training_model
from project_paths import local_path, portable_config, portable_path
from cost_records import normalized_record

VERSION = 'runner_test_costs_v2_fir'
TARGETS = {'SHD': 'datasets.shd.SHDLDM', 'SSC': 'datasets.ssc.SSCLDM',
           'CIFAR10DVS': 'datasets.cifar10dvs_comparison.ComparisonCIFAR10DVS',
           'ECG': 'datasets.ecg.ECGLDM'}


def update_training_summary(directory, record):
    """Mirror completed test measurements without changing training history."""
    path = directory / 'TRAINING_SUMMARY.md'
    if not path.exists():
        return
    start, end = '<!-- test-costs:start -->', '<!-- test-costs:end -->'
    text = path.read_text(encoding='utf-8')
    if start in text:
        before, rest = text.split(start, 1)
        if end not in rest:
            raise ValueError('Incomplete test-cost section in training summary')
        _, after = rest.split(end, 1)
    else:
        before, after = text, ''
    metrics = record['measurements']
    labels = {
        'total_parameters': 'Total parameters',
        'trainable_parameters': 'Trainable parameters',
        'spikes_total_per_sample': 'Hidden spikes/sample',
        'spikes_l1_per_sample': 'L1 spikes/sample',
        'spikes_l2_per_sample': 'L2 spikes/sample',
        'firing_l1_percent': 'L1 firing fraction (%)',
        'firing_l2_percent': 'L2 firing fraction (%)',
        'synops_per_sample': 'Synaptic operations/sample',
        'analog_input_dense_macs_per_sample': 'Analog input dense MACs/sample',
        'dense_gflops_test_padded': 'Dense matrix GFLOPs/sample',
        'arithmetic_gflops_test_padded': 'Matrix + scalar arithmetic GFLOPs/sample',
        'logical_gops_test_padded': 'Logical GOp/sample',
        'forward_ms_per_sample': 'Forward runtime (ms/sample)',
    }
    lines = [start, '## Test-set spike activity and inference cost', '',
             f"Validation-selected checkpoint, epoch {record['best_epoch']} (zero-based). No training performed.", '',
             '| Measurement | Value |', '|---|---:|']
    lines += [f'| {label} | {metrics[key]:,.6f} |' for key, label in labels.items()]
    lines += ['', 'Activity uses stored sequence lengths including minimum padding/burn-in; compute includes batch padding.',
              'ECG SynOps exclude analog input. Arithmetic excludes nonlinearities/comparisons; logical operations are not hardware FLOPs or energy.',
              'Runtime is forward-only, excluding data loading, transfer, loss and temporal aggregation.',
              'These test measurements are separate from the validation GFLOPs estimate above.',
              'Detailed measurements, checkpoint identity and environment: [COST_RESULTS.json](COST_RESULTS.json) / [COST_RESULTS.md](COST_RESULTS.md).', end]
    if 'stem_macs_per_sample' in metrics:
        lines.insert(-1, record['scopes']['synops'])
    if 'input_fir_arithmetic_ops_per_sample' in metrics:
        lines.insert(-1,
            'Input FIR is included in forward runtime and scalar arithmetic. Its first projection is analog: '
            'SynOps here cover hidden-driven connections only and are incompatible with raw-event total SynOps.')
    temporary = path.with_suffix('.md.costs.tmp')
    temporary.write_text(before.rstrip() + '\n\n' + '\n'.join(lines) + after.rstrip() + '\n', encoding='utf-8')
    temporary.replace(path)


def prepare_batches(dataset, cfg):
    return shared.prepare_batches(cfg) if dataset == 'SHD' else reference.prepare_batches(dataset, cfg)


@contextmanager
def measurement_lock(directory):
    with (directory / '.evaluation.lock').open('a+b') as lock:
        if platform.system() == 'Windows':
            import msvcrt
            lock.seek(0)
            if not lock.read(1):
                lock.write(b'0'); lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def collect(directory, dataset, dry_run=False):
    directory = local_path(directory, must_exist=True)
    if dry_run:
        return _collect(directory, dataset, True)
    with measurement_lock(directory):
        return _collect(directory, dataset, False)


def _collect(directory, dataset, dry_run=False):
    directory = local_path(directory, must_exist=True)
    frozen_ssc_test = None
    if not (directory / 'completed.txt').is_file():
        manifest = directory / 'FULL_RUN_CONFIG.json'
        if dataset == 'SSC' and manifest.is_file() and json.loads(manifest.read_text(encoding='utf-8')).get('ssc_study'):
            from ssc_validation_study import validate_final_evidence
            frozen_ssc_test = validate_final_evidence(directory)
        else:
            raise ValueError('Only completed training/test runs may be measured')
    if dataset == 'CIFAR10DVS':
        from cifar10dvs_comparison import checked_test
        receipt = checked_test(directory)
        path = local_path(receipt['checkpoint'], must_exist=True)
    else:
        path = shared.selected_checkpoint(directory)
    if frozen_ssc_test and (local_path(frozen_ssc_test['checkpoint']) != path.resolve()
                            or shared.sha256(path) != frozen_ssc_test['checkpoint_sha256']):
        raise ValueError('Cost checkpoint differs from frozen SSC final-test checkpoint')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(portable_config(OmegaConf.to_container(
        OmegaConf.create(checkpoint['hyper_parameters']['cfg']), resolve=True)))
    if cfg.dataset._target_ != TARGETS[dataset] or not cfg.two_layers or cfg.get('auto_regression', False):
        raise ValueError('Expected a supported two-hidden-layer classification checkpoint')
    if cfg.l1.cell not in layer_map or cfg.l2.cell not in layer_map:
        raise ValueError('Unregistered hidden cell')
    if dry_run:
        print(f'Would measure {dataset}: {portable_path(path)}; no inference or writes.')
        return None
    digest = shared.sha256(path)
    result_path = directory / 'COST_RESULTS.json'
    if result_path.exists():
        old = normalized_record(json.loads(result_path.read_text(encoding='utf-8')))
        if cfg.get('input_fir') and old.get('version') != VERSION:
            raise ValueError('Preserve the older FIR cost record before explicit versioned remeasurement')
        if (old.get('status') != 'complete' or old.get('checkpoint_sha256') != digest
                or old.get('dataset') != dataset or old.get('seed') != cfg.random_seed):
            raise ValueError('Existing cost record has a different checkpoint/protocol; preserve it before remeasurement')
        print(f'Reusing verified cost record: {portable_path(result_path)}')
        update_training_summary(directory, old)
        return old
    torch.manual_seed(cfg.random_seed)
    torch.set_float32_matmul_precision('high')
    device = torch.device(str(cfg.device))
    with redirect_stdout(io.StringIO()):
        model = build_training_model(cfg)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(device).eval()
    print(f'Measuring {dataset} test activity/cost: {portable_path(path)}', flush=True)
    batches, data_hash = prepare_batches(dataset, cfg)
    with torch.inference_mode():
        metrics = reference.measure(model, batches, device, dataset not in ('ECG', 'CIFAR10DVS'), 3, 2)
    if dataset == 'CIFAR10DVS':
        include_pooled_stem(metrics, model, cfg.dataset.frames)
    expected = (frozen_ssc_test['metrics']['test_acc'] if frozen_ssc_test
                else shared.saved_test_accuracy(directory))
    if abs(metrics['reproduced_test_acc'] - expected) > 1e-6:
        raise ValueError(f'Reproduced test accuracy differs: {metrics["reproduced_test_acc"]} vs {expected}')
    record = dict(version=VERSION, status='complete', dataset=dataset, seed=int(cfg.random_seed),
        created_utc=datetime.now(timezone.utc).isoformat(), checkpoint=portable_path(path),
        checkpoint_sha256=digest, best_epoch=int(checkpoint['epoch']),
        saved_config=portable_config(OmegaConf.to_container(cfg, resolve=True)), data_sha256=data_hash,
        environment=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
            packages={name:importlib.metadata.version(name) for name in
                      ['torch','tonic','numpy','h5py','pytorch-lightning','hydra-core','omegaconf']},
            device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
            matmul_precision=torch.get_float32_matmul_precision(), timing_repeats=3, warmup=2,
            source_sha256={portable_path(p): shared.sha256(p) for p in
                [Path(__file__), Path(__file__).with_name('cost_records.py'), Path(shared.__file__), Path(reference.__file__),
                 shared.ROOT / 'functional/count_thinning.py',
                 shared.ROOT / f'datasets/{dataset.lower()}.py',
                 shared.ROOT / 'datasets/utils/pad_tensors.py',
                 shared.ROOT / 'datasets/utils/transforms.py',
                 *sorted((shared.ROOT / 'models').rglob('*.py'))]}),
        scopes=dict(activity='Stored sequence extent before batch padding, including configured minimum padding and burn-in',
            compute='Executed batch-padded timesteps; registered model forward including optional input FIR',
            timing='Synchronized forward wall time; excludes transfer/loading/loss/temporal aggregation',
            synops=('Hidden-driven event fan-out only; FIR-filtered analog first projection stored as dense MACs; incompatible with raw-event total SynOps'
                    if cfg.get('input_fir') else 'Dense fan-out event estimate; ECG analog input projection excluded and stored as dense MACs'),
            arithmetic='Matrix MAC=2 FLOPs; selected scalar arithmetic; nonlinearities/comparisons excluded',
            logical='Matrix operations plus scalar operations, nonlinearities/comparisons each counted as one; not hardware FLOPs'),
        measurements=metrics)
    if dataset == 'CIFAR10DVS':
        record['version'] = f'runner_test_costs_{cfg.cifar10dvs_comparison}'
        record['scopes'].update(
            compute='Full forward including both convolutions, ReLUs and max pooling',
            synops='Hidden-driven SynOps only. Convolutions and analog first projection counted as dense MACs.')
        for name in ('datasets/cifar10dvs_comparison.py', 'datasets/cifar10dvs_spatial_shift.py',
                     'cifar10dvs_comparison.py', 'scripts/run_cifar10dvs_input_search.py',
                     'scripts/run_cifar10dvs_dth_channel_dropout.py', 'scripts/run_cifar10dvs_dth_screen.py'):
            record['environment']['source_sha256'][name] = shared.sha256(shared.ROOT / name)
    lines = ['# Test-set activity and forward costs', '',
             'Validation-selected checkpoint; no training. See `COST_RESULTS.json` for provenance and exact counts.', '',
             '| Measurement | Value |', '|---|---:|']
    for key in ['total_parameters', 'trainable_parameters', 'spikes_total_per_sample',
                'spikes_l1_per_sample', 'spikes_l2_per_sample', 'firing_l1_percent', 'firing_l2_percent',
                'synops_per_sample', 'analog_input_dense_macs_per_sample', 'dense_gflops_test_padded',
                'arithmetic_gflops_test_padded', 'logical_gops_test_padded', 'forward_ms_per_sample']:
        lines.append(f'| {key} | {metrics[key]:.6f} |')
    lines += ['', 'Activity is per stored sequence (including minimum padding/burn-in); compute includes batch padding.',
              'ECG SynOps exclude analog input; arithmetic/logical estimates are not exact full end-to-end FLOPs or energy.']
    if dataset == 'CIFAR10DVS':
        lines += [record['scopes']['synops'], f"Convolution MACs/sample: {metrics['stem_macs_per_sample']:.0f}"]
    if cfg.get('input_fir'):
        lines += ['', 'FIR source counts and filtered analog values are distinct. First-projection dense MACs and FIR scalar arithmetic are included. '
                  'FIR SynOps cover hidden-driven connections only and must not be directly compared with raw-event-input total SynOps.',
                  f'FIR arithmetic operations/sample: {metrics["input_fir_arithmetic_ops_per_sample"]:.6f}',
                  f'FIR logical operations/sample: {metrics["input_fir_logical_ops_per_sample"]:.6f}']
    temporary = directory / 'COST_RESULTS.md.tmp'
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temporary.replace(directory / 'COST_RESULTS.md')
    # JSON is the completion record; publish it after the human-readable summary.
    shared.save_json(result_path, record)
    update_training_summary(directory, record)
    return record


def include_pooled_stem(metrics, model, frames):
    """The shared scalar profiler covers the recurrent cells and output layer."""
    totals = metrics['totals']
    if totals['samples'] != 1000 or totals['padded_sample_timesteps'] != 1000 * frames:
        raise ValueError('Expected the entire fixed-length CIFAR10-DVS test split')
    macs = frames * model.stem_macs_per_frame()
    # One comparison per ReLU and three per 2x2 max. No bias in either convolution.
    comparisons = {'stem_relu': frames * (16 + 32) * 16**2, 'stem_max_pool': frames * 32 * 8**2 * 3}
    metrics['stem_macs_per_sample'] = macs
    for key in ('dense_gflops_test_padded', 'arithmetic_gflops_test_padded', 'logical_gops_test_padded'):
        metrics[key] += 2 * macs / 1e9
    for name, count in comparisons.items():
        metrics['nonmatrix_scalar_operations_by_kind'][name] = count * totals['samples']
        metrics['nonmatrix_ops_per_sample'] += count
        metrics['logical_gops_test_padded'] += count / 1e9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--dataset', required=True, choices=TARGETS)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    collect(args.run_dir, args.dataset, args.dry_run)


if __name__ == '__main__':
    main()
