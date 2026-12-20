"""Freeze the original checkpoints at each rung before the live run advances."""

import csv
import math
import shutil
from statistics import mean, stdev
import time

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from datasets.cifar10dvs import sha256
from datasets.cifar10dvs_spatial_shift import SpatialShiftCIFAR10DVS
from extended_seed_study import (
    atomic_json, checkpoint_selection, load_run_checkpoint, read_provenance,
    reject_test_artifacts, validation_rows,
)
from project_paths import local_path, portable_path
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import METRICS, atomic_text
from .model import AdaptiveModel
from .study import SEEDS, STAGES, WINDOW, engine

SNAPSHOT_FILES = ('last.ckpt', 'best.ckpt', 'CLEAN_TRAIN.json', 'environment.json', METRICS)


def stage_dir(directory, target):
    return directory / 'stages' / str(target)


def previous_target(plan, target):
    if target not in STAGES or (plan['seed'] != SEEDS[0] and target != STAGES[-1]):
        raise ValueError('Unregistered training stage')
    i = STAGES.index(target)
    return STAGES[i-1] if i and plan['seed'] == SEEDS[0] else 0


def live_epochs(plan):
    directory, cfg = plan['directory'], plan['config']
    state = engine.inspect(plan)
    if state == 'complete':
        raise ValueError('Unexpected non-staged receipt')
    if state == 'new':
        return 0
    return len(validation_rows(directory, cfg))


def check_start(plan, target):
    previous = previous_target(plan, target)
    directory = plan['directory']
    finished = live_epochs(plan)
    if not previous <= finished <= target:
        raise ValueError('Live checkpoint does not match the authorized training stage')
    if previous:
        prior = read_json(stage_dir(directory, previous) / 'RESULT.json')
        if finished == previous and sha256(directory / 'ckpt/last.ckpt') != prior['hashes']['last.ckpt']:
            raise ValueError('Promotion requires the exact preceding last.ckpt')
        rows = validation_rows(directory, plan['config'])
        if rows[:previous] != validation_rows(stage_dir(directory, previous), plan['config']):
            raise ValueError('Earlier validation history changed before promotion')
    return finished


@torch.inference_mode()
def clean_training(cfg, checkpoint, deadline):
    """Use all unaugmented training recordings in manifest order at the selected weights."""
    options = dict(cfg['dataset'])
    if options.pop('_target_') != engine.control()['dataset']['_target_']:
        raise ValueError('Unexpected data module')
    data = SpatialShiftCIFAR10DVS(**options)
    data.setup('fit')
    source = data.data['train'].source
    if len(source) != 7200:
        raise ValueError('Unexpected clean training cohort')
    loader = DataLoader(source, batch_size=cfg['batch_size'], shuffle=False, num_workers=0,
                        collate_fn=data.collate, drop_last=False)
    torch.set_float32_matmul_precision('high')
    model = AdaptiveModel(OmegaConf.create(cfg))
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(cfg['device']).eval()
    correct = total = 0
    for batch in loader:
        if time.time() >= deadline - 30:
            raise engine.DeadlineReached()
        x, targets, blocks = (item.to(cfg['device']) for item in batch)
        logits, _, _ = model.process_predictions_and_compute_losses(model(x), targets, blocks)
        logits = logits.reshape(len(x), 2, -1)[:, 1]
        if not torch.isfinite(logits).all() or not torch.all(blocks == 1):
            raise ValueError('Invalid clean predictions or masks')
        correct += int((logits.argmax(-1) == targets[:, 1].long()).sum())
        total += len(x)
    if total != len(source):
        raise ValueError('Partial clean pass')
    return dict(correct=correct, count=total, epoch=checkpoint['epoch'],
                mode='eval', split='train', augmented=False, matmul_precision='high')


def measure(plan, target, deadline):
    directory, cfg = plan['directory'], plan['config']
    last = load_run_checkpoint(directory / 'ckpt/last.ckpt', cfg)
    if last['epoch'] != target - 1:
        raise ValueError('Incomplete training stage')
    best, _ = checkpoint_selection(last, directory)
    dest = stage_dir(directory, target)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / 'CLEAN_TRAIN.json'
    if not path.exists():
        with engine.attempt(directory, phase='clean_training_evaluation', model=cfg['model_variant'],
                            seed=plan['seed'], trial=cfg['search_trial'], target=target):
            clean = clean_training(cfg, load_run_checkpoint(best, cfg), deadline)
            atomic_json(path, dict(**clean, best_sha256=sha256(best), config_sha256=sha256(directory / 'FULL_RUN_CONFIG.json')))


def preserve(src, dst):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + '.tmp')
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
    if sha256(dst) != sha256(src):
        raise ValueError(f'Conflicting stage snapshot: {portable_path(dst)}')


def history(stage, cfg, target):
    validation = validation_rows(stage, cfg)
    if [e for e, _ in validation] != list(range(target)):
        raise ValueError('Incomplete or mixed validation history')
    losses, online = {}, {}
    with (stage / METRICS).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('val_acc'):
                losses[int(row['epoch'])] = float(row['val_loss'])
            if row.get('train_acc_epoch'):
                epoch = int(row['epoch'])
                if epoch in online:
                    raise ValueError('Repeated training epoch')
                online[epoch] = float(row['train_acc_epoch'])
    if (set(online) != set(range(target)) or any(not 0 <= v <= 1 for v in online.values())
            or any(not math.isfinite(x) or x < 0 for x in losses.values())):
        raise ValueError('Incomplete or invalid epoch metrics')
    return [v for _, v in validation], [losses[i] for i in range(target)], online


def verify_stage(plan, target, *, publish=False):
    directory, cfg = plan['directory'], plan['config']
    stage = stage_dir(directory, target)
    previous = previous_target(plan, target)
    reject_test_artifacts(directory)
    reject_test_artifacts(stage)
    if read_json(directory / 'FULL_RUN_CONFIG.json') != cfg:
        raise ValueError('Changed run configuration')
    read_provenance(directory)
    receipt = stage / 'RESULT.json'
    if publish and not receipt.exists():
        last = load_run_checkpoint(directory / 'ckpt/last.ckpt', cfg)
        best, _ = checkpoint_selection(last, directory)
        if last['epoch'] != target - 1:
            raise ValueError('Cannot snapshot a different stage')
        for src, name in [(best, 'best.ckpt'), (directory / 'ckpt/last.ckpt', 'last.ckpt'),
                          (directory / METRICS, METRICS), (directory / 'LAUNCH_ENVIRONMENTS.json', 'environment.json')]:
            preserve(src, stage / name)
    hashes = {name: sha256(stage / name) for name in SNAPSHOT_FILES}
    hashes['config'] = sha256(directory / 'FULL_RUN_CONFIG.json')
    if receipt.exists() and read_json(receipt)['hashes'] != hashes:
        raise ValueError(f'Stage evidence changed: {portable_path(stage)}')
    last = load_run_checkpoint(stage / 'last.ckpt', cfg)
    best = load_run_checkpoint(stage / 'best.ckpt', cfg)
    selected = best['epoch']
    states = [s for s in last['callbacks'].values() if isinstance(s, dict) and s.get('monitor') == 'val_acc']
    state, = states
    original = local_path(state['best_model_path'])
    acc, ce, online = history(stage, cfg, target)
    if (last['epoch'] != target - 1 or selected >= target or not last['optimizer_states']
            or not last['lr_schedulers'] or original.parent != directory / 'ckpt'
            or acc[selected] != max(acc) or not math.isclose(float(state['best_model_score']), acc[selected], abs_tol=1e-7)):
        raise ValueError('Selection or full training state disagrees with stage history')
    if previous:
        earlier = stage_dir(directory, previous)
        if validation_rows(earlier, cfg) != list(enumerate(acc[:previous])):
            raise ValueError('Inconsistent staged history')
    clean = read_json(stage / 'CLEAN_TRAIN.json')
    if (clean['best_sha256'] != hashes['best.ckpt'] or clean['config_sha256'] != hashes['config']
            or clean['epoch'] != selected or clean['count'] != 7200 or clean['mode'] != 'eval'
            or clean['split'] != 'train' or clean['augmented'] is not False
            or clean['matmul_precision'] != 'high' or not 0 <= clean['correct'] <= 7200):
        raise ValueError('Clean measurement does not match selected weights')
    accuracy = clean['correct'] / clean['count']
    record = dict(plan['identity'], completed_epochs=target, status='verified', epoch_index_base=0,
                  selected_epoch=selected, validation_accuracy=acc[selected], validation_ce=ce[selected],
                  online_accuracy=online[selected], clean_train_accuracy=accuracy,
                  gap_pp=100 * (accuracy - acc[selected]), tail_mean=mean(acc[-WINDOW:]),
                  tail_ce=mean(ce[-WINDOW:]), tail_sd=stdev(acc[-WINDOW:]), hashes=hashes,
                  best_checkpoint=portable_path(stage / 'best.ckpt'),
                  previous_stage_sha256=sha256(stage_dir(directory, previous) / 'RESULT.json') if previous else None)
    if publish and not receipt.exists():
        atomic_text(stage / 'SUMMARY.md',
                    f"# {record['model']} validation at {target} epochs\n\n"
                    f"Seed {plan['seed']}, selected epoch {selected+1}. Clean training accuracy {accuracy:.2%}, "
                    f"validation accuracy {acc[selected]:.2%}, gap {record['gap_pp']:+.2f} pp. "
                    f"Final five validation epochs {record['tail_mean']:.2%} ± {record['tail_sd']:.2%} SD. "
                    "No test evaluation.\n\n[Evidence](RESULT.json)\n")
        atomic_json(receipt, record)
    if read_json(receipt) != record:
        raise ValueError(f'Stage receipt mismatch: {portable_path(stage)}')
    return record
