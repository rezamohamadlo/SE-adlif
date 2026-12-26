"""Train registered validation-only DTH and reference candidates before the cutoff."""

import argparse
import csv
from datetime import datetime
import hashlib
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path, portable_path
from scripts.cifar10dvs_dth48 import data as source
from scripts.cifar10dvs_dth48.model import event_mix
from scripts.cifar10dvs_dth85.model import geometric
from scripts.run_cifar10dvs_dth_followup import parent_recipe, source_hash as pilot_hash
from .data import MANIFEST, OUTPUT, cache_context, engine, read_original
from .model import SpikingVgg, crop_flip

VERSION = Path(OUTPUT).name
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
TRIALS = {name: dict(STUDY['defaults'], **overrides) for name, overrides in STUDY['trials'].items()}
CUTOFF = datetime.fromisoformat(STUDY['cutoff']).timestamp()
SOURCE_FILES = [DEFINITION, *(f'scripts/cifar10dvs_dth_arch_search/{name}.py'
                              for name in ('__init__', 'data', 'model', 'run'))]


class CutoffReached(engine.DeadlineReached):
    pass


def check_time():
    if time.time() >= CUTOFF:
        raise CutoffReached('Saturday 07:00 Tehran cutoff reached')


def source_hash():
    return engine.digest([pilot_hash(), *[hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                         for path in SOURCE_FILES]])


def datasets():
    root, (manifest, digest, _) = read_original()
    with cache_context():
        frames, cache = source.open_cache(root, MANIFEST)
    samples = [sample for sample in manifest['samples'] if sample['split'] in ('train', 'validation')]
    datasets = {}
    for split in ('train', 'validation'):
        selected = [(i, s['label']) for i, s in enumerate(samples) if s['split'] == split]
        rows, labels = zip(*selected)
        matrix = frames[list(rows)]
        if matrix.max() > np.iinfo(np.int32).max:
            raise ValueError('Event counts exceed the staging dtype')
        datasets[split] = TensorDataset(torch.from_numpy(matrix.astype(np.int32)), torch.tensor(labels))
    if (len(datasets['train']), len(datasets['validation'])) != (7200, 1800) or digest != MANIFEST:
        raise ValueError('Changed training/validation cohort')
    return datasets, cache


def parameter_groups(net, amount):
    decay = [parameter for parameter in net.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in net.parameters() if parameter.ndim < 2]
    # Temporal gain is structured for broadcasting, and follows the paper's exemption.
    exempt = {id(layer.time_gain) for layer in net.encoder if hasattr(layer, 'time_gain')}
    no_decay.extend(parameter for parameter in decay if id(parameter) in exempt)
    decay = [parameter for parameter in decay if id(parameter) not in exempt]
    return [dict(params=decay, weight_decay=amount), dict(params=no_decay, weight_decay=0.)]


def build_optimizer(net, recipe):
    groups = parameter_groups(net, recipe['weight_decay'])
    if recipe['optimizer'] == 'sgd':
        return torch.optim.SGD(groups, lr=recipe['lr'], momentum=recipe['momentum'], foreach=True)
    return torch.optim.AdamW(groups, lr=recipe['lr'], fused=True)


def run_epoch(net, loader, recipe, *, optimizer=None, seed=0, epoch=0):
    training = optimizer is not None
    net.train(training)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    aug = OmegaConf.create(parent_recipe())
    hits = torch.zeros((), device='cuda')
    loss_sum = torch.zeros_like(hits)
    with torch.set_grad_enabled(training), patch('scripts.cifar10dvs_dth48.model.STEPS', recipe['frames']):
        for batch, (inputs, targets) in enumerate(loader):
            check_time()
            inputs = inputs.to(device='cuda', dtype=torch.float32, non_blocking=True)
            targets = targets.to(device='cuda', non_blocking=True)
            labels = targets
            if training:
                inputs = crop_flip(inputs, rng)
                labels = F.one_hot(targets, 10).float()
                if recipe['geometry']:
                    inputs = geometric(inputs, rng, aug)
                if rng.random() < recipe['event_mix']:
                    inputs, labels = event_mix(inputs, labels, rng)
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = net(inputs).float()
                mean_logits = logits.mean(dim=1)
                if training and recipe['tet']:
                    temporal = logits.transpose(1, 2)
                    loss = F.cross_entropy(temporal, labels[..., None].expand_as(temporal),
                                           label_smoothing=recipe['smoothing'])
                else:
                    loss = F.cross_entropy(mean_logits, labels,
                                           label_smoothing=recipe['smoothing'] if training else 0.)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.)
                optimizer.step()
                net.apply_parameter_constraints()
            prediction = mean_logits.detach().argmax(-1)
            hits += (labels.gather(1, prediction[:, None]).sum() if training else (prediction == targets).sum())
            loss_sum += loss.detach() * len(targets)
            if batch == 0 and not torch.isfinite(loss).item():
                raise ValueError('Non-finite training loss')
    count = len(loader.dataset)
    accuracy, loss = float(hits) / count, float(loss_sum) / count
    if not math.isfinite(loss) or not 0 <= accuracy <= 1:
        raise ValueError('Invalid epoch metrics')
    return accuracy, loss


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def write_metrics(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def train(trial, seed, data, cache, layer_options, fingerprint):
    check_time()
    recipe = TRIALS[trial]
    folder = local_path(OUTPUT) / trial / 'CIFAR10DVS' / f'seed_{seed}'
    cfg = dict(study=VERSION, trial=trial, seed=seed, recipe=recipe, model=recipe['head'],
               cache_sha256=cache, manifest_sha256=MANIFEST, split_seed=42, source_sha256=fingerprint,
               paper_baseline=layer_options['baseline'], dth=[layer_options[k] for k in ('l1', 'l2')],
               dtype='bfloat16_autocast_float32_dth', initial_weights='fresh', test_evaluated=False)
    engine.freeze(folder / 'FULL_RUN_CONFIG.json', cfg)
    result = folder / 'RESULT.json'
    if result.exists():
        record = engine.read_json(result)
        best_path = local_path(record['best_checkpoint'], must_exist=True)
        if (record['config'] != cfg or record['status'] != 'complete' or best_path.parent != folder / 'ckpt'
                or engine.sha256(best_path) != record['best_checkpoint_sha256']
                or engine.sha256(folder / 'metrics.csv') != record['metrics_sha256']):
            raise ValueError(f'Changed result evidence for {trial}/{seed}')
        return record
    torch.manual_seed(seed)
    net = SpikingVgg(recipe, layer_options).cuda()
    for layer in net.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.to(memory_format=torch.channels_last)
    optimizer = build_optimizer(net, recipe)
    checkpoints = folder / 'ckpt'
    checkpoints.mkdir(exist_ok=True)
    last_path = checkpoints / 'last.ckpt'
    history = []
    best = None
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        if saved['config'] != cfg:
            raise ValueError('Resume configuration mismatch')
        net.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history, best = saved['history'], saved['best']
        if not (checkpoints / best['checkpoint']).is_file():
            raise ValueError('Missing selected checkpoint for this run')
        write_metrics(folder / 'metrics.csv', history)
    validation = DataLoader(data['validation'], batch_size=recipe['batch_size'], pin_memory=True)
    print(f'{trial} seed {seed} | from epoch {len(history)} through {recipe["epochs"]}', flush=True)
    with engine.attempt(folder, phase='training', model=recipe['head'], trial=trial, seed=seed,
                        from_epoch=len(history), deadline_utc=engine.utc(CUTOFF)):
        for epoch in range(len(history), recipe['epochs']):
            check_time()
            epoch_started = time.monotonic()
            torch.manual_seed(seed * 1000 + epoch)
            order = torch.Generator().manual_seed(seed * 1000 + epoch)
            training = DataLoader(data['train'], batch_size=recipe['batch_size'], shuffle=True, generator=order,
                                  pin_memory=True)
            warmup = recipe['warmup']
            multiplier = ((epoch + 1) / warmup if epoch < warmup else
                          (1 + math.cos(math.pi * (epoch - warmup) / (recipe['epochs'] - warmup))) / 2)
            for group in optimizer.param_groups:
                group['lr'] = recipe['lr'] * multiplier
            train_accuracy, train_ce = run_epoch(net, training, recipe, optimizer=optimizer, seed=seed, epoch=epoch)
            accuracy, ce = run_epoch(net, validation, recipe)
            row = dict(epoch=epoch + 1, online_train_accuracy=train_accuracy, online_train_ce=train_ce,
                       validation_accuracy=accuracy, validation_ce=ce, seconds=time.monotonic() - epoch_started)
            history.append(row)
            if best is None or accuracy > best['validation_accuracy']:
                previous = best['checkpoint'] if best else None
                best = dict(row, checkpoint=f'best-epoch-{epoch + 1:03}.ckpt')
                save_checkpoint(checkpoints / best['checkpoint'], dict(config=cfg, model=net.state_dict(), best=best))
            else:
                previous = None
            save_checkpoint(last_path, dict(config=cfg, model=net.state_dict(), optimizer=optimizer.state_dict(),
                                            history=history, best=best))
            if previous:
                (checkpoints / previous).unlink(missing_ok=True)
            write_metrics(folder / 'metrics.csv', history)
            print(f'{trial}/{seed} epoch {epoch + 1:03} | validation {accuracy:.2%} | '
                  f'best {best["validation_accuracy"]:.2%} | {row["seconds"]:.1f} s', flush=True)
    selected = checkpoints / best['checkpoint']
    net.load_state_dict(torch.load(selected, map_location='cpu', weights_only=True)['model'])
    with engine.attempt(folder, phase='clean_training_evaluation', trial=trial, seed=seed):
        clean, _ = run_epoch(net, DataLoader(data['train'], batch_size=recipe['batch_size'], pin_memory=True), recipe)
    accuracy = best['validation_accuracy']
    record = dict(config=cfg, status='complete', selected_epoch=best['epoch'], completed_epochs=recipe['epochs'],
                  clean_train_accuracy=clean, validation_accuracy=accuracy, validation_ce=best['validation_ce'],
                  gap_pp=100 * (clean - accuracy), validation_correct=round(accuracy * 1800),
                  best_checkpoint=portable_path(selected), best_checkpoint_sha256=engine.sha256(selected),
                  metrics_sha256=engine.sha256(folder / 'metrics.csv'))
    atomic_json(result, record)
    return record


def run_search(run, root):
    screen_seed = STUDY['screen_seed']
    confirmation_seeds = STUDY['confirmation_seeds']
    rankings = []
    confirmed = []

    def save():
        atomic_json(root / 'RANKING.json', dict(study=VERSION, screens=rankings, confirmations=confirmed,
                                               cutoff=STUDY['cutoff'], test_evaluated=False))

    def confirm(trial):
        if any(row['trial'] == trial for row in confirmed):
            return
        rows = [run(trial, seed) for seed in confirmation_seeds]
        hits = sum(row['validation_correct'] for row in rows)
        count = 1800 * len(rows)
        score = hits / count
        confirmed.append(dict(trial=trial, seeds=confirmation_seeds, validation_accuracy=score,
                              validation_correct=hits, validation_count=count,
                              above_target=hits > round(count * STUDY['minimum_mean_validation'])))
        save()
        print(f'{trial} confirmed mean: {score:.2%}', flush=True)

    for trial, recipe in TRIALS.items():
        row = run(trial, screen_seed)
        rankings.append(dict(trial=trial, head=recipe['head'], validation_accuracy=row['validation_accuracy'],
                             validation_ce=row['validation_ce'], clean_train_accuracy=row['clean_train_accuracy']))
        rankings.sort(key=lambda result: (-result['validation_accuracy'], result['validation_ce'], result['trial']))
        save()
        if recipe['head'] == 'dth' and row['validation_accuracy'] > STUDY['minimum_mean_validation']:
            confirm(trial)
    for row in [row for row in rankings if row['head'] == 'dth'][:2]:
        confirm(row['trial'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--trials', nargs='+', choices=tuple(TRIALS))
    modes.add_argument('--search', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', default=[STUDY['screen_seed']])
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if not set(args.seeds) <= {STUDY['screen_seed'], *STUDY['confirmation_seeds']}:
        parser.error('Use the registered screening or confirmation seeds')
    if not torch.cuda.is_available():
        parser.exit(1, 'CUDA unavailable.\n')
    selection = engine.read_json(local_path('results/experiments/cifar10dvs_dth85_v1/SELECTION.json'))
    selected = selection['selected_config']
    options = dict(l1=selected['l1'], l2=selected['l2'], baseline={
        'file': 'config/paper_baseline.yaml', 'version': selected['paper_baseline_version'], 'dataset': 'CIFAR10DVS'})
    fingerprint = source_hash()
    data, cache = datasets()
    print(f'{VERSION} | {torch.cuda.get_device_name(0)} | source {fingerprint} | cache {cache}', flush=True)
    if args.check_only:
        for name in args.trials or TRIALS:
            model = SpikingVgg(TRIALS[name], options)
            print(f'{name} | {sum(p.numel() for p in model.parameters()):,} parameters | {args.seeds}')
        return
    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)
    try:
        with patch.multiple(engine, VERSION=VERSION, source_hash=lambda: fingerprint), study_lock(root), \
             engine.attempt(root, phase='queue', trials=args.trials or list(TRIALS),
                            seeds=(args.seeds if not args.search else [STUDY['screen_seed'], *STUDY['confirmation_seeds']]),
                            cutoff=STUDY['cutoff']):
            def execute(trial, seed):
                row = train(trial, seed, data, cache, options, fingerprint)
                print(f'{trial}/{seed} complete | validation {row["validation_accuracy"]:.2%} | '
                      f'clean training {row["clean_train_accuracy"]:.2%}', flush=True)
                return row

            if args.search:
                run_search(execute, root)
            else:
                for trial in args.trials:
                    for seed in args.seeds:
                        execute(trial, seed)
    except CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
