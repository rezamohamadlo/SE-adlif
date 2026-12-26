"""Screen cheaper relevance-guided schedules using frozen training-only maps."""

import argparse
import hashlib
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from extended_seed_study import atomic_json, load_run_checkpoint, study_lock
from project_paths import ROOT, local_path, portable_path
from scripts.cifar10dvs_dth48.model import event_mix
from scripts.run_cifar10dvs_dth_followup import resolution
from . import distill, run as parent, twenty_saliency as raw, visual_transfer as visual
from .model import crop_flip

VERSION = 'cifar10dvs_dth_cached_saliency_v1'
OUTPUT = f'results/experiments/{VERSION}'
CACHE = 'data/CIFAR10DVS/dth48_training_relevance_v1'
engine = parent.engine
TRIALS = {
    'cached_late_pack': dict(pack_probability=.45, pack_warmup=45, event_mix=.35, time_scale=1.),
    'cached_light_pack': dict(pack_probability=.25, pack_warmup=15, event_mix=.35, time_scale=1.),
    'cached_no_pack': dict(pack_probability=0., pack_warmup=0, event_mix=.5, time_scale=1.),
    'cached_quick_membrane': dict(pack_probability=.25, pack_warmup=15, event_mix=.35, time_scale=.6),
}


def prepare_masks(training, teacher_cfg, checkpoint, result, cache_digest):
    folder = local_path(CACHE)
    identity = dict(input_cache_sha256=cache_digest, split_sha256=parent.MANIFEST,
                    teacher_checkpoint_sha256=result['hashes']['best.ckpt'],
                    interpretation='absolute true-class input-gradient times event count, spatially summed',
                    Torch_version=str(torch.__version__), recordings=len(training))
    if not folder.exists():
        loader = DataLoader(training, batch_size=32, pin_memory=True)
        maps = np.empty((len(training), 48, 48), dtype=np.float16)
        net = raw.RawDTH(OmegaConf.create(teacher_cfg)).cuda().eval().requires_grad_(False)
        net.load_state_dict(load_run_checkpoint(checkpoint, teacher_cfg)['state_dict'])
        offset = 0
        for inputs, targets in loader:
            parent.check_time()
            inputs = inputs.to(device='cuda', dtype=torch.float32, non_blocking=True)
            labels = F.one_hot(targets.to('cuda', dtype=torch.long, non_blocking=True), 10).float()
            relevance = distill.input_relevance(inputs, labels, net)
            if not relevance.isfinite().all().item():
                raise ValueError('Non-finite training relevance maps')
            maps[offset:offset+len(inputs)] = relevance.cpu().numpy().astype(np.float16)
            offset += len(inputs)
        if offset != len(training):
            raise ValueError('Incomplete training relevance cohort')
        with TemporaryDirectory(dir=folder.parent, prefix='dth-relevance-') as work:
            staged = local_path(work) / 'maps'
            staged.mkdir()
            path = staged / 'relevance.npy'
            np.save(path, maps, allow_pickle=False)
            atomic_json(staged / 'MANIFEST.json', dict(identity=identity, maps_sha256=engine.sha256(path)))
            staged.rename(folder)
        print(f'Cached relevance for {offset} training records', flush=True)
    saved = engine.read_json(folder / 'MANIFEST.json')
    path = folder / 'relevance.npy'
    values = np.load(path, allow_pickle=False)
    if (saved['identity'] != identity or saved['maps_sha256'] != engine.sha256(path)
            or values.dtype != np.float16 or values.shape != (len(training), 48, 48)):
        raise ValueError('Unexpected cached relevance evidence')
    return torch.from_numpy(values), engine.sha256(folder / 'MANIFEST.json')


def run_epoch(net, loader, recipe, *, optimizer=None, seed=0, epoch=0):
    training = optimizer is not None
    net.train(training)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    pack = recipe['pack_probability'] if epoch >= recipe['pack_warmup'] else 0.
    hits = torch.zeros((), device='cuda')
    loss_sum = torch.zeros_like(hits)
    with torch.set_grad_enabled(training):
        for inputs, targets, *masks in loader:
            parent.check_time()
            x = inputs.to(device='cuda', dtype=torch.float32, non_blocking=True)
            targets = targets.to(device='cuda', dtype=torch.long, non_blocking=True)
            labels = targets
            if training:
                optimizer.zero_grad(set_to_none=True)
                labels = F.one_hot(targets, 10).float()
                position = rng.random()
                if position < pack:
                    relevance = masks[0].to(device='cuda', dtype=torch.float32, non_blocking=True)
                    together = torch.cat((x.reshape(len(x), 40, 48, 48), relevance[:, None]), dim=1)
                    moved = crop_flip(together, rng)
                    x = moved[:, :40].reshape_as(x)
                    relevance = moved[:, 40].contiguous()
                    relevance = relevance / relevance.sum((1, 2), keepdim=True).clamp_min(1e-12)
                    with patch.object(distill, 'input_relevance', return_value=relevance):
                        x, labels = distill.pack_objects(x, labels, None, rng)
                else:
                    x = crop_flip(x, rng)
                    if position < pack + recipe['event_mix']:
                        x, labels = event_mix(x, labels, rng)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = net(x).float().mean(1)
                loss = F.cross_entropy(logits, labels, label_smoothing=.025 if training else 0.)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
                net.apply_parameter_constraints()
            prediction = logits.detach().argmax(-1)
            hits += (labels.gather(1, prediction[:, None]).sum() if training else (prediction == targets).sum())
            loss_sum += loss.detach() * len(targets)
    values = (float(hits) / len(loader.dataset), float(loss_sum) / len(loader.dataset))
    if not np.isfinite(values).all():
        raise ValueError('Invalid cached-saliency metrics')
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args(argv)
    cfg, checkpoint, result = raw.authenticate()
    fingerprint = engine.digest([parent.source_hash(), result['hashes']['best.ckpt'], *[
        hashlib.sha256((ROOT / f'scripts/cifar10dvs_dth_arch_search/{name}.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for name in ('cached_saliency', 'twenty_saliency', 'distill')]])
    if args.check_only:
        print(f'{VERSION} | {len(TRIALS)} recipes | source {fingerprint}')
        return
    data, digest = visual.datasets_for('fixed_twenty')
    root = local_path(OUTPUT)
    base_layers = dict(l1=cfg['l1'], l2=cfg['l2'], baseline={
        'file': 'config/paper_baseline.yaml', 'version': cfg['paper_baseline_version'], 'dataset': 'CIFAR10DVS'})
    standards = dict(head='dth', cache='fixed_twenty', frames=20, epochs=200, batch_size=32, optimizer='adamw',
                     lr=.001, weight_decay=.015, warmup=4, teacher_weight=0., teacher=dict(
                         trial='twenty_bins', checkpoint=result['best_checkpoint'], sha256=result['hashes']['best.ckpt']))
    torch.set_float32_matmul_precision('high')
    try:
        with study_lock(root), resolution(20), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION), \
             patch.multiple(engine, VERSION=VERSION, source_hash=lambda: fingerprint), \
             engine.attempt(root, phase='cached_saliency_queue', cutoff=parent.STUDY['cutoff']):
            relevance, maps_sha = prepare_masks(data['train'], cfg, checkpoint, result, digest)
            data['train'] = TensorDataset(*data['train'].tensors, relevance)
            if args.prepare:
                return
            trials = {name: dict(standards, **overrides, relevance_sha256=maps_sha) for name, overrides in TRIALS.items()}

            def new_model(_recipe, layers):
                return raw.RawDTH(OmegaConf.create(dict(cfg, l1=layers['l1'], l2=layers['l2'])))

            def execute(trial, seed):
                factor = trials[trial]['time_scale']
                layers = dict(base_layers)
                for key in ('l1', 'l2'):
                    layers[key] = dict(layers[key], tau_u_range=[value * factor for value in layers[key]['tau_u_range']])
                record = parent.train(trial, seed, data, digest, layers, fingerprint)
                print(f'{trial}/{seed} complete | validation {record["validation_accuracy"]:.2%}', flush=True)
                return record

            with patch.multiple(parent, TRIALS=trials, SpikingVgg=new_model, run_epoch=run_epoch):
                parent.run_search(execute, root)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
