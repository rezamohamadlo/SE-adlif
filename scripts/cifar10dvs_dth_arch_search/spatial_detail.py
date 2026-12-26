"""Test higher spatial resolution and a class-conditional DTH training loss."""

import argparse
from contextlib import contextmanager
import hashlib
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path
from scripts import prepare_cifar10dvs_event_counts as counts
from scripts.cifar10dvs_dth48 import model as augmentation
from scripts.cifar10dvs_dth85 import model as geometry
from . import run as parent, visual_transfer as visual
from .data import MANIFEST, encode, read_original, source as cache_source

VERSION = 'cifar10dvs_dth_spatial_detail_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
SIDE = 64
SHAPE = (9000, 8, 2 * SIDE**2)
SETTINGS = dict(cache_source.SETTINGS, spatial_size=SIDE, frames=8, duration_us=None)
ANIMAL_NAMES = {'bird', 'cat', 'deer', 'dog', 'frog', 'horse'}
CACHE = 'dth64_equal_events8_v1'


def metadata(manifest_sha, frames_sha):
    return dict(encoding='raw_counts_floor_xy_equal_events_v1', settings=SETTINGS,
                binary_manifest_sha256=manifest_sha, frames_sha256=frames_sha, samples=SHAPE[0])


@contextmanager
def cache_context():
    with patch.multiple(cache_source, CACHE=CACHE, SIDE=SIDE, STEPS=8, SHAPE=SHAPE,
                        SETTINGS=SETTINGS, metadata=metadata):
        yield


class DetailedDTH(visual.VisualDTH):
    def __init__(self, recipe, layers):
        super().__init__(recipe, layers)
        self.input_side = recipe['input_side']

    def forward(self, counts):
        side = self.input_side
        grouped = counts.reshape(len(counts), self.groups, -1, 2, side, side).sum(dim=2)
        channels = grouped.flatten(0, 1).log1p() / 4.
        positive, negative = channels.clamp(0, 1).unbind(1)
        images = torch.stack((positive, negative, .5 + .5 * (positive - negative)), dim=1)
        images = F.interpolate(images, (self.side, self.side), mode='bilinear', align_corners=False)
        images = ((images - self.image_mean) / self.image_sd).contiguous(memory_format=torch.channels_last)
        features = self.encoder(images).reshape(len(counts), self.groups, -1)
        return self.dth(features)


def crop_flip(x, rng, side):
    radius = round(side * 4 / 48)
    shifts = rng.integers(-radius, radius + 1, size=(len(x), 2))
    theta = x.new_zeros((len(x), 2, 3))
    theta[:, 0, 0] = torch.as_tensor(1 - 2 * (rng.random(len(x)) < .5), device=x.device, dtype=x.dtype)
    theta[:, 1, 1] = 1.
    theta[:, :, 2] = torch.as_tensor(shifts / (side / 2), device=x.device, dtype=x.dtype)
    images = x.reshape(len(x), -1, side, side)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, mode='nearest', align_corners=False).reshape_as(x)


def fine_loss(logits, labels, animal_indices, smoothing, weight):
    # Soft labels preserve the original target mass assigned to the animal group.
    loss = F.cross_entropy(logits, labels, label_smoothing=smoothing)
    if weight:
        animal_targets = labels[:, animal_indices]
        within_group = logits[:, animal_indices].log_softmax(-1)
        loss = loss - weight * (animal_targets * within_group).sum(-1).mean()
    return loss


def run_epoch(net, loader, recipe, *, optimizer=None, seed=0, epoch=0):
    training = optimizer is not None
    net.train(training)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    strength = OmegaConf.create(parent.parent_recipe())
    strength.cutout = round(strength.cutout * recipe['input_side'] / 48)
    animals = torch.tensor(recipe['animal_labels'], device='cuda')
    hits = torch.zeros((), device='cuda')
    loss_sum = torch.zeros_like(hits)
    with torch.set_grad_enabled(training), patch.multiple(
        augmentation, SIDE=recipe['input_side'], STEPS=recipe['frames']
    ), patch.object(geometry, 'SIDE', recipe['input_side']):
        for inputs, targets in loader:
            parent.check_time()
            x = inputs.to(device='cuda', dtype=torch.float32, non_blocking=True)
            targets = targets.to(device='cuda', dtype=torch.long, non_blocking=True)
            labels = targets
            if training:
                optimizer.zero_grad(set_to_none=True)
                x = geometry.geometric(crop_flip(x, rng, recipe['input_side']), rng, strength)
                labels = F.one_hot(targets, 10).float()
                if rng.random() < recipe['event_mix']:
                    x, labels = augmentation.event_mix(x, labels, rng)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = net(x).float().mean(1)
                loss = (fine_loss(logits, labels, animals, recipe['smoothing'], recipe['fine_weight'])
                        if training else F.cross_entropy(logits, labels))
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
        raise ValueError('Invalid spatial detail metrics')
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--prepare', action='store_true')
    args = parser.parse_args(argv)
    archive, original = read_original()
    id_to_name = {s['label']: s['id'].split('/')[0] for s in original[0]['samples'] if s['split'] == 'train'}
    labels = sorted(label for label, name in id_to_name.items() if name in ANIMAL_NAMES)
    if len(labels) != 6:
        raise ValueError('Unexpected label groups')
    base = dict(visual.build_trials()['transfer_eight'], animal_labels=labels)
    trials = {
        'detail64': dict(base, input_side=64, fine_weight=0.),
        'detail64_fine': dict(base, input_side=64, fine_weight=.35),
        'detail48_fine': dict(base, input_side=48, fine_weight=.35),
    }
    script = ROOT / 'scripts/cifar10dvs_dth_arch_search/spatial_detail.py'
    fingerprint = ENGINE.digest([parent.source_hash(), visual.STUDY['weights_sha256'],
                                 hashlib.sha256(script.read_bytes().replace(b'\r\n', b'\n')).hexdigest()])
    root = local_path(OUTPUT)
    if args.check_only:
        print(f'{VERSION} | {len(trials)} recipes | source {fingerprint}')
        return
    if args.prepare:
        with cache_context(), patch.object(counts, 'encode_counts', encode), study_lock(archive), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint), \
             ENGINE.attempt(root, phase='prepare_data', spatial_size=SIDE):
            cache_source.prepare(archive, *original)
            _, digest = cache_source.open_cache(archive, MANIFEST)
            atomic_json(root / 'INPUT.json', dict(cache_sha256=digest, spatial_size=SIDE, split_sha256=MANIFEST))
        return
    cfg = ENGINE.read_json(local_path('results/experiments/cifar10dvs_dth85_v1/SELECTION.json'))['selected_config']
    layers = dict(l1=cfg['l1'], l2=cfg['l2'], baseline={
        'file': 'config/paper_baseline.yaml', 'version': cfg['paper_baseline_version'], 'dataset': 'CIFAR10DVS'})
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = 'ImageNet-1K ResNet-18 with fresh DTH readout'
        return freeze(path, payload)

    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, SpikingVgg=DetailedDTH,
                                              TRIALS=trials, run_epoch=run_epoch), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='spatial_detail_queue', cutoff=parent.STUDY['cutoff']):
            caches = {}
            rows = []

            def execute(trial, seed):
                side = trials[trial]['input_side']
                if side not in caches:
                    if side == 64:
                        with patch.object(parent, 'cache_context', cache_context):
                            caches[side] = parent.datasets()
                    else:
                        caches[side] = parent.datasets()
                data, cache = caches[side]
                return parent.train(trial, seed, data, cache, layers, fingerprint)

            for trial in trials:
                result = execute(trial, parent.STUDY['screen_seed'])
                score = result['validation_accuracy']
                rows.append(dict(trial=trial, validation_accuracy=score))
                print(f'{trial} screened at {score:.2%}', flush=True)
                if score > parent.STUDY['minimum_mean_validation']:
                    seeds = parent.STUDY['confirmation_seeds']
                    hits = sum(execute(trial, seed)['validation_correct'] for seed in seeds)
                    rows[-1]['confirmation_accuracy'] = hits / (1800 * len(seeds))
                atomic_json(root / 'RANKING.json', dict(screens=rows))
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
