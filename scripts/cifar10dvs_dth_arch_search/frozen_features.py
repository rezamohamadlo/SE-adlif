"""Probe a frozen external visual backbone with lightweight recurrent DTH heads."""

import argparse
import hashlib
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path, portable_path
from . import run as parent
from . import visual_transfer as visual
from .model import DTHReadout, crop_flip

VERSION = 'cifar10dvs_dth_frozen_features_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
VIEWS = 4
GROUPS = 4
IMAGE_SIZE = 160
WIDTH = 768
AUGMENTATION_SEED = 39521
WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
WEIGHTS_SHA256 = '983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'
CACHE_DIR = 'data/CIFAR10DVS/frozen_features_v1'
DEFAULTS = dict(head='dth', pretrained=True, frozen_backbone=True, epochs=110, batch_size=128,
                optimizer='adamw', lr=.002, weight_decay=.025, warmup=5, dropout=.25,
                smoothing=.02, feature_mix=.4)
OPTIONS = {
    'frozen_dth': {},
    'frozen_dth_high_dropout': {'dropout': .45},
    'frozen_dth_high_mix': {'feature_mix': .8},
    'frozen_dth_bare': {'dropout': .1, 'feature_mix': 0.},
    'frozen_linear': {'head': 'linear', 'feature_mix': .25},
}


class Views(Dataset):
    def __init__(self, tensor, labels):
        self.tensor = torch.from_numpy(tensor)
        self.labels = torch.from_numpy(labels).long()
        self.view = 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.tensor[self.view, index], self.labels[index]


class CachedDTH(nn.Module):
    def __init__(self, recipe, layers):
        super().__init__()
        self.encoder = nn.Sequential(nn.LayerNorm(WIDTH), nn.Dropout(recipe['dropout']))
        self.dth = recipe['head'] == 'dth'
        self.readout = DTHReadout(WIDTH, layers, recipe['dropout']) if self.dth else nn.Linear(WIDTH, 10)

    def forward(self, features):
        return self.readout(self.encoder(features))

    def apply_parameter_constraints(self):
        if self.dth:
            self.readout.apply_parameter_constraints()


def images_for_backbone(counts):
    groups = counts.reshape(len(counts), GROUPS, -1, 2, 48, 48).sum(dim=2)
    on, off = (groups.flatten(0, 1).log1p() / 4.).clamp(0, 1).unbind(1)
    images = torch.stack((on, off, .5 + .5 * (on - off)), dim=1)
    images = F.interpolate(images, (IMAGE_SIZE, IMAGE_SIZE), mode='bilinear', align_corners=False)
    center = images.new_tensor([.485, .456, .406])[None, :, None, None]
    scale = images.new_tensor([.229, .224, .225])[None, :, None, None]
    return ((images - center) / scale).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def extract(net, datasets, folder):
    for split, data in datasets.items():
        loader = DataLoader(data, batch_size=32, pin_memory=True)
        count = len(data)
        views = VIEWS if split == 'train' else 1
        result = np.empty((views, count, GROUPS, WIDTH), dtype=np.float16)
        for view in range(views):
            rng = np.random.default_rng(np.random.SeedSequence([AUGMENTATION_SEED, view]))
            offset = 0
            for counts, _ in loader:
                parent.check_time()
                counts = counts.to(device='cuda', dtype=torch.float32, non_blocking=True)
                if view:
                    counts = crop_flip(counts, rng)
                images = images_for_backbone(counts)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    values = net(images).float().reshape(len(counts), GROUPS, WIDTH)
                if not values.isfinite().all().item():
                    raise ValueError('Non-finite visual features')
                result[view, offset:offset + len(counts)] = values.cpu().numpy().astype(np.float16)
                offset += len(counts)
            print(f'Frozen visual features | {split} view {view + 1}/{views} | {offset} recordings', flush=True)
        np.save(folder / (split + '.npy'), result, allow_pickle=False)
        np.save(folder / (split + '_labels.npy'), data.tensors[1].numpy(), allow_pickle=False)


def feature_data(weights_path, fingerprint):
    cache = local_path(CACHE_DIR)
    identity = dict(study=VERSION, source_sha256=fingerprint, input_cache_sha256=visual.STUDY['fixed_twenty_cache_sha256'],
                    split_sha256=parent.MANIFEST, weights_sha256=ENGINE.sha256(weights_path),
                    training_views=VIEWS, temporal_groups=GROUPS, spatial_size=IMAGE_SIZE)
    names = ('train.npy', 'train_labels.npy', 'validation.npy', 'validation_labels.npy')
    if not cache.exists():
        original, _ = visual.datasets_for('fixed_twenty')
        network = convnext_tiny(weights=None)
        network.load_state_dict(torch.load(weights_path, weights_only=True, map_location='cpu'))
        network.classifier[-1] = nn.Identity()
        network.cuda().to(memory_format=torch.channels_last).eval()
        with ENGINE.attempt(local_path(OUTPUT), phase='feature_extraction', cache=portable_path(cache)), \
             TemporaryDirectory(dir=cache.parent, prefix='frozen-features-') as work:
            stage = local_path(work) / 'features'
            stage.mkdir()
            extract(network, original, stage)
            del original, network
            hashes = {name: ENGINE.sha256(stage / name) for name in names}
            atomic_json(stage / 'MANIFEST.json', dict(identity=identity, hashes=hashes))
            stage.rename(cache)
    meta = ENGINE.read_json(cache / 'MANIFEST.json')
    if (meta['identity'] != identity or set(meta['hashes']) != set(names)
            or any(ENGINE.sha256(cache / name) != checksum for name, checksum in meta['hashes'].items())):
        raise ValueError('Frozen feature cache does not match the registration')
    datasets = {}
    for split, count, views in (('train', 7200, VIEWS), ('validation', 1800, 1)):
        tensor = np.load(cache / (split + '.npy'), allow_pickle=False)
        labels = np.load(cache / (split + '_labels.npy'), allow_pickle=False)
        if tensor.shape != (views, count, GROUPS, WIDTH) or labels.shape != (count,):
            raise ValueError('Changed frozen feature dimensions')
        datasets[split] = Views(tensor, labels)
    return datasets, ENGINE.sha256(cache / 'MANIFEST.json')


def run_epoch(net, loader, recipe, *, optimizer=None, seed=0, epoch=0):
    training = optimizer is not None
    net.train(training)
    loader.dataset.view = epoch % VIEWS if training else 0
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    hits = torch.zeros((), device='cuda')
    loss_sum = torch.zeros_like(hits)
    with torch.set_grad_enabled(training):
        for data, labels in loader:
            parent.check_time()
            data = data.to(device='cuda', dtype=torch.float32, non_blocking=True)
            labels = labels.to(device='cuda', non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
                labels = F.one_hot(labels, 10).float()
                if recipe['feature_mix']:
                    weight = rng.beta(recipe['feature_mix'], recipe['feature_mix'])
                    order = torch.randperm(len(labels), device='cuda')
                    data = torch.lerp(data, data[order], weight)
                    labels = torch.lerp(labels, labels[order], weight)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = net(data).float().mean(dim=1)
                loss = F.cross_entropy(logits, labels, label_smoothing=recipe['smoothing'] if training else 0.)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
                net.apply_parameter_constraints()
            prediction = logits.detach().argmax(-1)
            hits += (labels.gather(1, prediction[:, None]).sum() if training else (prediction == labels).sum())
            loss_sum += loss.detach() * len(labels)
    results = (float(hits) / len(loader.dataset), float(loss_sum) / len(loader.dataset))
    if not np.isfinite(results).all():
        raise ValueError('Invalid feature classifier metrics')
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    weights_name = WEIGHTS.url.rsplit('/', maxsplit=1)[-1]
    weights_path = local_path(f'data/CIFAR10DVS/reference_weights/{weights_name}', must_exist=True)
    weights_sha = ENGINE.sha256(weights_path)
    if weights_sha != WEIGHTS_SHA256:
        raise ValueError('Downloaded backbone does not match the published weight identity')
    source = hashlib.sha256((ROOT / 'scripts/cifar10dvs_dth_arch_search/frozen_features.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    fingerprint = ENGINE.digest([parent.source_hash(), weights_sha, source])
    trials = {name: dict(DEFAULTS, **overrides, backbone_sha256=weights_sha) for name, overrides in OPTIONS.items()}
    if args.check_only:
        print(f'{VERSION} | {len(trials)} recipes | source {fingerprint}')
        return
    cfg = ENGINE.read_json(local_path('results/experiments/cifar10dvs_dth85_v1/SELECTION.json'))['selected_config']
    layers = dict(l1=cfg['l1'], l2=cfg['l2'], baseline={
        'file': 'config/paper_baseline.yaml', 'version': cfg['paper_baseline_version'], 'dataset': 'CIFAR10DVS'})
    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)
    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, SpikingVgg=CachedDTH,
                                              TRIALS=trials, run_epoch=run_epoch), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint), \
             ENGINE.attempt(root, phase='frozen_feature_queue', cutoff=parent.STUDY['cutoff']):
            data, cache = feature_data(weights_path, fingerprint)

            def execute(trial, seed):
                result = parent.train(trial, seed, data, cache, layers, fingerprint)
                print(f'{trial}/{seed} complete | validation {result["validation_accuracy"]:.2%}', flush=True)
                return result

            parent.run_search(execute, root)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
