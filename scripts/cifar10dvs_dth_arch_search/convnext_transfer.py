"""Fine-tune a ConvNeXt visual encoder jointly with a fresh recurrent DTH head."""

import argparse
import hashlib
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path, portable_path
from . import run as parent
from . import visual_transfer as visual
from .frozen_features import WEIGHTS_SHA256
from .model import DTHReadout

VERSION = 'cifar10dvs_dth_convnext_transfer_v1'
OUTPUT = f'results/experiments/{VERSION}'
WEIGHTS = 'data/CIFAR10DVS/reference_weights/convnext_tiny-983f1562.pth'
ENGINE = parent.engine
DEFAULTS = dict(head='dth', pretrained=True, spatial_size=128, frames=8, cache='equal_events',
                temporal_groups=8, dropout=.2, optimizer='adamw', lr=.0003, weight_decay=.035,
                warmup=5, smoothing=.05, tet=False, event_mix=.4, geometry=True, batch_size=16, epochs=140,
                backbone_weights=WEIGHTS, backbone_sha256=WEIGHTS_SHA256)
TRIALS = {
    'convnext_eight': dict(DEFAULTS),
    'convnext_twenty_five': dict(DEFAULTS, cache='fixed_twenty', frames=20, temporal_groups=5, batch_size=24),
    'convnext_eight_temporal': dict(DEFAULTS, lr=.0002, tet=True, membrane_scale=.6),
}


class ConvNeXtDTH(nn.Module):
    def __init__(self, recipe, layers):
        super().__init__()
        backbone = convnext_tiny(weights=None)
        backbone.load_state_dict(torch.load(local_path(WEIGHTS, must_exist=True), weights_only=True, map_location='cpu'))
        backbone.classifier[-1] = nn.Identity()
        self.encoder = nn.Sequential(backbone)
        self.groups = recipe['temporal_groups']
        self.side = recipe['spatial_size']
        self.dth = DTHReadout(768, layers, recipe['dropout'])
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('image_sd', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))

    def forward(self, counts):
        groups = counts.reshape(len(counts), self.groups, -1, 2, 48, 48).sum(dim=2)
        positive, negative = (groups.flatten(0, 1).log1p() / 4.).clamp(0, 1).unbind(1)
        images = torch.stack((positive, negative, .5 + .5 * (positive - negative)), dim=1)
        images = F.interpolate(images, (self.side, self.side), mode='bilinear', align_corners=False)
        images = ((images - self.image_mean) / self.image_sd).contiguous(memory_format=torch.channels_last)
        features = self.encoder(images).reshape(len(counts), self.groups, -1)
        return self.dth(features)

    def apply_parameter_constraints(self):
        self.dth.apply_parameter_constraints()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if ENGINE.sha256(local_path(WEIGHTS, must_exist=True)) != WEIGHTS_SHA256:
        raise ValueError('Backbone weight identity changed')
    source_path = ROOT / 'scripts/cifar10dvs_dth_arch_search/convnext_transfer.py'
    fingerprint = ENGINE.digest([parent.source_hash(), WEIGHTS_SHA256,
                                 hashlib.sha256(source_path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()])
    cfg = ENGINE.read_json(local_path('results/experiments/cifar10dvs_dth85_v1/SELECTION.json'))['selected_config']
    base_layers = dict(l1=cfg['l1'], l2=cfg['l2'], baseline={
        'file': 'config/paper_baseline.yaml', 'version': cfg['paper_baseline_version'], 'dataset': 'CIFAR10DVS'})
    if args.check_only:
        model = ConvNeXtDTH(TRIALS['convnext_eight'], base_layers)
        print(f'{VERSION} | {sum(p.numel() for p in model.parameters()):,} parameters | source {fingerprint}')
        return
    root = local_path(OUTPUT)
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = 'ImageNet-1K ConvNeXt-Tiny with fresh DTH readout'
        return freeze(path, payload)

    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, SpikingVgg=ConvNeXtDTH, TRIALS=TRIALS), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='convnext_transfer_queue', cutoff=parent.STUDY['cutoff']):
            caches = {}
            screens, confirmations = [], []

            def execute(trial, seed):
                recipe = TRIALS[trial]
                name = recipe['cache']
                if name not in caches:
                    caches[name] = visual.datasets_for(name)
                data, cache = caches[name]
                layers = dict(base_layers)
                for key in ('l1', 'l2'):
                    layers[key] = dict(layers[key], tau_u_range=[
                        value * recipe.get('membrane_scale', 1.) for value in layers[key]['tau_u_range']])
                return parent.train(trial, seed, data, cache, layers, fingerprint)

            for trial in TRIALS:
                result = execute(trial, parent.STUDY['screen_seed'])
                score = result['validation_accuracy']
                screens.append(dict(trial=trial, validation_accuracy=score))
                print(f'{trial} screened at {score:.2%}', flush=True)
                if score > parent.STUDY['minimum_mean_validation']:
                    seeds = parent.STUDY['confirmation_seeds']
                    hits = sum(execute(trial, seed)['validation_correct'] for seed in seeds)
                    count = len(seeds) * 1800
                    confirmations.append(dict(trial=trial, seeds=seeds, validation_accuracy=hits / count,
                                              above_target=hits > round(count * parent.STUDY['minimum_mean_validation'])))
                atomic_json(root / 'RANKING.json', dict(screens=screens, confirmations=confirmations))
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
