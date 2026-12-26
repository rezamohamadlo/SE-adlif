"""Evaluate a separately identified ImageNet-initialized visual encoder with DTH."""

import argparse
from datetime import datetime
import hashlib
from unittest.mock import patch

from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path
from scripts.run_cifar10dvs_dth_followup import resolution
from . import run as parent
from .data import MANIFEST, read_original, source as count_data
from .model import DTHReadout

VERSION = 'cifar10dvs_dth_visual_transfer_v1'
OUTPUT = f'results/experiments/{VERSION}'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
engine = parent.engine


class VisualDTH(nn.Module):
    def __init__(self, recipe, layers):
        super().__init__()
        net = resnet18(weights=None)
        if recipe['pretrained']:
            path = local_path(recipe['backbone_weights'], must_exist=True)
            net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        net.fc = nn.Identity()
        self.encoder = nn.Sequential(net)
        self.freeze_encoder = recipe['freeze_encoder']
        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
        self.groups = recipe['temporal_groups']
        self.side = recipe['spatial_size']
        self.dth = DTHReadout(512, layers, recipe['dropout'])
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('image_sd', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, counts):
        grouped = counts.reshape(len(counts), self.groups, -1, 2, 48, 48).sum(dim=2)
        channels = grouped.flatten(0, 1).log1p() / 4.
        positive, negative = channels.clamp(0, 1).unbind(1)
        images = torch.stack((positive, negative, .5 + .5 * (positive - negative)), dim=1)
        images = F.interpolate(images, (self.side, self.side), mode='bilinear', align_corners=False)
        images = ((images - self.image_mean) / self.image_sd).contiguous(memory_format=torch.channels_last)
        features = self.encoder(images).reshape(len(counts), self.groups, -1)
        return self.dth(features)

    def apply_parameter_constraints(self):
        self.dth.apply_parameter_constraints()


def build_trials():
    weights = local_path(STUDY['weights'], must_exist=True)
    if engine.sha256(weights) != STUDY['weights_sha256']:
        raise ValueError('Public reference weights differ from the registration')
    trials = {}
    for name, changes in STUDY['trials'].items():
        recipe = dict(STUDY['defaults'], **changes)
        if recipe['pretrained']:
            recipe.update(backbone_weights=STUDY['weights'], backbone_sha256=STUDY['weights_sha256'])
        trials[name] = recipe
    return trials


def datasets_for(cache):
    if cache == 'equal_events':
        return parent.datasets()
    if cache != 'fixed_twenty':
        raise ValueError(f'Unexpected cache: {cache}')
    with patch.object(parent, 'cache_context', lambda: resolution(20)):
        data, digest = parent.datasets()
    if digest != STUDY['fixed_twenty_cache_sha256']:
        raise ValueError('The 20-bin input differs from the verified pilot')
    return data, digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--prepare-20', action='store_true')
    mode.add_argument('--trials', nargs='+', choices=tuple(STUDY['trials']))
    args = parser.parse_args(argv)
    trials = build_trials()
    source_files = (DEFINITION, 'scripts/cifar10dvs_dth_arch_search/visual_transfer.py')
    fingerprint = engine.digest([parent.source_hash(), *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for path in source_files]])
    root = local_path(OUTPUT)
    if args.prepare_20:
        archive, original = read_original()
        with study_lock(archive), resolution(20), patch.multiple(engine, VERSION=VERSION, source_hash=lambda: fingerprint), \
             engine.attempt(root, phase='prepare_data', cache='fixed_twenty'):
            count_data.prepare(archive, *original)
            _, digest = count_data.open_cache(archive, MANIFEST, STUDY['fixed_twenty_cache_sha256'])
            atomic_json(root / 'FIXED_TWENTY_INPUT.json', dict(cache_sha256=digest, manifest_sha256=MANIFEST))
        return
    selection = engine.read_json(local_path('results/experiments/cifar10dvs_dth85_v1/SELECTION.json'))['selected_config']
    options = dict(l1=selection['l1'], l2=selection['l2'], baseline={
        'file': 'config/paper_baseline.yaml', 'version': selection['paper_baseline_version'], 'dataset': 'CIFAR10DVS'})
    if args.check_only:
        trial = trials['transfer_four']
        model = VisualDTH(trial, options)
        print(f'{VERSION} | source {fingerprint} | {sum(p.numel() for p in model.parameters()):,} parameters')
        return
    torch.set_float32_matmul_precision('high')
    cutoff = datetime.fromisoformat(STUDY['cutoff']).timestamp()
    freeze = engine.freeze

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json' and payload['recipe']['pretrained']:
            payload['initial_weights'] = 'ImageNet-1K ResNet-18 with fresh DTH readout'
        return freeze(path, payload)

    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, CUTOFF=cutoff,
                                              SpikingVgg=VisualDTH, TRIALS=trials), \
             patch.multiple(engine, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             engine.attempt(root, phase='visual_transfer_queue', cutoff=STUDY['cutoff']):
            caches = {}

            def execute(trial, seed):
                cache_name = trials[trial]['cache']
                if cache_name not in caches:
                    caches[cache_name] = datasets_for(cache_name)
                data, cache = caches[cache_name]
                result = parent.train(trial, seed, data, cache, options, fingerprint)
                print(f'{trial}/{seed} complete | validation {result["validation_accuracy"]:.2%}', flush=True)
                return result

            if args.trials:
                for trial in args.trials:
                    execute(trial, parent.STUDY['screen_seed'])
            else:
                parent.run_search(execute, root)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
