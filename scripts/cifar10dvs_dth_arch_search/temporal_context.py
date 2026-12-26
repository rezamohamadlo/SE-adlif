"""Screen event-context channels for ImageNet-initialized ResNet-18 with DTH."""

import argparse
import hashlib
from unittest.mock import patch

import torch
from torch.nn import functional as F

from extended_seed_study import study_lock
from project_paths import ROOT, local_path
from . import run as parent
from . import visual_transfer as visual

VERSION = 'cifar10dvs_dth_temporal_context_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine


class ContextDTH(visual.VisualDTH):
    def __init__(self, recipe, layers):
        super().__init__(recipe, layers)
        self.context = recipe['context']

    def forward(self, counts):
        time_groups = counts.reshape(len(counts), self.groups, -1, 2, 48, 48).sum(dim=2)
        local = (time_groups.log1p() / 4.).clamp(0, 1)
        density = time_groups.sum(dim=2, keepdim=True)
        if self.context == 'recording':
            density = density.mean(dim=1, keepdim=True).expand_as(density)
        else:
            denominators = torch.arange(1, self.groups + 1, device=density.device).reshape(1, -1, 1, 1, 1)
            density = density.cumsum(dim=1) / denominators
        context = (density.log1p() / 4.).clamp(0, 1)
        images = torch.cat((local, context), dim=2).flatten(0, 1)
        images = F.interpolate(images, (self.side, self.side), mode='bilinear', align_corners=False)
        images = ((images - self.image_mean) / self.image_sd).contiguous(memory_format=torch.channels_last)
        return self.dth(self.encoder(images).reshape(len(counts), self.groups, -1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    base = visual.build_trials()
    trials = {
        'context8_recording': dict(base['transfer_eight'], context='recording'),
        'context8_cumulative': dict(base['transfer_eight'], context='cumulative'),
        'context4_recording': dict(base['transfer_four'], context='recording'),
    }
    source_files = (visual.DEFINITION, 'scripts/cifar10dvs_dth_arch_search/visual_transfer.py',
                    'scripts/cifar10dvs_dth_arch_search/temporal_context.py')
    fingerprint = ENGINE.digest([parent.source_hash(), *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for path in source_files
    ]])
    cfg = ENGINE.read_json(local_path('results/experiments/cifar10dvs_dth85_v1/SELECTION.json'))['selected_config']
    layers = dict(l1=cfg['l1'], l2=cfg['l2'], baseline={
        'file': 'config/paper_baseline.yaml', 'version': cfg['paper_baseline_version'], 'dataset': 'CIFAR10DVS'})
    if args.check_only:
        model = ContextDTH(trials['context8_recording'], layers)
        print(f'{VERSION} | {sum(p.numel() for p in model.parameters()):,} parameters | source {fingerprint}')
        return
    root = local_path(OUTPUT)
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = 'ImageNet-1K ResNet-18 with fresh DTH readout'
        return freeze(path, payload)

    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, SpikingVgg=ContextDTH,
                                              TRIALS=trials), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='temporal_context_queue', cutoff=parent.STUDY['cutoff']):
            data, cache = visual.datasets_for('equal_events')
            parent.run_search(lambda trial, seed: parent.train(trial, seed, data, cache, layers, fingerprint), root)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
