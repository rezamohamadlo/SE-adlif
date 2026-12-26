"""Continue the selected 96-bin temporal checkpoint with a short, low-rate schedule."""

import argparse
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_ema as ema
from . import convnext_temporal_detail as temporal
from . import run as parent

VERSION = 'cifar10dvs_dth_convnext_continuation_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
TRIAL = 'convnext_eight_temporal96_continued'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    receipt, baseline = ema.verified.load_screen(temporal.OUTPUT, temporal.TRIAL)
    cfg = baseline['config']
    selected = local_path(baseline['best_checkpoint'], must_exist=True)
    checksum = ENGINE.sha256(selected)
    if (checksum != baseline['best_checkpoint_sha256'] or selected.parent != receipt.parent / 'ckpt'
            or ENGINE.sha256(receipt.parent / 'metrics.csv') != baseline['metrics_sha256']):
        raise ValueError('Selected checkpoint or training history differs from the completed receipt')
    state = torch.load(selected, weights_only=True, map_location='cpu')
    if state['config'] != cfg or state['best']['epoch'] != baseline['selected_epoch']:
        raise ValueError('Selected checkpoint metadata does not match the recorded run')
    initialization = dict(receipt=portable_path(receipt), checkpoint=portable_path(selected), sha256=checksum)
    recipe = dict(cfg['recipe'], continuation_from=initialization, epochs=30, warmup=0, lr=.00003,
                  ema_decay=.99, ema_buffers='average_float_copy_integer')
    if ENGINE.sha256(local_path(ema.verified.base.WEIGHTS, must_exist=True)) != ema.verified.base.WEIGHTS_SHA256:
        raise ValueError('Backbone initialization differs from the registered encoder')
    fingerprint = ENGINE.digest([cfg['source_sha256'], initialization, *[
        ema.verified.sha(name) for name in ('convnext_continuation', 'convnext_ema', 'convnext_temporal_detail',
                                            'convnext_detail', 'fine_resolution', 'spatial_detail')]])
    if args.check_only:
        print(f'{VERSION} | saved epoch {baseline["selected_epoch"]} | new 30-epoch optimizer schedule | {fingerprint}')
        return
    layers = dict(zip(('l1', 'l2'), cfg['dth']), baseline=cfg['paper_baseline'])
    raw_augmentation = parent.parent_recipe()
    augmentation = dict(raw_augmentation, cutout=round(raw_augmentation['cutout'] * temporal.SIDE / 48))
    freeze, build_optimizer = ENGINE.freeze, parent.build_optimizer
    root = local_path(OUTPUT)
    torch.set_float32_matmul_precision('high')

    class Continued(ema.EmaConvNeXtDTH):
        def __init__(self, options, dth):
            super().__init__(options, dth)
            self.net.load_state_dict(state['model'])
            self.ema.module.load_state_dict(state['model'])

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = 'Selected 96-bin temporal checkpoint with a fresh optimizer and schedule'
        return freeze(path, payload)

    try:
        parent.check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, SpikingVgg=Continued,
                                              TRIALS={TRIAL: recipe}, build_optimizer=lambda net, r: build_optimizer(net.net, r),
                                              cache_context=lambda: temporal.fine_resolution.resolution(temporal.SIDE),
                                              crop_flip=lambda x, rng: temporal.detail.crop_flip(x, rng, temporal.SIDE),
                                              parent_recipe=lambda: augmentation), \
             patch.object(temporal.detail.augmentation, 'SIDE', temporal.SIDE), \
             patch.object(temporal.detail.geometry, 'SIDE', temporal.SIDE), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             ENGINE.attempt(root, phase='convnext_weights_only_queue', cutoff=parent.STUDY['cutoff']):
            data, cache = parent.datasets()
            if cache != cfg['cache_sha256']:
                raise ValueError('Selected checkpoint and current input use different caches')
            with ENGINE.attempt(root, phase='source_checkpoint_replay', seed=cfg['seed']):
                reference = Continued(recipe, layers).cuda()
                for layer in reference.modules():
                    if isinstance(layer, torch.nn.Conv2d):
                        layer.to(memory_format=torch.channels_last)
                loader = DataLoader(data['validation'], batch_size=recipe['batch_size'], pin_memory=True)
                accuracy, _ = parent.run_epoch(reference, loader, recipe)
                if accuracy != baseline['validation_accuracy']:
                    raise ValueError('Source checkpoint validation replay differs')
                del reference
            freeze(root / 'BASELINE.json', dict(**initialization, validation_accuracy=accuracy,
                                               selected_epoch=baseline['selected_epoch'], test_evaluated=False))
            result = parent.train(TRIAL, cfg['seed'], data, cache, layers, fingerprint)
            score = result['validation_accuracy']
            atomic_json(root / 'RANKING.json', dict(trial=TRIAL, validation_accuracy=score, baseline=accuracy,
                                                   training_mode='weights_only_continuation'))
            print(f'{TRIAL} | {score:.2%} validation | source {accuracy:.2%}', flush=True)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
