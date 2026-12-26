"""Evaluate fixed ConvNeXt ensembles extended by the new 96-bin temporal models."""

import argparse
from contextlib import nullcontext
from unittest.mock import patch

import torch

from extended_seed_study import study_lock
from project_paths import local_path, portable_path
from . import convnext_confirmation as verified
from . import convnext_ema as ema
from . import convnext_temporal_detail as temporal
from . import ensemble_audit as audit
from . import run as parent

ENGINE = parent.engine


def build_members(include_ema):
    original = {**{k: verified.base.OUTPUT for k in verified.base.TRIALS},
                verified.enhanced.TRIAL: verified.enhanced.OUTPUT}
    receipts, models = {}, {}

    def add(name, path, cfg, source, model):
        if cfg['source_sha256'] != source:
            raise ValueError(f'Source identity changed for {name}')
        if cfg['recipe'].get('input_side') == 96:
            cache_context = patch.object(parent, 'cache_context', lambda: temporal.fine_resolution.resolution(96))
        else:
            cache_context = nullcontext()
        receipts[name] = (path, cfg, source, cache_context)
        models[name] = model

    for name, output in original.items():
        path, record = verified.load_screen(output, name)
        cfg = record['config']
        source, recipe = verified.expected_identity(cfg)
        if cfg['recipe'] != recipe:
            raise ValueError(f'Unexpected ConvNeXt recipe for {name}')
        model = verified.enhanced.FineConvNeXtDTH if name == verified.enhanced.TRIAL else verified.base.ConvNeXtDTH
        add(name, path, cfg, source, model)
    reference, screen = verified.load_screen(verified.base.OUTPUT, 'convnext_eight_temporal')
    source, recipe = verified.expected_identity(screen['config'])
    input_path = local_path(f'{temporal.fine_resolution.OUTPUT}/INPUT_{temporal.SIDE}.json')
    components = ('convnext_temporal_detail', 'convnext_detail', 'fine_resolution', 'spatial_detail')
    source = ENGINE.digest([source, ENGINE.sha256(reference), ENGINE.sha256(input_path), *[
        verified.sha(name) for name in components]])
    path, record = verified.load_screen(temporal.OUTPUT, temporal.TRIAL)
    expected = dict(recipe, input_side=temporal.SIDE)
    if record['config']['recipe'] != expected:
        raise ValueError('Unexpected 96-bin temporal recipe')
    add(temporal.TRIAL, path, record['config'], source, temporal.spatial_model.FineConvNeXtDTH)
    if include_ema:
        ema_path, ema_record = verified.load_screen(ema.OUTPUT, ema.TRIAL)
        ema_source = ENGINE.digest([source, ENGINE.sha256(path), verified.sha('convnext_ema')])
        if ema_record['config']['recipe'] != dict(expected, ema_decay=.995, ema_buffers='average_float_copy_integer'):
            raise ValueError('Unexpected EMA temporal recipe')
        add(ema.TRIAL, ema_path, ema_record['config'], ema_source, ema.EmaConvNeXtDTH)
    return receipts, models


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--include-ema', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    receipts, models = build_members(args.include_ema)
    if ENGINE.sha256(local_path(verified.base.WEIGHTS, must_exist=True)) != verified.base.WEIGHTS_SHA256:
        raise ValueError('Unexpected ConvNeXt initialization')
    if args.check_only:
        print(f'{len(receipts)} matched validation receipts')
        return
    parent.check_time()
    torch.set_float32_matmul_precision('high')
    _, original = temporal.detail.read_original()
    samples = [row for row in original[0]['samples'] if row['split'] == 'validation']
    labels = torch.tensor([sample['label'] for sample in samples])
    order = ENGINE.digest([sample['id'] for sample in samples])
    root = local_path(audit.OUTPUT)
    anchor = root / 'VALIDATION_ENSEMBLE.json'
    baseline = ENGINE.read_json(anchor)
    if baseline['validation_order_sha256'] != order or baseline['split_sha256'] != parent.MANIFEST or len(labels) != 1800:
        raise ValueError('The validation order differs from the original ensemble')
    with study_lock(root), ENGINE.attempt(root, phase='extended_convnext_ensemble', count=len(receipts)):
        output = {}
        logits = audit.run_members(receipts, models, receipts, output, labels)
        correct = int((logits.argmax(1) == labels).sum())
        scripts = ('ensemble_extension', 'ensemble_audit', 'convnext_confirmation', 'convnext_ema')
        ENGINE.freeze(root / f'VALIDATION_CONVNEXT_{len(receipts)}.json', dict(
            members=output['members'], rule='equal weights on temporal mean logits',
            validation_accuracy=correct / len(labels), validation_count=len(labels), validation_correct=correct,
            baseline=portable_path(anchor), baseline_sha256=ENGINE.sha256(anchor),
            split_sha256=parent.MANIFEST, validation_order_sha256=order,
            source_sha256=ENGINE.digest([verified.sha(name) for name in scripts]), test_evaluated=False, exploratory=True))
        print(f'Fixed {len(receipts)}-member ConvNeXt ensemble | {correct}/{len(labels)} | {correct / len(labels):.2%}')


if __name__ == '__main__':
    main()
