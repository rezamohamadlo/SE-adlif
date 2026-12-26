"""Measure a fixed equal-family logit ensemble on the ordinary validation split."""

import hashlib
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from extended_seed_study import study_lock
from project_paths import local_path, portable_path
from . import convnext_confirmation as convnext
from . import run as parent
from . import spatial_confirmation as spatial
from . import spatial_detail as detail
from . import transfer_distill as transfer
from . import visual_transfer as visual

OUTPUT = 'results/experiments/cifar10dvs_dth_ensemble_audit_v1'
ENGINE = parent.engine


def load_model(path, model_type, source, cache):
    result = ENGINE.read_json(path)
    cfg = result['config']
    checkpoint = local_path(result['best_checkpoint'], must_exist=True)
    checksum = ENGINE.sha256(checkpoint)
    if (result['status'] != 'complete' or cfg['source_sha256'] != source or cfg['test_evaluated']
            or cfg['manifest_sha256'] != parent.MANIFEST or cfg['cache_sha256'] != cache
            or checkpoint.parent != path.parent / 'ckpt' or checksum != result['best_checkpoint_sha256']
            or ENGINE.sha256(path.parent / 'metrics.csv') != result['metrics_sha256']):
        raise ValueError(f'Invalid ensemble member evidence at {portable_path(path)}')
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if saved['config'] != cfg:
        raise ValueError(f'Mismatched checkpoint configuration: {portable_path(checkpoint)}')
    model = model_type(cfg['recipe'], dict(zip(('l1', 'l2'), cfg['dth']))).cuda().eval()
    model.load_state_dict(saved['model'])
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.to(memory_format=torch.channels_last)
    member = dict(seed=cfg['seed'], trial=cfg['trial'], receipt=portable_path(path), checkpoint=portable_path(checkpoint),
                  cache_sha256=cache, sha256=checksum, correct=result['validation_correct'])
    return model, member


def predict(model, data, batch_size, expected_labels):
    if not torch.equal(data.tensors[1], expected_labels):
        raise ValueError('Validation label order changed across input caches')
    pieces = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for inputs, _ in DataLoader(data, batch_size=batch_size, pin_memory=True):
            parent.check_time()
            logits = model(inputs.to(device='cuda', dtype=torch.float32, non_blocking=True)).float().mean(1).cpu()
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite ensemble member logits')
            pieces.append(logits)
    return torch.cat(pieces)


def run_members(ids, model_types, receipts, output, labels):
    logits, members = [], []
    for name in ids:
        path, cfg, source, cache_ctx = receipts[name]
        with cache_ctx:
            datasets, cache = visual.datasets_for(cfg['recipe']['cache'])
        model, member = load_model(path, model_types[name], source, cache)
        estimates = predict(model, datasets['validation'], cfg['recipe']['batch_size'], labels)
        if int((estimates.argmax(1) == labels).sum()) != member['correct']:
            raise ValueError(f'Validation replay differs for {name}')
        logits.append(estimates)
        members.append(member)
        del datasets, model
    output['members'] = members
    return torch.stack(logits).mean(0)


def main():
    parent.check_time()
    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)
    families = {name: {} for name in ('convnext', 'resnet_eight', 'resnet_detail')}
    _, original = detail.read_original()
    records = [row for row in original[0]['samples'] if row['split'] == 'validation']
    labels = torch.tensor([row['label'] for row in records], dtype=torch.long)
    if len(labels) != 1800:
        raise ValueError('Unexpected validation count')
    membership = ENGINE.digest([row['id'] for row in records])
    ids = {**{k: convnext.base.OUTPUT for k in convnext.base.TRIALS}, convnext.enhanced.TRIAL: convnext.enhanced.OUTPUT}
    conv_receipts, architectures = {}, {}
    for name, output in ids.items():
        path, receipt = convnext.load_screen(output, name)
        cfg = receipt['config']
        source, recipe = convnext.expected_identity(cfg)
        if cfg['recipe'] != recipe:
            raise ValueError(f'Unexpected ConvNeXt recipe for {name}')
        is_detailed = name == convnext.enhanced.TRIAL
        ctx = (patch.object(parent, 'cache_context', lambda: convnext.fine_resolution.resolution(96))
               if is_detailed else nullcontext())
        architectures[name] = convnext.enhanced.FineConvNeXtDTH if is_detailed else convnext.base.ConvNeXtDTH
        conv_receipts[name] = (path, cfg, source, ctx)
    trial, spatial_cfg, spatial_source, _ = spatial.load_screen(local_path(detail.OUTPUT))
    scripts = ('ensemble_audit', 'convnext_confirmation', 'spatial_confirmation', 'spatial_detail', 'transfer_distill')
    code = [hashlib.sha256(local_path(f'scripts/cifar10dvs_dth_arch_search/{name}.py').read_bytes().replace(
        b'\r\n', b'\n')).hexdigest() for name in scripts]
    with study_lock(root), ENGINE.attempt(root, phase='fixed_ensemble_validation'):
        conv_logits = run_members(ids, architectures, conv_receipts, families['convnext'], labels)
        data, cache = parent.datasets()
        teacher, resnet_members = transfer.load_teachers(cache, 'cuda')
        resnet_logits = predict(teacher, data['validation'], 32, labels)
        teacher_result = ENGINE.read_json(local_path(transfer.OUTPUT) / 'ENSEMBLE_VALIDATION.json')
        if int((resnet_logits.argmax(1) == labels).sum()) != teacher_result['validation_correct']:
            raise ValueError('ResNet-eight ensemble replay differs')
        families['resnet_eight']['members'] = resnet_members
        del data, teacher
        detail_receipts = {}
        for seed in parent.STUDY['confirmation_seeds']:
            path = local_path(detail.OUTPUT) / trial / 'CIFAR10DVS' / f'seed_{seed}' / 'RESULT.json'
            detail_receipts[seed] = (path, spatial_cfg, spatial_source, patch.object(parent, 'cache_context', detail.cache_context))
        detail_logits = run_members(detail_receipts, dict.fromkeys(detail_receipts, detail.DetailedDTH),
                                    detail_receipts, families['resnet_detail'], labels)
        summaries = dict(zip(families, (conv_logits, resnet_logits, detail_logits)))
        for name, logits in summaries.items():
            families[name]['correct'] = int((logits.argmax(1) == labels).sum())
        combined = torch.stack(tuple(summaries.values())).mean(0)
        correct = int((combined.argmax(1) == labels).sum())
        ENGINE.freeze(root / 'VALIDATION_ENSEMBLE.json', dict(
            families=families, validation_correct=correct, validation_count=len(labels), validation_accuracy=correct / len(labels),
            policy='Equal mean of temporal mean logits within each family, then equal mean across families',
            split_sha256=parent.MANIFEST, validation_order_sha256=membership, source_sha256=ENGINE.digest(code),
            test_evaluated=False, exploratory=True))
        print(f'Fixed three-family ensemble | {correct}/{len(labels)} | {correct / len(labels):.2%} validation')


if __name__ == '__main__':
    main()
