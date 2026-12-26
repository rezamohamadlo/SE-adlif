"""Train a full-event-volume teacher and test its logits in fresh DTH runs."""

import argparse
from datetime import datetime
import hashlib
import math
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path, portable_path
from scripts.cifar10dvs_dth48.model import event_mix
from scripts.cifar10dvs_dth85.model import geometric
from . import run as parent
from .model import SpikingVgg, crop_flip

VERSION = 'cifar10dvs_dth_distillation_v1'
OUTPUT = f'results/experiments/{VERSION}'
DEFINITION = f'config/studies/{VERSION}.yaml'
STUDY = OmegaConf.to_container(OmegaConf.load(ROOT / DEFINITION), resolve=True)
engine = parent.engine


class VolumeTeacher(nn.Module):
    def __init__(self, recipe, _):
        super().__init__()
        self.encoder = resnet18(weights=None, num_classes=10)
        self.steps = recipe['frames']
        self.encoder.conv1 = nn.Conv2d(self.steps * 2, 64, kernel_size=3, padding=1, bias=False)
        self.encoder.maxpool = nn.Identity()
        self.encoder.fc = nn.Sequential(nn.Dropout(recipe['dropout']), nn.Linear(512, 10))

    def forward(self, x):
        volume = x.log1p().reshape(-1, self.steps * 2, 48, 48).contiguous(memory_format=torch.channels_last)
        return self.encoder(volume)[:, None, :].expand(-1, self.steps, -1)

    def apply_parameter_constraints(self):
        pass


def build_model(recipe, layers):
    architecture = VolumeTeacher if recipe['head'] == 'teacher' else SpikingVgg
    return architecture(recipe, layers)


def input_relevance(inputs, labels, teacher):
    leaves = inputs.detach().requires_grad_(True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        evidence = teacher(leaves).float().mean(1).gather(1, labels.argmax(1, keepdim=True)).sum()
    gradient, = torch.autograd.grad(evidence, leaves)
    images = inputs.reshape(len(inputs), -1, 48, 48)
    relevance = (gradient.detach() * inputs).abs().reshape_as(images).sum(1)
    relevance = torch.where(relevance.sum((1, 2), keepdim=True) > 0, relevance, images.sum(1))
    mass = relevance.sum((1, 2), keepdim=True).clamp_min(1e-12)
    return relevance / mass


def mix_patches(first, second, first_relevance, second_relevance, mask, labels, other):
    retained = (first_relevance * ~mask).sum((1, 2))
    added = (second_relevance * mask).sum((1, 2))
    total = retained + added
    weight = torch.where(total > 0, added / total.clamp_min(1e-12), 0.)[:, None]
    mixed = torch.where(mask[:, None], second, first)
    mixed = torch.where((total > 0)[:, None, None, None], mixed, first)
    return mixed, (1 - weight) * labels + weight * other


def guided_patch(inputs, labels, teacher, rng):
    """Use a frozen teacher to place and weight an event patch on training data."""
    images = inputs.reshape(len(inputs), -1, 48, 48)
    relevance = input_relevance(inputs, labels, teacher)
    order = torch.as_tensor(rng.permutation(len(inputs)), device=inputs.device)
    pooled = F.avg_pool2d(relevance[order, None], 9, stride=1, padding=4)
    center = pooled.flatten(1).argmax(1)
    radius = torch.as_tensor(rng.integers(8, 17, size=len(inputs)), device=inputs.device)[:, None, None]
    yy = torch.arange(48, device=inputs.device)[None, :, None]
    xx = torch.arange(48, device=inputs.device)[None, None, :]
    within_rows = (yy - center[:, None, None] // 48).abs() <= radius
    within_cols = (xx - center[:, None, None] % 48).abs() <= radius
    patch_mask = within_rows & within_cols
    mixed, soft = mix_patches(images, images[order], relevance, relevance[order], patch_mask, labels, labels[order])
    return mixed.reshape_as(inputs), soft


def localize(relevance):
    center, radius = [], []
    for axis in (2, 1):
        cdf = relevance.sum(axis).cumsum(1)
        low = (cdf < .15).sum(1).clamp(max=47)
        high = (cdf < .85).sum(1).clamp(max=47)
        center.append((low + high) // 2)
        radius.append(((high - low + 1) // 2).clamp(4, 17))
    return torch.stack(center, 1), torch.stack(radius, 1)


def translate(images, relevance, shift):
    theta = images.new_zeros((len(images), 2, 3))
    theta[:, :, :2] = torch.eye(2, device=images.device)
    theta[:, :, 2] = -shift.flip(1) / 24.
    stacked = torch.cat((images, relevance[:, None]), dim=1)
    grid = F.affine_grid(theta, stacked.shape, align_corners=False)
    moved = F.grid_sample(stacked, grid, mode='nearest', align_corners=False)
    return moved[:, :-1], moved[:, -1]


def pack_objects(inputs, labels, teacher, rng):
    """Place the two salient regions on opposing sides before mixing counts."""
    images = inputs.reshape(len(inputs), -1, 48, 48)
    relevance = input_relevance(inputs, labels, teacher)
    center, radius = localize(relevance)
    order = torch.as_tensor(rng.permutation(len(inputs)), device=inputs.device)
    axis = (radius + radius[order]).argmin(dim=1, keepdim=True)
    swap = torch.as_tensor(rng.random((len(inputs), 1)) < .5, device=inputs.device)
    first_edge = torch.where(swap, 47 - radius, radius).gather(1, axis)
    other_radius = radius[order]
    other_edge = torch.where(swap, other_radius, 47 - other_radius).gather(1, axis)
    first_target = center.clamp(radius, 47 - radius).scatter(1, axis, first_edge)
    other_target = center[order].clamp(other_radius, 47 - other_radius).scatter(1, axis, other_edge)
    first, first_relevance = translate(images, relevance, first_target - center)
    second, second_relevance = translate(images[order], relevance[order], other_target - center[order])
    yy = torch.arange(48, device=inputs.device)[None, :, None]
    xx = torch.arange(48, device=inputs.device)[None, None, :]
    inside_y = (yy - other_target[:, 0, None, None]).abs() <= other_radius[:, 0, None, None]
    inside_x = (xx - other_target[:, 1, None, None]).abs() <= other_radius[:, 1, None, None]
    mixed, soft = mix_patches(first, second, first_relevance, second_relevance, inside_y & inside_x, labels, labels[order])
    eligible = (relevance.sum((1, 2)) > 0) & (relevance[order].sum((1, 2)) > 0)
    mixed = torch.where(eligible[:, None, None, None], mixed, images)
    soft = torch.where(eligible[:, None], soft, labels)
    return mixed.reshape_as(inputs), soft


def teacher_training(teacher, original_epoch):
    def run_epoch(net, loader, recipe, *, optimizer=None, seed=0, epoch=0):
        if optimizer is None or 'teacher_weight' not in recipe:
            return original_epoch(net, loader, recipe, optimizer=optimizer, seed=seed, epoch=epoch)
        net.train()
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        geometry = OmegaConf.create(parent.parent_recipe())
        temperature = recipe['temperature']
        fraction = recipe['teacher_weight']
        hits = torch.zeros((), device='cuda')
        loss_sum = torch.zeros_like(hits)
        with patch('scripts.cifar10dvs_dth48.model.STEPS', recipe['frames']):
            for batch, (inputs, targets) in enumerate(loader):
                parent.check_time()
                inputs = inputs.to(device='cuda', dtype=torch.float32, non_blocking=True)
                labels = F.one_hot(targets.to('cuda', non_blocking=True), 10).float()
                inputs = crop_flip(inputs, rng)
                if recipe['geometry']:
                    inputs = geometric(inputs, rng, geometry)
                if rng.random() < recipe['event_mix']:
                    if recipe.get('packed_objects'):
                        inputs, labels = pack_objects(inputs, labels, teacher, rng)
                    elif recipe.get('guided_patch'):
                        inputs, labels = guided_patch(inputs, labels, teacher, rng)
                    else:
                        inputs, labels = event_mix(inputs, labels, rng)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    if fraction:
                        with torch.no_grad():
                            soft = (teacher(inputs).float().mean(1) / temperature).softmax(-1)
                    logits = net(inputs).float()
                    mean_logits = logits.mean(1)
                if recipe['tet']:
                    temporal = logits.transpose(1, 2)
                    ce = F.cross_entropy(temporal, labels[..., None].expand_as(temporal),
                                         label_smoothing=recipe['smoothing'])
                else:
                    ce = F.cross_entropy(mean_logits, labels, label_smoothing=recipe['smoothing'])
                loss = ce
                if fraction:
                    kl = F.kl_div((mean_logits / temperature).log_softmax(-1), soft, reduction='batchmean')
                    loss = (1 - fraction) * ce + fraction * temperature**2 * kl
                if batch == 0 and not torch.isfinite(loss).item():
                    raise ValueError('Non-finite distillation loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.)
                optimizer.step()
                net.apply_parameter_constraints()
                hits += labels.gather(1, mean_logits.detach().argmax(-1, keepdim=True)).sum()
                loss_sum += loss.detach() * len(labels)
        accuracy = float(hits) / len(loader.dataset)
        loss = float(loss_sum) / len(loader.dataset)
        if not math.isfinite(loss) or not 0 <= accuracy <= 1:
            raise ValueError('Invalid distillation metrics')
        return accuracy, loss

    return run_epoch


def choose_reference(ann, spiking, layers):
    winner = max((ann, spiking), key=lambda row: row['validation_accuracy'])
    path = local_path(winner['best_checkpoint'], must_exist=True)
    checksum = engine.sha256(path)
    if checksum != winner['best_checkpoint_sha256']:
        raise ValueError('Teacher checkpoint hash mismatch')
    net = build_model(winner['config']['recipe'], layers).cuda()
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['config'] != winner['config']:
        raise ValueError('Teacher checkpoint configuration mismatch')
    net.load_state_dict(saved['model'])
    net.requires_grad_(False).eval()
    return net, dict(checkpoint=portable_path(path), sha256=checksum, trial=winner['config']['trial'],
                     validation_accuracy=winner['validation_accuracy'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    cutoff = datetime.fromisoformat(STUDY['cutoff']).timestamp()
    ranking_path = local_path(f'{parent.OUTPUT}/RANKING.json', must_exist=True)
    ranking = engine.read_json(ranking_path)['screens']
    candidates = [row for row in ranking if row['head'] == 'dth']
    if not candidates or not any(row['trial'] == 'imp_reference' for row in ranking):
        parser.exit(1, 'Need completed reference and DTH screening results.\n')
    best = candidates[0]['trial']
    screen_seed = parent.STUDY['screen_seed']
    spiking = engine.read_json(local_path(f'{parent.OUTPUT}/imp_reference/CIFAR10DVS/seed_{screen_seed}/RESULT.json'))
    baseline = engine.read_json(local_path(f'{parent.OUTPUT}/{best}/CIFAR10DVS/seed_{screen_seed}/RESULT.json'))
    if spiking['config']['source_sha256'] != parent.source_hash() or baseline['config']['source_sha256'] != parent.source_hash():
        parser.exit(1, 'Screen evidence comes from another source revision.\n')
    root = local_path(OUTPUT)
    code = (DEFINITION, 'scripts/cifar10dvs_dth_arch_search/distill.py')
    source = engine.digest([parent.source_hash(), engine.sha256(ranking_path), *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for path in code]])
    recipe = dict(parent.STUDY['defaults'], **STUDY['teacher'])
    layers = dict(zip(('l1', 'l2'), baseline['config']['dth']), baseline=baseline['config']['paper_baseline'])
    if args.check_only:
        print(f'{VERSION} | fresh teacher and variants of {best} | source {source}')
        print(f'{sum(p.numel() for p in VolumeTeacher(recipe, layers).parameters()):,} teacher parameters')
        return
    data, cache = parent.datasets()
    torch.set_float32_matmul_precision('high')
    original_epoch = parent.run_epoch
    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, CUTOFF=cutoff,
                                              SpikingVgg=build_model, TRIALS={'volume_teacher': recipe}), \
             patch.multiple(engine, VERSION=VERSION, source_hash=lambda: source), \
             engine.attempt(root, phase='distillation_queue', cutoff=STUDY['cutoff'], baseline=best):
            print(f'Training event-volume teacher before distilling {best}', flush=True)
            ann = parent.train('volume_teacher', screen_seed, data, cache, layers, source)
            reference, teacher = choose_reference(ann, spiking, layers)
            engine.freeze(root / 'TEACHER.json', teacher)
            trials = {name: dict(baseline['config']['recipe'], **overrides, teacher=teacher)
                      for name, overrides in STUDY['students'].items()}
            with patch.multiple(parent, TRIALS=trials, run_epoch=teacher_training(reference, original_epoch)):
                results = []
                for name in trials:
                    screen = parent.train(name, screen_seed, data, cache, layers, source)
                    results.append(dict(trial=name, validation_accuracy=screen['validation_accuracy']))
                    results.sort(key=lambda result: (-result['validation_accuracy'], result['trial']))
                    atomic_json(root / 'RANKING.json', dict(teacher=teacher, students=results))
                finalist = results[0]['trial']
                seeds = parent.STUDY['confirmation_seeds']
                finished = [parent.train(finalist, seed, data, cache, layers, source) for seed in seeds]
                hits = sum(row['validation_correct'] for row in finished)
                count = 1800 * len(seeds)
                atomic_json(root / 'CONFIRMATION.json', dict(trial=finalist, seeds=seeds, validation_accuracy=hits / count,
                                                            above_target=hits > round(count * parent.STUDY['minimum_mean_validation'])))
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
