"""Training-only augmentation and schedules. Validation always uses ordinary hard labels."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from functional.temporal_consistency import temporal_js_loss
from models.pl_module import aggregate_temporal_outputs
from scripts.run_cifar10dvs_input_search import mixup_batch
from scripts.run_cifar10dvs_model_search import SearchModel, grid


def mask_3d(length, rng):
    """EventMix-style Gaussian mixture on time and space, shared by both polarities."""
    coords = np.ogrid[0:1:length * 1j, 0:1:32j, 0:1:32j]
    density = np.zeros((length, 32, 32))
    for weight in rng.dirichlet(np.ones(3)):
        centre = rng.uniform(0, 1, 3)
        scale = rng.uniform(.10, .40, 3)
        distance = sum(((axis - mu) / sigma) ** 2 for axis, mu, sigma in zip(coords, centre, scale))
        density += weight * np.exp(-.5 * distance) / scale.prod()
    k = int(rng.uniform() * density.size)
    return density < np.partition(density.ravel(), k)[k]


def event_mix(x, targets, rng):
    """Use retained fractions of each source's active binary bins as label weights."""
    other = torch.as_tensor(rng.permutation(len(x)), device=x.device)
    paired = x[other]
    mask = torch.as_tensor(mask_3d(x.shape[1], rng), device=x.device)
    mask = mask[:, None].expand(-1, 2, -1, -1).flatten(1)
    first = (x * mask).sum((1, 2)) / x.sum((1, 2)).clamp_min(1)
    second = (paired * ~mask).sum((1, 2)) / paired.sum((1, 2)).clamp_min(1)
    total = first + second
    weight = torch.where(total > 0, first / total.clamp_min(1e-12), 1.)
    mixed = torch.where(mask, x, paired)
    return torch.where((total > 0)[:, None, None], mixed, x), targets[other], weight


def augment(x, targets, cfg, epoch, batch):
    opt = cfg.adaptive
    rng = np.random.default_rng(np.random.SeedSequence([cfg.random_seed, epoch, batch, 71]))
    if opt.event_mix:
        if rng.random() < opt.event_mix:
            return event_mix(x, targets, rng)
        return x, targets, 1.
    if opt.scale:
        # One scale per recording across time and polarities. Zeros beyond the image.
        frames = x.reshape(len(x), -1, 32, 32)
        scale = x.new_tensor(rng.uniform(1 - opt.scale, 1 + opt.scale, len(x)))
        theta = torch.eye(2, 3, device=x.device)[None] / scale[:, None, None]
        positions = F.affine_grid(theta, frames.shape, align_corners=False)
        x = F.grid_sample(frames, positions, mode='nearest', align_corners=False).reshape_as(x)
    if opt.event_drop:
        generator = torch.Generator(device=x.device).manual_seed(int(rng.integers(2**62)))
        x = x * (torch.rand(x.shape, generator=generator, device=x.device) >= opt.event_drop)
    return mixup_batch(x, targets, cfg.cifar10dvs_mixup_alpha, cfg.random_seed, epoch, batch)


def lr_multiplier(epoch, warmup, horizon):
    if epoch < warmup:
        return (epoch + 1) / warmup
    phase = min(1., (epoch - warmup) / (horizon - warmup - 1))
    return .05 + .95 * .5 * (1 + math.cos(math.pi * phase))


class AdaptiveModel(SearchModel):
    def configure_optimizers(self):
        setup = super().configure_optimizers()
        cfg = self.hparams.cfg
        if cfg.adaptive.cosine:
            # The schedule is tied to the full 60 epochs even when pausing at 24 or 40.
            schedule = torch.optim.lr_scheduler.LambdaLR(
                setup['optimizer'], lambda epoch: lr_multiplier(epoch, cfg.adaptive.warmup, cfg.n_epochs))
            setup['lr_scheduler'] = {'scheduler': schedule, 'interval': 'epoch'}
        return setup

    def training_step(self, batch, batch_idx):
        cfg = self.hparams.cfg
        opt = cfg.adaptive
        if not (opt.smoothing or opt.event_mix or opt.scale or opt.event_drop):
            return super().training_step(batch, batch_idx)
        x, targets, blocks = batch
        if (targets.shape != (len(x), 2) or not torch.all(targets[:, 0] == -1)
                or not torch.all(targets[:, 1] >= 0) or not torch.all(blocks == 1)):
            raise ValueError('Expected one constant label and a full recording')
        mixed, other, weight = augment(x, targets, cfg, self.current_epoch, batch_idx)
        frames = self(mixed)
        logits = aggregate_temporal_outputs(frames, blocks, 2, self.output_func)[:, 1].float()
        y, z = targets[:, 1].long(), other[:, 1].long()
        a = F.cross_entropy(logits, y, reduction='none', label_smoothing=opt.smoothing)
        b = F.cross_entropy(logits, z, reduction='none', label_smoothing=opt.smoothing)
        loss = (weight * a + (1 - weight) * b).mean()
        pred = logits.argmax(-1)
        acc = (weight * (pred == y).float() + (1 - weight) * (pred == z).float()).mean()
        self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=len(x))
        self.log('train_acc', acc, on_step=True, on_epoch=True, batch_size=len(x))
        if cfg.model_variant == grid.TC:
            tc = cfg.temporal_consistency
            js = temporal_js_loss(frames, targets, blocks, tc.window, self.ignore_target_idx)
            self.log('train_temporal_js', js, on_epoch=True, batch_size=len(x))
            loss = loss + tc.weight * js
            self.log('train_total_loss', loss, on_epoch=True, batch_size=len(x))
        return loss
