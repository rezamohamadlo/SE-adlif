"""Only the new study uses these training and inference variants."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from functional.temporal_consistency import temporal_js_loss
from scripts.cifar10dvs_adaptive.model import AdaptiveModel


def transform(x, cfg, epoch, batch):
    """Use one transform per recording across time and polarities, before EventMix."""
    opt = cfg.adaptive
    if not (opt.angle or opt.zoom or opt.flip):
        return x
    rng = np.random.default_rng(np.random.SeedSequence([cfg.random_seed, epoch, batch, 89]))
    n = len(x)
    radians = np.deg2rad(rng.uniform(-opt.angle, opt.angle, n))
    scale = rng.uniform(1 - opt.zoom, 1 + opt.zoom, n)
    sign = np.where(rng.random(n) < .5, -1., 1.) if opt.flip else 1.
    c, s = np.cos(radians) / scale, np.sin(radians) / scale
    matrix = np.zeros((n, 2, 3))
    matrix[:, 0, 0], matrix[:, 0, 1] = c * sign, -s
    matrix[:, 1, 0], matrix[:, 1, 1] = s * sign, c
    images = x.reshape(n, -1, 32, 32)
    grid = F.affine_grid(x.new_tensor(matrix), images.shape, align_corners=False)
    return F.grid_sample(images, grid, mode='nearest', align_corners=False).reshape_as(x)


class ResidualBlock(nn.Module):
    """Keep 32 feature channels and initialize the residual branch at zero."""

    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32))
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, x):
        return F.relu(x + self.branch(x))


class EventMixModel(AdaptiveModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        opt = cfg.adaptive
        if opt.blocks:
            # The inherited dropout implementation expects exactly five stem modules.
            with torch.random.fork_rng(devices=[]):
                stack = nn.Sequential(*(ResidualBlock() for _ in range(opt.blocks)))
                pool = self.spatial_stem[4]
                self.spatial_stem[4] = nn.Sequential(stack, pool) if opt.before_pool else nn.Sequential(pool, stack)
        self.ema_names = []
        if opt.ema:
            for name, param in self.named_parameters():
                if param.requires_grad:
                    key = f'ema_{len(self.ema_names)}'
                    self.ema_names.append((name, key))
                    self.register_buffer(key, param.detach().clone())
            self.register_buffer('ema_updates', torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch, batch_idx):
        super().on_train_batch_end(outputs, batch, batch_idx)
        # One optimizer update per batch. Persistent buffers survive full resume.
        if self.ema_names:
            params = dict(self.named_parameters())
            for name, key in self.ema_names:
                getattr(self, key).lerp_(params[name], 1 - self.hparams.cfg.adaptive.ema)
            self.ema_updates.add_(1)

    def forward(self, inputs, *, averaged=False):
        if not self.training and self.ema_names and not averaged:
            # Validation and clean training both use the same checkpointed shadow.
            # Keep live parameters intact for the optimizer and last.ckpt.
            shadow = {name: getattr(self, key) for name, key in self.ema_names}
            return torch.func.functional_call(self, shadow, (inputs,), {'averaged': True})
        return super().forward(inputs)

    def training_step(self, batch, batch_idx):
        x, targets, blocks = batch
        cfg = self.hparams.cfg
        batch = transform(x, cfg, self.current_epoch, batch_idx), targets, blocks
        if not cfg.adaptive.extra_js:
            return super().training_step(batch, batch_idx)
        # Reuse the one stochastic forward. MT-TC already includes its native 0.1 term.
        frames = []
        with self.register_forward_hook(lambda module, args, value: frames.append(value)):
            base = super().training_step(batch, batch_idx)
        output, = frames
        js = temporal_js_loss(output, targets, blocks, 5, self.ignore_target_idx)
        total = base + cfg.adaptive.extra_js * js
        self.log('train_extra_js', js, on_epoch=True, batch_size=len(x))
        self.log('train_eventmix_total', total, on_epoch=True, batch_size=len(x))
        return total
