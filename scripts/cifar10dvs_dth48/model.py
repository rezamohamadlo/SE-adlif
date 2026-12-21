"""Isolated spiking vision encoder and two recurrent DTH layers."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from models.pl_module import MLPSNN
from .data import SIDE, STEPS


def spatial(x, rng, roll, flip):
    """Apply one flip and circular translation per recording across time and polarities."""
    shifts = rng.integers(-roll, roll + 1, (2, len(x), 1, 1))
    yy, xx = np.ogrid[:SIDE, :SIDE]
    xx = (xx - shifts[1]) % SIDE
    xx = np.where(rng.random((len(x), 1, 1)) < flip, SIDE - 1 - xx, xx)
    indices = ((yy - shifts[0]) % SIDE * SIDE + xx).reshape(len(x), 1, -1)
    flat = x.reshape(len(x), -1, SIDE**2)
    index = torch.as_tensor(indices, device=x.device, dtype=torch.long)
    return flat.gather(2, index.expand_as(flat)).reshape_as(x)


def event_mix(x, labels, rng):
    """Mask both polarities together. Weight labels by each source's retained fraction."""
    coords = np.ogrid[0:1:STEPS*1j, 0:1:SIDE*1j, 0:1:SIDE*1j]
    density = np.zeros((STEPS, SIDE, SIDE))
    for mass in rng.dirichlet(np.ones(3)):
        centre = rng.uniform(0, 1, 3)
        scale = rng.uniform(.10, .40, 3)
        dist = sum(((a - m) / s)**2 for a, m, s in zip(coords, centre, scale))
        density += mass * np.exp(-.5 * dist) / scale.prod()
    mask = torch.as_tensor(density < np.quantile(density, rng.random()), device=x.device)
    mask = mask[:, None].expand(-1, 2, -1, -1).flatten(1)
    order = torch.as_tensor(rng.permutation(len(x)), device=x.device)
    paired = x[order]
    first = (x * mask).sum((1, 2)) / x.sum((1, 2)).clamp_min(1)
    second = (paired * ~mask).sum((1, 2)) / paired.sum((1, 2)).clamp_min(1)
    total = first + second
    weight = torch.where(total > 0, first / total.clamp_min(1e-12), 1.)[:, None]
    mixed = torch.where(mask, x, paired)
    return torch.where((total > 0)[:, None, None], mixed, x), weight * labels + (1 - weight) * labels[order]


def objective(logits, labels, options):
    if not options.tet:
        return F.cross_entropy(logits.mean(1), labels)
    temporal = F.cross_entropy(logits.transpose(1, 2), labels.unsqueeze(-1).expand_as(logits.transpose(1, 2)))
    return (1 - options.mse_weight) * temporal + options.mse_weight * (logits - 1).square().mean()


class ConvLIF(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(outputs)

    def forward(self, x):
        currents = self.bn(self.conv(x)).unflatten(0, (-1, STEPS))
        membrane = 0.
        spikes = []
        for current in currents.unbind(1):
            membrane = .5 * membrane + current
            v = membrane.detach()
            # Hard threshold in forward, triangular surrogate in backward, detached reset.
            hard = (v >= 1).to(v.dtype)
            spikes.append(hard + (membrane - v) * (1 - (v - 1).abs()).clamp_min(0))
            membrane = membrane * (1 - hard)
        return torch.stack(spikes, 1).flatten(0, 1)


class DTH48(MLPSNN):
    def __init__(self, cfg):
        super().__init__(cfg)
        layers = []
        inputs = 2
        for width in cfg.dth48.channels:
            layers.extend([ConvLIF(inputs, width), ConvLIF(width, width), nn.AvgPool2d(2)])
            inputs = width
        self.encoder = nn.Sequential(*layers)
        self.norms = nn.ModuleList(nn.BatchNorm1d(cell.out_features) for cell in (self.l1, self.l2))
        for norm in self.norms:
            nn.init.constant_(norm.weight, cfg.dth48.current_gain)

    def recurrent_block(self, features, cell, norm):
        # Normalize the feedforward current before the shared DTH recurrence.
        current = F.linear(features, cell.weight, cell.bias)
        current = norm(current.flatten(0, 1)).reshape_as(current)
        state = cell.initial_state(len(features), features.device)
        rest = cell.u0 if cell.use_u_rest else torch.zeros_like(cell.u0)
        args = (cell.recurrent, cell.tau_u_trainer.get_decay(), cell.tau_w_trainer.get_decay(),
                cell.thr, cell.a, cell.b, rest)
        spikes = []
        for frame in current.unbind(1):
            state, z = cell.step(*args, state, frame)
            spikes.append(z)
        return F.dropout(torch.stack(spikes, 1), self.dropout, self.training)

    def forward(self, inputs):
        features = self.encoder(inputs.reshape(-1, 2, SIDE, SIDE)).reshape(len(inputs), STEPS, -1)
        features = self.recurrent_block(features, self.l1, self.norms[0])
        features = self.recurrent_block(features, self.l2, self.norms[1])
        # Linear per-frame logits, without the LI output time filter.
        return F.linear(features, self.out_layer.weight, self.out_layer.bias)

    def training_step(self, batch, batch_idx):
        x, targets, blocks = batch
        if (targets.shape != (len(x), 2) or not torch.all(targets[:, 0] == -1)
                or not torch.all(blocks == 1)):
            raise ValueError('Expected one constant label and a full recording')
        cfg = self.hparams.cfg
        opt = cfg.dth48
        rng = np.random.default_rng(np.random.SeedSequence([cfg.random_seed, self.current_epoch, batch_idx]))
        x = spatial(x, rng, opt.roll, opt.flip)
        labels = F.one_hot(targets[:, 1].long(), self.output_size).float()
        if rng.random() < opt.event_mix:
            x, labels = event_mix(x, labels, rng)
        logits = self(x).float()
        loss = objective(logits, labels, opt)
        predictions = logits.mean(1).argmax(-1, keepdim=True)
        accuracy = labels.gather(1, predictions).mean()
        self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=len(x))
        self.log('train_acc', accuracy, on_step=True, on_epoch=True, batch_size=len(x))
        return loss
