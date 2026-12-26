"""Spiking VGG reference and matched recurrent DTH readout on the same features."""

import torch
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F

from models.ours.dth_adlif import DTHSEAdLIF
from scripts.cifar10dvs_dth48.model import DTH48


class ImpLif(nn.Module):
    def __init__(self, inputs, outputs, steps, initial, slope):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(outputs)
        self.time_gain = nn.Parameter(torch.ones(1, steps, 1, 1, 1))
        self.initial = nn.Parameter(torch.full((1, outputs, 1, 1), float(initial)))
        self.steps = steps
        self.slope = slope

    def forward(self, x):
        current = self.norm(self.conv(x)).unflatten(0, (-1, self.steps))
        currents = current * self.time_gain.to(current.dtype)
        membrane = self.initial.clamp(-0.2, 0.9).to(current.dtype)
        spikes = []
        for frame in currents.unbind(1):
            membrane = 0.25 * membrane + frame
            detached = membrane.detach()
            fired = (detached >= 1).to(current.dtype)
            derivative = self.slope * (1 - (detached - 1).abs() * self.slope).clamp_min(0)
            spikes.append(fired + (membrane - detached) * derivative)
            membrane = membrane * (1 - fired)
        return torch.stack(spikes, dim=1).flatten(0, 1).contiguous(memory_format=torch.channels_last)


class DTHReadout(nn.Module):
    def __init__(self, features, options, dropout):
        super().__init__()
        self.l1 = DTHSEAdLIF(OmegaConf.create(dict(options['l1'], input_size=features)))
        self.l2 = DTHSEAdLIF(OmegaConf.create(options['l2']))
        self.norm1 = nn.BatchNorm1d(self.l1.out_features)
        self.norm2 = nn.BatchNorm1d(self.l2.out_features)
        for norm in (self.norm1, self.norm2):
            nn.init.constant_(norm.weight, 5.)
        self.classify = nn.Linear(self.l2.out_features, 10)
        self.dropout = dropout

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = DTH48.recurrent_block(self, x.float(), self.l1, self.norm1)
            x = DTH48.recurrent_block(self, x, self.l2, self.norm2)
            return self.classify(x)

    def apply_parameter_constraints(self):
        self.l1.apply_parameter_constraints()
        self.l2.apply_parameter_constraints()


class SpikingVgg(nn.Module):
    def __init__(self, recipe, layer_options):
        super().__init__()
        encoder = []
        channels = 2
        self.steps = recipe['frames']
        self.encoding = recipe['encoding']
        for stage in recipe['stages']:
            for width in stage:
                encoder.append(ImpLif(channels, width, self.steps, recipe['initial'], recipe['slope']))
                channels = width
            encoder.append(nn.AvgPool2d(2))
        self.encoder = nn.Sequential(*encoder)
        side = 48 // 2**len(recipe['stages'])
        features = side * side * channels
        self.dropout = nn.Dropout(recipe['dropout'])
        self.reference = nn.Linear(features, 10) if recipe['head'] in ('linear', 'hybrid') else None
        self.dth = DTHReadout(features, layer_options, recipe['dropout']) if recipe['head'] != 'linear' else None

    def forward(self, x):
        if self.encoding == 'log':
            x = x.log1p()
        elif self.encoding == 'sqrt':
            x = x.sqrt()
        images = x.reshape(-1, 2, 48, 48).contiguous(memory_format=torch.channels_last)
        features = self.encoder(images).reshape(len(x), self.steps, -1)
        if self.dth is None:
            return self.reference(self.dropout(features))
        result = self.dth(features)
        if self.reference is not None:
            result = 0.75 * result + 0.25 * self.reference(self.dropout(features))
        return result

    def apply_parameter_constraints(self):
        if self.dth is not None:
            self.dth.apply_parameter_constraints()


def crop_flip(x, rng):
    shifts = rng.integers(-4, 5, size=(len(x), 2))
    theta = x.new_zeros((len(x), 2, 3))
    flip = 1 - 2 * (rng.random(len(x)) < 0.5)
    theta[:, 0, 0] = torch.as_tensor(flip, device=x.device, dtype=x.dtype)
    theta[:, 1, 1] = 1.
    theta[:, :, 2] = torch.as_tensor(shifts / 24., device=x.device, dtype=x.dtype)
    images = x.reshape(len(x), -1, 48, 48)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, mode='nearest', align_corners=False).reshape_as(x)
