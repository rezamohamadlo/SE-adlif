"""Recording-coherent, training-only affine augmentation of binary frames."""

import math
from random import Random

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.cifar10dvs import CIFAR10DVSLDM
from datasets.cifar10dvs_spatial_shift import SpatialShiftCIFAR10DVS, _ShiftedTrainingSplit


def affine_frames(frames, side, dx, dy, angle_degrees, scale):
    """Inverse nearest-neighbor sampling, with zero fill and shared geometry."""
    center = (side - 1) / 2
    y, x = np.indices((side, side), dtype=np.float64)
    x = x - center - dx
    y = y - center - dy
    angle = math.radians(angle_degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    source_x = np.rint((cosine * x + sine * y) / scale + center).astype(np.intp)
    source_y = np.rint((-sine * x + cosine * y) / scale + center).astype(np.intp)
    valid = (source_x >= 0) & (source_x < side) & (source_y >= 0) & (source_y < side)
    indices = np.clip(source_y, 0, side - 1) * side + np.clip(source_x, 0, side - 1)
    source = frames.numpy().reshape(-1, 2, side * side)
    transformed = source[..., indices.ravel()]
    transformed[..., ~valid.ravel()] = 0
    return torch.from_numpy(np.ascontiguousarray(transformed.reshape(frames.shape)))


class _AffineTrainingSplit(Dataset):
    def __init__(self, source, datamodule):
        self.source = source
        self.datamodule = datamodule

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        frames, label, blocks = self.source[index]
        data = self.datamodule
        sample_seed = data.augmentation_seed * 2**32 + data.trainer.current_epoch * len(self) + index
        rng = Random(sample_seed)
        dx = rng.randint(-data.max_shift, data.max_shift)
        dy = rng.randint(-data.max_shift, data.max_shift)
        angle = rng.uniform(-data.rotation_degrees, data.rotation_degrees)
        scale = rng.uniform(1 - data.scale_fraction, 1 + data.scale_fraction)
        return affine_frames(frames, data.settings['spatial_size'], dx, dy, angle, scale), label, blocks


class AffineCIFAR10DVS(SpatialShiftCIFAR10DVS):
    def __init__(self, rotation_degrees, scale_fraction, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= rotation_degrees <= 45 or not 0 <= scale_fraction < 1:
            raise ValueError('Invalid affine augmentation range.')
        self.rotation_degrees = rotation_degrees
        self.scale_fraction = scale_fraction

    def setup(self, stage=None):
        if stage not in ('fit', 'validate'):
            raise ValueError('This search can only access training and validation.')
        CIFAR10DVSLDM.setup(self, stage)
        if stage == 'fit':
            self.data['train'] = _AffineTrainingSplit(self.data['train'], self)


def causal_occupancy_surface(frames, decay):
    """Keep the most recent occupied-bin signal, decaying once per empty bin."""
    surface = frames.numpy().copy()
    for step in range(1, len(surface)):
        np.maximum(surface[step], decay * surface[step - 1], out=surface[step])
    return torch.from_numpy(surface)


class _SurfaceSplit(Dataset):
    def __init__(self, source, decay):
        self.source = source
        self.decay = decay

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        frames, label, blocks = self.source[index]
        return causal_occupancy_surface(frames, self.decay), label, blocks


class TemporalSurfaceCIFAR10DVS(SpatialShiftCIFAR10DVS):
    def __init__(self, surface_decay, **kwargs):
        super().__init__(**kwargs)
        if not 0 < surface_decay < 1:
            raise ValueError('Surface decay must be between zero and one.')
        self.surface_decay = surface_decay

    def setup(self, stage=None):
        if stage not in ('fit', 'validate'):
            raise ValueError('This search can only access training and validation.')
        CIFAR10DVSLDM.setup(self, stage)
        self.data['validation'] = _SurfaceSplit(self.data['validation'], self.surface_decay)
        if stage == 'fit':
            train = _SurfaceSplit(self.data['train'], self.surface_decay)
            self.data['train'] = _ShiftedTrainingSplit(train, self)


def temporal_rate_frames(frames, scale):
    """Forward-map occupied bins in time, combining collisions by binary OR."""
    center = (len(frames) - 1) / 2
    destination = np.rint((np.arange(len(frames)) - center) * scale + center).astype(np.intp)
    valid = (destination >= 0) & (destination < len(frames))
    source = frames.numpy()
    warped = np.zeros_like(source)
    for source_index in np.flatnonzero(valid):
        target = warped[destination[source_index]]
        np.maximum(target, source[source_index], out=target)
    return torch.from_numpy(warped)


class _TemporalRateSplit(Dataset):
    def __init__(self, source, datamodule):
        self.source = source
        self.datamodule = datamodule

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        frames, label, blocks = self.source[index]
        data = self.datamodule
        sample_seed = data.augmentation_seed * 2**32 + data.trainer.current_epoch * len(self) + index
        rng = Random(sample_seed)
        rng.randint(-data.max_shift, data.max_shift)
        rng.randint(-data.max_shift, data.max_shift)
        scale = rng.uniform(1 - data.temporal_scale_fraction, 1 + data.temporal_scale_fraction)
        return temporal_rate_frames(frames, scale), label, blocks


class TemporalRateCIFAR10DVS(SpatialShiftCIFAR10DVS):
    def __init__(self, temporal_scale_fraction, **kwargs):
        super().__init__(**kwargs)
        if not 0 < temporal_scale_fraction < 1:
            raise ValueError('Invalid temporal scaling range.')
        self.temporal_scale_fraction = temporal_scale_fraction

    def setup(self, stage=None):
        super().setup(stage)
        if stage == 'fit':
            self.data['train'] = _TemporalRateSplit(self.data['train'], self)
