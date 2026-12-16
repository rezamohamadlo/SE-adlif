"""Training-only translations for the sealed CIFAR10-DVS frames."""

from random import Random

import torch
from torch.utils.data import Dataset

from datasets.cifar10dvs import CIFAR10DVSLDM


class _ShiftedTrainingSplit(Dataset):
    def __init__(self, source, datamodule):
        self.source = source
        self.datamodule = datamodule

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        frames, label, blocks = self.source[index]
        data = self.datamodule
        # A stable draw for each recording and epoch, independent of sampler and dropout RNG.
        epoch = data.trainer.current_epoch
        sample_seed = data.augmentation_seed * 2**32 + epoch * len(self) + index
        rng = Random(sample_seed)
        dx = rng.randint(-data.max_shift, data.max_shift)
        dy = rng.randint(-data.max_shift, data.max_shift)
        side = data.settings['spatial_size']
        frames = frames.reshape(frames.shape[0], 2, side, side)
        shifted = torch.zeros_like(frames)
        src_x = slice(max(0, -dx), side - max(0, dx))
        src_y = slice(max(0, -dy), side - max(0, dy))
        dst_x = slice(max(0, dx), side - max(0, -dx))
        dst_y = slice(max(0, dy), side - max(0, -dy))
        shifted[..., dst_y, dst_x] = frames[..., src_y, src_x]
        return shifted.flatten(1), label, blocks


class SpatialShiftCIFAR10DVS(CIFAR10DVSLDM):
    def __init__(self, augmentation_seed, max_shift, **kwargs):
        super().__init__(**kwargs)
        if self.num_workers != 0 or not 0 < max_shift < self.settings['spatial_size']:
            raise ValueError('Spatial shifts require a valid shift range and the in-process data loader.')
        self.augmentation_seed = augmentation_seed
        self.max_shift = max_shift

    def setup(self, stage=None):
        if stage not in ('fit', 'validate'):
            raise ValueError('This augmentation study can only load training and validation splits.')
        super().setup(stage)
        if stage == 'fit':
            self.data['train'] = _ShiftedTrainingSplit(self.data['train'], self)
