"""Add a training-only time translation to the frozen spatial augmentation."""

from random import Random

from torch.utils.data import Dataset

from datasets.cifar10dvs_spatial_shift import SpatialShiftCIFAR10DVS


class _TimeShiftedTrainingSplit(Dataset):
    def __init__(self, source, datamodule):
        self.source = source
        self.datamodule = datamodule

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        frames, label, blocks = self.source[index]
        data = self.datamodule
        epoch = data.trainer.current_epoch
        # A separate deterministic draw leaves spatial shifts and model RNG intact.
        seed = 2**64 + data.augmentation_seed * 2**32 + epoch * len(self) + index
        shift = Random(seed).randint(-data.max_temporal_shift, data.max_temporal_shift)
        if shift == 0:
            return frames, label, blocks
        shifted = frames.new_zeros(frames.shape)
        if shift > 0:
            shifted[shift:] = frames[:-shift]
        else:
            shifted[:shift] = frames[-shift:]
        return shifted, label, blocks


class TemporalShiftCIFAR10DVS(SpatialShiftCIFAR10DVS):
    def __init__(self, max_temporal_shift, **kwargs):
        super().__init__(**kwargs)
        if not 0 < max_temporal_shift < self.settings['frames']:
            raise ValueError('The temporal shift must be smaller than the fixed recording length.')
        self.max_temporal_shift = max_temporal_shift

    def setup(self, stage=None):
        super().setup(stage)
        if stage == 'fit':
            self.data['train'] = _TimeShiftedTrainingSplit(self.data['train'], self)
