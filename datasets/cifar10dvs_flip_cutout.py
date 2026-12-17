"""Recording-level horizontal flip and Cutout on the shifted training split."""

from random import Random

from torch.utils.data import Dataset

from datasets.cifar10dvs_spatial_shift import SpatialShiftCIFAR10DVS


class _FlipCutoutTrainingSplit(Dataset):
    def __init__(self, source, datamodule):
        self.source = source
        self.datamodule = datamodule

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        frames, label, blocks = self.source[index]
        data = self.datamodule
        epoch = data.trainer.current_epoch
        # Keep these draws independent of the existing spatial shifts and sampler.
        rng = Random(f'flip_cutout:{data.augmentation_seed}:{epoch}:{index}')
        side = data.settings['spatial_size']
        frames = frames.reshape(frames.shape[0], 2, side, side)
        if rng.random() < data.flip_probability:
            frames = frames.flip((-1,))
        if rng.random() < data.cutout_probability:
            size = data.cutout_size
            row = rng.randint(0, side - size)
            column = rng.randint(0, side - size)
            frames = frames.clone()
            frames[..., row:row + size, column:column + size] = 0
        return frames.flatten(1), label, blocks


class FlipCutoutCIFAR10DVS(SpatialShiftCIFAR10DVS):
    def __init__(self, flip_probability, cutout_probability, cutout_size, **kwargs):
        super().__init__(**kwargs)
        if not (0 <= flip_probability <= 1 and 0 <= cutout_probability <= 1):
            raise ValueError('Augmentation probabilities must be in [0, 1].')
        if type(cutout_size) is not int or not 0 < cutout_size < self.settings['spatial_size']:
            raise ValueError('Cutout must be smaller than the spatial dimensions.')
        self.flip_probability = flip_probability
        self.cutout_probability = cutout_probability
        self.cutout_size = cutout_size

    def setup(self, stage=None):
        super().setup(stage)
        if stage == 'fit':
            self.data['train'] = _FlipCutoutTrainingSplit(self.data['train'], self)
