"""Ordinary testing for the frozen comparison only. Search loaders remain validation-only."""

from datasets.cifar10dvs import CIFAR10DVSLDM
from datasets.cifar10dvs_spatial_shift import SpatialShiftCIFAR10DVS


class ComparisonCIFAR10DVS(SpatialShiftCIFAR10DVS):
    def setup(self, stage=None):
        if stage == 'test':
            return CIFAR10DVSLDM.setup(self, stage)
        return super().setup(stage)
