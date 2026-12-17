"""Count-frame input for the unchanged two-pixel CIFAR10-DVS protocol."""

import json

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.cifar10dvs import read_manifest, sha256
from datasets.cifar10dvs_spatial_shift import SpatialShiftCIFAR10DVS, _ShiftedTrainingSplit


CACHE = 'event_counts_v1'
MANIFEST = 'COUNT_MANIFEST.json'
FRAMES = 'frames.npy'
ENCODING = 'log2_one_plus_event_count_v1'


def training_validation_samples(manifest):
    return [sample for sample in manifest['samples'] if sample['split'] in ('train', 'validation')]


def open_counts(root, settings, binary_manifest_sha256, expected_sha=None, *, verify_frames=False):
    cache = root / CACHE
    path = cache / MANIFEST
    record = json.loads(path.read_text(encoding='utf-8'))
    digest = sha256(path)
    if (record.get('encoding') != ENCODING or record.get('binary_manifest_sha256') != binary_manifest_sha256
            or record.get('samples') != 9000 or record.get('settings') != settings
            or (expected_sha is not None and digest != expected_sha)):
        raise ValueError(f'Count cache identity differs: {cache}')
    frames_path = cache / FRAMES
    frames = np.load(frames_path, mmap_mode='r', allow_pickle=False)
    shape = (9000, settings['frames'], 2 * settings['spatial_size'] ** 2)
    if frames.dtype != np.uint32 or frames.shape != shape:
        raise ValueError(f'Count cache shape or dtype differs: {frames_path}')
    if verify_frames and sha256(frames_path) != record['frames_sha256']:
        raise ValueError(f'Count cache checksum failed: {frames_path}')
    return frames, digest


class _CountSplit(Dataset):
    def __init__(self, frames, samples, split):
        self.frames = frames
        self.indices = [(index, row['label']) for index, row in enumerate(samples) if row['split'] == split]
        self.blocks = torch.ones(frames.shape[1], dtype=torch.long)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row, target = self.indices[index]
        frames = self.frames[row].astype(np.float32)
        frames += 1
        np.log2(frames, out=frames)
        return torch.from_numpy(frames), torch.tensor([target], dtype=torch.long), self.blocks


class EventCountSpatialShiftCIFAR10DVS(SpatialShiftCIFAR10DVS):
    def __init__(self, count_manifest_sha256, **kwargs):
        super().__init__(**kwargs)
        if not count_manifest_sha256:
            raise ValueError('Run the event-count launcher to verify the count cache.')
        self.count_manifest_sha256 = count_manifest_sha256

    def setup(self, stage=None):
        if stage not in ('fit', 'validate'):
            raise ValueError('The event-count study only loads training and validation.')
        manifest, _, _ = read_manifest(self.root, self.settings, self.manifest_sha256)
        samples = training_validation_samples(manifest)
        frames, _ = open_counts(self.root, self.settings, self.manifest_sha256, self.count_manifest_sha256)
        self.data['validation'] = _CountSplit(frames, samples, 'validation')
        if stage == 'fit':
            train = _CountSplit(frames, samples, 'train')
            self.data['train'] = _ShiftedTrainingSplit(train, self)
