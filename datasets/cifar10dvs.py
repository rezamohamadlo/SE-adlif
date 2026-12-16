"""Load the sealed CIFAR10-DVS pilot split and cached binary event frames."""

from collections import Counter
import hashlib
import json

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from datasets.utils.pad_tensors import PadTensors
from project_paths import local_path


ENCODING = 'polarity_y_x_binary_time_v1'
SPLIT_COUNTS = {'train': 720, 'validation': 180, 'test': 100}
MANIFEST = 'PILOT_DATA_MANIFEST.json'
PACKED_FRAMES = 'pilot_frames_packed.npy'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_manifest(root, settings, expected_sha=None, *, verify_frames=False):
    path = root / MANIFEST
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f'CIFAR10-DVS manifest changed: {path}')
    manifest = json.loads(payload)
    if manifest.get('schema') != 1 or manifest.get('settings') != settings:
        raise ValueError(f'CIFAR10-DVS cache settings differ from this pilot: {path}')
    samples = manifest['samples']
    counts = Counter((row['label'], row['split']) for row in samples)
    expected = {(label, split): count for label in range(10) for split, count in SPLIT_COUNTS.items()}
    if counts != expected or len({row['id'] for row in samples}) != len(samples):
        raise ValueError(f'CIFAR10-DVS manifest has invalid split membership: {path}')
    packed_path = root / PACKED_FRAMES
    packed = np.load(packed_path, mmap_mode='r', allow_pickle=False)
    packed_width = (2 * settings['spatial_size'] ** 2 + 7) // 8
    if packed.shape != (len(samples), settings['frames'], packed_width) or packed.dtype != np.uint8:
        raise ValueError(f'CIFAR10-DVS cache has incompatible shape or dtype: {packed_path}')
    if verify_frames and sha256(packed_path) != manifest['frames_sha256']:
        raise ValueError(f'CIFAR10-DVS cache checksum failed: {packed_path}')
    return manifest, digest, packed


class _Split(Dataset):
    def __init__(self, packed, samples, split, settings):
        self.packed = packed
        self.indices = [(index, row['label']) for index, row in enumerate(samples) if row['split'] == split]
        self.features = 2 * settings['spatial_size'] ** 2
        self.blocks = torch.ones(settings['frames'], dtype=torch.long)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row, target = self.indices[index]
        frames = np.unpackbits(self.packed[row], axis=-1, count=self.features)
        return torch.from_numpy(frames.astype(np.float32)), torch.tensor([target], dtype=torch.long), self.blocks


class CIFAR10DVSLDM(pl.LightningDataModule):
    def __init__(self, data_path, num_classes, batch_size, num_workers, split_seed,
                 spatial_size, frames, duration_us, manifest_sha256):
        super().__init__()
        if num_classes != 10 or not manifest_sha256:
            raise ValueError('CIFAR10-DVS requires a sealed data manifest from the pilot launcher')
        self.root = local_path(data_path, must_exist=True)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.manifest_sha256 = manifest_sha256
        self.settings = dict(encoding=ENCODING, split_seed=split_seed, spatial_size=spatial_size,
                             frames=frames, duration_us=duration_us)
        self.data = {}
        self.collate = PadTensors(require_padding=False)

    def setup(self, stage=None):
        manifest, _, packed = read_manifest(self.root, self.settings, self.manifest_sha256)
        stages = {None: tuple(SPLIT_COUNTS), 'fit': ('train', 'validation'),
                  'validate': ('validation',), 'test': ('test',)}
        for split in stages[stage]:
            self.data[split] = _Split(packed, manifest['samples'], split, self.settings)

    def _loader(self, split):
        return DataLoader(self.data[split], batch_size=self.batch_size, shuffle=split == 'train',
                          num_workers=self.num_workers, collate_fn=self.collate, pin_memory=True,
                          persistent_workers=self.num_workers > 0)

    def train_dataloader(self):
        return self._loader('train')

    def val_dataloader(self):
        return self._loader('validation')

    def test_dataloader(self):
        return self._loader('test')
