"""Rebin raw training and validation events while retaining the sealed split."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from datasets.cifar10dvs import CIFAR10DVSLDM, ENCODING, read_manifest, sha256
from datasets.cifar10dvs_event_counts import training_validation_samples
from extended_seed_study import atomic_json

CACHE = 'dth48_v1'
SIDE, STEPS = 48, 10
WIDTH = 2 * SIDE**2
SHAPE = (9000, STEPS, WIDTH)
SETTINGS = dict(spatial_size=SIDE, frames=STEPS, duration_us=1300000, split_seed=42)
ORIGINAL = dict(SETTINGS, spatial_size=32, frames=48, encoding=ENCODING)


def metadata(manifest_sha, frames_sha):
    return dict(encoding='raw_counts_floor_xy_fixed_duration_v1', settings=SETTINGS,
                binary_manifest_sha256=manifest_sha, frames_sha256=frames_sha, samples=SHAPE[0])


def open_cache(root, manifest_sha, expected=None):
    folder = root / CACHE
    index = folder / 'MANIFEST.json'
    if not index.is_file():
        if folder.exists():
            raise ValueError(f'Incomplete {CACHE} folder. Check the original transfer before retrying.')
        if (root / 'CIFAR10DVS.zip').is_file():
            raise ValueError(f'Missing {CACHE}. The original archive is here. Prepare it once with\n'
                             r'.\.venv\Scripts\python.exe -m scripts.cifar10dvs_dth48.run --prepare-data')
        raise ValueError(f'Copy the prepared {CACHE} folder into data/CIFAR10DVS/ from the archive PC.')
    digest = sha256(index)
    path = folder / 'frames.npy'
    if ((expected is not None and digest != expected)
            or json.loads(index.read_bytes()) != metadata(manifest_sha, sha256(path))):
        raise ValueError('Changed count cache or source manifest')
    frames = np.load(path, mmap_mode='r', allow_pickle=False)
    if frames.dtype != np.uint32 or frames.shape != SHAPE:
        raise ValueError('Expected uint32 training and validation counts at 48x48')
    return frames, digest


def check_archive(root, manifest):
    """Verify decoder, archive and class names without decoding recordings or writing files."""
    archive = root / 'CIFAR10DVS.zip'
    if not archive.is_file():
        raise ValueError('Missing CIFAR10DVS.zip. See docs/experiments/cifar10dvs-dth48-v1.md')
    from importlib.metadata import version
    try:
        from aedat import Decoder
    except ImportError as exc:
        raise ValueError('Install aedat==2.2.0 in the project environment before preparation') from exc
    if not callable(Decoder) or version('aedat') != '2.2.0':
        raise ValueError('Use aedat==2.2.0 for the archive decoder')
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != manifest['source_md5']:
            raise ValueError('Raw archive differs from the original pilot')
    groups = {s['id'].split('/', 1)[0] + '.zip' for s in training_validation_samples(manifest)}
    with ZipFile(archive) as source:
        if len(groups) != 10 or not groups.issubset(source.namelist()):
            raise ValueError('Missing CIFAR10-DVS class archives')
    return archive


def prepare(root, manifest, digest, packed, *, check_only=False):
    if (root / CACHE).exists():
        print('Verified count cache', open_cache(root, digest)[1])
        return
    archive = check_archive(root, manifest)
    if check_only:
        print('Verified original archive and aedat 2.2.0. Run --prepare-data to build the count cache.')
        return
    from tonic.io import read_aedat4
    from scripts.prepare_cifar10dvs import encode_record
    from scripts.prepare_cifar10dvs_event_counts import encode_counts

    groups = {}
    offset = 0
    for i, sample in enumerate(manifest['samples']):
        if sample['split'] in ('train', 'validation'):
            group, name = sample['id'].split('/', 1)
            groups.setdefault(group, []).append((name, i, offset))
            offset += 1
    if offset != SHAPE[0]:
        raise ValueError('Unexpected cohort')
    with TemporaryDirectory(dir=root, prefix='prepare48-') as tmp, ZipFile(archive) as source:
        work = Path(tmp)
        stage = work / CACHE
        stage.mkdir()
        path = stage / 'frames.npy'
        frames = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint32, shape=SHAPE)
        group_zip, record = work / 'class.zip', work / 'record.aedat4'
        try:
            for group, rows in groups.items():
                with source.open(group + '.zip') as src, group_zip.open('wb') as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
                with ZipFile(group_zip) as recordings:
                    names = {PurePosixPath(n).name: n for n in recordings.namelist()}
                    for name, i, row in rows:
                        with recordings.open(names[name]) as src, record.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
                        events = read_aedat4(str(record))
                        if not np.array_equal(encode_record(events, ORIGINAL), packed[i]):
                            raise ValueError(f'Original recording mismatch in {group}/{name}')
                        counts = encode_counts(events, SETTINGS)
                        if counts.max() > np.iinfo(frames.dtype).max:
                            raise ValueError('Counts exceed uint32')
                        frames[row] = counts
                print(f'Prepared {group} ({len(rows)} recordings)', flush=True)
            frames.flush()
        finally:
            del frames
        atomic_json(stage / 'MANIFEST.json', metadata(digest, sha256(path)))
        stage.rename(root / CACHE)
    print('Verified count cache', open_cache(root, digest)[1])


class CountSplit(torch.utils.data.Dataset):
    def __init__(self, frames, samples, split):
        if split not in ('train', 'validation'):
            raise ValueError('Pilot split must be training or validation')
        self.frames = frames
        self.rows = [(i, s['label']) for i, s in enumerate(samples) if s['split'] == split]
        self.blocks = torch.ones(STEPS, dtype=torch.long)

    @property
    def source(self):
        # The clean training evaluator expects the original split. Augmentation lives in training_step.
        return self

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        i, label = self.rows[index]
        return torch.from_numpy(self.frames[i].astype(np.float32)), torch.tensor([label], dtype=torch.long), self.blocks


class Count48Data(CIFAR10DVSLDM):
    def __init__(self, cache_sha256, **kwargs):
        super().__init__(**kwargs)
        if not cache_sha256 or any(self.settings[k] != v for k, v in SETTINGS.items()):
            raise ValueError('Invalid count input settings')
        self.cache_sha256 = cache_sha256
        self.settings['encoding'] = 'raw_counts_floor_xy_fixed_duration_v1'

    def setup(self, stage=None):
        if stage not in ('fit', 'validate'):
            raise ValueError('Validation pilot only')
        manifest, _, _ = read_manifest(self.root, ORIGINAL, self.manifest_sha256)
        samples = training_validation_samples(manifest)
        frames, _ = open_cache(self.root, self.manifest_sha256, self.cache_sha256)
        for split in (('train', 'validation') if stage == 'fit' else ('validation',)):
            self.data[split] = CountSplit(frames, samples, split)
