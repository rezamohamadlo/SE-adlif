"""Encode the pinned CIFAR10-DVS archive for the user-launched pilot."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from tonic.datasets import CIFAR10DVS
from tonic.io import read_aedat4

from datasets.cifar10dvs import MANIFEST, PACKED_FRAMES, SPLIT_COUNTS, read_manifest, sha256
from extended_seed_study import study_lock


ARCHIVE_URL = 'https://api.figshare.com/v2/file/download/38023437'


def encode_record(events, settings):
    width = settings['spatial_size']
    frames = settings['frames']
    duration = settings['duration_us']
    if not len(events):
        raise ValueError('CIFAR10-DVS recording has no events')
    t = events['t'].astype(np.int64)
    x, y = events['x'].astype(np.int64), events['y'].astype(np.int64)
    polarity = events['p'].astype(np.int64)
    if (np.any((x < 0) | (x >= 128)) or np.any((y < 0) | (y >= 128))
            or np.any((polarity < 0) | (polarity > 1))):
        raise ValueError('CIFAR10-DVS recording has invalid coordinates or polarity')
    elapsed = t - t.min()
    keep = elapsed < duration
    step = elapsed[keep] * frames // duration
    column = x[keep] * width // 128
    row = y[keep] * width // 128
    channel = (polarity[keep] * width + row) * width + column
    result = np.zeros((frames, 2 * width ** 2), dtype=np.uint8)
    result[step, channel] = 1
    return np.packbits(result, axis=-1)


def build_cache(archive_path, work, settings):
    record_count = sum(SPLIT_COUNTS.values())
    feature_count = 2 * settings['spatial_size'] ** 2
    shape = (len(CIFAR10DVS.classes) * record_count, settings['frames'], (feature_count + 7) // 8)
    packed = np.lib.format.open_memmap(work / PACKED_FRAMES, mode='w+', dtype=np.uint8, shape=shape)
    rng = np.random.default_rng(settings['split_seed'])
    split_names = np.repeat(tuple(SPLIT_COUNTS), tuple(SPLIT_COUNTS.values()))
    samples = []
    class_path, recording = work / 'class.zip', work / 'record.aedat4'
    with ZipFile(archive_path) as archive:
        for name, label in sorted(CIFAR10DVS.classes.items(), key=lambda item: item[1]):
            with archive.open(f'{name}.zip') as src, class_path.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            with ZipFile(class_path) as group:
                members = sorted(n for n in group.namelist() if n.lower().endswith('.aedat4'))
                ids = [f'{name}/{PurePosixPath(member).name}' for member in members]
                if len(members) != record_count or len(set(ids)) != record_count:
                    raise ValueError(f'Expected {record_count} unique recordings in {name}.zip')
                class_splits = rng.permutation(split_names)
                for member, sample_id, split in zip(members, ids, class_splits, strict=True):
                    with group.open(member) as src, recording.open('wb') as dst:
                        shutil.copyfileobj(src, dst)
                    try:
                        packed[len(samples)] = encode_record(read_aedat4(str(recording)), settings)
                    except (ValueError, RuntimeError) as error:
                        raise ValueError(f'Cannot encode {sample_id}: {error}') from error
                    samples.append({'id': sample_id, 'label': label, 'split': str(split)})
            print(f'Prepared {len(samples)}/{shape[0]} recordings ({name})', flush=True)
    packed.flush()
    return samples


def prepare_data(root, settings):
    archive_path = root / CIFAR10DVS.filename
    if not archive_path.is_file():
        raise FileNotFoundError(f'Place the {CIFAR10DVS.filename} archive in data/CIFAR10DVS first')
    with study_lock(root):
        if (root / MANIFEST).is_file():
            read_manifest(root, settings, verify_frames=True)
            print('Existing CIFAR10-DVS pilot cache verified.', flush=True)
            return
        print('Checking source archive and preparing CIFAR10-DVS frames.', flush=True)
        with archive_path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'md5').hexdigest()
        if digest != CIFAR10DVS.file_md5:
            raise ValueError(f'Unexpected checksum for {CIFAR10DVS.filename}')
        with TemporaryDirectory(prefix='prepare-', dir=root) as directory:
            work = Path(directory)
            samples = build_cache(archive_path, work, settings)
            manifest = dict(schema=1, source_url=ARCHIVE_URL, source_md5=digest, settings=settings,
                            packages={name: version(name) for name in ('tonic', 'aedat', 'numpy')},
                            frames_sha256=sha256(work / PACKED_FRAMES), samples=samples)
            (work / MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            (work / PACKED_FRAMES).replace(root / PACKED_FRAMES)
            (work / MANIFEST).replace(root / MANIFEST)
    print('CIFAR10-DVS data ready: 7,200 training, 1,800 validation, 1,000 test recordings.', flush=True)
