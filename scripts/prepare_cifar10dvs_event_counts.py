"""Build count frames for the sealed training and validation recordings."""

import hashlib
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from tonic.io import read_aedat4

from datasets.cifar10dvs import read_manifest, sha256
from datasets.cifar10dvs_event_counts import CACHE, ENCODING, FRAMES, MANIFEST, open_counts
from extended_seed_study import atomic_json


def encode_counts(events, settings):
    side, steps, duration = (settings[k] for k in ('spatial_size', 'frames', 'duration_us'))
    width = 2 * side**2
    timestamps = events['t'].astype(np.int64)
    elapsed = timestamps - timestamps.min()
    keep = elapsed < duration
    step = elapsed[keep] * steps // duration
    x = events['x'][keep].astype(np.int64) * side // 128
    y = events['y'][keep].astype(np.int64) * side // 128
    polarity = events['p'][keep].astype(np.int64)
    index = step * width + (polarity * side + y) * side + x
    return np.bincount(index, minlength=steps * width).reshape(steps, width)


def build_frames(archive, work, output, manifest, packed, settings):
    groups = {}
    offset = 0
    for binary_index, sample in enumerate(manifest['samples']):
        if sample['split'] in ('train', 'validation'):
            group, name = sample['id'].split('/', 1)
            groups.setdefault(group, []).append((name, binary_index, offset))
            offset += 1
    shape = (offset, settings['frames'], 2 * settings['spatial_size'] ** 2)
    frames = np.lib.format.open_memmap(output, mode='w+', dtype=np.uint32, shape=shape)
    group_path, recording = work / 'class.zip', work / 'record.aedat4'
    done = 0
    with ZipFile(archive) as source:
        for group, samples in groups.items():
            with source.open(f'{group}.zip') as src, group_path.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            with ZipFile(group_path) as recordings:
                members = {PurePosixPath(name).name: name for name in recordings.namelist()
                           if name.lower().endswith('.aedat4')}
                for name, binary_index, offset in samples:
                    with recordings.open(members[name]) as src, recording.open('wb') as dst:
                        shutil.copyfileobj(src, dst)
                    counts = encode_counts(read_aedat4(str(recording)), settings)
                    if not np.array_equal(np.packbits(counts > 0, axis=-1), packed[binary_index]):
                        raise ValueError(f'Count frames disagree with the original occupancy: {group}/{name}')
                    if counts.max() > np.iinfo(frames.dtype).max:
                        raise ValueError(f'Event counts exceed the cache dtype: {group}/{name}')
                    frames[offset] = counts
            done += len(samples)
            print(f'Prepared {done}/{shape[0]} training and validation recordings.', flush=True)
    frames.flush()


def prepare_counts(root, settings, binary_manifest_sha):
    cache = root / CACHE
    if cache.exists():
        return open_counts(root, settings, binary_manifest_sha, verify_frames=True)[1]
    archive = root / 'CIFAR10DVS.zip'
    manifest, _, packed = read_manifest(root, settings, binary_manifest_sha)
    print('Verifying the raw archive and encoding training and validation counts.', flush=True)
    with archive.open('rb') as stream:
        source_digest = hashlib.file_digest(stream, 'md5').hexdigest()
    if source_digest != manifest['source_md5']:
        raise ValueError('The raw archive differs from the original CIFAR10-DVS archive.')
    with TemporaryDirectory(prefix='prepare-counts-', dir=root) as temporary:
        work = Path(temporary)
        staged = work / CACHE
        staged.mkdir()
        build_frames(archive, work, staged / FRAMES, manifest, packed, settings)
        digest = sha256(staged / FRAMES)
        atomic_json(staged / MANIFEST, dict(encoding=ENCODING, binary_manifest_sha256=binary_manifest_sha,
                                          source_md5=source_digest, frames_sha256=digest, settings=settings,
                                          samples=9000))
        staged.rename(cache)
    return open_counts(root, settings, binary_manifest_sha)[1]
