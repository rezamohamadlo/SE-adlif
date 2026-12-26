"""Prepare equal-event frames for the existing training and validation cohort."""

import argparse
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path
from scripts import prepare_cifar10dvs_event_counts as counts
from scripts.cifar10dvs_dth48 import data as source
from scripts.cifar10dvs_dth48.study import MANIFEST, engine

CACHE = 'dth48_equal_events8_v1'
SHAPE = (9000, 8, 4608)
SETTINGS = dict(source.SETTINGS, frames=8, duration_us=None)
OUTPUT = 'results/experiments/cifar10dvs_dth_arch_search_v1'


def encode(events, settings):
    # Timestamps are ordered by the archive decoder. Equal-count windows each
    # cover a contiguous portion of the complete recording.
    order = np.argsort(events['t'], kind='stable')
    side, steps = settings['spatial_size'], settings['frames']
    step = np.minimum(np.arange(len(order)) * steps // len(order), steps - 1)
    xy = np.column_stack((events['x'][order], events['y'][order])).astype(np.int64) * side // 128
    polarity = events['p'][order].astype(np.int64)
    index = ((2 * step + polarity) * side + xy[:, 1]) * side + xy[:, 0]
    return np.bincount(index, minlength=steps * 2 * side**2).reshape(steps, -1)


def metadata(manifest_sha, frames_sha):
    return dict(encoding='raw_counts_floor_xy_equal_events_v1', settings=SETTINGS,
                binary_manifest_sha256=manifest_sha, frames_sha256=frames_sha, samples=SHAPE[0])


@contextmanager
def cache_context():
    with patch.multiple(source, CACHE=CACHE, STEPS=8, SHAPE=SHAPE, SETTINGS=SETTINGS, metadata=metadata):
        yield


def read_original():
    root, settings = engine.pilot_settings()
    if settings != source.ORIGINAL:
        raise ValueError('Unexpected original dataset settings')
    return root, engine.read_manifest(root, settings, MANIFEST, verify_frames=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root, original = read_original()
    with cache_context(), patch.object(counts, 'encode_counts', encode):
        if args.check_only:
            source.prepare(root, *original, check_only=True)
            return
        output = local_path(OUTPUT)
        with study_lock(root), engine.attempt(output, phase='prepare_data', cache=CACHE):
            source.prepare(root, *original)
            _, digest = source.open_cache(root, MANIFEST)
            atomic_json(output / 'INPUT.json', dict(cache=CACHE, manifest_sha256=MANIFEST,
                                                    cache_sha256=digest))


if __name__ == '__main__':
    main()
