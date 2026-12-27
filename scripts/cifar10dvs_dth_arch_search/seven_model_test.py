"""Evaluate the sealed CIFAR10-DVS cohort after all 35 checkpoints are fixed."""

from collections import defaultdict
from math import isfinite
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import data as counts
from . import seven_model_full as full

ENGINE = full.ENGINE
TEST_CACHE = 'dth48_equal_events8_test_v1'
SHAPE = (1000, 8, 4608)


def test_cache(side=48):
    if side not in (48, 96, 128):
        raise ValueError(f'Unsupported held-out event-map resolution: {side}')
    archive_root, (manifest, digest, packed) = full.PILOT.read_original()
    selected = [(index, row) for index, row in enumerate(manifest['samples']) if row['split'] == 'test']
    if len(selected) != SHAPE[0]:
        raise ValueError('Unexpected held-out CIFAR10-DVS membership')
    root = archive_root / (TEST_CACHE if side == 48 else f'dth{side}_equal_events8_test_v1')
    settings = dict(counts.SETTINGS, spatial_size=side)
    shape = (SHAPE[0], SHAPE[1], 2 * side**2)
    identity = dict(split='test', count=len(selected), settings=settings, manifest_sha256=digest,
                    ordered_ids_sha256=ENGINE.digest([row['id'] for _, row in selected]))
    if not root.exists():
        prepare_cache(archive_root, root, selected, packed, manifest, identity, shape)
    index = root / 'MANIFEST.json'
    path = root / 'frames.npy'
    if ENGINE.read_json(index) != dict(identity, frames_sha256=ENGINE.sha256(path)):
        raise ValueError('Held-out cache checksum or identity differs')
    frames = np.load(path, mmap_mode='r', allow_pickle=False)
    if frames.shape != shape or frames.dtype != np.uint32 or frames.max() > np.iinfo(np.int32).max:
        raise ValueError('Invalid held-out count frames')
    dataset = TensorDataset(torch.from_numpy(frames.astype(np.int32)), torch.tensor([row['label'] for _, row in selected]))
    return dataset, ENGINE.sha256(index)


def prepare_cache(archive_root, root, selected, packed, manifest, identity, shape):
    from tonic.io import read_aedat4
    from scripts.prepare_cifar10dvs import encode_record

    archive = counts.source.check_archive(archive_root, manifest)
    groups = defaultdict(list)
    for offset, (index, row) in enumerate(selected):
        group, name = row['id'].split('/', 1)
        groups[group].append((name, index, offset))
    with TemporaryDirectory(dir=archive_root, prefix='convnext-heldout-') as tmp, ZipFile(archive) as outer:
        workspace = Path(tmp)
        stage = workspace / 'counts'
        stage.mkdir()
        path = stage / 'frames.npy'
        frames = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint32, shape=shape)
        class_file = workspace / 'class.zip'
        recording = workspace / 'record.aedat4'
        try:
            for group, rows in groups.items():
                with outer.open(group + '.zip') as src, class_file.open('wb') as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
                with ZipFile(class_file) as inner:
                    names = {PurePosixPath(name).name: name for name in inner.namelist()}
                    for name, index, offset in rows:
                        with inner.open(names[name]) as src, recording.open('wb') as dst:
                            shutil.copyfileobj(src, dst, length=1024**2)
                        events = read_aedat4(str(recording))
                        if not np.array_equal(encode_record(events, counts.source.ORIGINAL), packed[index]):
                            raise ValueError(f'Raw held-out record does not match the sealed pilot: {group}/{name}')
                        encoded = counts.encode(events, identity['settings'])
                        if encoded.max() > np.iinfo(frames.dtype).max:
                            raise ValueError('Held-out event counts exceed uint32')
                        frames[offset] = encoded
                print(f'Prepared {group} ({len(rows)} held-out recordings)', flush=True)
            frames.flush()
        finally:
            del frames
        atomic_json(stage / 'MANIFEST.json', dict(identity, frames_sha256=ENGINE.sha256(path)))
        stage.rename(root)


def protocol(root):
    path = root / 'TEST_PROTOCOL.json'
    source = local_path('scripts/cifar10dvs_dth_arch_search/seven_model_test.py')
    source_hash = ENGINE.digest([full.VERSION, full.PILOT.source_hash(), source.read_text(encoding='utf-8')])
    if path.exists():
        registered = ENGINE.read_json(path)
        if (registered['study'] != full.VERSION or registered['test_split_sha256'] != full.PILOT.MANIFEST
                or registered['source_sha256'] != source_hash or registered['test_count'] != SHAPE[0]
                or len(registered['training_results']) != 35 or registered['tta']):
            raise ValueError('Unexpected held-out test protocol')
        return registered, source_hash
    return None, source_hash


def test_folder(root, row):
    return root / row['model'] / 'CIFAR10DVS' / f'seed_{row["seed"]}'


def read_result(root, row, registered):
    path = test_folder(root, row) / 'TEST_RESULTS.json'
    if not path.exists():
        return None
    result = ENGINE.read_json(path)
    if (registered is None or 'result_sha256' not in row or not result['test_evaluated']
            or result['model'] != row['model'] or result['seed'] != row['seed'] or result['tta']
            or result['checkpoint_sha256'] != row['checkpoint_sha256']
            or result['training_result_sha256'] != row['result_sha256']
            or result['protocol_sha256'] != ENGINE.sha256(root / 'TEST_PROTOCOL.json')
            or result['count'] != SHAPE[0] or not 0 <= result['correct'] <= result['count']
            or result['test_accuracy'] != result['correct'] / result['count']
            or not isfinite(result['test_ce'])):
        raise ValueError(f'Unexpected test result at {portable_path(path)}')
    return result


def attach_results(root, rows):
    registered, _ = protocol(root)
    for row in rows:
        result = read_result(root, row, registered)
        if result is not None:
            row.update(test=result['test_accuracy'], test_ce=result['test_ce'])


def evaluate_checkpoint(net, state, dataset, recipe):
    net.load_state_dict(state)
    net.cuda()
    for layer in net.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.to(memory_format=torch.channels_last)
    loader = DataLoader(dataset, batch_size=recipe['batch_size'], pin_memory=True)
    with patch.object(full.PILOT, 'check_time', lambda: None):
        return full.PILOT.run_epoch(net, loader, recipe)


def evaluate(root, rows, study):
    if len(rows) != 35 or any('result_sha256' not in row for row in rows):
        raise ValueError('Verify all 35 completed training receipts and checkpoints before accessing the held-out cohort')
    if not torch.cuda.is_available():
        raise ValueError('The checkpoint evaluation requires CUDA')
    registered, source = protocol(root)
    fixed_runs = [row['result_sha256'] for row in rows]
    if registered is not None and fixed_runs != registered['training_results']:
        raise ValueError('Training receipts differ from the frozen test cohort')
    recipes, layers, _, _ = study
    torch.set_float32_matmul_precision('high')
    archive_root, _ = full.PILOT.read_original()
    with study_lock(archive_root), patch.multiple(ENGINE, VERSION=full.VERSION, source_hash=lambda: source), \
         ENGINE.attempt(root, phase='heldout_test_queue'):
        dataset, cache = test_cache()
        registered = dict(study=full.VERSION, source_sha256=source, test_split_sha256=full.PILOT.MANIFEST,
                          test_cache_sha256=cache, test_count=len(dataset), tta=False, training_results=fixed_runs)
        protocol_path = root / 'TEST_PROTOCOL.json'
        ENGINE.freeze(protocol_path, registered)
        checksum = ENGINE.sha256(protocol_path)
        for row in rows:
            if read_result(root, row, registered):
                continue
            model, seed = row['model'], row['seed']
            output = test_folder(root, row)
            checkpoint = local_path(row['checkpoint'], must_exist=True)
            receipt = ENGINE.read_json(local_path(row['result']))
            if ENGINE.sha256(checkpoint) != row['checkpoint_sha256']:
                raise ValueError(f'Checkpoint changed for {model} seed {seed}')
            saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
            if saved['config'] != receipt['config'] or saved['best']['epoch'] != row['selected_epoch']:
                raise ValueError(f'Checkpoint configuration or epoch differs for {model} seed {seed}')
            recipe = recipes[model]
            with ENGINE.attempt(output, phase='heldout_test', model=model, seed=seed):
                net = full.pilot.build_model(recipe, layers[model])
                accuracy, ce = evaluate_checkpoint(net, saved['model'], dataset, recipe)
                atomic_json(output / 'TEST_RESULTS.json', dict(model=model, seed=seed, test_evaluated=True, tta=False,
                    checkpoint_sha256=row['checkpoint_sha256'], training_result_sha256=row['result_sha256'],
                    protocol_sha256=checksum, count=len(dataset), correct=round(accuracy * len(dataset)),
                    test_accuracy=accuracy, test_ce=ce))
                print(f'{model}/{seed} | test {accuracy:.2%}', flush=True)
            del net, saved
