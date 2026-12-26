"""Check whether averaging the selected and final weights helps on validation."""

import argparse
import hashlib

import torch
from torch.utils.data import DataLoader

from extended_seed_study import study_lock
from project_paths import local_path, portable_path
from . import run as parent
from . import visual_transfer as visual

OUTPUT = 'results/experiments/cifar10dvs_dth_checkpoint_average_v1'
ENGINE = parent.engine
TRIALS = ('transfer_eight', 'transfer_wider_input')
FRACTIONS = (0., .25, .5, .75, 1.)


def load_run(trial, seed):
    folder = local_path(visual.OUTPUT) / trial / 'CIFAR10DVS' / f'seed_{seed}'
    result = ENGINE.read_json(folder / 'RESULT.json')
    best = local_path(result['best_checkpoint'], must_exist=True)
    last = folder / 'ckpt' / 'last.ckpt'
    recipe = visual.build_trials()[trial]
    config = result['config']
    paths = {'selected': best, 'last': last}
    hashes = {name: ENGINE.sha256(path) for name, path in paths.items()}
    if (result['status'] != 'complete' or config['test_evaluated'] or config['recipe'] != recipe
            or config['seed'] != seed or config['manifest_sha256'] != parent.MANIFEST
            or best.parent != last.parent or hashes['selected'] != result['best_checkpoint_sha256']
            or ENGINE.sha256(folder / 'metrics.csv') != result['metrics_sha256']):
        raise ValueError(f'Invalid completed trial evidence: {trial}')
    selected, final = (torch.load(path, weights_only=True, map_location='cpu') for path in paths.values())
    if (selected['config'] != config or final['config'] != config or final['best'] != selected['best']
            or len(final['history']) != result['completed_epochs']):
        raise ValueError(f'Checkpoint metadata mismatch: {trial}')
    provenance = {name: dict(path=portable_path(path), sha256=hashes[name]) for name, path in paths.items()}
    return result, selected['model'], final['model'], provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    seed = parent.STUDY['screen_seed']
    root = local_path(OUTPUT)
    fingerprints = [parent.source_hash(), *[
        hashlib.sha256(local_path(f'scripts/cifar10dvs_dth_arch_search/{name}.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for name in ('checkpoint_average', 'visual_transfer')
    ]]
    if args.check_only:
        for trial in TRIALS:
            load_run(trial, seed)
        print(f'{len(TRIALS)} completed trial pairs verified')
        return
    parent.check_time()
    torch.set_float32_matmul_precision('high')
    with study_lock(root), ENGINE.attempt(root, phase='checkpoint_average', seed=seed):
        data, cache = visual.datasets_for('equal_events')
        for trial in TRIALS:
            result, selected, final, provenance = load_run(trial, seed)
            cfg = result['config']
            if cfg['cache_sha256'] != cache or selected.keys() != final.keys():
                raise ValueError(f'Checkpoint tensors or input data differ: {trial}')
            options = dict(l1=cfg['dth'][0], l2=cfg['dth'][1])
            recipe = cfg['recipe']
            model = visual.VisualDTH(recipe, options).cuda()
            for layer in model.modules():
                if isinstance(layer, torch.nn.Conv2d):
                    layer.to(memory_format=torch.channels_last)
            loader = DataLoader(data['validation'], batch_size=recipe['batch_size'], pin_memory=True)
            rows = []
            for fraction in FRACTIONS:
                parent.check_time()
                state = final if fraction == 1. else selected
                if 0. < fraction < 1.:
                    state = {key: value.lerp(final[key], fraction) if value.is_floating_point() else value
                             for key, value in selected.items()}
                model.load_state_dict(state)
                accuracy, ce = parent.run_epoch(model, loader, recipe)
                if fraction == 0. and (accuracy != result['validation_accuracy']
                                       or abs(ce - result['validation_ce']) > 1e-5):
                    raise ValueError(f'Selected checkpoint replay differs: {trial}')
                rows.append(dict(final_fraction=fraction, validation_correct=round(accuracy * 1800),
                                 validation_accuracy=accuracy, validation_ce=ce))
                print(f'{trial} | {fraction:.0%} final | {accuracy:.2%} validation', flush=True)
            folders = root / trial / 'CIFAR10DVS' / f'seed_{seed}'
            ENGINE.freeze(folders / 'VALIDATION_AVERAGE.json', dict(
                trial=trial, seed=seed, validation_count=1800, checkpoint_evidence=provenance,
                split_sha256=parent.MANIFEST, cache_sha256=cache, source_sha256=ENGINE.digest(fingerprints),
                test_evaluated=False, rows=rows))


if __name__ == '__main__':
    main()
