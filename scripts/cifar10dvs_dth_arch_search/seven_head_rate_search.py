"""Search separate encoder and readout learning rates on a worker PC."""

import argparse
from datetime import datetime
import time
from unittest.mock import patch

import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from . import convnext_temporal_detail as temporal
from . import run as parent
from . import seven_head_temporal_search as matched
from . import six_head_search as study

VERSION = 'cifar10dvs_convnext_seven_head_rate_search_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
SEED = matched.SEED
MODELS = matched.MODELS
RATES = {'slow_encoder': (.00004, .0002), 'slower_encoder': (.00002, .00015),
         'medium_encoder': (.00006, .0002)}


def build_optimizer(net, recipe):
    encoder = {id(parameter) for parameter in net.encoder.parameters()}
    groups = []
    for in_encoder, rate in ((True, recipe['encoder_lr']), (False, recipe['readout_lr'])):
        for decay in (True, False):
            params = [p for p in net.parameters() if (id(p) in encoder) == in_encoder and (p.ndim >= 2) == decay]
            groups.append(dict(params=params, weight_decay=recipe['weight_decay'] if decay else 0.,
                               relative_lr=rate / recipe['lr']))
    optimizer = torch.optim.AdamW(groups, lr=recipe['lr'], fused=True)
    scheduled = []

    def apply_rates(opt, *_):
        scheduled[:] = [group['lr'] for group in opt.param_groups]
        for group, rate in zip(opt.param_groups, scheduled):
            group['lr'] = rate * group['relative_lr']

    def restore_schedule(opt, *_):
        for group, rate in zip(opt.param_groups, scheduled):
            group['lr'] = rate

    optimizer.register_step_pre_hook(apply_rates)
    optimizer.register_step_post_hook(restore_schedule)
    return optimizer


def configuration():
    weights, evidence, common, cells, inherited = matched.configuration()
    recipes, layers = {}, {}
    for model in MODELS:
        baseline = f'{model}/jitter96'
        base = dict(common[baseline])
        del base['time_jitter']
        for variant, (encoder_lr, readout_lr) in RATES.items():
            name = f'{model}/{variant}'
            recipes[name] = dict(base, encoder_lr=encoder_lr, readout_lr=readout_lr)
            layers[name] = cells[baseline]
    source = ENGINE.digest([VERSION, inherited, recipes, temporal.verified.sha('seven_head_rate_search')])
    return weights, evidence, recipes, layers, source


def records_from_disk(root, config):
    _, _, recipes, layers, source = config
    rows = {}
    for path in sorted(root.glob('*/*/CIFAR10DVS/seed_*/RESULT.json')):
        record = ENGINE.read_json(path)
        cfg = record['config']
        trial = cfg['trial']
        checkpoint = local_path(record['best_checkpoint'], must_exist=True)
        if (record['status'] != 'complete' or cfg != ENGINE.read_json(path.parent / 'FULL_RUN_CONFIG.json')
                or cfg['study'] != VERSION or cfg['seed'] != SEED or cfg['source_sha256'] != source or cfg['test_evaluated']
                or cfg['recipe'] != recipes[trial] or cfg['dth'] != [layers[trial]['l1'], layers[trial]['l2']]
                or cfg['manifest_sha256'] != parent.MANIFEST or cfg['cache_sha256'] != study.CACHES[96]
                or path.parent.name != f'seed_{SEED}' or path.parent.parent.parent != root / trial
                or record['completed_epochs'] != recipes[trial]['epochs']
                or abs(record['validation_correct'] / 1800 - record['validation_accuracy']) > 1e-10
                or ENGINE.sha256(path.parent / 'metrics.csv') != record['metrics_sha256']
                or checkpoint.parent != path.parent / 'ckpt' or ENGINE.sha256(checkpoint) != record['best_checkpoint_sha256']):
            raise ValueError(f'Unexpected completed rate result: {portable_path(path)}')
        rows[trial] = record
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    config = configuration()
    weights, evidence, recipes, layers, source = config
    animals = study.protected_inputs(recipes)
    if not torch.cuda.is_available():
        raise ValueError('This search requires CUDA')

    def build_model(recipe, layer_options):
        builder = temporal.spatial_model.FineConvNeXtDTH if recipe['head'] == 'DTH_SE_adLIF' else study.build_model
        model = builder(recipe, layer_options)
        model.encoder.load_state_dict(weights)
        return model

    if args.check_only:
        trial = next(iter(recipes))
        net = build_model(recipes[trial], layers[trial])
        opt = build_optimizer(net, recipes[trial])
        identifiers = [id(p) for group in opt.param_groups for p in group['params']]
        if set(identifiers) != {id(p) for p in net.parameters()} or len(identifiers) != len(set(identifiers)):
            raise ValueError('Rate groups do not partition the model parameters')
        print(f'{len(recipes)} registered trials | verified encoder and rate groups | {torch.cuda.get_device_name()}')
        return
    root = local_path(OUTPUT)
    deadline = datetime.fromisoformat(study.CUTOFF).timestamp()
    torch.set_float32_matmul_precision('high')
    freeze = ENGINE.freeze

    def check_time():
        if time.time() >= deadline:
            raise parent.CutoffReached('Sunday 07:00 Tehran cutoff reached')

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = matched.INITIAL
        return freeze(path, payload)

    try:
        check_time()
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=recipes,
                                              SpikingVgg=build_model, CUTOFF=deadline, check_time=check_time,
                                              build_optimizer=build_optimizer, run_epoch=study.run_epoch_for(96, animals),
                                              cache_context=lambda: study.fine_resolution.resolution(96)), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source, freeze=freeze_config), \
             ENGINE.attempt(root, phase='seven_head_rate_search', cutoff=study.CUTOFF):
            rows = records_from_disk(root, config)
            data, cache = parent.datasets()
            if cache != study.CACHES[96]:
                raise ValueError('Verified count cache changed')
            freeze(root / 'ENCODER_SOURCE.json', evidence)
            for variant in RATES:
                for model in MODELS:
                    trial = f'{model}/{variant}'
                    rows[trial] = parent.train(trial, SEED, data, cache, layers[trial], source)
                    snapshot = [dict(trial=name, validation=row['validation_accuracy'], seed=SEED) for name, row in rows.items()]
                    atomic_json(root / 'RANKING.json', dict(rows=snapshot, test_evaluated=False))
                    print(f'{trial}/{SEED} | completed validation {rows[trial]["validation_accuracy"]:.2%}', flush=True)
    except parent.CutoffReached as exc:
        print(f'{exc}. Last completed epoch preserved.', flush=True)


if __name__ == '__main__':
    main()
