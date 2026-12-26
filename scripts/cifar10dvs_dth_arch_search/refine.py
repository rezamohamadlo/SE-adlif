"""Continue local DTH optimization with two separately tracked recipe families."""

import hashlib
from statistics import mean, stdev
from unittest.mock import patch

import numpy as np
import torch

from extended_seed_study import atomic_json, study_lock
from project_paths import ROOT, local_path
from . import run as parent
from . import visual_transfer as visual
from .model import SpikingVgg

VERSION = 'cifar10dvs_dth_refinement_v1'
OUTPUT = f'results/experiments/{VERSION}'
FAMILIES = ('spiking_scratch', 'visual_transfer')
engine = parent.engine
TIME_NEIGHBORS = (
    ('membrane_time_scale', (.35, .6, 1., 1.5)),
    ('adaptation_time_scale', (.15, .35, .6, 1.)),
    ('target_firing_rate', (.05, .1, .2)),
)
TIME_DEFAULTS = dict(membrane_time_scale=1., adaptation_time_scale=1., target_firing_rate=.05)


def initial_evidence(output, head):
    root = local_path(output)
    ranking_path = root / 'RANKING.json'
    if not ranking_path.is_file():
        return []
    rankings = engine.read_json(ranking_path)['screens']
    seed = parent.STUDY['screen_seed']
    rows = []
    for row in rankings:
        if row['head'] != head:
            continue
        receipt = root / row['trial'] / 'CIFAR10DVS' / f'seed_{seed}' / 'RESULT.json'
        result = engine.read_json(receipt)
        if (result['config']['seed'] != seed or result['validation_accuracy'] != row['validation_accuracy']
                or result['status'] != 'complete' or result['config']['test_evaluated']):
            raise ValueError(f'Unexpected seed or invalid screening receipt: {receipt.name}')
        rows.append(result)
    return rows


def candidate(current, tried, rng, temporal_first=False):
    current = dict(TIME_DEFAULTS, **current)
    sgd = current['optimizer'] == 'sgd'
    rates = (.02, .04, .06, .08, .1, .14) if sgd else (.00015, .0003, .0006, .001, .0015, .002)
    decays = (.0002, .0005, .001, .002, .005) if sgd else (.0005, .005, .01, .02, .04, .08)
    temporal_settings = TIME_NEIGHBORS
    if 'temporal_groups' in current:
        groups = tuple(count for count in (2, 4, 5, 8, 10) if current['frames'] % count == 0)
        temporal_settings += (('temporal_groups', groups),)
    options = temporal_settings + (
        ('lr', rates),
        ('weight_decay', decays),
        ('dropout', (.05, .1, .2, .3, .4)),
        ('event_mix', (.15, .35, .5, .65, .8)),
        ('smoothing', (.0, .01, .03, .05, .1)),
        ('tet', (True, False)),
    )
    neighbors = [dict(current, **{key: x}) for key, values in options for x in values if x != current.get(key)]
    unique = [recipe for recipe in neighbors if engine.digest(recipe) not in tried]
    if temporal_first:
        temporal = [recipe for recipe in unique if any(recipe.get(key) != current.get(key) for key, _ in temporal_settings)]
        if temporal:
            unique = temporal
    if unique:
        return unique[int(rng.integers(len(unique)))]
    # Expand the search if all one-setting neighbors of the current best were tried.
    for _ in range(128):
        recipe = dict(current)
        for i in rng.choice(len(options), size=2, replace=False):
            name, values = options[i]
            recipe[name] = values[int(rng.integers(len(values)))]
        if engine.digest(recipe) not in tried:
            return recipe
    raise ValueError('No untried recipe in the local search region')


def dth_options(baseline, recipe):
    updated = {}
    for key in ('l1', 'l2'):
        options = dict(baseline[key])
        options['tau_u_range'] = [tau * recipe.get('membrane_time_scale', 1.) for tau in options['tau_u_range']]
        options['tau_w_range'] = [tau * recipe.get('adaptation_time_scale', 1.) for tau in options['tau_w_range']]
        options['target_rate'] = recipe.get('target_firing_rate', options['target_rate'])
        updated[key] = options
    updated['baseline'] = baseline['baseline']
    return updated


def main():
    reference = {FAMILIES[0]: initial_evidence(parent.OUTPUT, 'dth'),
                 FAMILIES[1]: initial_evidence(visual.OUTPUT, 'dth')}
    if not any(reference.values()):
        raise ValueError('Refinement requires completed DTH screening results')
    variants = [name for name in FAMILIES if reference[name]]
    if reference[FAMILIES[1]]:
        visual.build_trials()
    source_files = ('scripts/cifar10dvs_dth_arch_search/refine.py', 'scripts/cifar10dvs_dth_arch_search/visual_transfer.py')
    fingerprint = engine.digest([parent.source_hash(), engine.digest(reference), *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for path in source_files]])
    seed = parent.STUDY['screen_seed']
    confirmation_seeds = parent.STUDY['confirmation_seeds']
    caches = {}
    parent_config = engine.read_json(local_path('results/experiments/cifar10dvs_dth85_v1/SELECTION.json'))['selected_config']
    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)
    freeze = engine.freeze

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json' and payload['recipe'].get('pretrained'):
            payload['initial_weights'] = 'ImageNet-1K ResNet-18 with fresh DTH readout'
        return freeze(path, payload)

    def execute(family, trial, run_seed, recipe, options):
        model = SpikingVgg if family == FAMILIES[0] else visual.VisualDTH
        cache_name = recipe['cache']
        if cache_name not in caches:
            caches[cache_name] = visual.datasets_for(cache_name)
        data, cache = caches[cache_name]
        with patch.multiple(parent, SpikingVgg=model, TRIALS={trial: recipe}):
            return parent.train(trial, run_seed, data, cache, options, fingerprint)

    search = {family: list(reference[family]) for family in variants}
    tried = {family: {engine.digest(dict(TIME_DEFAULTS, **row['config']['recipe'])) for row in reference[family]}
             for family in variants}
    confirmations = []
    completed = []
    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION), \
             patch.multiple(engine, VERSION=VERSION, source_hash=lambda: fingerprint, freeze=freeze_config), \
             engine.attempt(root, phase='refinement_queue', cutoff=parent.STUDY['cutoff']):
            index = 0
            while True:
                parent.check_time()
                family = variants[index % len(variants)]
                index += 1
                best = max(search[family], key=lambda row: (row['validation_accuracy'], -row['validation_ce']))
                rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
                recipe = candidate(best['config']['recipe'], tried[family], rng,
                                   temporal_first=index <= 3 * len(variants))
                name = f'{family}_{index:03}'
                plan = dict(trial=name, family=family, recipe=recipe, parent=best['config']['trial'], seed=seed)
                engine.freeze(root / 'plans' / f'{name}.json', plan)
                tried[family].add(engine.digest(recipe))
                baseline = dict(l1=parent_config['l1'], l2=parent_config['l2'], baseline=best['config']['paper_baseline'])
                layers = dth_options(baseline, recipe)
                result = execute(family, name, seed, recipe, layers)
                search[family].append(result)
                score = result['validation_accuracy']
                completed.append(dict(family=family, trial=name, validation_accuracy=score))
                atomic_json(root / 'RANKING.json', dict(screens=completed, confirmations=confirmations))
                print(f'{name} screen: {score:.2%}', flush=True)
                if score > max(best['validation_accuracy'], parent.STUDY['minimum_mean_validation']):
                    rows = [execute(family, name, s, recipe, layers) for s in confirmation_seeds]
                    scores = [row['validation_correct'] / 1800 for row in rows]
                    confirmations.append(dict(family=family, trial=name, seeds=confirmation_seeds,
                                              mean=mean(scores), sd=stdev(scores),
                                              above_target=sum(row['validation_correct'] for row in rows) >
                                              round(1800 * len(rows) * parent.STUDY['minimum_mean_validation'])))
                    atomic_json(root / 'RANKING.json', dict(screens=completed, confirmations=confirmations))
    except parent.CutoffReached as exc:
        print(f'{exc}. Last completed epoch preserved.', flush=True)


if __name__ == '__main__':
    main()
