"""Run the frozen, validation-only ConvNeXt transfer pilot across seven heads."""

import argparse
import hashlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F

from extended_seed_study import atomic_json, study_lock
from functional.temporal_consistency import temporal_js_loss
from models.pl_module import layer_map
from project_paths import ROOT, local_path, portable_path
from scripts.run_cifar10dvs_pilot import atomic_text
from . import convnext_transfer as backbone
from . import run as parent

VERSION = 'cifar10dvs_convnext_seven_pilot_v1'
OUTPUT = f'results/experiments/{VERSION}'
SEED = 41011
CACHE_SHA = 'afa778c521ab4c1be8112ea3277aac862b59180b7dd77b6dc7ca47c1f912df79'
MODEL_GROUPS = {1: ('SE_adLIF', 'DTH_SE_adLIF', 'LT_DTH_SE_adLIF'),
                2: ('MT_SE_adLIF', 'MT_TC_SE_adLIF', 'AMT_SE_adLIF', 'SA_MT_SE_adLIF')}
MODELS = ('SE_adLIF', 'DTH_SE_adLIF', 'LT_DTH_SE_adLIF', 'MT_SE_adLIF',
          'MT_TC_SE_adLIF', 'AMT_SE_adLIF', 'SA_MT_SE_adLIF')
BASE_TRIAL = 'convnext_eight_temporal'
ENGINE = parent.engine


class RecurrentReadout(backbone.DTHReadout):
    def __init__(self, features, options, dropout):
        nn.Module.__init__(self)
        first = OmegaConf.create(dict(options['l1'], input_size=features))
        second = OmegaConf.create(options['l2'])
        self.l1 = layer_map[first.cell](first)
        self.l2 = layer_map[second.cell](second)
        self.norm1 = nn.BatchNorm1d(self.l1.out_features)
        self.norm2 = nn.BatchNorm1d(self.l2.out_features)
        for norm in (self.norm1, self.norm2):
            nn.init.constant_(norm.weight, 5.)
        self.classify = nn.Linear(self.l2.out_features, 10)
        self.dropout = dropout


def build_model(recipe, layers):
    if layers['l1']['cell'] == 'dth_se_adlif':
        return backbone.ConvNeXtDTH(recipe, layers)
    with patch.object(backbone, 'DTHReadout', RecurrentReadout):
        return backbone.ConvNeXtDTH(recipe, layers)


def study_config():
    recipes, layers = {}, {}
    base = backbone.TRIALS[BASE_TRIAL]
    with initialize_config_dir(config_dir=str(ROOT / 'config'), version_base=None):
        for name in MODELS:
            cfg = compose(config_name='main', overrides=[f'experiment=CIFAR10DVS_{name}', '+comparison=CIFAR10DVS'])
            recipes[name] = dict(base, head=name)
            if cfg.get('training_objective') == 'mt_temporal_consistency_v1':
                recipes[name]['temporal_consistency'] = OmegaConf.to_container(cfg.temporal_consistency, resolve=True)
            layers[name] = dict(baseline=dict(file='config/paper_baseline.yaml', version=cfg.paper_baseline.version,
                                              dataset='CIFAR10DVS'))
            for key, width in (('l1', 768), ('l2', int(cfg.l1.n_neurons))):
                block = OmegaConf.to_container(cfg[key], resolve=True)
                block['tau_u_range'] = [float(tau) * base['membrane_scale'] for tau in block['tau_u_range']]
                block['input_size'] = width
                layers[name][key] = block
    return recipes, layers


def build_epoch(original):
    def run_epoch(net, loader, recipe, *, optimizer=None, seed=0, epoch=0):
        options = recipe.get('temporal_consistency') if optimizer is not None else None
        context = nullcontext()
        if options:
            def temporal_loss(logits, targets, **kwargs):
                ce = F.cross_entropy(logits, targets, **kwargs)
                # Each recording has one constant target, including after EventMix.
                blocks = logits.new_zeros((len(logits), logits.shape[-1]), dtype=torch.long)
                labels = blocks[:, :1]
                return ce + options['weight'] * temporal_js_loss(logits.transpose(1, 2), labels, blocks, options['window'])

            context = patch.object(parent, 'F', SimpleNamespace(one_hot=F.one_hot, cross_entropy=temporal_loss))
        with context:
            return original(net, loader, recipe, optimizer=optimizer, seed=seed, epoch=epoch)
    return run_epoch


def verify_inputs():
    if ENGINE.sha256(local_path(backbone.WEIGHTS, must_exist=True)) != backbone.WEIGHTS_SHA256:
        raise ValueError('Unexpected ConvNeXt-Tiny weights')
    archive, _ = parent.read_original()
    with parent.cache_context():
        _, digest = parent.source.open_cache(archive, parent.MANIFEST, CACHE_SHA)
    parent.parent_recipe()
    return digest


def fingerprint(recipes, options):
    sources = (
        'scripts/cifar10dvs_dth_arch_search/seven_model_pilot.py',
        'scripts/cifar10dvs_dth_arch_search/convnext_transfer.py',
        'scripts/cifar10dvs_dth48/model.py', 'functional/temporal_consistency.py',
        'models/alif.py', 'models/lif.py', 'models/pl_module.py', 'models/helpers.py', 'module/tau_trainers.py',
        *(f'models/ours/{name}_adlif.py' for name in ('dth', 'lt_dth', 'mt', 'amt', 'sa_mt')),
    )
    hashes = [hashlib.sha256(local_path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for path in sources]
    return ENGINE.digest([VERSION, SEED, CACHE_SHA, parent.source_hash(), recipes, options, *hashes])


def results(root, recipes, layers, source):
    rows = []
    for model in MODELS:
        folder = root / model / 'CIFAR10DVS' / f'seed_{SEED}'
        path = folder / 'RESULT.json'
        if not path.exists():
            rows.append(dict(model=model, status='pending'))
            continue
        result = ENGINE.read_json(path)
        cfg = result['config']
        checkpoint = local_path(result['best_checkpoint'], must_exist=True)
        if (result['status'] != 'complete' or cfg != ENGINE.read_json(folder / 'FULL_RUN_CONFIG.json')
                or cfg['study'] != VERSION or cfg['trial'] != model or cfg['seed'] != SEED or cfg['test_evaluated']
                or cfg['cache_sha256'] != CACHE_SHA or cfg['manifest_sha256'] != parent.MANIFEST
                or cfg['source_sha256'] != source or cfg['recipe'] != recipes[model]
                or cfg['dth'] != [layers[model]['l1'], layers[model]['l2']]
                or result['completed_epochs'] != recipes[model]['epochs']
                or round(result['validation_accuracy'] * 1800) != result['validation_correct']
                or checkpoint.parent != folder / 'ckpt' or ENGINE.sha256(checkpoint) != result['best_checkpoint_sha256']
                or ENGINE.sha256(folder / 'metrics.csv') != result['metrics_sha256']):
            raise ValueError(f'Unexpected completed result for {model}')
        rows.append(dict(model=model, status='complete', train=result['clean_train_accuracy'],
                         validation=result['validation_accuracy'], validation_ce=result['validation_ce'],
                         receipt=portable_path(path)))
    return rows


def write_summary(root, rows):
    atomic_json(root / 'SUMMARY.json', dict(seed=SEED, split_seed=42, test_evaluated=False, rows=rows))
    lines = ['# CIFAR10-DVS ConvNeXt seven-model pilot', '',
             f'Training seed {SEED}. The validation set has 1,800 recordings.', '',
             '| Model | Clean training accuracy | Validation accuracy | Validation CE |', '|---|---:|---:|---:|']
    for row in rows:
        if row['status'] == 'complete':
            lines.append(f"| {row['model']} | {row['train']:.2%} | {row['validation']:.2%} | {row['validation_ce']:.4f} |")
        else:
            lines.append(f"| {row['model']} | Pending | Pending | Pending |")
    atomic_text(root / 'SUMMARY.md', '\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pc', type=int, choices=MODEL_GROUPS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--summarize', action='store_true')
    args = parser.parse_args(argv)
    if not (args.pc or args.check_only or args.summarize):
        parser.error('Select --pc, --check-only or --summarize')
    if args.pc and args.summarize:
        parser.error('--summarize uses all seven models')
    names = MODEL_GROUPS[args.pc] if args.pc else MODELS
    recipes, layers = study_config()
    source = fingerprint(recipes, layers)
    selected = {name: recipes[name] for name in names}
    root = local_path(OUTPUT)
    if args.summarize:
        with study_lock(root):
            rows = results(root, recipes, layers, source)
            write_summary(root, rows)
        print(f'{sum(row["status"] == "complete" for row in rows)}/{len(rows)} results verified')
        return
    verify_inputs()
    if not torch.cuda.is_available():
        raise ValueError('A CUDA device is required')
    if args.check_only:
        for name in names:
            model = build_model(recipes[name], layers[name])
            print(f'{name} | seed {SEED} | {sum(p.numel() for p in model.parameters()):,} parameters')
        print(f'Input cache and ConvNeXt weights verified | {torch.cuda.get_device_name()}')
        return
    initial = 'ImageNet-1K ConvNeXt-Tiny with fresh recurrent readout'
    freeze, utc = ENGINE.freeze, ENGINE.utc
    no_deadline = object()

    def freeze_config(path, payload):
        if path.name == 'FULL_RUN_CONFIG.json':
            payload['initial_weights'] = initial
        return freeze(path, payload)

    torch.set_float32_matmul_precision('high')
    with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=selected,
                                          SpikingVgg=build_model, run_epoch=build_epoch(parent.run_epoch),
                                          CUTOFF=no_deadline, check_time=lambda: None), \
         patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source, freeze=freeze_config,
                        utc=lambda timestamp=None: None if timestamp is no_deadline else utc(timestamp)), \
         ENGINE.attempt(root, phase='pilot_queue', models=list(names), seed=SEED, pc=args.pc):
        data, cache = parent.datasets()
        if cache != CACHE_SHA:
            raise ValueError('Verified event-count cache changed')
        for name in names:
            result = parent.train(name, SEED, data, cache, layers[name], source)
            print(f'{name} | validation {result["validation_accuracy"]:.2%}', flush=True)
        write_summary(root, results(root, recipes, layers, source))


if __name__ == '__main__':
    main()
