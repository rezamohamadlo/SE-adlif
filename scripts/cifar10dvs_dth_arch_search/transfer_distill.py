"""Transfer the confirmed eight-step DTH ensemble's training predictions to fresh DTH students."""

import argparse
import hashlib
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

from extended_seed_study import study_lock
from project_paths import local_path, portable_path
from . import distill
from . import run as parent
from . import visual_transfer as visual

VERSION = 'cifar10dvs_dth_transfer_distill_v1'
OUTPUT = f'results/experiments/{VERSION}'
ENGINE = parent.engine
TEACHER = 'transfer_eight'
BASELINE = 'imp_dth_augmented'


class TeacherEnsemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, counts):
        logits = torch.stack([model(counts).float().mean(1) for model in self.models])
        return logits.mean(0).unsqueeze(1)


def load_teachers(cache, device):
    recipe = visual.build_trials()[TEACHER]
    models, evidence = [], []
    for seed in parent.STUDY['confirmation_seeds']:
        folder = local_path(visual.OUTPUT) / TEACHER / 'CIFAR10DVS' / f'seed_{seed}'
        path = folder / 'RESULT.json'
        result = ENGINE.read_json(path)
        cfg = result['config']
        checkpoint = local_path(result['best_checkpoint'], must_exist=True)
        if (result['status'] != 'complete' or cfg['seed'] != seed or cfg['recipe'] != recipe
                or cfg['manifest_sha256'] != parent.MANIFEST or cfg['cache_sha256'] != cache
                or cfg['test_evaluated'] or checkpoint.parent != folder / 'ckpt'
                or ENGINE.sha256(checkpoint) != result['best_checkpoint_sha256']
                or ENGINE.sha256(folder / 'metrics.csv') != result['metrics_sha256']):
            raise ValueError(f'Changed ensemble teacher evidence at {portable_path(path)}')
        saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if saved['config'] != cfg:
            raise ValueError(f'Mismatched ensemble checkpoint at {portable_path(checkpoint)}')
        layers = dict(zip(('l1', 'l2'), cfg['dth']))
        net = visual.VisualDTH(recipe, layers)
        net.load_state_dict(saved['model'])
        net.to(device)
        for layer in net.modules():
            if isinstance(layer, nn.Conv2d):
                layer.to(memory_format=torch.channels_last)
        models.append(net.requires_grad_(False).eval())
        evidence.append(dict(seed=seed, receipt=portable_path(path), checkpoint=portable_path(checkpoint),
                             sha256=result['best_checkpoint_sha256'], validation_correct=result['validation_correct']))
    return TeacherEnsemble(models).eval(), evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    data, cache = parent.datasets()
    seed = parent.STUDY['screen_seed']
    baseline_path = local_path(parent.OUTPUT) / BASELINE / 'CIFAR10DVS' / f'seed_{seed}' / 'RESULT.json'
    baseline = ENGINE.read_json(baseline_path)
    cfg = baseline['config']
    if (baseline['status'] != 'complete' or cfg['recipe'] != parent.TRIALS[BASELINE]
            or cfg['manifest_sha256'] != parent.MANIFEST or cfg['cache_sha256'] != cache
            or cfg['source_sha256'] != parent.source_hash() or cfg['test_evaluated']):
        raise ValueError('Student baseline evidence changed')
    if args.check_only:
        _, teachers = load_teachers(cache, 'cpu')
        print(f'{VERSION} | {len(teachers)} teacher checkpoints verified | student baseline {BASELINE}')
        return
    parent.check_time()
    torch.set_float32_matmul_precision('high')
    teacher, members = load_teachers(cache, 'cuda')
    teacher_info = dict(initialization='ImageNet-1K ResNet-18 with recurrent DTH readout',
                        rule='equal mean of each member’s temporal mean logits', members=members)
    sources = (visual.DEFINITION, distill.DEFINITION, *(
        f'scripts/cifar10dvs_dth_arch_search/{name}.py' for name in ('transfer_distill', 'distill', 'visual_transfer')))
    source = ENGINE.digest([parent.source_hash(), teacher_info, ENGINE.sha256(baseline_path), *[
        hashlib.sha256(local_path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in sources]])
    root = local_path(OUTPUT)
    recipe = cfg['recipe']
    layers = dict(zip(('l1', 'l2'), cfg['dth']), baseline=cfg['paper_baseline'])
    trials = {
        'transfer_distilled': dict(recipe, teacher=teacher_info, teacher_weight=.45, temperature=2.),
        'transfer_distilled_strong': dict(recipe, teacher=teacher_info, teacher_weight=.7, temperature=2.),
    }
    try:
        with study_lock(root), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION, TRIALS=trials), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: source), \
             ENGINE.attempt(root, phase='teacher_validation_audit' if args.audit else 'transfer_distillation_queue',
                            cutoff=parent.STUDY['cutoff']):
            ENGINE.freeze(root / 'TEACHER.json', teacher_info)
            if args.audit:
                loader = DataLoader(data['validation'], batch_size=recipe['batch_size'], pin_memory=True)
                for model, member in zip(teacher.models, members):
                    accuracy, _ = parent.run_epoch(model, loader, recipe)
                    if round(accuracy * 1800) != member['validation_correct']:
                        raise ValueError(f"Validation replay differs for seed {member['seed']}")
                accuracy, ce = parent.run_epoch(teacher, loader, recipe)
                ENGINE.freeze(root / 'ENSEMBLE_VALIDATION.json', dict(
                    rule=teacher_info['rule'], members=members, validation_count=1800,
                    validation_correct=round(accuracy * 1800), validation_accuracy=accuracy, validation_ce=ce,
                    manifest_sha256=parent.MANIFEST, cache_sha256=cache, source_sha256=source, test_evaluated=False))
                print(f'Fixed three-member ensemble | {accuracy:.2%} validation', flush=True)
                return
            with patch.object(parent, 'run_epoch', distill.teacher_training(teacher, parent.run_epoch)):
                parent.run_search(lambda name, s: parent.train(name, s, data, cache, layers, source), root)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
