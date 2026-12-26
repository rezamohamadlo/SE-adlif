"""Try relevance-guided mixing on the strongest prior 20-bin DTH encoder."""

import argparse
import hashlib
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

from extended_seed_study import load_run_checkpoint, study_lock
from project_paths import ROOT, local_path
from scripts.cifar10dvs_dth85.model import SearchDTH
from scripts.run_cifar10dvs_dth_followup import resolution, source_hash as pilot_hash
from . import run as parent
from . import visual_transfer as visual
from .distill import teacher_training

VERSION = 'cifar10dvs_dth_twenty_saliency_v1'
OUTPUT = f'results/experiments/{VERSION}'
FOLDER = 'results/experiments/cifar10dvs_dth_followup_v1/twenty_bins/DTH_SE_adLIF/CIFAR10DVS/seed_35023'
ENGINE = parent.engine
TRIALS = {
    'packed_20': {'packed_objects': True, 'teacher_weight': 0., 'temperature': 2., 'event_mix': 0.5},
    'packed_20_distill': {'packed_objects': True, 'teacher_weight': 0.35, 'temperature': 2., 'event_mix': 0.5},
    'packed_20_tet': {'packed_objects': True, 'teacher_weight': 0.25, 'temperature': 2., 'event_mix': 0.65, 'tet': True},
    'eventmix_20_distill': {'teacher_weight': 0.35, 'temperature': 2., 'event_mix': 0.5},
}


class RawDTH(SearchDTH):
    def recurrent_block(self, features, cell, norm):
        with torch.autocast('cuda', enabled=False):
            return super().recurrent_block(features.float(), cell, norm)

    def apply_parameter_constraints(self):
        self.l1.apply_parameter_constraints()
        self.l2.apply_parameter_constraints()
        self.out_layer.apply_parameter_constraints()


def authenticate():
    folder = local_path(FOLDER, must_exist=True)
    result = ENGINE.read_json(folder / 'stages/300/RESULT.json')
    cfg_path = folder / 'FULL_RUN_CONFIG.json'
    checkpoint = local_path(result['best_checkpoint'], must_exist=True)
    if (result['source_sha256'] != pilot_hash() or result['status'] != 'verified'
            or result['cache_sha256'] != visual.STUDY['fixed_twenty_cache_sha256']
            or ENGINE.sha256(cfg_path) != result['hashes']['config']
            or ENGINE.sha256(checkpoint) != result['hashes']['best.ckpt']):
        raise ValueError('The 20-bin pilot teacher differs from the verified receipt')
    return ENGINE.read_json(cfg_path), checkpoint, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    cfg, checkpoint, result = authenticate()
    source_files = ('scripts/cifar10dvs_dth_arch_search/twenty_saliency.py', 'scripts/cifar10dvs_dth_arch_search/distill.py')
    fingerprint = ENGINE.digest([parent.source_hash(), result['hashes']['best.ckpt'], *[
        hashlib.sha256((ROOT / path).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for path in source_files]])
    config = dict(head='dth', cache='fixed_twenty', frames=20, epochs=240, batch_size=32, optimizer='adamw',
                  lr=.001, weight_decay=.015, warmup=4, geometry=True, smoothing=.025, tet=False,
                  teacher=dict(trial='twenty_bins', checkpoint=result['best_checkpoint'],
                               sha256=result['hashes']['best.ckpt'], validation_accuracy=result['validation_accuracy']))
    trials = {trial: dict(config, **overrides) for trial, overrides in TRIALS.items()}
    options = dict(l1=cfg['l1'], l2=cfg['l2'], baseline={
        'file': 'config/paper_baseline.yaml', 'version': cfg['paper_baseline_version'], 'dataset': 'CIFAR10DVS'})
    if args.check_only:
        print(f'{VERSION} | {len(trials)} recipes | source {fingerprint}')
        return
    data, cache = visual.datasets_for('fixed_twenty')
    original_epoch = parent.run_epoch

    def new_model(_recipe, _layers):
        return RawDTH(OmegaConf.create(cfg))

    torch.set_float32_matmul_precision('high')
    root = local_path(OUTPUT)
    try:
        with study_lock(root), resolution(20), patch.multiple(parent, OUTPUT=OUTPUT, VERSION=VERSION,
                                                              SpikingVgg=new_model, TRIALS=trials), \
             patch.multiple(ENGINE, VERSION=VERSION, source_hash=lambda: fingerprint), \
             ENGINE.attempt(root, phase='twenty_bin_saliency_queue', cutoff=parent.STUDY['cutoff']):
            teacher = RawDTH(OmegaConf.create(cfg)).cuda().eval().requires_grad_(False)
            teacher.load_state_dict(load_run_checkpoint(checkpoint, cfg)['state_dict'])
            with patch.object(parent, 'run_epoch', teacher_training(teacher, original_epoch)):
                def execute(trial, seed):
                    record = parent.train(trial, seed, data, cache, options, fingerprint)
                    print(f'{trial}/{seed} complete | validation {record["validation_accuracy"]:.2%}', flush=True)
                    return record

                parent.run_search(execute, root)
    except parent.CutoffReached as exc:
        parser.exit(2, f'{exc}. Last completed epoch preserved.\n')


if __name__ == '__main__':
    main()
