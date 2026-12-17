"""Extend the frozen two-pixel CIFAR10-DVS protocol to five matched seeds."""

import argparse
from copy import deepcopy
import json
from statistics import mean, stdev
import subprocess

import torch

import runner
from extended_seed_study import atomic_json, study_lock
from project_paths import local_path, portable_path
from scripts import run_cifar10dvs_spatial_shift as pilot
from scripts.run_cifar10dvs_dropout import baseline_records
from scripts.run_cifar10dvs_full import read_json
from scripts.run_cifar10dvs_pilot import DATASET, atomic_text, pilot_protocol


ADDITIONAL = (456, 789, 1011)
SEEDS = (*pilot.SEEDS, *ADDITIONAL)
LAUNCHER = 'scripts/run_cifar10dvs_spatial_shift_five_seed.py'


def build_additional_plan(seed, anchor, controls):
    row, baseline = controls[seed]
    manifest_sha = anchor['dataset']['manifest_sha256']
    source_sha = anchor['cifar10dvs_pilot_source_sha256']
    deviations = anchor['paper_baseline_deviations']
    with pilot_protocol(manifest_sha, version=pilot.VERSION, seeds=SEEDS, source_sha=source_sha):
        runner.PROTOCOL[DATASET].update({
            'dataset._target_': pilot.DATA_TARGET,
            'dataset.augmentation_seed': seed,
            'dataset.max_shift': pilot.MAX_SHIFT,
            'run_test': False,
            'paper_baseline_deviations': deviations,
            'launcher_script': LAUNCHER,
        })
        plan = runner.build_plan(pilot.MODEL, seeds=(seed,), datasets=(DATASET,), inspect_existing=False)[0]
    expected = deepcopy(baseline)
    expected.update(logdir=f'{pilot.OUTPUT}/{pilot.MODEL}/{DATASET}/seed_{seed}', launcher_logdir=pilot.OUTPUT,
                    launcher_script=LAUNCHER, evaluation_protocol=pilot.VERSION, run_test=False,
                    paper_baseline_deviations=deviations, cifar10dvs_pilot_source_sha256=source_sha)
    expected['dataset'].update(_target_=pilot.DATA_TARGET, augmentation_seed=seed, max_shift=pilot.MAX_SHIFT)
    if plan['config'] != expected or expected['dropout'] != 0.15:
        raise ValueError(f'Seed {seed} differs from the matched baseline and frozen augmentation protocol.')
    pilot_expected = deepcopy(anchor)
    pilot_expected.update(logdir=expected['logdir'], launcher_script=LAUNCHER, random_seed=seed)
    pilot_expected['dataset']['augmentation_seed'] = seed
    if plan['config'] != pilot_expected:
        raise ValueError(f'Seed {seed} differs from the verified two-pixel settings.')
    plan['baseline_validation_accuracy'] = row['val_acc']
    plan['overrides'] = [
        f'hydra.run.dir={json.dumps(expected["logdir"])}' if arg.startswith('hydra.run.dir=') else arg
        for arg in plan['overrides']
    ]
    return plan


def write_report(plans):
    rows = []
    lines = [
        '# CIFAR10-DVS two-pixel spatial augmentation', '',
        'Each run used a checkpoint selected by validation accuracy. Seeds 42 and 123 informed the choice '
        'of augmentation. The other three seeds extend the comparison on the same validation split.', '',
        '| Seed | Baseline accuracy | Two-pixel accuracy | Paired difference (pp) |',
        '|---:|---:|---:|---:|',
    ]
    for plan in plans:
        if pilot.inspect_plan(plan) != 'complete':
            raise ValueError(f'Run is incomplete: {plan["directory"]}')
        record = read_json(plan['directory'] / pilot.RESULT)
        reference = plan['baseline_validation_accuracy']
        if (record['study'] != pilot.VERSION or record['max_shift'] != pilot.MAX_SHIFT
                or record['manifest_sha256'] != plan['config']['dataset']['manifest_sha256']
                or record['baseline_validation_accuracy'] != reference):
            raise ValueError(f'Incompatible result record: {plan["directory"]}')
        accuracy = record['validation_accuracy']
        difference = 100 * (accuracy - reference)
        rows.append(dict(seed=plan['seed'], baseline_validation_accuracy=reference,
                         augmented_validation_accuracy=accuracy, difference_pp=difference,
                         result=portable_path(plan['directory'] / pilot.RESULT)))
        lines.append(f'| {plan["seed"]} | {reference:.2%} | {accuracy:.2%} | {difference:+.2f} |')
    differences = [row['difference_pp'] for row in rows]
    additional = [row['difference_pp'] for row in rows if row['seed'] in ADDITIONAL]
    report = dict(study=pilot.VERSION, metric='validation_accuracy', status='complete', runs=rows,
                  mean_difference_pp=mean(differences), sample_sd_difference_pp=stdev(differences),
                  additional_seeds_mean_difference_pp=mean(additional))
    lines += ['', f'Mean paired gain across five seeds: {mean(differences):+.2f} pp '
              f'(sample SD {stdev(differences):.2f} pp).',
              f'Mean paired gain on the three additional seeds: {mean(additional):+.2f} pp.']
    output = local_path(pilot.OUTPUT)
    atomic_json(output / 'FIVE_SEED_SUMMARY.json', report)
    atomic_text(output / 'FIVE_SEED_SUMMARY.md', '\n'.join(lines) + '\n')
    print(f'Saved {portable_path(output / "FIVE_SEED_SUMMARY.md")}.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--report-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        verified_pilot = [pilot.build_plan(seed) for seed in pilot.SEEDS]
        for plan in verified_pilot:
            if pilot.inspect_plan(plan) != 'complete':
                raise ValueError(f'Verified two-pixel pilot result required: {plan["directory"]}')
        anchor = verified_pilot[0]['config']
        controls = baseline_records(anchor['dataset']['manifest_sha256'])
        additional = [build_additional_plan(seed, anchor, controls) for seed in ADDITIONAL]
        plans = [*verified_pilot, *additional]
        if not args.report_only and not torch.cuda.is_available():
            raise ValueError('A CUDA device is required.')
        if args.check_only:
            for plan in plans:
                print(f'{portable_path(plan["directory"])} | {pilot.inspect_plan(plan)}')
            print('Binary input, train-only two-pixel shifts, test evaluation disabled.')
            return
        with study_lock(local_path(pilot.OUTPUT)):
            if not args.report_only:
                for plan in additional:
                    pilot.train(plan)
            write_report(plans)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
