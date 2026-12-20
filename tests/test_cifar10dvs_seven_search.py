"""User-run scheduling, selection and replay contracts for the seven-model search."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_cifar10dvs_seven_search as search


def record(block, recipe, seed, score):
    return dict(model=block.model, recipe=recipe, trial=search.engine.digest(recipe)[:16],
                study=search.VERSION, status='verified', source_sha256=search.source_hash(),
                validation_accuracy=score, validation_ce=1., seed=seed, selected_epoch=3, best_checkpoint='example')


def synthetic_selection(block):
    rows = [record(block, r, search.SEEDS[0], .4 + i/100)
            for i, r in enumerate(search.space.screen(block.epochs))]
    rows.extend(record(block, r, search.SEEDS[0], .6) for r in block.refine(rows))
    finalists = block.shortlist(rows)
    repeats = [record(block, f['recipe'], seed, .7 - i/100)
               for seed in search.SEEDS[1:] for i, f in enumerate(finalists)]
    return search.engine.selection(block.model, finalists, repeats)


class SevenSearchContracts(unittest.TestCase):
    def test_schedule_is_disjoint_and_balanced(self):
        all_blocks = []
        for pc in search.PCS:
            blocks = search.schedule(pc)
            all_blocks.extend(blocks)
            self.assertCountEqual([b.model for b in blocks], search.MODELS)
            self.assertEqual(len(blocks) * search.JOBS, 189)
            self.assertEqual(sum(b.epochs for b in blocks) * search.JOBS, 11340)
        self.assertCountEqual(all_blocks, search.schedule())
        self.assertEqual(len({b.queue for b in all_blocks}), 21)
        self.assertFalse(set(search.SEEDS).intersection(search.space.SEEDS))

    def test_plans_preserve_objectives_and_output_isolation(self):
        original = search.engine.VERSION
        with search.study_context():
            for block in search.schedule(2):
                plan = block.plan(block.control, search.SEEDS[1])
                cfg = plan['config']
                self.assertEqual(cfg['n_epochs'], block.epochs)
                self.assertEqual(cfg['dataset']['split_seed'], 42)
                self.assertFalse(cfg['run_test'])
                self.assertIsNone(cfg['init_ckpt_path'])
                self.assertIsNone(cfg['ckpt_path'])
                self.assertEqual(cfg.get('temporal_consistency'),
                                 {'weight': .1, 'window': 5} if block.model == search.engine.grid.TC else None)
                self.assertTrue(cfg['logdir'].startswith(search.OUTPUT + '/'))
                with self.assertRaises(ValueError):
                    block.plan(block.control, 123)
        self.assertEqual(search.engine.VERSION, original)

    def test_mt_control_replaces_only_last_refinement_if_needed(self):
        block = search.Block(search.engine.grid.MT, 80)
        initial = search.space.screen(80)
        rows = [record(block, r, search.SEEDS[0], i/100) for i, r in enumerate(initial)]
        extra = block.refine(rows)
        self.assertEqual(extra[-1], block.control)
        self.assertEqual(len({search.engine.digest(r) for r in initial + extra}), 18)
        self.assertEqual(block.control['stem_decay'], .02)
        with self.assertRaises(ValueError):
            block.refine(rows[:-1])
        with self.assertRaises(ValueError):
            block.refine(rows[:-1] + rows[:1])
        rows.extend(record(block, r, search.SEEDS[0], 0.) for r in extra)
        self.assertEqual(block.shortlist(rows)[0]['recipe'], block.control)
        rows[0]['model'] = search.engine.grid.DTH
        with self.assertRaises(ValueError):
            block.shortlist(rows)

    def test_complete_joint_report_and_repeat_only_ranking(self):
        with search.study_context():
            results = {b: synthetic_selection(b) for b in search.schedule()}
            summary = search.combine(results)
            self.assertEqual(summary['jobs_verified'], 567)
            for model in summary['models'].values():
                self.assertEqual(len(model['ranking']), 9)
                self.assertIn(model['selected']['trial'], model['control_trials'])
            key = next(iter(results))
            partial = dict(results)
            partial.pop(key)
            with self.assertRaises(ValueError):
                search.combine(partial)
            results[key]['ranking'][0]['repeats'].pop()
            with self.assertRaises(ValueError):
                search.combine(results)

    def test_replay_never_starts_training(self):
        block = search.Block(search.engine.grid.DTH, 40)

        def fake_plan(recipe, seed):
            return dict(identity=dict(trial=search.engine.digest(recipe)[:16]), seed=seed,
                        recipe=recipe, directory=Path(work))

        def fake_record(plan, *args, **kwargs):
            return record(block, plan['recipe'], plan['seed'], .5)

        with tempfile.TemporaryDirectory() as work, search.study_context(), redirect_stdout(io.StringIO()), \
                patch.object(search, 'OUTPUT', work), patch.object(search.Block, 'plan', side_effect=fake_plan), \
                patch.object(search.engine, 'sha256', return_value='digest'), \
                patch.object(search.engine, 'run_trial', side_effect=fake_record) as train, \
                patch.object(search.engine, 'verify_or_publish', side_effect=fake_record) as verify:
            result = search.process_block(block, report=False)
            self.assertEqual(train.call_count, 27)
            train.reset_mock()
            self.assertEqual(search.process_block(block, report=True), result)
            train.assert_not_called()
            self.assertEqual(verify.call_count, 27)
            self.assertTrue(all(c.kwargs == {'publish': False} for c in verify.call_args_list))
            (block.queue / 'SELECTION.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                search.process_block(block, report=True)
            train.assert_not_called()
