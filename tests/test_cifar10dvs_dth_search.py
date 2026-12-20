"""User-run contracts for the isolated DTH search. No dataset or GPU needed."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_cifar10dvs_dth_search as search


def record(recipe, seed, score):
    return dict(study=search.VERSION, model=search.MODEL, seed=seed, status='verified',
                trial=search.engine.digest(recipe)[:16], recipe=recipe, source_sha256=search.source_hash(),
                validation_accuracy=score, validation_ce=1.0, selected_epoch=3, best_checkpoint='example')


class DTHSearchContracts(unittest.TestCase):
    def test_isolated_plans(self):
        old = search.engine.VERSION
        ids = set()
        with search.study_context():
            for epochs in search.ASSIGNMENTS.values():
                recipes = search.screen(epochs)
                self.assertEqual(len(recipes), 12)
                for base in recipes:
                    for recipe in [base, *search.variants(base)]:
                        search.validate_recipe(recipe)
                        ids.add(search.engine.digest(recipe)[:16])
                trial = search.variants(recipes[-1])[-1]
                cfg = search.plan_for(trial, search.SEEDS[-1])['config']
                self.assertEqual(cfg['n_epochs'], epochs)
                self.assertFalse(cfg['run_test'])
                self.assertIsNone(cfg['init_ckpt_path'])
                self.assertIsNone(cfg['ckpt_path'])
                self.assertEqual(cfg['dataset']['split_seed'], 42)
                self.assertEqual(cfg['cifar10dvs_optimization']['stem_weight_decay'], 0.02)
                self.assertTrue(cfg['logdir'].startswith(search.OUTPUT + '/'))
            self.assertEqual(len(ids), 144)
            with self.assertRaises(ValueError):
                search.plan_for(recipes[0], 123)
            with self.assertRaises(ValueError):
                search.plan_for(dict(trial, channel=0.15), search.SEEDS[0])
        self.assertEqual(search.engine.VERSION, old)
        self.assertNotIn(search.MODEL, search.engine.MODELS)

    def test_shortlist_and_repeat_only_selection(self):
        seed = search.SEEDS[0]
        rows = [record(r, seed, 0.5 + i/100) for i, r in enumerate(search.screen(60))]
        with self.assertRaises(ValueError):
            search.refine(60, rows[:-1])
        with self.assertRaises(ValueError):
            search.refine(60, rows[:-1] + rows[:1])
        extra = search.refine(60, rows)
        self.assertEqual(extra, search.variants(rows[-1]['recipe']) + search.variants(rows[-2]['recipe']))
        rows.extend(record(r, seed, 0.7) for r in extra)
        finalists = search.shortlist(60, rows)
        self.assertEqual(finalists[0], rows[0])
        self.assertEqual([r['trial'] for r in finalists[1:]], sorted(r['trial'] for r in rows[-6:])[:2])
        repeats = [record(r['recipe'], s, 0.66 - i/100) for s in search.SEEDS[1:]
                   for i, r in enumerate(finalists)]
        with search.study_context():
            result = search.engine.selection(search.MODEL, finalists, repeats)
            self.assertEqual(result['selected']['trial'], rows[0]['trial'])
            with self.assertRaises(ValueError):
                search.engine.selection(search.MODEL, finalists, repeats[:-1])

    def test_report_rechecks_all_jobs_without_training(self):
        def fake_plan(recipe, seed):
            return dict(identity=dict(trial=search.engine.digest(recipe)[:16]), seed=seed,
                        recipe=recipe, directory=Path(work))

        def fake_result(plan, **kwargs):
            return record(plan['recipe'], plan['seed'], 0.6)

        with tempfile.TemporaryDirectory() as work, search.study_context(), \
                patch.object(search, 'queue_path', return_value=Path(work)), \
                patch.object(search, 'plan_for', side_effect=fake_plan), \
                patch.object(search.engine, 'sha256', return_value='digest'), \
                patch.object(search.engine, 'run_trial', side_effect=lambda plan, *_: fake_result(plan)) as run, \
                patch.object(search.engine, 'verify_or_publish', side_effect=fake_result) as verify:
            result = search.process_queue(40)
            self.assertEqual(run.call_count, 27)
            run.reset_mock()
            self.assertEqual(search.process_queue(40, report=True), result)
            self.assertEqual(verify.call_count, 27)
            self.assertTrue(all(call.kwargs == {'publish': False} for call in verify.call_args_list))
            (Path(work) / 'FINALISTS.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                search.process_queue(40, report=True)
            run.assert_not_called()
            with self.assertRaises(ValueError):
                search.joint_report({40: result})
