"""User-run adaptive validation contracts, including toy forward and backward passes."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch

from scripts.cifar10dvs_adaptive import evidence, model, run, study


def record(name, recipe, seed, score, epochs=60):
    return dict(model=name, trial=study.engine.digest(recipe)[:16], recipe=recipe, seed=seed,
                completed_epochs=epochs, status='verified', validation_accuracy=score,
                validation_ce=1., clean_train_accuracy=.75, gap_pp=100*(.75-score),
                tail_mean=score, tail_sd=.01, tail_ce=1.)


class AdaptiveContracts(unittest.TestCase):
    def test_plans_and_objective(self):
        study.validate_study()
        self.assertEqual(len({study.control_seed(t) for t in study.TRACKS}), 3)
        with study.study_context():
            for name in study.MODELS:
                recipe = study.recipes(name, 'optimization')[-1]
                cfg = study.plan_for(name, recipe, study.SEEDS[0])['config']
                self.assertEqual(cfg['n_epochs'], 60)
                self.assertEqual(cfg['l_out']['input_size'], 288)
                self.assertEqual(cfg['dataset']['split_seed'], 42)
                self.assertEqual(cfg['scheduler'], 'cosine')
                self.assertFalse(cfg['run_test'])
                self.assertIsNone(cfg['init_ckpt_path'])
                self.assertEqual(cfg.get('temporal_consistency'),
                                 dict(weight=.1, window=5) if name == study.engine.grid.TC else None)
                with self.assertRaises(ValueError):
                    study.plan_for(name, recipe, 123)

    def test_promotions_ignore_single_score_and_reject_partial_rows(self):
        name, seed = study.MODELS[0], study.SEEDS[0]
        for track in study.TRACKS:
            candidates = study.recipes(name, track)
            for target, keep in zip(study.STAGES, (3, 2, 1)):
                rows = [record(name, r, seed, .5+i/100, target) for i, r in enumerate(candidates)]
                rows[0]['validation_accuracy'] = .99
                with self.assertRaises(ValueError):
                    study.promote(name, track, target, candidates, rows[:-1])
                survivors = study.promote(name, track, target, candidates, rows)
                self.assertEqual(survivors, list(reversed(candidates))[:keep])
                candidates = survivors

    def test_control_can_win_and_partial_tracks_cannot(self):
        results = {}
        for track in study.TRACKS:
            results[track] = result = dict(study=study.VERSION, track=track, source_sha256=study.source_hash(),
                                           controls={}, finalists={})
            for name in study.MODELS:
                result['controls'][name] = record(name, study.control(name), study.control_seed(track), .66)
                r = study.recipes(name, track)[0]
                rows = [record(name, r, s, .61) for s in study.SEEDS[1:]]
                result['finalists'][name] = study.summarize(name, r, rows)
                with self.assertRaises(ValueError):
                    study.summarize(name, r, [rows[0], rows[0], rows[2]])
        summary = run.combine(results)
        for entry in summary['models'].values():
            self.assertEqual(entry['selected']['track'], 'control')
        results.pop('optimization')
        with self.assertRaises(ValueError):
            run.combine(results)

    def test_deadline_and_resume_guards(self):
        with tempfile.TemporaryDirectory() as work, patch.object(run, 'queue_path', return_value=Path(work)):
            self.assertIsNone(run.budget('augmentation'))
            end = run.budget('augmentation', create=True)
            self.assertAlmostEqual(end-run.STARTED, 86400, places=4)
            with patch.object(run, 'STARTED', time.time()+3600):
                self.assertEqual(run.budget('augmentation', create=True), end)
            with self.assertRaises(ValueError):
                run.budget('optimization')
            plan = dict(seed=study.SEEDS[0], config={}, directory=Path(work))
            with patch.object(evidence, 'live_epochs', return_value=0):
                with self.assertRaises(ValueError):
                    evidence.check_start(plan, 40)
            with patch.object(run, 'check_start', return_value=0), patch.object(run.subprocess, 'run') as worker:
                with self.assertRaises(study.engine.DeadlineReached):
                    run.train_stage(plan, 24, time.time()+60, 20)
                worker.assert_not_called()

    def test_guarded_epoch_horizon(self):
        with patch.dict(run.os.environ, ADAPTIVE_TARGET='24', CIFAR_SEARCH_DEADLINE=str(time.time()+600)):
            trainer = unittest.mock.Mock()
            run.StageLimit(None, None).on_fit_start(trainer, None)
            self.assertEqual(trainer.fit_loop.max_epochs, 24)
        self.assertAlmostEqual(model.lr_multiplier(0, 5, 60), .2)
        self.assertAlmostEqual(model.lr_multiplier(59, 5, 60), .05)
        self.assertGreater(model.lr_multiplier(23, 5, 60), model.lr_multiplier(39, 5, 60))

    def test_event_mix_empty_and_binary(self):
        x = torch.zeros(3, 8, 2048)
        labels = torch.tensor([[-1, 0], [-1, 1], [-1, 2]])
        mixed, _, weights = model.event_mix(x, labels, np.random.default_rng(42))
        self.assertTrue(torch.equal(mixed, x))
        self.assertTrue(torch.all(weights == 1))
        x[:, :, ::4] = 1
        a = model.event_mix(x, labels, np.random.default_rng(10))
        b = model.event_mix(x, labels, np.random.default_rng(10))
        for first, second in zip(a, b):
            self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.all((a[2] >= 0) & (a[2] <= 1)))

    def test_training_variants_and_clean_eval(self):
        name = study.engine.grid.TC
        with study.study_context(), redirect_stdout(io.StringIO()):
            for track, i in [('augmentation', 2), ('augmentation', 3), ('augmentation', 5),
                             ('regularization', 5), ('optimization', 5)]:
                r = study.recipes(name, track)[i]
                cfg = OmegaConf.create(study.plan_for(name, r, study.SEEDS[0])['config'])
                net = model.AdaptiveModel(cfg)
                setup = net.configure_optimizers()
                if r['cosine']:
                    self.assertIsInstance(setup['lr_scheduler']['scheduler'], torch.optim.lr_scheduler.LambdaLR)
                batch = ((torch.rand(2, 8, 2048) < .1).float(), torch.tensor([[-1, 3], [-1, 1]]),
                         torch.ones(2, 8, dtype=torch.long))
                with patch.object(net, 'log') as log:
                    loss = net.training_step(batch, 0)
                    self.assertTrue(any(c.args[0] == 'train_temporal_js' for c in log.call_args_list))
                    loss.backward()
                self.assertTrue(torch.isfinite(net.spatial_stem[0].weight.grad).all())
                with torch.no_grad(), patch.object(model, 'augment', side_effect=AssertionError):
                    net.eval()
                    self.assertTrue(torch.isfinite(net(batch[0])).all())
