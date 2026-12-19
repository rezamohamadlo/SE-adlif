"""User-run search contracts, including synthetic model forward and backward."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

from scripts import run_cifar10dvs_model_search as search


def fake_screen(model):
    return [dict(recipe=r, validation_accuracy=(i+1)/100, validation_ce=1.,
                 trial=search.digest(r)[:16], model=model, seed=search.SEEDS[0])
            for i, r in enumerate(search.initial())]


class SearchContracts(unittest.TestCase):
    def test_six_models_and_no_test(self):
        self.assertCountEqual(search.MODELS, set(search.grid.MODELS)-{search.grid.DTH})
        for model in search.MODELS:
            cfg = search.build_plan(model, search.initial()[0], 2027)['config']
            self.assertFalse(cfg['run_test'])
            self.assertIsNone(cfg['init_ckpt_path'])
            self.assertEqual(cfg['dataset']['split_seed'], 42)
            self.assertEqual(cfg['dataset']['augmentation_seed'], 2027)
            self.assertEqual(cfg['cifar10dvs_mixup_alpha'], 0.05)
            self.assertEqual(cfg['dataset']['_target_'], search.control()['dataset']['_target_'])
        for model, seed in [(search.grid.DTH, 2027), (search.grid.MT, 123)]:
            with self.assertRaises(ValueError):
                search.build_plan(model, search.initial()[0], seed)

    def test_unique_refinements_and_frozen_control(self):
        rows = fake_screen(search.grid.MT)
        for i in range(len(rows)):
            rows[i]['validation_accuracy'] += .5
            new = search.refine(rows)
            self.assertEqual(len(new), 6)
            self.assertEqual(len({search.digest(c) for c in search.initial()+new}), 22)
            for candidate in new:
                search.validate_recipe(candidate)
            rows[i]['validation_accuracy'] -= .5
        with self.assertRaises(ValueError):
            search.shortlist(rows)
        trial_rows = [dict(rows[-1], trial=search.digest(c)[:16], recipe=c) for c in new]
        shortlist = search.shortlist(rows+trial_rows)
        self.assertEqual(shortlist[0], rows[0])
        self.assertEqual(len(shortlist), 4)

    def test_selection_only_uses_complete_repeats(self):
        candidates = fake_screen(search.grid.MT)[:4]
        repeats = [dict(row, seed=seed, validation_accuracy=.8-.1*i, selected_epoch=32, best_checkpoint='example')
                   for seed in search.SEEDS[1:] for i, row in enumerate(candidates)]
        result = search.selection(search.grid.MT, candidates, repeats)
        self.assertEqual(result['selected']['trial'], candidates[0]['trial'])
        with self.assertRaises(ValueError):
            search.selection(search.grid.MT, candidates, repeats[:-1])

    def test_resume_cannot_reset_time_budget(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/'queue'
            start = time.time()-1200
            limit = search.open_budget(path, search.PAIRS[2], start)
            self.assertAlmostEqual(limit-start, 18*3600, places=4)
            self.assertEqual(search.open_budget(path, search.PAIRS[2], time.time()), limit)
            with self.assertRaises(ValueError):
                search.open_budget(path, search.PAIRS[3], time.time())
            with self.assertRaises(search.DeadlineReached), patch.object(search, 'inspect', return_value='new'), \
                    patch.object(search.subprocess, 'run') as worker:
                plan = search.build_plan(search.grid.MT, search.initial()[0], 2027)
                search.run_trial(plan, time.time()+30, 20)
            worker.assert_not_called()

    def test_training_paths_and_optimizer(self):
        for model, index in [(search.grid.MT, 0), (search.grid.TC, 1), (search.grid.TC, 13)]:
            cfg = OmegaConf.create(search.build_plan(model, search.initial()[index], 2027)['config'])
            with redirect_stdout(io.StringIO()):
                network = search.SearchModel(cfg)
            optimizer = network.configure_optimizers()['optimizer']
            if index == 13:
                self.assertIsInstance(optimizer, torch.optim.AdamW)
                self.assertEqual([g['weight_decay'] for g in optimizer.param_groups], [.02, 0])
            else:
                self.assertIsInstance(optimizer, torch.optim.Adam)
            batch = torch.rand(2, 8, 2048), torch.tensor([[-1, 1], [-1, 2]]), torch.ones(2, 8, dtype=torch.long)
            with patch.object(network, 'log') as log, patch.object(network, 'log_dict'), \
                    patch.object(network, 'forward', wraps=network.forward) as forward:
                loss = network.training_step(batch, 0)
                self.assertEqual(forward.call_count, 1)
                self.assertEqual(any(c.args[0]=='train_temporal_js' for c in log.call_args_list), model==search.grid.TC)
                loss.backward()
                self.assertTrue(torch.isfinite(network.spatial_stem[0].weight.grad).all())
