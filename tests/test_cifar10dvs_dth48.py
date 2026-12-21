"""User-run contracts. Includes synthetic model forward and backward passes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from scripts.cifar10dvs_dth48 import data, model, run, study


class Pilot(unittest.TestCase):
    def test_validation_target_includes_both_endpoints(self):
        for score, expected in ((.8399, 'below'), (.84, 'within'), (.86, 'within'), (.8601, 'above')):
            self.assertEqual(run.target_status(score), expected)

    def test_schedule_and_guards(self):
        jobs = [study.assignments(track) for track in study.TRACKS]
        self.assertCountEqual([job for queue in jobs for job in queue],
                              [(r, s) for r in study.RECIPES for s in study.SEEDS])
        for queue in jobs:
            self.assertCountEqual([r for r, _ in queue], study.RECIPES)
            self.assertEqual([s for _, s in queue], list(study.SEEDS))
        plan = study.plan_for('tet', study.SEEDS[0], 'b' * 64)
        self.assertFalse(plan['config']['run_test'])
        with self.assertRaises(ValueError):
            study.validate_config(dict(plan['config'], run_test=True))
        with self.assertRaises(ValueError):
            run.rank([])

    def test_refuse_binary_substitution_or_test(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                data.open_cache(Path(tmp), study.MANIFEST)
        with self.assertRaises(ValueError):
            data.CountSplit(None, [], 'test')

    def test_mixing_and_roll(self):
        x = torch.zeros(4, data.STEPS, data.WIDTH)
        x[:, :, 42] = 3
        shifted = model.spatial(x, np.random.default_rng(42), 5, .5)
        torch.testing.assert_close(x.sum(-1), shifted.sum(-1))
        torch.testing.assert_close(shifted, shifted[:, :1].expand_as(shifted))
        labels = torch.eye(4)
        for values in (shifted, torch.zeros_like(x)):
            mixed, soft = model.event_mix(values, labels, np.random.default_rng(1))
            self.assertEqual(mixed.shape, x.shape)
            torch.testing.assert_close(soft.sum(1), torch.ones(4))
            self.assertTrue((soft >= 0).all())
            if values.sum() == 0:
                torch.testing.assert_close(soft, labels)

    def test_temporal_loss_and_gradients(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            for name in study.RECIPES:
                opt = OmegaConf.create(study.recipe(name))
                logits = torch.randn(4, data.STEPS, 10, device=device, requires_grad=True)
                targets = torch.arange(4, device=device, dtype=torch.int32).long()
                loss = model.objective(logits, F.one_hot(targets, 10).float(), opt)
                if opt.tet:
                    temporal = torch.stack([F.cross_entropy(t, targets) for t in logits.unbind(1)]).mean()
                    expected = .999 * temporal + .001 * (logits - 1).square().mean()
                else:
                    expected = F.cross_entropy(logits.mean(1), targets)
                torch.testing.assert_close(loss, expected)
                loss.backward()
                self.assertTrue(torch.isfinite(logits.grad).all())

    def test_dth_path(self):
        cfg = study.plan_for('tet_eventmix', study.SEEDS[0], 'c' * 64)['config']
        cfg = OmegaConf.create(cfg)
        network = model.DTH48(cfg)
        x = torch.rand(2, data.STEPS, data.WIDTH)
        logits = network(x)
        self.assertEqual(tuple(logits.shape), (2, data.STEPS, 10))
        model.objective(logits, torch.eye(10)[:2], cfg.dth48).backward()
        for parameter in (network.encoder[0].conv.weight, network.l1.threshold_logits,
                          network.l2.threshold_logits, network.out_layer.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == '__main__':
    unittest.main()
