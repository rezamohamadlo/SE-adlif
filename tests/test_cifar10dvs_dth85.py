"""User-run checks for the DTH search, including synthetic forward/backward passes."""

from copy import deepcopy
import time
import unittest

import numpy as np
from omegaconf import OmegaConf
import torch

from scripts.cifar10dvs_dth48.model import DTH48
from scripts.cifar10dvs_dth85 import model, run, study


class SearchTests(unittest.TestCase):
    def test_allocation_and_promotion(self):
        study.validate_study()
        jobs = []
        for track in study.TRACKS:
            screen = run.screen_jobs(track)
            rows = [dict(trial=name, seed=seed, tail_mean=i / 10, tail_ce=1.,
                         status='verified', completed_epochs=study.EPOCHS)
                    for i, (name, seed) in enumerate(screen)]
            selected = run.screen_decision(track, rows)['selected']
            self.assertEqual(selected, [screen[-1][0], screen[-2][0]])
            with self.assertRaises(ValueError):
                run.screen_decision(track, rows[:-1])
            jobs.extend([study.control_job(track), *screen, *run.confirm_jobs(selected)])
        self.assertEqual(len(set(jobs)), 48)
        self.assertEqual([s for name, s in jobs if name == 'control'], list(study.REPEATS))

    def test_confirmation_minimum_and_identity(self):
        rows = [dict(trial='control', seed=seed, recipe=study.RECIPES['control'],
                     source_sha256=study.source_hash(), cache_sha256=study.CACHE, model=study.MODEL,
                     completed_epochs=study.EPOCHS, status='verified', clean_train_accuracy=1.,
                     gap_pp=15., validation_accuracy=float(np.float32(h / 1800)), validation_ce=.8)
                for h, seed in zip((1529, 1530, 1531), study.REPEATS)]
        self.assertTrue(run.summarize('control', rows)['reached_minimum'])
        rows[0]['validation_accuracy'] = 1528 / 1800
        self.assertFalse(run.summarize('control', rows)['reached_minimum'])
        for change in (dict(seed=study.SCREEN), dict(cache_sha256='wrong'), dict(seed=study.REPEATS[1])):
            with self.assertRaises(ValueError):
                run.summarize('control', [dict(rows[0], **change), *rows[1:]])

    def test_augmentation(self):
        x = torch.rand(4, 1, 2 * 48**2).expand(-1, 10, -1).contiguous()
        rng = np.random.default_rng(31)
        opt = OmegaConf.create(study.RECIPES['strong_tet_mix'])
        z = model.geometric(x, rng, opt)
        mixed, soft = model.cutmix(z, torch.eye(4), rng)
        torch.testing.assert_close(mixed[:, :1].expand_as(mixed), mixed)
        torch.testing.assert_close(soft.sum(1), torch.ones(4))
        self.assertTrue((soft >= 0).all())
        torch.testing.assert_close(model.encode(x, 'context')[:, 0], x[:, 0].log1p())

    def test_control_and_encoder(self):
        with study.study_context(time.time()):
            ctrl = study.plan_for('control', study.REPEATS[0])['config']
            changed = deepcopy(ctrl)
            changed['run_test'] = True
            with self.assertRaises(ValueError):
                study.validate_worker(changed)
            cfg = study.plan_for('combined_tet_event', study.SCREEN)['config']
        x = torch.rand(2, 10, 2 * 48**2)
        ref = DTH48(OmegaConf.create(ctrl)).eval()
        replica = model.SearchDTH(OmegaConf.create(ctrl)).eval()
        replica.load_state_dict(ref.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(ref(x), replica(x), rtol=0, atol=0)
        net = model.SearchDTH(OmegaConf.create(cfg))
        optimizer = net.configure_optimizers()['optimizer']
        self.assertEqual([g['weight_decay'] for g in optimizer.param_groups], [.02, 0.])
        logits = net(x)
        self.assertEqual(tuple(logits.shape), (2, 10, 10))
        model.objective(logits, torch.eye(10)[:2], net.hparams.cfg.dth48).backward()
        for p in (net.encoder[0].conv.weight, net.l1.threshold_logits, net.l2.threshold_logits):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == '__main__':
    unittest.main()
