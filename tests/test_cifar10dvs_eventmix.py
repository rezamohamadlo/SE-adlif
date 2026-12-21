"""User-run contracts. Includes synthetic model forward and backward passes."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

from scripts.cifar10dvs_eventmix import model, run, study


def record(m, recipe, seed, acc):
    return dict(model=m, recipe=recipe, trial=study.engine.digest(recipe)[:16], seed=seed,
                completed_epochs=60, status='verified', validation_accuracy=acc, validation_ce=1.,
                tail_mean=acc, tail_ce=1., clean_train_accuracy=.8, gap_pp=100*(.8-acc))


class EventMixContracts(unittest.TestCase):
    def config(self, track, idx, m=study.MODELS[0]):
        with study.study_context():
            recipe = study.recipes(m, track)[idx] if idx is not None else study.control(m, track)
            plan = study.plan_for(m, recipe, study.REPEATS[0])
            self.assertEqual(run.worker_recipe(plan['config']), recipe)
            return OmegaConf.create(plan['config'])

    def test_scoped_plans_and_no_test(self):
        study.validate_study()
        self.assertEqual([run.count_jobs(t) for t in study.TRACKS], [48, 42, 48])
        original = study.engine.VERSION
        with study.study_context():
            paths = set()
            for m in study.MODELS:
                for t in study.TRACKS:
                    base = study.control(m, t)
                    with self.assertRaises(ValueError):
                        study.plan_for(m, base, study.SCREENS[0])
                    plan = study.plan_for(m, base, study.REPEATS[0])
                    self.assertNotIn(plan['directory'], paths)
                    paths.add(plan['directory'])
                    self.assertFalse(plan['config']['run_test'])
                    self.assertEqual(plan['config']['dataset']['split_seed'], 42)
                    with self.assertRaises(ValueError):
                        run.worker_recipe(dict(plan['config'], run_test=True))
        self.assertEqual(original, study.engine.VERSION)

    def test_count_identity_and_missing_cache(self):
        cfg = self.config('input', 2, study.MODELS[1])
        self.assertEqual(cfg.dataset._target_, study.COUNT_TARGET)
        self.assertEqual(cfg.adaptive.event_mix, .5)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run.count_input(Path(tmp), {}, {}, build=False)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_recording_coherent_transform(self):
        cfg = self.config('input', 4)
        x = torch.zeros(3, 5, 2048)
        x[:, :, 200:400] = x[:, :, 1224:1424] = 1.
        y = model.transform(x, cfg, 1, 0)
        self.assertTrue(torch.equal(y, model.transform(x, cfg, 1, 0)))
        self.assertTrue(torch.equal(y[:, 0], y[:, -1]))
        self.assertTrue(torch.equal(y[:, :, :1024], y[:, :, 1024:]))
        self.assertTrue((y == 1).any())

    def test_screen_requires_two_seeds_and_ignores_peak(self):
        m, t = study.MODELS[0], 'encoder'
        choices = study.recipes(m, t)
        rows = [[record(m, r, seed, .60+i/100) for seed in study.SCREENS]
                for i, r in enumerate(choices)]
        rows[0][0]['validation_accuracy'] = .99
        self.assertEqual(run.screen(m, t, rows)['selected'], choices[-1])
        rows[0].pop()
        with self.assertRaises(ValueError):
            run.screen(m, t, rows)

    def test_control_can_outperform_finalist(self):
        m, t = study.MODELS[1], 'temporal'
        def summary(recipe, acc):
            rows = [record(m, recipe, s, acc) for s in study.REPEATS]
            return run.summarize(m, recipe, rows, study.REPEATS)
        control = summary(study.control(m, t), .64)
        candidate = summary(study.recipes(m, t)[0], .62)
        self.assertFalse(run.compare(candidate, control)['higher_validation'])
        control['runs'][0]['seed'] = 1
        with self.assertRaises(ValueError):
            run.compare(candidate, control)

    def test_residual_shapes_and_ema_restore(self):
        batch = ((torch.rand(2, 8, 2048) < .1).float(), torch.tensor([[-1, 3], [-1, 2]]),
                 torch.ones(2, 8, dtype=torch.long))
        with redirect_stdout(io.StringIO()):
            for track, i in [('encoder', 0), ('encoder', 3), ('temporal', 4)]:
                cfg = self.config(track, i, study.MODELS[2])
                net = model.EventMixModel(cfg)
                with patch.object(net, 'log'):
                    loss = net.training_step(batch, 0)
                    loss.backward()
                self.assertTrue(torch.isfinite(net.spatial_stem[0].weight.grad).all())
                if track == 'temporal':
                    name, key = net.ema_names[0]
                    before = getattr(net, key).clone()
                    net.on_train_batch_end(None, batch, 0)
                    self.assertEqual(int(net.ema_updates), 1)
                    self.assertTrue(torch.allclose(getattr(net, key),
                                                   before.lerp(dict(net.named_parameters())[name], .01)))
                    saved = deepcopy(net.state_dict())
                    restored = model.EventMixModel(cfg)
                    restored.load_state_dict(saved, strict=True)
                    with torch.no_grad():
                        net.eval()
                        restored.eval()
                        reference = net(batch[0])
                        restored.spatial_stem[0].weight.zero_()
                        self.assertTrue(torch.allclose(restored(batch[0]), reference))
                        self.assertEqual(int(restored.spatial_stem[0].weight.count_nonzero()), 0)
