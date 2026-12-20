"""User-run checks. Synthetic tensors only, no dataset or checkpoint access."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

import cifar10dvs_comparison as study
import runner
from measure_run_costs import include_pooled_stem
from models.pl_module import build_training_model
from scripts.run_cifar10dvs_input_search import DTHWithMixup


def configuration(model):
    frozen = study.frozen_config()
    with study.protocol(runner, frozen) as settings:
        plan = study.plan_job(runner, settings, frozen, model, 123, inspect=False)
    return OmegaConf.create(plan['config'])


class ComparisonTests(unittest.TestCase):
    def test_schedule(self):
        queues = [study.jobs(pc) for pc in (1, 2, 3)]
        self.assertEqual(list(map(len, queues)), [12, 12, 11])
        self.assertCountEqual(sum(queues, []), [(m, s) for m in study.MODELS for s in (42, 123, 456, 789, 1011)])
        for queue in queues:
            for model, seed in queue:
                parent = study.PARENTS.get(model)
                if parent in (study.MT, study.DTH):
                    self.assertIn((parent, seed), queue)

    def test_shared_contract_and_registry(self):
        before = runner.SEEDS, runner.PROTOCOL, runner.RUN_LOGDIR
        for model in study.MODELS:
            cfg = configuration(model)
            self.assertTrue(cfg.run_test)
            self.assertEqual(cfg.dataset.split_seed, 42)
            self.assertEqual(cfg.cifar10dvs_comparison, 'cifar10dvs_selected_v1')
            self.assertEqual(cfg.n_epochs, 40 if model == study.DTH else 60)
            self.assertEqual(cfg.lr, 0.005 if model in (study.REFERENCE, study.TC, 'SA_MT_SE_adLIF') else 0.003)
            self.assertEqual(cfg.cifar10dvs_mixup_alpha,
                             {'AMT_SE_adLIF': 0.1, 'LT_DTH_SE_adLIF': 0.2}.get(model, 0.05))
            self.assertIsNone(cfg.init_ckpt_path)
            self.assertIsNone(cfg.ckpt_path)
            self.assertFalse(cfg.early_stopping)
            self.assertEqual(cfg.dataset.batch_size, 128)
            self.assertEqual(cfg.dataset.augmentation_seed, 123)
            with redirect_stdout(io.StringIO()):
                network = build_training_model(cfg)
            self.assertIsInstance(network, DTHWithMixup)
            setup = network.configure_optimizers()
            opt = setup['optimizer']
            self.assertIs(setup['lr_scheduler']['scheduler'].optimizer, opt)
            if model == study.MT:
                self.assertIsInstance(opt, torch.optim.AdamW)
                self.assertEqual([group['weight_decay'] for group in opt.param_groups], [0.02, 0.0])
                self.assertEqual({id(p) for p in opt.param_groups[0]['params']},
                                 {id(network.spatial_stem[i].weight) for i in (0, 2)})
            else:
                self.assertIsInstance(opt, torch.optim.Adam)
            self.assertEqual(network.stem_macs_per_frame(), 16**2 * 9 * (2*16 + 16*32))
            cfg.lr *= 2
            with self.assertRaises(ValueError):
                study.validate_plan(OmegaConf.to_container(cfg), study.frozen_config(), model, 123)
        self.assertEqual(before, (runner.SEEDS, runner.PROTOCOL, runner.RUN_LOGDIR))

    def test_mixed_tc_single_forward_and_ordinary_inference(self):
        cfg = configuration(study.TC)
        with redirect_stdout(io.StringIO()):
            model = build_training_model(cfg)
        x = torch.rand(2, 8, 2048)
        labels = torch.tensor([[-1, 1], [-1, 3]], dtype=torch.long)
        blocks = torch.ones(2, 8, dtype=torch.long)
        logged = {}
        def log(name, value, **kwargs):
            logged[name] = value
        with patch.object(model, 'log', side_effect=log), patch.object(model, 'forward', wraps=model.forward) as forward:
            loss = model.training_step((x, labels, blocks), 0)
            self.assertEqual(forward.call_count, 1)
            torch.testing.assert_close(loss, logged['train_loss'] + 0.1 * logged['train_temporal_js'])
            loss.backward()
            self.assertTrue(torch.isfinite(model.spatial_stem[0].weight.grad).all())
        model.eval()
        with torch.no_grad(), patch('scripts.run_cifar10dvs_input_search.mixup_batch', side_effect=AssertionError):
            torch.testing.assert_close(model(x), model(x))

    def test_convolution_accounting(self):
        cfg = configuration(study.DTH)
        with redirect_stdout(io.StringIO()):
            model = build_training_model(cfg)
        metrics = dict(totals=dict(samples=1000, padded_sample_timesteps=48000),
                       nonmatrix_scalar_operations_by_kind={}, nonmatrix_ops_per_sample=0,
                       dense_gflops_test_padded=0, arithmetic_gflops_test_padded=0, logical_gops_test_padded=0)
        include_pooled_stem(metrics, model, 48)
        self.assertEqual(metrics['stem_macs_per_sample'], 48 * 16**2 * 9 * (2*16 + 16*32))
        self.assertEqual(metrics['nonmatrix_ops_per_sample'], 48 * (48*16**2 + 3*32*8**2))
        self.assertGreater(metrics['logical_gops_test_padded'], metrics['dense_gflops_test_padded'])
