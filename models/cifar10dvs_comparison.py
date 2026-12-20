"""Use the PC3 recording Mixup implementation on every registered hidden cell."""

from functional.temporal_consistency import temporal_js_loss
from scripts.run_cifar10dvs_input_search import DTHWithMixup
from scripts.run_cifar10dvs_optimization_search import OptimizedPooledDTH


class ComparisonModel(DTHWithMixup, OptimizedPooledDTH):
    # Despite the historical name, the stem delegates both cell choices to MLPSNN.
    # Preserve the exact PC3 initialization, dropout, pairing and weighted CE.
    def __init__(self, cfg):
        from cifar10dvs_comparison import VERSION
        if (cfg.cifar10dvs_comparison != VERSION
                or cfg.dataset._target_ != 'datasets.cifar10dvs_comparison.ComparisonCIFAR10DVS'
                or cfg.get('training_objective', 'classification') not in
                ('classification', 'mt_temporal_consistency_v1')):
            raise ValueError('Unsupported CIFAR10-DVS comparison configuration')
        super().__init__(cfg)

    def stem_macs_per_frame(self):
        # Both registered convolutions produce a 16x16 map before max pooling.
        return 16 * 16 * sum(self.spatial_stem[i].weight.numel() for i in (0, 2))

    def training_step(self, batch, batch_idx):
        cfg = self.hparams.cfg
        if cfg.get('training_objective') != 'mt_temporal_consistency_v1':
            return super().training_step(batch, batch_idx)

        # Capture the single mixed forward for the MT-TC term. No second
        # stochastic pass. Both members have the same valid, constant-label window mask.
        outputs = []
        with self.register_forward_hook(lambda module, args, result: outputs.append(result)):
            supervised = super().training_step(batch, batch_idx)
        frames, = outputs
        _, targets, block_idx = batch
        tc = cfg.temporal_consistency
        js = temporal_js_loss(frames, targets, block_idx, tc.window, self.ignore_target_idx)
        total = supervised + tc.weight * js
        self.log('train_temporal_js', js, on_step=True, on_epoch=True, batch_size=len(targets))
        self.log('train_total_loss', total, on_step=True, on_epoch=True, batch_size=len(targets))
        return total
