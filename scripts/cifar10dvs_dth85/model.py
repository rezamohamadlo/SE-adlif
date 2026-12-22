"""Training-only augmentation and optional spiking encoder changes for DTH."""

import numpy as np
import torch
import torch.nn.functional as F

from scripts.cifar10dvs_dth48.model import DTH48, SIDE, STEPS, event_mix, objective, spatial


def geometric(x, rng, opt):
    """Choose a rotation, shear, zoom or cutout independently for each recording."""
    if opt.geometry == 'none':
        return x
    images = x.reshape(len(x), -1, SIDE, SIDE)
    kind = rng.integers(4, size=len(x))
    magnitude = rng.uniform(-1, 1, size=len(x))
    angle = np.deg2rad((kind == 0) * magnitude * opt.degrees)
    shear = (kind == 1) * magnitude * opt.shear
    scale = 1 / (1 + (kind == 2) * magnitude * opt.zoom)
    theta = np.zeros((len(x), 2, 3), dtype=np.float32)
    theta[:, 0, 0] = theta[:, 1, 1] = np.cos(angle) * scale
    theta[:, 0, 1] = shear - np.sin(angle)
    theta[:, 1, 0] = np.sin(angle)
    grid = F.affine_grid(x.new_tensor(theta), images.shape, align_corners=False)
    images = F.grid_sample(images, grid, mode='nearest', padding_mode='zeros', align_corners=False)
    length = ((kind == 3) * rng.integers(1, opt.cutout + 1, size=len(x)))[:, None, None]
    y, z = rng.integers(SIDE, size=(2, len(x), 1, 1))
    yy, xx = np.ogrid[:SIDE, :SIDE]
    y0, x0 = y - length // 2, z - length // 2
    erase = (yy >= y0) & (yy < y0 + length) & (xx >= x0) & (xx < x0 + length)
    return images.masked_fill(torch.as_tensor(erase, device=x.device)[:, None], 0).reshape_as(x)


def cutmix(x, labels, rng):
    """One spatial patch across all frames. Use its actual area after clipping."""
    side = max(1, round(SIDE * np.sqrt(rng.random())))
    y, z = rng.integers(SIDE, size=2) - side // 2
    y0, x0 = max(y, 0), max(z, 0)
    y1, x1 = min(y + side, SIDE), min(z + side, SIDE)
    order = torch.as_tensor(rng.permutation(len(x)), device=x.device)
    images = x.reshape(len(x), -1, SIDE, SIDE)
    mixed = images.clone()
    mixed[:, :, y0:y1, x0:x1] = images[order, :, y0:y1, x0:x1]
    alpha = float((y1 - y0) * (x1 - x0)) / SIDE**2
    return mixed.reshape_as(x), (1 - alpha) * labels + alpha * labels[order]


def encode(x, mode):
    if mode == 'raw':
        return x
    if mode == 'sqrt':
        return x.sqrt()
    if mode == 'log':
        return x.log1p()
    if mode == 'context':
        # Integrate the previous bin without wrapping the end into the first frame.
        previous = F.pad(x[:, :-1], (0, 0, 1, 0))
        return (x + .5 * previous).log1p()
    raise ValueError(f'Unknown event representation {mode}')


class SearchDTH(DTH48):
    def forward(self, inputs):
        opt = self.hparams.cfg.dth48
        x = encode(inputs, opt.encoding)
        if not (opt.residual or opt.channel_drop):
            return super().forward(x)
        x = x.reshape(-1, 2, SIDE, SIDE)
        for i in range(0, len(self.encoder), 3):
            first = self.encoder[i](x)
            second = self.encoder[i + 1](first)
            x = self.encoder[i + 2](first + second if opt.residual else second)
            if self.training and opt.channel_drop:
                # One channel mask per recording, held fixed across all ten bins.
                mask = F.dropout(x.new_ones((len(inputs), 1, x.shape[1], 1, 1)), p=opt.channel_drop)
                x = (x.unflatten(0, (-1, STEPS)) * mask).flatten(0, 1)
        features = x.reshape(len(inputs), STEPS, -1)
        features = self.recurrent_block(features, self.l1, self.norms[0])
        features = self.recurrent_block(features, self.l2, self.norms[1])
        return F.linear(features, self.out_layer.weight, self.out_layer.bias)

    def configure_optimizers(self):
        cfg = self.hparams.cfg
        if not cfg.dth48.weight_decay:
            return super().configure_optimizers()
        # Restrict decoupled decay to the convolution kernels, preserving DTH dynamics.
        kernels = [m.weight for m in self.encoder.modules() if isinstance(m, torch.nn.Conv2d)]
        selected = {id(p) for p in kernels}
        rest = [p for p in self.parameters() if id(p) not in selected]
        optimizer = torch.optim.AdamW([dict(params=kernels, weight_decay=cfg.dth48.weight_decay),
                                       dict(params=rest, weight_decay=0.)], lr=cfg.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.n_epochs, eta_min=cfg.scheduler_min_lr)
        return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=scheduler, interval='epoch'))

    def training_step(self, batch, batch_idx):
        cfg = self.hparams.cfg
        opt = cfg.dth48
        if opt.name == 'control':
            return super().training_step(batch, batch_idx)
        x, targets, blocks = batch
        if (targets.shape != (len(x), 2) or not torch.all(targets[:, 0] == -1)
                or not torch.all(blocks == 1)):
            raise ValueError('Expected a full recording with one label')
        rng = np.random.default_rng(np.random.SeedSequence([cfg.random_seed, self.current_epoch, batch_idx]))
        x = geometric(spatial(x, rng, opt.roll, opt.flip), rng, opt)
        labels = F.one_hot(targets[:, 1].long(), self.output_size).float()
        draw = rng.random()
        if draw < opt.event_mix:
            x, labels = event_mix(x, labels, rng)
        elif draw < opt.event_mix + opt.cutmix:
            x, labels = cutmix(x, labels, rng)
        logits = self(x).float()
        loss = objective(logits, labels, opt)
        pred = logits.mean(1).argmax(-1, keepdim=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=len(x))
        self.log('train_acc', labels.gather(1, pred).mean(), on_step=True, on_epoch=True, batch_size=len(x))
        return loss
