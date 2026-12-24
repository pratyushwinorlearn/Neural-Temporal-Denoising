"""Capacity-matched framewise, recurrent and gated U-Nets."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

CONFIG = json.loads((Path(__file__).resolve().parents[1] / 'configs/experiment.json').read_text(encoding='utf-8'))
ARM_NAMES = tuple(CONFIG['arms'])
INPUTS = 12


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(.1, inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(.1, inplace=True))


class Denoiser(nn.Module):
    def __init__(self, arm, widths=CONFIG['widths'], hidden=CONFIG['hidden_channels']):
        super().__init__()
        if arm not in ARM_NAMES:
            raise ValueError(f'Unknown model {arm}')
        self.arm, self.hidden = arm, hidden
        self.recurrent, self.gated = arm != 'spatial', arm.startswith('gated')
        # All arms use the same weights and widths, including inactive history channels in the spatial control.
        size = INPUTS + 3 + hidden + 1
        self.encoder = nn.ModuleList(block(cin, cout) for cin, cout in zip((size, *widths[:-1]), widths))
        self.decoder = nn.ModuleList(block(cin + cout, cout) for cin, cout in zip(widths[:0:-1], widths[-2::-1]))
        self.output = nn.Conv2d(widths[0], 3 + hidden + 1, 1)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs, history):
        x = torch.cat((inputs, history), dim=1).contiguous(memory_format=torch.channels_last)
        skips = []
        for i, layer in enumerate(self.encoder):
            if i:
                x = F.max_pool2d(x, 2)
            x = layer(x)
            skips.append(x)
        for layer, skip in zip(self.decoder, reversed(skips[:-1])):
            x = layer(torch.cat((F.interpolate(x, scale_factor=2, mode='nearest'), skip), dim=1))
        x = self.output(x)
        return x[:, :3].float().sigmoid(), x[:, 3:-1].float().tanh(), x[:, -1:].float().sigmoid()


def sampling_grid(flow, safe):
    """Flow is current-to-previous in top-left pixel coordinates."""
    height, width = flow.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=flow.device, dtype=torch.float32),
                          torch.arange(width, device=flow.device, dtype=torch.float32), indexing='ij')
    x, y = x + flow[..., 0, :, :], y + flow[..., 1, :, :]
    inside = (x >= -1e-4) & (x <= width - 1 + 1e-4) & (y >= -1e-4) & (y <= height - 1 + 1e-4)
    grid = torch.stack((2 * x.clamp(0, width - 1) / (width - 1) - 1,
                        2 * y.clamp(0, height - 1) / (height - 1) - 1), dim=-1)
    return grid, safe & inside.unsqueeze(-3)


def warp(values, grid):
    return F.grid_sample(values.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)


def step(model, features, grid, valid, state=None, disable_history=False):
    if state is None or not model.recurrent or disable_history:
        history = features.new_zeros((features.shape[0], 3 + model.hidden + 1, *features.shape[-2:]))
        valid = torch.zeros_like(valid)
    else:
        context = warp(state, grid) * valid
        history = torch.cat((context, valid.float()), dim=1)
    prediction, hidden, gate = model(features, history)
    gate = gate * valid if model.gated else torch.zeros_like(gate)
    if model.gated:
        prediction = torch.lerp(prediction, history[:, :3], gate)
    return prediction, torch.cat((prediction, hidden), dim=1), gate


def rollout(model, inputs, grid, safe):
    if not model.recurrent:
        batch, time, _, height, width = inputs.shape
        flat = inputs.flatten(0, 1)
        history = flat.new_zeros((batch * time, 3 + model.hidden + 1, height, width))
        pred, _, _ = model(flat, history)
        return pred.reshape(batch, time, 3, height, width)
    preds, state = [], None
    for t in range(inputs.shape[1]):
        prediction, state, _ = step(model, inputs[:, t], grid[:, t], safe[:, t], state)
        preds.append(prediction)
    return torch.stack(preds, dim=1)


def display_torch(tone):
    return torch.where(tone <= .0031308, 12.92 * tone, 1.055 * tone.clamp_min(0) ** (1 / 2.4) - .055)


def objective(prediction, target, grid, valid, weight):
    residual = prediction - target
    recon = residual.abs().mean()
    temporal = recon.new_zeros(())
    if weight:
        prev = warp(residual[:, :-1].flatten(0, 1), grid[:, 1:].flatten(0, 1))
        mask = valid[:, 1:].flatten(0, 1)
        change = (residual[:, 1:].flatten(0, 1) - prev).abs()
        temporal = (change * mask).sum() / (3 * mask.sum().clamp_min(1))
    return recon + weight * temporal, recon.detach(), temporal.detach()
