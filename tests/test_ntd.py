"""CPU checks for causal reprojection and frozen splits."""

import unittest

import numpy as np
import torch

from ntd.corpus import MANIFEST, SEQUENCES, specs
from ntd.model import ARM_NAMES, Denoiser, objective, sampling_grid, step, warp
from ntd.train import extract


class ReprojectionTests(unittest.TestCase):
    def test_zero_motion_identity(self):
        picture = torch.arange(30, dtype=torch.float32).reshape(1, 1, 5, 6)
        flow = torch.zeros(1, 2, 5, 6)
        grid, safe = sampling_grid(flow, torch.ones(1, 1, 5, 6, dtype=torch.bool))
        torch.testing.assert_close(warp(picture, grid), picture)
        self.assertTrue(safe.all())

    def test_both_motion_axes_and_crop(self):
        previous = torch.zeros((1, 1, 7, 9))
        previous[0, 0, 3, 2] = 1
        flow = torch.zeros(1, 2, 7, 9)
        flow[:, 0] = -2
        flow[:, 1] = 1
        declared = torch.ones(1, 1, 7, 9, dtype=torch.bool)
        declared[..., 3, 5] = False
        grid, safe = sampling_grid(flow, declared)
        projected = warp(previous, grid) * safe
        torch.testing.assert_close(projected[0, 0, 2, 4], torch.tensor(1.))
        self.assertEqual(int((projected > .01).sum()), 1)
        self.assertTrue(not safe[..., :2].any() and not safe[..., -1, :].any())
        self.assertFalse(safe[0, 0, 3, 5])

    def test_cut_zeroes_effective_history(self):
        model = Denoiser('gated', widths=(4, 8), hidden=2).eval()
        rgb = torch.rand(1, 12, 16, 16)
        cut = torch.zeros(1, 1, 16, 16, dtype=torch.bool)
        grid, safe = sampling_grid(torch.zeros(1, 2, 16, 16), cut)
        state = torch.rand(1, 5, 16, 16)
        before, after = step(model, rgb, grid, safe, None), step(model, rgb, grid, safe, state)
        torch.testing.assert_close(before[0], after[0])
        torch.testing.assert_close(before[1], after[1])
        self.assertFalse(after[2].any())

    def test_masked_temporal_loss(self):
        pred = torch.zeros(1, 3, 3, 4, 4)
        truth = torch.ones_like(pred)
        pred[:, 1] = 1
        mask = torch.zeros(1, 3, 1, 4, 4, dtype=torch.bool)
        grid, safe = sampling_grid(torch.zeros(1, 3, 2, 4, 4), mask)
        loss, recon, temporal = objective(pred, truth, grid, safe, 1)
        self.assertEqual(temporal.item(), 0)
        torch.testing.assert_close(loss, recon)


class CorpusTests(unittest.TestCase):
    def test_family_split_isolation(self):
        splits = [{s['family'] for s in specs(split)} for split in ('train', 'validation', 'test')]
        self.assertEqual([len(specs(s)) for s in ('train', 'validation', 'test')], [25, 5, 10])
        self.assertEqual(len(set.union(*splits)), sum(map(len, splits)))
        self.assertEqual(len(SEQUENCES), 40)
        self.assertTrue(all(SEQUENCES[seq]['split'] != 'test' for seq in MANIFEST['pilot_sources']))
        self.assertTrue(all(SEQUENCES[seq]['split'] == 'test' for seq in MANIFEST['showcase']))

    def test_crop_input_is_target_independent(self):
        data = np.zeros((3, 9, 9, 20), np.float16)
        guide = np.zeros((3, 9, 9, 2), np.float32)
        safe = np.ones((3, 9, 9), bool)
        a, y, flow, mask = extract((data, guide, safe), 2, rows=slice(2, 7), cols=slice(2, 7))
        data[..., 9:12] = 99
        b, updated, _, _ = extract((data, guide, safe), 2, rows=slice(2, 7), cols=slice(2, 7))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(y, updated))
        self.assertEqual(a.shape, (3, 5, 5, 12))
        self.assertEqual(flow.shape, (3, 5, 5, 2))
        self.assertFalse(mask[0].any())
        self.assertTrue(mask[1:].all())

    def test_model_parameter_budget(self):
        totals = {sum(p.numel() for p in Denoiser(arm).parameters()) for arm in ARM_NAMES}
        self.assertEqual(len(totals), 1)
        self.assertTrue(2_000_000 <= totals.pop() <= 5_000_000)


if __name__ == '__main__':
    unittest.main()
