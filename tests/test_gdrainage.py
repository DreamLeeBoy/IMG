"""Unit tests for the temporal Gaussian Drainage proposal."""
import math
import unittest

import torch

from model.losses import drainage_probability, gdrainage_loss
from model.layers import ConditionedPredictor


class TestGDrainage(unittest.TestCase):
    def test_matches_probability_formula(self):
        logits = torch.tensor([[0.3, -0.2, 0.7, 80.0],
                               [0.1, 0.4, -0.8, 0.9]], dtype=torch.float64)
        d = torch.tensor([0.1, -0.3], dtype=torch.float64)
        targets = torch.tensor([1, 2])
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
        sigma, alpha, beta = 0.25, 0.7, 1.4
        expected = []
        for row, z_d, target, m in zip(logits, d, targets, mask):
            valid = row[m]
            p = torch.softmax(torch.cat((valid, z_d[None])), dim=0)
            n = valid.numel()
            j = torch.arange(n)
            w = 1 - torch.exp(-0.5 * ((j - target).abs().double() /
                                     max(n - 1, 1) / sigma).square())
            p_j = p[:-1].sum() - p[target]
            p_j_g = (w * p[:-1]).sum()
            expected.append(torch.log1p(alpha * (p[-1] + p_j) / p[target]
                                       + beta * p_j_g / p[-1]))
        got = gdrainage_loss(logits, d, targets, mask, sigma, alpha, beta)
        torch.testing.assert_close(got, torch.stack(expected), rtol=1e-10, atol=1e-10)

    def test_far_error_penalized_more(self):
        near = torch.tensor([[2., 4., -1., -1., -1.]])
        far = torch.tensor([[2., -1., -1., -1., 4.]])
        d, target, mask = torch.tensor([0.]), torch.tensor([0]), torch.ones_like(near)
        a = gdrainage_loss(near, d, target, mask, bandwidth=0.4)
        b = gdrainage_loss(far, d, target, mask, bandwidth=0.4)
        self.assertGreater(b.item(), a.item())

    def test_padding_excluded_and_gradients(self):
        logits = torch.tensor([[1., 2., -1., 1000.]], requires_grad=True)
        d = torch.tensor([0.2], requires_grad=True)
        target = torch.tensor([1])
        mask = torch.tensor([[1, 1, 1, 0]])
        loss = gdrainage_loss(logits, d, target, mask)
        cropped = gdrainage_loss(logits[:, :3], d, target, mask[:, :3])
        torch.testing.assert_close(loss, cropped)
        pd = drainage_probability(logits, d, mask)
        torch.testing.assert_close(pd, drainage_probability(logits[:, :3], d, mask[:, :3]))
        loss.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())
        self.assertEqual(logits.grad[0, -1].item(), 0.0)
        self.assertNotEqual(d.grad.item(), 0.0)

    def test_single_position(self):
        z = torch.tensor([[1., 50.]], requires_grad=True)
        d = torch.tensor([0.], requires_grad=True)
        got = gdrainage_loss(z, d, torch.tensor([0]), torch.tensor([[1, 0]]))
        expected = math.log1p(math.exp(-1))
        self.assertAlmostEqual(got.item(), expected, places=6)
        got.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())

    def test_extreme_logits_are_finite(self):
        z = torch.tensor([[-1000., 1000., 100.]], requires_grad=True)
        d = torch.tensor([-800.], requires_grad=True)
        out = gdrainage_loss(z, d, torch.tensor([0]), torch.ones_like(z))
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())

    def test_zero_audio_selection_is_finite_and_zero_gradient(self):
        z = torch.tensor([[0., 2.], [2., 0.]], requires_grad=True)
        d = torch.tensor([0.5, 0.5], requires_grad=True)
        losses = gdrainage_loss(z, d, torch.tensor([0, 1]), torch.ones_like(z))
        boola = torch.zeros(2)
        selected = (boola * losses).sum() / (boola.sum() + 1e-6)
        self.assertEqual(selected.item(), 0.0)
        selected.backward()
        self.assertEqual(z.grad.abs().sum().item(), 0.0)
        self.assertEqual(d.grad.abs().sum().item(), 0.0)

    def test_bad_target_and_parameters(self):
        z = torch.zeros(1, 2)
        d = torch.zeros(1)
        with self.assertRaises(ValueError):
            gdrainage_loss(z, d, torch.tensor([1]), torch.tensor([[1, 0]]))
        with self.assertRaises(ValueError):
            gdrainage_loss(z, d, torch.tensor([0]), torch.ones_like(z), bandwidth=0)
        with self.assertRaises(ValueError):
            gdrainage_loss(z, d, torch.tensor([0]), torch.ones_like(z), beta=-1)

    def test_conditioned_predictor_closed_output_and_optional_heads(self):
        predictor = ConditionedPredictor(dim=8, num_heads=2, max_pos_len=8, drop_rate=0).eval()
        self.assertFalse(any('drainage' in key for key in predictor.state_dict()))
        x = torch.randn(2, 4, 8)
        mask = torch.tensor([[1., 1., 1., 1.], [1., 1., 0., 0.]])
        before = predictor(x, mask)
        predictor.enable_drainage(8)
        closed = predictor(x, mask)
        opened = predictor(x, mask, return_drainage=True)
        self.assertEqual(len(closed), 2)
        self.assertEqual(len(opened), 4)
        for old, new, open_logit in zip(before, closed, opened[:2]):
            torch.testing.assert_close(old, new)
            torch.testing.assert_close(new, open_logit)
        self.assertEqual(opened[2].shape, (2,))
        self.assertEqual(opened[3].shape, (2,))
        self.assertTrue(torch.isfinite(opened[2]).all())
        self.assertTrue(torch.isfinite(opened[3]).all())

    def test_masked_pool(self):
        x = torch.tensor([[[1., 3.], [3., 5.], [100., 100.]]])
        got = ConditionedPredictor._pool_for_drainage(x, torch.tensor([[1, 1, 0]]))
        torch.testing.assert_close(got, torch.tensor([[2., 4.]]))


if __name__ == '__main__':
    unittest.main()
