"""Tests for the original, distance-free temporal Drainage loss."""
import math
import unittest
from types import SimpleNamespace

import torch

from model.losses import (
    drainage_loss, drainage_mode, drainage_probability, gaussian_cdl_loss,
)
from model.layers import ConditionedPredictor


class TestDrainage(unittest.TestCase):
    def test_original_paper_formula(self):
        z = torch.tensor([[0.3, -0.2, 0.7, 80.0],
                          [0.1, 0.4, -0.8, 0.9]], dtype=torch.float64)
        d = torch.tensor([0.1, -0.3], dtype=torch.float64)
        targets = torch.tensor([1, 2])
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
        alpha, beta = 0.7, 1.4
        expected = []
        for logits, zd, target, valid in zip(z, d, targets, mask):
            p = torch.softmax(torch.cat((logits[valid], zd[None])), dim=0)
            pt = p[target]
            pd = p[-1]
            pj = p[:-1].sum() - pt
            expected.append(torch.log1p(alpha * (pd + pj) / pt + beta * pj / pd))
        got = drainage_loss(z, d, targets, mask, alpha=alpha, beta=beta)
        torch.testing.assert_close(got, torch.stack(expected), rtol=1e-10, atol=1e-10)

    def test_wrong_temporal_classes_equally_treated(self):
        near = torch.tensor([[2., 4., -1., -1., -1.]])
        far = torch.tensor([[2., -1., -1., -1., 4.]])
        d, y, mask = torch.tensor([0.]), torch.tensor([0]), torch.ones_like(near)
        torch.testing.assert_close(
            drainage_loss(near, d, y, mask), drainage_loss(far, d, y, mask))

    def test_original_monotonicity(self):
        # Convert normalized probabilities to logits; both transfers from the
        # non-target class must decrease the original Drainage loss.
        def loss(pt, pj, pd):
            return drainage_loss(
                torch.tensor([[pt, pj]], dtype=torch.float64).log(),
                torch.tensor([pd], dtype=torch.float64).log(),
                torch.tensor([0]), torch.ones(1, 2)).item()
        baseline = loss(0.4, 0.4, 0.2)
        self.assertLess(loss(0.5, 0.3, 0.2), baseline)
        self.assertLess(loss(0.4, 0.3, 0.3), baseline)

    def test_padding_excluded(self):
        z = torch.tensor([[1., 2., -1., 1000.]], requires_grad=True)
        d = torch.tensor([0.2], requires_grad=True)
        y, m = torch.tensor([1]), torch.tensor([[1, 1, 1, 0]])
        got = drainage_loss(z, d, y, m)
        torch.testing.assert_close(got, drainage_loss(z[:, :3], d, y, m[:, :3]))
        torch.testing.assert_close(
            drainage_probability(z, d, m), drainage_probability(z[:, :3], d, m[:, :3]))
        got.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())
        self.assertEqual(z.grad[0, -1].item(), 0.0)

    def test_single_valid_class(self):
        z = torch.tensor([[1., 50.]], requires_grad=True)
        d = torch.tensor([0.], requires_grad=True)
        out = drainage_loss(z, d, torch.tensor([0]), torch.tensor([[1, 0]]))
        self.assertAlmostEqual(out.item(), math.log1p(math.exp(-1)), places=6)
        out.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())

    def test_extreme_logits_are_finite(self):
        z = torch.tensor([[-1000., 1000., 100.]], requires_grad=True)
        d = torch.tensor([-800.], requires_grad=True)
        out = drainage_loss(z, d, torch.tensor([0]), torch.ones_like(z))
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())

    def test_no_audio_selection(self):
        z = torch.tensor([[0., 2.], [2., 0.]], requires_grad=True)
        d = torch.tensor([0.5, 0.5], requires_grad=True)
        per_sample = drainage_loss(z, d, torch.tensor([0, 1]), torch.ones_like(z))
        boola = torch.zeros(2)
        selected = (boola * per_sample).sum() / (boola.sum() + 1e-6)
        self.assertEqual(selected.item(), 0.0)
        selected.backward()
        self.assertEqual(z.grad.abs().sum().item(), 0.0)
        self.assertEqual(d.grad.abs().sum().item(), 0.0)

    def test_gaussian_cdl_does_not_see_drainage_nodes(self):
        predictor = ConditionedPredictor(dim=8, num_heads=2, max_pos_len=8, drop_rate=0).eval()
        predictor.enable_drainage(8)
        x = torch.randn(2, 4, 8)
        mask = torch.tensor([[1., 1., 1., 1.], [1., 1., 0., 0.]])
        y_start, y_end = torch.tensor([0, 0]), torch.tensor([2, 1])
        s, e, ds, de = predictor(x, mask, return_drainage=True)
        s_closed, e_closed = predictor(x, mask)
        loss = gaussian_cdl_loss(s, y_start, mask, 0.3) + gaussian_cdl_loss(e, y_end, mask, 0.3)
        expected = gaussian_cdl_loss(s_closed, y_start, mask, 0.3) + gaussian_cdl_loss(
            e_closed, y_end, mask, 0.3)
        torch.testing.assert_close(loss, expected)
        # CDL must not backpropagate to either drainage logit/head.
        grads = torch.autograd.grad(loss.sum(),
                                    (ds, de, predictor.start_drainage.weight,
                                     predictor.end_drainage.weight),
                                    allow_unused=True, retain_graph=True)
        self.assertTrue(all(g is None for g in grads))
        # The original Drainage objective does train the extra heads.
        dloss = drainage_loss(s, ds, y_start, mask) + drainage_loss(e, de, y_end, mask)
        dloss.sum().backward()
        self.assertIsNotNone(predictor.start_drainage.weight.grad)
        self.assertIsNotNone(predictor.end_drainage.weight.grad)
        self.assertTrue(torch.isfinite(predictor.start_drainage.weight.grad).all())
        self.assertTrue(torch.isfinite(predictor.end_drainage.weight.grad).all())

    def test_config_modes_and_invalid_inputs(self):
        self.assertIsNone(drainage_mode(SimpleNamespace()))
        self.assertEqual(drainage_mode(SimpleNamespace(w_drainage=1.0)), 'drainage')
        self.assertEqual(drainage_mode(SimpleNamespace(w_gdrainage=1.0)), 'gdrainage')
        with self.assertRaises(ValueError):
            drainage_mode(SimpleNamespace(w_drainage=1.0, w_gdrainage=1.0))
        z, d = torch.zeros(1, 2), torch.zeros(1)
        with self.assertRaises(ValueError):
            drainage_loss(z, d, torch.tensor([1]), torch.tensor([[1, 0]]))
        with self.assertRaises(ValueError):
            drainage_loss(z, d, torch.tensor([0]), torch.ones_like(z), beta=0)


if __name__ == '__main__':
    unittest.main()
