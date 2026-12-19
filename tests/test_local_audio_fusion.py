import math
import unittest

import torch

from model.content_similarity import ContentSimilarityConv1D
from model.layers import LocalAudioFusion


class ContentSimilarityConvTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)

    def test_matches_equations_and_restores_order(self):
        # A different K and V per channel, including interleaved padding.
        module = ContentSimilarityConv1D(dim=2, alpha=1).double()
        x = torch.randn(2, 10, 2, dtype=torch.float64)
        mask = torch.tensor([[1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
                             [1, 0, 1, 0, 1, 1, 0, 0, 0, 0]], dtype=torch.bool)
        keys = module.key_proj(x.transpose(1, 2)).transpose(1, 2)
        vals = module.value_proj(x.transpose(1, 2)).transpose(1, 2)
        expected = torch.zeros_like(x)
        for b in range(x.size(0)):
            valid = mask[b].nonzero(as_tuple=True)[0].tolist()
            steps = module.alpha * int(math.log(len(valid))) + 1
            for c in range(x.size(2)):
                order = sorted(valid, key=lambda t: keys[b, t, c].item())
                for rank, t in enumerate(order):
                    neighbors = range(max(0, rank - steps + 1),
                                      min(len(order), rank + steps))
                    weights = [10.0 ** ((steps - abs(j - rank)) / steps)
                               for j in neighbors]
                    mean = sum(w * vals[b, order[j], c]
                               for j, w in zip(neighbors, weights)) / sum(weights)
                    expected[b, t, c] = keys[b, t, c] * mean
        torch.testing.assert_close(module(x, mask), expected, rtol=1e-10, atol=1e-10)

    def test_far_content_neighbors_are_aggregated(self):
        module = ContentSimilarityConv1D(dim=1, alpha=1)
        with torch.no_grad():
            for p in (module.key_proj, module.value_proj):
                p.weight.fill_(1.0)
                p.bias.zero_()
        # The first and last time positions are adjacent by value (rank).
        x = torch.tensor([[[1.0], [9.0], [8.0], [7.0], [6.0], [1.1]]])
        mask = torch.ones(1, 6, dtype=torch.bool)
        first = module(x, mask)[0, 0, 0]
        changed = x.clone()
        changed[0, -1, 0] = 1.2
        self.assertNotEqual(first.item(), module(changed, mask)[0, 0, 0].item())

    def test_padding_content_length_and_batch_invariance(self):
        module = ContentSimilarityConv1D(dim=4).eval()
        x = torch.randn(1, 5, 4)
        y = module(x, torch.ones(1, 5))
        padded = torch.cat((x, torch.full((1, 4, 4), float('nan'))), dim=1)
        batch = torch.cat((padded, torch.randn(1, 9, 4)), dim=0)
        mask = torch.tensor([[1] * 5 + [0] * 4, [1] * 9])
        result = module(batch, mask)
        torch.testing.assert_close(result[0, :5], y[0])
        self.assertTrue(torch.equal(result[0, 5:], torch.zeros_like(result[0, 5:])))

    def test_empty_and_single_valid_position(self):
        module = ContentSimilarityConv1D(dim=3)
        x = torch.randn(2, 4, 3)
        mask = torch.tensor([[0, 0, 0, 0], [0, 0, 1, 0]])
        y = module(x, mask)
        k = module.key_proj(x.transpose(1, 2)).transpose(1, 2)
        v = module.value_proj(x.transpose(1, 2)).transpose(1, 2)
        expected = (k * v).masked_fill(~mask.bool().unsqueeze(-1), 0.0)
        torch.testing.assert_close(y, expected)
        self.assertTrue(torch.isfinite(y).all())

    def test_gradients_and_padded_positions(self):
        module = ContentSimilarityConv1D(dim=4)
        x = torch.randn(2, 8, 4, requires_grad=True)
        mask = torch.tensor([[1] * 5 + [0] * 3, [1] * 8], dtype=torch.bool)
        module(x, mask).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.equal(x.grad[~mask], torch.zeros_like(x.grad[~mask])))
        for p in module.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.0)


class LocalAudioFusionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)

    def test_legacy_mode_matches_original_and_loads_strictly(self):
        m = LocalAudioFusion(dim=4, num_heads=2, drop_rate=0).eval()
        v, a = torch.randn(2, 7, 4), torch.randn(2, 7, 4)
        ap = torch.rand(2, 1, 1)
        mask = torch.tensor([[1] * 5 + [0] * 2, [1] * 7])
        la = m.downsamplea(torch.cat([torch.relu(c(a.transpose(1, 2)))
                                      for c in m.conv_blocka], dim=1).transpose(1, 2))
        lv = m.downsamplev(torch.cat([torch.relu(c(v.transpose(1, 2)))
                                      for c in m.conv_blockv], dim=1).transpose(1, 2))
        torch.testing.assert_close(m(v, a, ap, mask), m.fusion(lv, la, ap, mask),
                                   rtol=0, atol=0)
        self.assertFalse(any('content' in k or 'gamma' in k for k in m.state_dict()))
        other = LocalAudioFusion(dim=4, num_heads=2, mode='masked_temporal')
        other.load_state_dict(m.state_dict(), strict=True)

    def test_masked_and_ego_modes_ignore_padding_and_preserve_shape(self):
        for mode in ('masked_temporal', 'ego'):
            m = LocalAudioFusion(dim=4, num_heads=2, drop_rate=0, mode=mode).eval()
            v, a = torch.randn(1, 5, 4), torch.randn(1, 5, 4)
            ap = torch.rand(1, 1, 1)
            short = m(v, a, ap, torch.ones(1, 5))
            vp = torch.cat((v, torch.randn(1, 4, 4) * 1000), dim=1)
            pa = torch.cat((a, torch.full((1, 4, 4), float('nan'))), dim=1)
            long = m(vp, pa, ap, torch.tensor([[1] * 5 + [0] * 4]))
            self.assertEqual(long.shape, (1, 9, 4))
            torch.testing.assert_close(long[:, :5], short)
            self.assertTrue(torch.equal(long[:, 5:], torch.zeros_like(long[:, 5:])))

    def test_ego_residual_and_both_modality_gradients(self):
        m = LocalAudioFusion(dim=4, num_heads=2, drop_rate=0, mode='ego')
        v = torch.randn(2, 6, 4, requires_grad=True)
        a = torch.randn(2, 6, 4, requires_grad=True)
        ap = torch.full((2, 1, 1), 0.5)
        mask = torch.tensor([[1] * 4 + [0] * 2, [1] * 6], dtype=torch.bool)
        # Setting both scales to zero must recover the mask-only control.
        control = LocalAudioFusion(dim=4, num_heads=2, drop_rate=0, mode='masked_temporal')
        control.load_state_dict({k: m.state_dict()[k] for k in control.state_dict()})
        with torch.no_grad():
            old_a, old_v = m.gamma_a.clone(), m.gamma_v.clone()
            m.gamma_a.zero_()
            m.gamma_v.zero_()
            torch.testing.assert_close(m(v, a, ap, mask), control(v, a, ap, mask))
            m.gamma_a.copy_(old_a)
            m.gamma_v.copy_(old_v)
        y = m(v, a, ap, mask)
        y.square().sum().backward()
        for p in (m.gamma_a, m.gamma_v, m.contenta.key_proj.weight,
                  m.contenta.value_proj.weight, m.contentv.key_proj.weight,
                  m.contentv.value_proj.weight):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.0)
        for grad in (v.grad, a.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue(torch.equal(grad[~mask], torch.zeros_like(grad[~mask])))


if __name__ == '__main__':
    unittest.main()
