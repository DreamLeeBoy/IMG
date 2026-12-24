"""Regression checks for CDDS §3.1. No data files or GPU required."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from model.cdds import MomentCDDS


def build(**kwargs):
    cfg = dict(dim=8, num_heads=2, drop_rate=0., cdds_noise_samples=3)
    cfg.update(kwargs)
    return MomentCDDS(SimpleNamespace(**cfg))


class DualPathTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(515)
        self.x = torch.randn(2, 5, 8, requires_grad=True)
        self.mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)

    def test_eq_1_to_4_encode_once_shared_draws_then_average_outputs(self):
        model = build().train()
        self.assertEqual(model.arch, "unet")
        self.assertIsInstance(model.noise_encoder, nn.TransformerEncoderLayer)
        enc, noise, sem, priv = [], [], [], []
        model.encoders["v"].register_forward_hook(lambda m, a, out: enc.append(out))
        model.noise_encoder.register_forward_hook(lambda m, a, out: noise.append((a[0], out)))
        model.semantic["vt"].register_forward_hook(lambda m, a, out: sem.append((a, out)))
        model.private["v"].register_forward_hook(lambda m, a, out: priv.append((a, out)))
        draws = [torch.randn_like(self.x) for _ in range(3)]
        with patch("torch.randn_like", side_effect=draws):
            target, s, p = model._split(self.x, self.mask, "v")
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target, self.x)
        self.assertEqual((len(enc), len(enc[0]), len(noise), len(sem), len(priv)),
                         (1, 2, 3, 3, 3))
        invalid = ~self.mask.unsqueeze(-1)
        for i, (delta, encoded) in enumerate(noise):
            torch.testing.assert_close(delta, (draws[i] * .05).masked_fill(invalid, 0.))
            self.assertIs(sem[i][0][0], priv[i][0][0])
            self.assertIs(sem[i][0][1], enc[0])
            self.assertIs(priv[i][0][1], enc[0])
            expected = (enc[0][-1] + encoded).masked_fill(invalid, 0.)
            torch.testing.assert_close(sem[i][0][0], expected)
        torch.testing.assert_close(s, torch.stack([out for _, out in sem]).mean(0))
        torch.testing.assert_close(p, torch.stack([out for _, out in priv]).mean(0))

    def test_mirrored_skip_at_every_level_and_both_heads(self):
        model = build(cdds_depth=3).eval()
        skips = []
        model.encoders["a"].register_forward_hook(lambda m, a, out: skips.extend(out))
        seen = []
        for decoder in (model.semantic["at"], model.private["a"]):
            self.assertEqual(len(decoder.blocks), 3)
            self.assertEqual(len(decoder.projections), 3)
            for proj in decoder.projections:
                proj.register_forward_pre_hook(lambda m, a: seen.append(a[0][..., 8:]))
        model._split(self.x, self.mask, "a")
        self.assertEqual(len(seen), 6)
        for actual, expected in zip(seen, list(reversed(skips)) * 2):
            torch.testing.assert_close(actual, expected)

    def test_padding_and_empty_rows_do_not_leak_or_produce_nan(self):
        model = build().eval()
        mask = self.mask.clone()
        mask[0].fill_(False)
        _, s, p = model._split(self.x, mask, "v")
        changed = self.x.detach().clone().masked_fill(~mask.unsqueeze(-1), 1e6)
        _, s2, p2 = model._split(changed, mask, "v")
        for out, other in ((s, s2), (p, p2)):
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(out[~mask].abs().sum().item(), 0.)
            torch.testing.assert_close(out, other)
        (s.square().sum() + p.square().sum()).backward()
        self.assertTrue(torch.isfinite(self.x.grad).all())
        self.assertEqual(self.x.grad[~mask].abs().sum().item(), 0.)

    def test_four_streams_and_label_free_losses(self):
        model = build().train()
        inputs = [self.x, torch.randn_like(self.x), torch.randn(2, 3, 8),
                  torch.randn(2, 3, 8)]
        qmask = self.mask[:, :3]
        with patch.object(model.vt_sampler, "forward", side_effect=AssertionError), \
             patch.object(model.at_sampler, "forward", side_effect=AssertionError):
            branches = model(*inputs, self.mask.float(), qmask.float())
            self.assertEqual(set(branches), {"v", "tv", "a", "ta"})
            for key, x in zip(("v", "a", "tv", "ta"), inputs):
                self.assertEqual([v.shape for v in branches[key]], [x.shape] * 3)
            losses = model.compute_losses(branches, self.mask, qmask)
        for key in ("vt", "at", "x_reconstruction"):
            self.assertEqual(losses[key].item(), 0.)
        sum(losses.values()).backward()
        for group in (model.encoders, model.semantic, model.private, model.noise_encoder):
            for param in group.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
        self.assertGreater(model.noise_encoder.self_attn.in_proj_weight.grad.abs().sum().item(), 0.)
        self.assertIsNone(model.vt_sampler.threshold_scale.grad)
        self.assertIsNone(model.at_sampler.threshold_scale.grad)

    def test_clean_pass_and_eval_do_not_draw_noise(self):
        model = build()
        with patch("torch.randn_like", side_effect=AssertionError), \
             patch.object(model.noise_encoder, "forward", side_effect=AssertionError):
            model.eval()
            with torch.no_grad():
                clean = model._split(self.x, self.mask, "v")
            model.train()
            model.noise_std = 0.
            other = model._split(self.x, self.mask, "v")
        for a, b in zip(clean, other):
            torch.testing.assert_close(a, b)

    def test_semantic_gradient_routes_within_pairs(self):
        model = build().eval()
        self.assertEqual(set(model.encoders), {"v", "a", "tv", "ta"})
        self.assertEqual(set(model.semantic), {"vt", "at"})
        self.assertEqual(set(model.private), {"v", "a", "t"})
        for key, head in (("v", "vt"), ("tv", "vt"), ("a", "at"), ("ta", "at")):
            model.zero_grad(set_to_none=True)
            model._split(self.x, self.mask, key)[1].square().mean().backward()
            for name, encoder in model.encoders.items():
                self.assertEqual(any(p.grad is not None for p in encoder.parameters()), name == key)
            for name, decoder in model.semantic.items():
                self.assertEqual(any(p.grad is not None for p in decoder.parameters()), name == head)
            self.assertTrue(all(p.grad is None for p in model.private.parameters()))

    def test_opt_in_sampler_and_independent_heads(self):
        model = build(cdds_semantic_sharing="independent").eval()
        self.assertEqual(set(model.semantic), {"v", "a", "tv", "ta"})
        branches = model(self.x, self.x, self.x, self.x, self.mask, self.mask)
        losses = model.compute_losses(branches, self.mask, self.mask, torch.tensor([0, 1]),
                                      torch.tensor([3, 2]), torch.ones(2), sample_alignment=True)
        self.assertGreater(losses["vt"].item(), 0.)
        self.assertGreater(losses["at"].item(), 0.)
        sum(losses.values()).backward()
        self.assertTrue(torch.isfinite(model.vt_sampler.threshold_scale.grad).all())

    def test_invalid_configuration(self):
        for cfg in (dict(cdds_arch="invalid"), dict(num_heads=3), dict(cdds_depth=0),
                    dict(cdds_noise_samples=0), dict(cdds_noise_std=-1.)):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                build(**cfg)


if __name__ == "__main__":
    unittest.main()
