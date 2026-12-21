"""CPU smoke/regression tests: python -m unittest discover -s tests -v."""
import unittest
from types import SimpleNamespace

import torch

from model.cmsa import CMSA, distribution_bridge


def config(enabled=True):
    return SimpleNamespace(
        cmsa=enabled, dim=16, num_heads=4, drop_rate=0.0,
        cmsa_neighbors=3, cmsa_threshold=0.5, cmsa_temperature=0.1,
        cmsa_semantic_weight=1.0, cmsa_modal_weight=0.1,
        cmsa_recon_weight=1.0, cmsa_cross_weight=0.5,
        cmsa_noise_std=0.05, cmsa_noise_samples=2,
        video_feature_dim=12, audio_feature_dim=8, text_feature_dim=10,
        max_pos_len=16, word_size=25, char_size=15, word_dim=8, char_dim=4,
        event_num=2, slot_layers=1, layers=1)


class DistributionTests(unittest.TestCase):
    def test_empirical_quantiles_and_unequal_lengths(self):
        source = torch.tensor([[0.0], [1.0], [2.0]], requires_grad=True)
        target = torch.tensor([[10.0], [20.0], [30.0], [40.0], [50.0]])
        mapped = distribution_bridge(source, target)
        torch.testing.assert_close(mapped, torch.tensor([[10.0], [30.0], [50.0]]))
        self.assertFalse(mapped.requires_grad)

    def test_ties_singletons_and_threshold_fallback(self):
        for source in (torch.zeros(1, 1), torch.zeros(3, 1)):
            mapped = distribution_bridge(source, torch.tensor([[2.0], [8.0]]))
            torch.testing.assert_close(mapped, torch.full_like(source, 5.0))
        source = torch.randn(5, 4)
        target = torch.randn(2, 4)
        mapped = distribution_bridge(source, target, 2, threshold=100.0)
        self.assertEqual(mapped.shape, source.shape)
        self.assertTrue(torch.isfinite(mapped).all())


class CMSATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.model = CMSA(config())
        self.v = torch.randn(3, 6, 16, requires_grad=True)
        self.a = torch.randn(3, 6, 16, requires_grad=True)
        self.qv = torch.randn(3, 4, 16, requires_grad=True)
        self.qa = torch.randn(3, 4, 16, requires_grad=True)
        self.vm = torch.tensor([[1, 1, 1, 1, 1, 1],
                                [1, 1, 1, 1, 0, 0],
                                [1, 1, 0, 0, 0, 0]], dtype=torch.bool)
        self.qm = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0]],
                               dtype=torch.bool)
        self.moment = torch.tensor([[0, 1, 1, 0, 0, 0],
                                    [1, 1, 0, 0, 0, 0],
                                    [1, 1, 0, 0, 0, 0]], dtype=torch.bool)

    def test_train_backward_shapes_and_masks(self):
        out = self.model(self.v, self.a, self.qv, self.qa, self.vm, self.qm, True)
        for mixed, original, mask in zip(out[:4], (self.v, self.a, self.qv, self.qa),
                                         (self.vm, self.vm, self.qm, self.qm)):
            self.assertEqual(mixed.shape, original.shape)
            self.assertTrue(torch.isfinite(mixed).all())
            self.assertEqual(mixed[~mask].abs().sum().item(), 0)
        losses = self.model.auxiliary_loss(out[4], self.moment, torch.tensor([1, 0, 0]),
                                           torch.tensor([0, 0, 1]))
        self.assertTrue(all(torch.isfinite(x) for x in losses.values()))
        loss = losses["total"] + sum(x.square().mean() for x in out[:4])
        loss.backward()
        for split in self.model.splitters.values():
            for layer in (split.encoder, split.semantic_decoder, split.modal_decoder):
                grads = [p.grad for p in layer.parameters() if p.requires_grad]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
        self.assertIsNotNone(self.v.grad)
        self.assertIsNotNone(self.qv.grad)

    def test_audio_rejection_and_empty_moment(self):
        state = self.model(self.v, self.a, self.qv, self.qa, self.vm, self.qm, True)[4]
        loss = self.model.auxiliary_loss(state, self.moment, torch.zeros(3))
        self.assertTrue(torch.isfinite(loss['total']))
        empty = self.model.auxiliary_loss(state, torch.zeros_like(self.moment), torch.ones(3))
        self.assertEqual(empty['semantic'].item(), 0)
        self.assertEqual(empty['cross_reconstruction'].item(), 0)
        self.assertTrue(torch.isfinite(empty['total']))
        # Alter only rejected audio semantics: neither semantic nor cross loss changes.
        changed = dict(state)
        raw, sem, modal, valid = changed['a']
        changed['a'] = (raw + 100, sem + 100, modal, valid)
        rejected = self.model.auxiliary_loss(changed, self.moment, torch.zeros(3))
        torch.testing.assert_close(loss['semantic'], rejected['semantic'])
        torch.testing.assert_close(loss['cross_reconstruction'], rejected['cross_reconstruction'])

    def test_inference_does_not_sample_and_is_padding_invariant(self):
        self.model.eval()
        with torch.no_grad():
            out = self.model(self.v, self.a, self.qv, self.qa, self.vm, self.qm)
            changed = self.v.detach().clone()
            changed[~self.vm] = 1e4
            again = self.model(changed, self.a, self.qv, self.qa, self.vm, self.qm)
        self.assertIsNone(out[4])
        torch.testing.assert_close(out[0], again[0])
        for a, b in zip(out[:4], again[:4]):
            torch.testing.assert_close(a, b)


class IMGIntegrationTests(unittest.TestCase):
    def test_both_model_variants_and_baseline_checkpoint(self):
        # Imports here so the standalone CMSA tests need only PyTorch.
        from model.IMGNet import IMGNet, IMGNet4VLM
        torch.set_num_threads(1)
        video = torch.randn(2, 6, 12)
        audio = torch.randn(2, 6, 8)
        text = torch.randn(2, 4, 10)
        vm = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]]).float()
        qm = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]).float()
        words = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 0]])
        chars = torch.randint(0, 15, (2, 4, 5))
        moment = torch.tensor([[0, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0]]).bool()
        for cls, args in (
            (IMGNet, (words, chars, video, vm, audio, qm, 1.0)),
            (IMGNet4VLM, (video, vm, audio, text, qm, 1.0)),
        ):
            with self.subTest(model=cls.__name__):
                torch.manual_seed(21)
                baseline = cls(config(False), None)
                self.assertIsNone(baseline.cmsa)
                self.assertFalse(any(k.startswith('cmsa.') for k in baseline.state_dict()))
                torch.manual_seed(21)
                enhanced = cls(config(True), None)
                for name, value in baseline.state_dict().items():
                    torch.testing.assert_close(value, enhanced.state_dict()[name])
                enhanced.train()
                outputs = enhanced(*args, return_cmsa=True)
                self.assertEqual(len(outputs), 11)
                for tensor in outputs[:9]:
                    self.assertEqual(tensor.shape, (2, 6))
                    self.assertTrue(torch.isfinite(tensor).all())
                self.assertEqual(outputs[9].shape, (2,))
                loss = enhanced.cmsa.auxiliary_loss(outputs[10], moment, torch.ones(2))['total']
                loss = loss + enhanced.compute_loss(outputs[0], outputs[1],
                                                     torch.tensor([1, 1]), torch.tensor([2, 2])).mean()
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertIsNotNone(enhanced.cmsa.splitters['v'].semantic_projection.weight.grad)
                enhanced.eval()
                with torch.no_grad():
                    self.assertEqual(len(enhanced(*args)), 10)
                    baseline.eval()
                    self.assertEqual(len(baseline(*args)), 10)
                restored = cls(config(True), None)
                restored.load_state_dict(enhanced.state_dict(), strict=True)


if __name__ == '__main__':
    unittest.main()
