"""Regression tests for GT-matrix supervision and the fractional anchor."""
import math
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from model.attention_region import (
    decode_attention_boundaries,
    partition_scores,
    region_attention_loss,
    select_center_anchor,
    temporal_attention_probabilities,
)


class AttentionRegionTests(unittest.TestCase):
    def test_five_frame_fractional_anchor(self):
        # User's example: above 1/5 are frames 1 and 4, average = 2.5.
        # Internal zero-based center = 1.5; sides = [0, 1] and [2, 3, 4].
        prob = torch.tensor([[.27, .12, .11, .39, .11]])
        scores = prob.log()[:, None, :, None].expand(-1, 2, -1, 3).clone()
        time = torch.ones(1, 5, dtype=torch.bool)
        text = torch.ones(1, 3, dtype=torch.bool)
        actual = temporal_attention_probabilities(scores, time, text)
        self.assertTrue(torch.allclose(actual, prob, atol=1e-6))
        center = select_center_anchor(actual, time)
        self.assertAlmostEqual(center.item(), 1.5)
        left, right = decode_attention_boundaries(scores, time, text)
        self.assertEqual(torch.isfinite(left[0]).nonzero().flatten().tolist(), [0, 1])
        self.assertEqual(torch.isfinite(right[0]).nonzero().flatten().tolist(), [2, 3, 4])
        self.assertLessEqual(left.argmax(1).item(), 1)
        self.assertGreaterEqual(right.argmax(1).item(), 2)

    def test_masked_region_bce_and_gradient(self):
        # T=0,1,2 valid; T=1,2 positive; Q=0,1 valid; two heads.
        logits = torch.zeros(1, 2, 4, 3, requires_grad=True)
        time = torch.tensor([[1, 1, 1, 0]])
        text = torch.tensor([[1, 1, 0]])
        loss = region_attention_loss(logits, torch.tensor([1]), torch.tensor([2]), time, text)
        self.assertEqual(loss.shape, (1,))
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.sum().backward()
        self.assertTrue((logits.grad[:, :, 0, :2] > 0).all())
        self.assertTrue((logits.grad[:, :, 1:3, :2] < 0).all())
        self.assertTrue((logits.grad[:, :, 3, :] == 0).all())
        self.assertTrue((logits.grad[:, :, :, 2] == 0).all())
        # Padded arbitrarily large values must not change the loss.
        altered = logits.detach().clone()
        altered[:, :, 3, :] = 1000
        altered[:, :, :, 2] = -1000
        self.assertTrue(torch.allclose(loss, region_attention_loss(
            altered, torch.tensor([1]), torch.tensor([2]), time, text)))

    def test_partition_matches_literal_formula(self):
        x = torch.tensor([[1., 0.], [.9, .1], [0., 1.], [-.1, 1.], [0., 0.]])
        expected = []
        for b in range(x.shape[0]):
            first = sum(F.cosine_similarity(x[0], x[i], dim=0).item() for i in range(1, b + 1))
            last = sum(F.cosine_similarity(x[-1], x[j], dim=0).item() for j in range(b + 1, len(x)))
            expected.append(first + last)
        self.assertTrue(torch.allclose(partition_scores(x), torch.tensor(expected), atol=1e-6))
        self.assertTrue(torch.isfinite(partition_scores(x)).all())

    def test_padding_and_uniform_fallback(self):
        time = torch.tensor([[1, 1, 1, 1, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
        text = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
        scores = torch.zeros(2, 2, 5, 3)
        scores[:, :, 4, :] = 1000
        scores[:, :, :, 2] = 1000
        probs = temporal_attention_probabilities(scores, time, text)
        self.assertTrue(torch.allclose(probs[0], torch.tensor([.25, .25, .25, .25, 0.])))
        self.assertTrue(torch.allclose(probs[1], torch.tensor([1., 0., 0., 0., 0.])))
        self.assertEqual(select_center_anchor(probs, time).tolist(), [1.5, 0.0])
        left, right = decode_attention_boundaries(scores, time, text)
        self.assertTrue(torch.isneginf(left[:, 4]).all())
        self.assertTrue(torch.isneginf(right[:, 4]).all())
        self.assertEqual(left[1].argmax().item(), 0)
        self.assertEqual(right[1].argmax().item(), 0)
        self.assertTrue((left.argmax(1) <= right.argmax(1)).all())

    def test_integer_anchor_in_both_sides(self):
        probability = torch.tensor([[.1, .1, .6, .1, .1]])
        time = torch.ones(1, 5, dtype=torch.bool)
        text = torch.ones(1, 1, dtype=torch.bool)
        left, right = decode_attention_boundaries(probability.log()[:, None, :, None], time, text)
        self.assertEqual(torch.isfinite(left[0]).nonzero().flatten().tolist(), [0, 1, 2])
        self.assertEqual(torch.isfinite(right[0]).nonzero().flatten().tolist(), [2, 3, 4])

    def test_invalid_masks_rejected(self):
        scores = torch.zeros(1, 2, 5, 3)
        with self.assertRaises(ValueError):
            temporal_attention_probabilities(scores, torch.ones(1, 5), torch.ones(1, 5))
        with self.assertRaises(ValueError):
            temporal_attention_probabilities(scores, torch.ones(1, 5), torch.zeros(1, 3))


class PredictorIntegrationTests(unittest.TestCase):
    def test_model_branches_training_and_inference(self):
        # Exercises both model variants, deliberately different T and Q sizes.
        from model.IMGNet import IMGNet, IMGNet4VLM
        torch.manual_seed(42)
        configs = SimpleNamespace(dim=8, num_heads=2, max_pos_len=16, drop_rate=0.0,
                                  word_size=20, char_size=30, word_dim=300,
                                  char_dim=4, video_feature_dim=6, audio_feature_dim=5,
                                  text_feature_dim=7, event_num=2, slot_layers=1, layers=1)
        v = torch.randn(2, 5, 6)
        a = torch.randn(2, 5, 5)
        t = torch.randn(2, 3, 7)
        words = torch.tensor([[1, 2, 3], [3, 2, 0]])
        chars = torch.randint(0, 30, (2, 3, 4))
        vm = torch.tensor([[1., 1., 1., 1., 1.], [1., 1., 1., 0., 0.]])
        qm = torch.tensor([[1., 1., 1.], [1., 1., 0.]])
        for model_cls, model_args in ((IMGNet, (words, chars, v, vm, a, qm, 1)),
                                      (IMGNet4VLM, (v, vm, a, t, qm, 1))):
            with self.subTest(model=model_cls.__name__):
                model = model_cls(configs, word_vectors=None)
                model.train()
                out = model(*model_args, return_attention=True)
                self.assertEqual(len(out), 7)
                self.assertEqual([tuple(x.shape) for x in out[:3]], [(2, 2, 5, 3)] * 3)
                losses = [region_attention_loss(x, torch.tensor([1, 0]), torch.tensor([3, 1]), vm, qm).mean()
                          for x in out[:3]]
                sum(losses).backward()
                for p in (model.predictor_av, model.predictor_v, model.predictor_a):
                    self.assertIsNotNone(p.query.conv1d.weight.grad)
                    self.assertIsNotNone(p.key.conv1d.weight.grad)
                    self.assertFalse(hasattr(p, 'start_block'))
                    self.assertFalse(hasattr(p, 'end_block'))
                model.eval()
                with torch.no_grad():
                    pred = model(*model_args)
                self.assertEqual(len(pred), 10)
                for start_scores, end_scores in zip(pred[:6:2], pred[1:6:2]):
                    self.assertEqual(tuple(start_scores.shape), (2, 5))
                    start, end = model.extract_index(start_scores, end_scores)
                    self.assertTrue((start <= end).all())
                    self.assertTrue((end < vm.sum(dim=1)).all())


if __name__ == '__main__':
    unittest.main()
