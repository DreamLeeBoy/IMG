import importlib.util
import math
import unittest

import numpy as np

from model.daas import DAASSelector, compute_daas_loss


def observe(selector, a, v, n, threshold=0.2, temperature=3.0):
    """NumPy equivalent for exercising selector lifecycle without PyTorch."""
    shift, group = selector.step(a, v, n)
    gap = np.asarray(a) - np.asarray(v)
    raw = 1.0 / (1.0 + np.exp(gap / temperature))
    adjusted = 1.0 / (1.0 + np.exp((gap - shift) / temperature))
    selector.record(raw, adjusted, raw > threshold, adjusted > threshold, group)
    return shift, group, adjusted


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([1., 2., 3., 4., 5., 6., 7., 8.])
        self.n = np.full(8, 8)
        self.a = self.v + np.array([0., 0., 2., 2., 4., 4., 6., 6.])

    def fitted(self, **kwargs):
        options = dict(groups=4, alpha=0.5, max_shift=1.0,
                       warmup_epochs=1, min_group_size=1)
        options.update(kwargs)
        s = DAASSelector(**options)
        s.begin_epoch(0)
        shift, _, _ = observe(s, self.a, self.v, self.n)
        np.testing.assert_array_equal(shift, 0.)
        metrics, used, groups = s.end_epoch()
        self.assertEqual(metrics['active'], 0)
        self.assertEqual(metrics['raw_keep_rate'], metrics['keep_rate'])
        self.assertIsNone(used)
        self.assertEqual(groups, [])
        return s

    def test_median_correction_and_clipping(self):
        s = self.fitted()
        self.assertEqual(s.previous.global_median, 3.)
        np.testing.assert_array_equal(s.previous.counts, [2, 2, 2, 2])
        np.testing.assert_array_equal(s.previous.medians, [0., 2., 4., 6.])
        np.testing.assert_array_equal(s.previous.shifts, [-1., -.5, .5, 1.])
        s.begin_epoch(1)
        shift, group, _ = observe(s, self.a, self.v, self.n)
        np.testing.assert_array_equal(shift, [-1., -1., -.5, -.5, .5, .5, 1., 1.])
        np.testing.assert_array_equal(group, [0, 0, 1, 1, 2, 2, 3, 3])
        metrics, used, groups = s.end_epoch()
        self.assertEqual(metrics['active'], 1)
        self.assertEqual(len(groups), 4)
        self.assertEqual(sum(g['count'] for g in groups), 8)
        self.assertEqual(used.global_median, 3.)

    def test_bidirectional_selection_and_metrics(self):
        s = self.fitted()
        v = np.array([1., 8.])
        a = v + np.array([3.5, 5.0])
        s.begin_epoch(1)
        shift, _, adjusted = observe(s, a, v, [8, 8])
        np.testing.assert_array_equal(shift, [-1., 1.])
        np.testing.assert_array_equal(adjusted > .2, [False, True])
        metrics, _, _ = s.end_epoch()
        self.assertEqual(metrics['rescued_count'], 1)
        self.assertEqual(metrics['suppressed_count'], 1)
        self.assertEqual(metrics['raw_keep_rate'], .5)
        self.assertEqual(metrics['keep_rate'], .5)

    def test_previous_epoch_only(self):
        s = self.fitted()
        old = s.previous
        s.begin_epoch(1)
        first, _, _ = observe(s, self.v + 20., self.v, self.n)
        second, _, _ = observe(s, self.v + 20., self.v, self.n)
        np.testing.assert_array_equal(first, second)
        self.assertIs(s.previous, old)
        _, used, _ = s.end_epoch()
        self.assertIs(used, old)
        self.assertEqual(s.previous.global_median, 20.)
        s.begin_epoch(2)
        shifts, _, _ = observe(s, self.a, self.v, self.n)
        np.testing.assert_array_equal(shifts, 0.)
        s.end_epoch()

    def test_five_epoch_warmup(self):
        s = DAASSelector(warmup_epochs=5, min_group_size=1)
        for e in range(6):
            s.begin_epoch(e)
            shift, _, _ = observe(s, self.a, self.v, self.n)
            metrics, _, _ = s.end_epoch()
            if e < 5:
                np.testing.assert_array_equal(shift, 0.)
                self.assertEqual(metrics['active'], 0)
            else:
                self.assertGreater(np.abs(shift).sum(), 0.)
                self.assertEqual(metrics['active'], 1)

    def test_zero_warmup_still_requires_previous_epoch(self):
        s = self.fitted(warmup_epochs=0)
        s.begin_epoch(1)
        shift, _, _ = observe(s, self.a, self.v, self.n)
        self.assertGreater(np.abs(shift).sum(), 0.)
        s.end_epoch()

    def test_length_normalization(self):
        s = DAASSelector(groups=2, warmup_epochs=1, min_group_size=1)
        n = np.array([2, 8, 2, 8])
        v = 2.0 * np.log(n) + np.array([0., 0., 1., 1.])
        a = v + np.array([0., 0., 4., 4.])
        s.begin_epoch(0)
        observe(s, a, v, n)
        s.end_epoch()
        s.begin_epoch(1)
        shift, group, _ = observe(s, a, v, n)
        np.testing.assert_array_equal(group, [0, 0, 1, 1])
        np.testing.assert_array_equal(shift, [-1., -1., 1., 1.])
        s.end_epoch()

    def test_ties_and_flat_difficulty(self):
        s = DAASSelector(groups=4, warmup_epochs=1, min_group_size=1)
        v = np.full(8, 4.)
        s.begin_epoch(0)
        observe(s, self.a, v, self.n)
        s.end_epoch()
        self.assertEqual(s.previous.cuts.size, 0)
        s.begin_epoch(1)
        shift, group, _ = observe(s, self.a, v, self.n)
        np.testing.assert_array_equal(shift, 0.)
        np.testing.assert_array_equal(group, 0)
        s.end_epoch()

        v = np.array([1., 1., 1., 1., 1., 1., 2., 2.])
        s.begin_epoch(2)
        observe(s, self.a, v, self.n)
        s.end_epoch()
        self.assertEqual(s.previous.counts.sum(), 8)
        self.assertEqual(s.previous.counts[0], 6)

    def test_sparse_groups_and_disabled_strength(self):
        for options in (dict(min_group_size=3), dict(alpha=0.), dict(max_shift=0.)):
            s = self.fitted(**options)
            s.begin_epoch(1)
            shift, _, _ = observe(s, self.a, self.v, self.n)
            np.testing.assert_array_equal(shift, 0.)
            s.end_epoch()

    def test_single_clip_excluded_and_fallback(self):
        s = DAASSelector(groups=2, warmup_epochs=1, min_group_size=1)
        s.begin_epoch(0)
        observe(s, [1., 7., 100.], [1., 3., 0.], [8, 8, 1])
        s.end_epoch()
        self.assertEqual(s.previous.global_median, 2.)
        self.assertEqual(s.previous.counts.sum(), 2)
        s.begin_epoch(1)
        shift, group, _ = observe(s, [0., 0.], [0., 0.], [1, 1])
        np.testing.assert_array_equal(shift, 0.)
        np.testing.assert_array_equal(group, -1)
        s.end_epoch()
        self.assertIsNone(s.previous)
        s.begin_epoch(2)
        shift, _, _ = observe(s, self.a, self.v, self.n)
        np.testing.assert_array_equal(shift, 0.)
        s.end_epoch()

    def test_batch_order_independence(self):
        first = self.fitted()
        second = DAASSelector(warmup_epochs=1, min_group_size=1)
        second.begin_epoch(0)
        order = [4, 7, 0, 5, 6, 2, 1, 3]
        for idx in (order[:3], order[3:]):
            observe(second, self.a[idx], self.v[idx], self.n[idx])
        second.end_epoch()
        for a, b in zip(first.previous, second.previous):
            np.testing.assert_array_equal(a, b)

    def test_bad_inputs(self):
        for kwargs in (dict(groups=1), dict(alpha=float('nan')), dict(max_shift=-1),
                       dict(min_group_size=0), dict(warmup_epochs=-1)):
            with self.assertRaises(ValueError):
                DAASSelector(**kwargs)
        s = DAASSelector()
        with self.assertRaises(ValueError):
            s.step([1.], [1.], [2])
        s.begin_epoch(0)
        for a, v, n in (([float('nan')], [1.], [8]),
                        ([1.], [1.], [0]), ([1.], [1.], [2.5]),
                        ([1., 2.], [1.], [8])):
            with self.assertRaises(ValueError):
                s.step(a, v, n)
        with self.assertRaises(ValueError):
            s.begin_epoch(1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class TorchBridgeTests(unittest.TestCase):
    def test_warmup_matches_original_and_detaches(self):
        import torch
        import torch.nn.functional as F
        s = DAASSelector()
        s.begin_epoch(0)
        a = torch.tensor([1., 9., 2., 12.], requires_grad=True)
        v = torch.tensor([9., 1., 3., 7.], requires_grad=True)
        p = torch.tensor([.5, .5, .5, .5], requires_grad=True)
        video_mask = torch.ones(4, 8)
        result, label, keep = compute_daas_loss(s, a, v, p, video_mask, .2, 3.)
        expected = torch.exp(v.detach()/3.) / (torch.exp(a.detach()/3.) + torch.exp(v.detach()/3.))
        expected_keep = (expected > .2).int()
        expected = expected * expected_keep
        expected[expected > .8] = 1.
        self.assertTrue(torch.equal(label, expected))
        self.assertTrue(torch.equal(keep, expected_keep))
        self.assertEqual(keep.dtype, torch.int32)
        self.assertTrue(torch.equal(result, F.binary_cross_entropy(p, expected)))
        result.backward()
        self.assertIsNone(a.grad)
        self.assertIsNone(v.grad)
        self.assertIsNotNone(p.grad)
        s.end_epoch()

    def test_actual_gate_target_and_audio_loss_mask(self):
        import torch
        s = DAASSelector(groups=2, warmup_epochs=1, min_group_size=1)
        s.begin_epoch(0)
        observe(s, [1., 7.], [1., 3.], [8, 8])
        s.end_epoch()
        s.begin_epoch(1)
        a = torch.tensor([4.5, 8.], requires_grad=True)
        v = torch.tensor([1., 3.], requires_grad=True)
        p = torch.tensor([.5, .5], requires_grad=True)
        loss, label, keep = compute_daas_loss(s, a, v, p, torch.ones(2, 8), .2, 3.)
        self.assertEqual(keep.tolist(), [0, 1])
        self.assertEqual(label[0].item(), 0.)
        self.assertAlmostEqual(label[1].item(), 1. / (1. + math.exp(4./3.)), places=6)
        loss.backward()
        self.assertIsNone(a.grad)
        self.assertIsNone(v.grad)
        (a * keep).sum().backward()
        self.assertEqual(a.grad.tolist(), [0., 1.])
        metrics, _, _ = s.end_epoch()
        self.assertEqual(metrics['rescued_count'], 1)
        self.assertEqual(metrics['suppressed_count'], 1)

    def test_exp_overflow_is_stable(self):
        import torch
        s = DAASSelector()
        s.begin_epoch(0)
        _, label, keep = compute_daas_loss(
            s, torch.tensor([10000., 10000., 1.]),
            torch.tensor([10000., 1., 10000.]),
            torch.full((3,), .5), torch.ones(3, 8), .2, 3.)
        self.assertEqual(label.tolist(), [.5, 0., 1.])
        self.assertEqual(keep.tolist(), [1, 0, 1])
        s.end_epoch()


if __name__ == "__main__":
    unittest.main()
