import math
import unittest

import numpy as np

from model.dmil import DMILSelector, compute_dmil_loss, mann_kendall_upward

try:
    import torch
except ImportError:
    torch = None


def losses_from_prob(p):
    """Return positive audio/visual losses whose unit-T softmax gives p."""
    p = np.asarray(p, dtype=np.float64)
    return -np.log(p), -np.log1p(-p)


def select(selector, probs, epoch, ids=None, threshold=0.2):
    a, v = losses_from_prob(probs)
    return selector.step(a, v, 1.0, threshold, epoch, ids)


class DMILTest(unittest.TestCase):
    def test_full_mda_matches_dss_normalized_probability(self):
        model = DMILSelector(epochs=1, alpha=1, momentum=0.75, warmup_epochs=0)
        p = np.array([0.05, 0.20, 0.30])
        out = select(model, p, 0)
        raw = np.column_stack((1 - p, p))
        prior = 0.75 * np.array([0.5, 0.5]) + 0.25 * raw.mean(0)
        expected = raw / prior
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(model.marginal, prior)
        np.testing.assert_allclose(out.calibrated, expected[:, 1])
        self.assertTrue((out.calibrated > out.raw).all())

    def test_partial_correction_interpolates_log_odds(self):
        p = np.array([0.12, 0.30])
        results = []
        for alpha in (0, 0.5, 1):
            selector = DMILSelector(epochs=1, alpha=alpha, momentum=0,
                                    warmup_epochs=0)
            results.append(select(selector, p, 0).calibrated)
        np.testing.assert_allclose(results[0], p)
        self.assertTrue((results[0] < results[1]).all())
        self.assertTrue((results[1] < results[2]).all())

    def test_warmup_collects_without_mda(self):
        selector = DMILSelector(epochs=2, alpha=1, momentum=0.5, warmup_epochs=1)
        out = select(selector, [0.1, 0.15], 0)
        np.testing.assert_allclose(out.raw, out.calibrated)
        self.assertAlmostEqual(selector.marginal[1], 0.3125)
        out = select(selector, [0.1, 0.15], 1)
        self.assertTrue((out.calibrated > out.raw).all())

    def test_alpha_zero_and_img_clipping(self):
        model = DMILSelector(epochs=1, alpha=0, warmup_epochs=0)
        out = select(model, [0.1, 0.21, 0.5, 0.79, 0.9], 0)
        np.testing.assert_array_equal(out.audio_keep, [False, True, True, True, True])
        np.testing.assert_allclose(out.label, [0, 0.21, 0.5, 0.79, 1])
        self.assertTrue(out.aip_keep.all())
        self.assertFalse(out.protected.any())

    def test_large_loss_saturation(self):
        s = DMILSelector(epochs=2, alpha=1, momentum=0, warmup_epochs=0)
        # Marginal can be numerically zero on one side; results must stay finite.
        for epoch, (a, v) in enumerate((([1e6, 1e6], [0, 0]), ([0, 0], [1e6, 1e6]))):
            out = s.step(a, v, 0.001, 0.2, epoch)
            self.assertTrue(np.isfinite(out.calibrated).all())
            self.assertTrue(np.isfinite(out.label).all())

    def test_mk_up_flat_down_missing(self):
        h = [[0, 1, 2, 3, 4], [2, 2, 2, 2, 2], [4, 3, 2, 1, 0],
             [0, 1, np.nan, 3, 4]]
        np.testing.assert_array_equal(
            mann_kendall_upward(h, significance=0.1, min_history=5),
            [True, False, False, False])

    def test_ccs_tracks_ids_and_excludes_only_uncertain_negative(self):
        selector = DMILSelector(epochs=6, alpha=0, warmup_epochs=0,
                                ccs=True, sample_ids=[501, 9, 70])
        for epoch in range(5):
            # Sample 501 improves; 9 is flat; 70 gets progressively worse.
            ids = [501, 9, 70] if epoch % 2 == 0 else [70, 501, 9]
            scores = {501: 0.01 + 0.02 * epoch, 9: 0.1, 70: 0.18 - 0.02 * epoch}
            out = select(selector, [scores[i] for i in ids], epoch, ids)
            self.assertFalse(out.protected.any())
        out = select(selector, [0.08, 0.1, 0.01], 5, [501, 9, 70])
        np.testing.assert_array_equal(out.protected, [True, False, False])
        np.testing.assert_array_equal(out.audio_keep, [True, False, False])
        np.testing.assert_array_equal(out.aip_keep, [False, True, True])
        np.testing.assert_allclose(out.label, 0.0)
        stats = selector.epoch_metrics()
        self.assertEqual(stats["ccs_protected_count"], 1)
        self.assertAlmostEqual(stats["audio_keep_rate"], 1 / 18)
        selector.reset_epoch_stats()
        self.assertEqual(selector.epoch_metrics()["ccs_protected_count"], 0)
        self.assertTrue(np.isfinite(selector.history[0, :]).all())

    def test_ccs_does_not_mask_already_selected_sample(self):
        s = DMILSelector(epochs=6, alpha=0, warmup_epochs=0,
                         ccs=True, sample_ids=[1])
        for epoch in range(5):
            select(s, [0.01 + 0.02 * epoch], epoch, [1])
        out = select(s, [0.6], 5, [1])
        self.assertTrue(out.audio_keep[0])
        self.assertTrue(out.aip_keep[0])
        self.assertFalse(out.protected[0])
        self.assertAlmostEqual(out.label[0], 0.6)

    def test_ccs_uses_raw_score_history_even_with_mda(self):
        s = DMILSelector(epochs=2, alpha=1, momentum=0, warmup_epochs=0,
                         ccs=True, sample_ids=[1, 2])
        out = select(s, [0.1, 0.2], 0, [1, 2])
        self.assertFalse(np.allclose(out.raw, out.calibrated))
        np.testing.assert_allclose(s.history[:, 0], out.raw)

    def test_ccs_rejects_duplicate_and_unknown_id(self):
        s = DMILSelector(epochs=2, alpha=0, ccs=True, sample_ids=[1, 4])
        with self.assertRaises(ValueError):
            select(s, [0.1], 0, [3])
        with self.assertRaises(ValueError):
            select(s, [0.1, 0.2], 0, [1, 1])
        select(s, [0.1], 0, [1])
        with self.assertRaises(ValueError):
            select(s, [0.2], 0, [1])
        with self.assertRaises(ValueError):
            DMILSelector(epochs=2, ccs=True, sample_ids=[1, 1])

    def test_rolling_window_ignores_older_uptrend(self):
        s = DMILSelector(epochs=11, alpha=0, warmup_epochs=0, ccs=True,
                         sample_ids=[1], ccs_window=5, ccs_min_history=5)
        for epoch in range(10):
            p = 0.01 + 0.01 * epoch if epoch < 5 else 0.16 - 0.02 * (epoch - 5)
            select(s, [p], epoch, [1])
        out = select(s, [0.05], 10, [1])
        self.assertFalse(out.protected[0])


@unittest.skipIf(torch is None, "PyTorch not installed")
class DMILTorchTest(unittest.TestCase):
    def test_bridge_backprop_only_to_aip(self):
        s = DMILSelector(epochs=1, alpha=0.5, momentum=0, warmup_epochs=0)
        a = torch.tensor([2.0, 3.0], requires_grad=True)
        v = torch.tensor([1.0, 0.5], requires_grad=True)
        p = torch.tensor([0.4, 0.7], requires_grad=True)
        loss, label, keep = compute_dmil_loss(s, a, v, p, 0.2, 3.0, 0)
        self.assertEqual(keep.dtype, torch.int32)
        self.assertEqual(label.shape, p.shape)
        self.assertFalse(label.requires_grad)
        loss.backward()
        self.assertIsNone(a.grad)
        self.assertIsNone(v.grad)
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_protected_bce_has_zero_gradient(self):
        # Entire batch protected: BCE remains finite, and AIP gradients vanish.
        s = DMILSelector(epochs=6, alpha=0, warmup_epochs=0, ccs=True,
                         sample_ids=[1])
        for epoch in range(5):
            select(s, [0.01 + 0.02 * epoch], epoch, [1])
        a, v = losses_from_prob([0.09])
        p = torch.tensor([0.3], requires_grad=True)
        loss, label, keep = compute_dmil_loss(
            s, torch.tensor(a), torch.tensor(v), p, 0.2, 1.0, 5, [1])
        self.assertEqual(keep.item(), 1)
        self.assertEqual(label.item(), 0)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertEqual(p.grad.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
