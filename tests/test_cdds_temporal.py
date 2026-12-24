"""Temporal CDDS alignment checks using synthetic clips and query tokens."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from model.cdds import DistributionSampler, MomentCDDS, background_mask, temporal_nce
from util.data_loader import other_positive_mask, repeated_query_spans


class TemporalNCETest(unittest.TestCase):
    def test_iv2_alternate_windows_are_excluded_without_changing_cached_labels(self):
        record = dict(vid="v", qid="qid_1", s_ind=0, e_ind=1, duration=8., v_len=8)
        row = dict(vid="v", qid=1, relevant_windows=[[0., 2.], [4., 6.]])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "train.jsonl"
            path.write_text(json.dumps(row), encoding="utf-8")
            repeated = repeated_query_spans([record], path)
        self.assertEqual((record["s_ind"], record["e_ind"]), (0, 1))
        mask = other_positive_mask([record], repeated, length=8)
        self.assertEqual(mask.nonzero().tolist(), [[0, 4], [0, 5]])

    def test_alternate_spans_are_scoped_to_the_same_training_video_and_query(self):
        def item(vid, qid, start, words):
            return dict(vid=vid, qid=qid, s_ind=start, e_ind=start+1, words=words)
        a = item("v", 1, 0, ["open", "door"])
        b = item("v", 2, 4, ["open", "door"])
        c = item("v", 3, 2, ["close", "door"])
        d = item("w", 1, 6, ["open", "door"])
        repeated = repeated_query_spans([a, b, b, c, d])
        mask = other_positive_mask([c, b, a, d], repeated, length=8)
        self.assertEqual(mask.nonzero().tolist(), [[1, 0], [1, 1], [2, 4], [2, 5]])
        self.assertIsNone(other_positive_mask([a], repeated_query_spans([a, a]), 8))

    def test_single_clip_keeps_temporal_loss_and_reconstruction_but_skips_word_nce(self):
        sampler = DistributionSampler(2, topk=1, temperature=1.)
        v = torch.tensor([[[1., 0.], [0., 1.]]])
        q = torch.tensor([[[.5, .2], [.7, .1], [.1, .3]]])
        fg = torch.tensor([[True, False]])
        time, word, vx, qx = sampler.temporal(v, q, fg, torch.ones(1, 3), ~fg)
        self.assertGreater(time.item(), 0.)
        self.assertEqual(word.item(), 0.)
        self.assertEqual(tuple(vx.shape), (1, 2))
        self.assertEqual(tuple(qx.shape), (3, 2))

    def test_single_pair_mapping_matches_flat_cdf_on_valid_positions(self):
        torch.manual_seed(515)
        sampler = DistributionSampler(4, topk=3)
        v, q = torch.randn(1, 6, 4), torch.randn(1, 5, 4)
        fg = torch.tensor([[False, True, True, True, False, False]])
        qm = torch.tensor([[True, True, True, True, False]])
        time, word, vx, qx = sampler.temporal(v, q, fg, qm, ~fg)
        torch.testing.assert_close(vx, sampler._map(v[fg], q[qm], 0))
        torch.testing.assert_close(qx, sampler._map(q[qm], v[fg], 1))
        (time + word).backward()
        grad = sampler.threshold_scale.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad.abs().sum(1) > 0).all())

    def test_denominator_contains_only_own_positive_and_same_video_background(self):
        # Two GT positions, two negatives, one ignored clip. The overlapping
        # masks deliberately try to include both GTs as negatives.
        x = torch.tensor([[[2., 0.], [0., 4.], [-1., 0.], [0., -1.], [2., 2.]]])
        y = torch.tensor([[[1., 0.], [1., 0.], [3., 3.], [2., 1.], [0., 1.]]])
        fg = torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.bool)
        bg = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)
        # The two positive logits are 2 and 0. Both anchors see -2 and 0.
        expected = (math.log(1 + math.exp(-4) + math.exp(-2))
                    + math.log(2 + math.exp(-2))) / 2
        self.assertAlmostEqual(temporal_nce(x, y, fg, bg, .5).item(), expected, places=6)

    def test_weight_each_eligible_anchor_once_and_skip_rows_without_negatives(self):
        fg = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        x = torch.ones(3, 4, 2)
        # Equal cosine scores give log(number of candidates) per anchor.
        expected = (2 * math.log(3) + math.log(4)) / 3
        loss = temporal_nce(x, x, fg, ~fg, .1)
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_background_gradient_and_ignored_positions(self):
        x = torch.tensor([[[1., 1.], [0., 1.], [1., 0.]]], requires_grad=True)
        y = torch.tensor([[[1., 0.], [1., 1.], [1., 1.]]], requires_grad=True)
        fg = torch.tensor([[True, False, False]])
        bg = torch.tensor([[False, True, False]])
        temporal_nce(x, y, fg, bg, .5).backward()
        # Gradient descent decreases the negative's component along the anchor.
        self.assertGreater(x.grad[0, 1, 0].item(), 0.)
        self.assertLess(x.grad[0, 0, 0].item(), 0.)
        self.assertEqual(x.grad[0, 2].abs().sum().item(), 0.)
        self.assertEqual(y.grad[0, 1:].abs().sum().item(), 0.)
        self.assertGreater(y.grad[0, 0].abs().sum().item(), 0.)

    def test_no_valid_anchor_is_a_differentiable_zero(self):
        x = torch.ones(2, 3, 2, requires_grad=True)
        fg = torch.tensor([[False] * 3, [True] * 3])
        loss = temporal_nce(x, x, fg, ~fg, .1)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertEqual(x.grad.abs().sum().item(), 0.)

    def test_both_boundaries_known_positives_and_padding(self):
        valid = torch.tensor([[1] * 10 + [0, 0]], dtype=torch.bool)
        fg = torch.zeros_like(valid)
        fg[:, 2:5] = True
        excluded = torch.zeros_like(valid)
        excluded[:, 8] = True
        bg = background_mask(valid, fg, 1, excluded)
        self.assertEqual(bg[0].nonzero().flatten().tolist(), [0, 6])
        self.assertTrue(torch.equal(background_mask(valid, fg, 0), valid & ~fg))
        self.assertFalse(background_mask(valid, fg, 50).any())


class TemporalSamplingTest(unittest.TestCase):
    def test_cdf_transport_uses_only_paired_tokens_and_respects_ties(self):
        # A single channel makes the channel weight exactly one. Invalid
        # values would perturb both ranks and interpolation if not masked.
        sampler = DistributionSampler(1)
        v = torch.tensor([[[3.], [-99.], [1.]], [[5.], [5.], [7.]]])
        q = torch.tensor([[[10.], [20.], [-99.]], [[300.], [100.], [200.]]])
        fg = torch.tensor([[True, False, True], [True, True, True]])
        qm = torch.tensor([[True, True, False], [True, True, True]])
        _, _, vx, tx = sampler.temporal(v, q, fg, qm, ~fg)
        torch.testing.assert_close(vx.flatten(), torch.tensor([20., 10., 150., 150., 300.]))
        torch.testing.assert_close(tx.flatten(), torch.tensor([1., 3., 7., 5., 5.]))

    def test_swapping_queries_changes_the_loss_but_preserves_batch_statistics(self):
        sampler = DistributionSampler(1, temperature=1.)
        v = torch.tensor([[[1.], [-1.]], [[-1.], [1.]]])
        q = torch.tensor([[[2.]], [[-2.]]])
        fg = torch.tensor([[True, False], [True, False]])
        qm = torch.ones(2, 1, dtype=torch.bool)
        good, word, _, _ = sampler.temporal(v, q, fg, qm, ~fg)
        bad, _, _, _ = sampler.temporal(v, q.flip(0), fg, qm, ~fg)
        self.assertAlmostEqual(good.item(), math.log1p(math.exp(-2)), places=6)
        self.assertAlmostEqual(bad.item(), math.log1p(math.exp(2)), places=6)
        self.assertEqual(word.item(), 0.)  # single word has no competitors

    def test_gradient_routing_margin_and_audio_gate(self):
        torch.manual_seed(515)
        model = MomentCDDS(SimpleNamespace(
            dim=8, num_heads=2, cdds_contrast="temporal", cdds_bg_margin=1,
            cdds_temperature=.5, cdds_topk=3))
        branches = {}
        for key, length in (("v", 9), ("a", 9), ("tv", 3), ("ta", 3)):
            x = torch.randn(2, length, 8, requires_grad=True)
            branches[key] = (x.detach(), x, torch.randn_like(x))
        valid = torch.tensor([[1] * 8 + [0]] * 2, dtype=torch.bool)
        qm = torch.tensor([[True, True, False], [True, True, True]])
        exclude = torch.zeros_like(valid)
        exclude[:, 6] = True  # GT 2:4, margin 1, other event 6. Only 0 is negative.
        args = (branches, valid, qm, torch.tensor([2, 2]), torch.tensor([4, 4]))
        losses = model.compute_losses(*args, torch.tensor([1., 0.]),
                                      sample_alignment=True, exclude_mask=exclude)
        self.assertGreater(losses["vt_time"].item(), 0.)
        self.assertGreater(losses["at_time"].item(), 0.)
        self.assertEqual(losses["audio_fraction"].item(), .5)
        (losses["vt"] + losses["at"]).backward()
        for key in ("v", "a"):
            grad = branches[key][1].grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[0, 0].abs().sum().item(), 0.)
            self.assertEqual(grad[:, [1, 5, 6, 7, 8]].abs().sum().item(), 0.)
        for key in ("a", "ta"):
            self.assertEqual(branches[key][1].grad[1].abs().sum().item(), 0.)
        for key in ("tv", "ta"):
            self.assertEqual(branches[key][1].grad[0, 2].abs().sum().item(), 0.)
        no_audio = model.compute_losses(*args, torch.zeros(2), sample_alignment=True,
                                        exclude_mask=valid)
        self.assertEqual(no_audio["at"].item(), 0.)
        self.assertEqual(no_audio["vt_time"].item(), 0.)
        self.assertGreater(no_audio["vt_word"].item(), 0.)

    def test_empty_query_or_invalid_interval_has_no_alignment(self):
        model = MomentCDDS(SimpleNamespace(dim=8, num_heads=2, cdds_contrast="temporal"))
        x = torch.randn(2, 4, 8)
        branches = {key: (x, x, x) for key in ("v", "a", "tv", "ta")}
        vm = torch.tensor([[True] * 4, [True, True, True, False]])
        qm = torch.tensor([[False] * 4, [True] * 4])
        losses = model.compute_losses(branches, vm, qm, torch.tensor([1, 1]),
                                      torch.tensor([2, 3]), torch.ones(2), sample_alignment=True)
        for name in ("vt", "at", "x_reconstruction"):
            self.assertEqual(losses[name].item(), 0.)


if __name__ == "__main__":
    unittest.main()
