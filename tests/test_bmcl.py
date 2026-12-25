"""Synthetic BMCL math and runner regressions (no checkpoint/data needed)."""
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from model.bmcl import (
    ROUTES, FEATURE_DIM, BMCLRouter, boundary_log_probs, joint_log_scores,
    iou_grid, expected_quality, quality_target, route_features, route_loss,
    mixture_log_scores, decode, decoded_ious,
)
from bmcl import evaluate, normalized_gt, video_split, save_router, read_router_checkpoint


def synthetic():
    # GT clips [1,2]. V sees the correct start; AV sees the correct end.
    # Fifth location is padding with huge logit, which must not win.
    mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)
    def peak(i):
        z = torch.full((1, 5), -30.0)
        z[0, i] = 30
        z[0, 4] = 999
        return z
    lp = boundary_log_probs(peak(1), peak(3), peak(0), peak(2), mask)
    gt = torch.tensor([[0.25, 0.75]])
    return lp, mask, gt


class TestBMCL(unittest.TestCase):
    def test_route_order_padding_and_exact_decode(self):
        lp, mask, _ = synthetic()
        self.assertEqual(ROUTES, ("V-V", "V-AV", "AV-V", "AV-AV"))
        self.assertTrue(torch.isneginf(lp[..., 4]).all())
        self.assertTrue(torch.allclose(lp.exp().sum(-1), torch.ones(1, 4)))
        joint = joint_log_scores(lp, mask)
        self.assertTrue(torch.isneginf(joint[..., 4, :]).all())
        self.assertTrue(torch.isneginf(joint[..., :, 4]).all())
        self.assertTrue(torch.isneginf(joint[..., 3, 0]).all())
        s, e = decode(joint)
        self.assertEqual(s.tolist(), [[1, 1, 0, 0]])
        self.assertEqual(e.tolist(), [[3, 2, 3, 2]])

    def test_continuous_tiou_expected_quality_and_oracle(self):
        lp, mask, gt = synthetic()
        joint = joint_log_scores(lp, mask)
        grid = iou_grid(mask, gt)
        actual = decoded_ious(joint, grid)
        want = torch.tensor([[2/3, 1.0, 0.5, 2/3]])
        self.assertTrue(torch.allclose(actual, want, atol=1e-6))
        self.assertTrue(torch.allclose(expected_quality(joint, grid), want, atol=1e-6))
        self.assertEqual(quality_target(want, 0.1).argmax(-1).item(), 1)

    def test_router_mixture_and_oracle_metrics(self):
        lp, mask, gt = synthetic()
        joint = joint_log_scores(lp, mask)
        f = route_features(lp, mask, joint, torch.tensor([0.6]))
        self.assertEqual(f.shape, (1, FEATURE_DIM))
        self.assertTrue(torch.isfinite(f).all())
        logits = torch.tensor([[-20.0, 20.0, -20.0, -20.0]])
        self.assertEqual(tuple(t.item() for t in decode(mixture_log_scores(joint, logits))), (1, 2))
        router = BMCLRouter(hidden_dim=8, dropout=0)
        for p in router.parameters():
            p.data.zero_()
        router.net[-1].bias.data.copy_(logits[0])
        report = evaluate([{"features": f, "log_probs": lp, "mask": mask, "gt": gt}],
                          torch.device("cpu"), router)
        self.assertAlmostEqual(report["metrics"]["BMCL"]["mIoU"], 100)
        self.assertAlmostEqual(report["metrics"]["oracle_same_branch"]["mIoU"], 200/3, places=4)
        self.assertEqual(report["hybrid_oracle_improved_percent"], 100)

    def test_invalid_pair_probability_is_not_renormalized(self):
        mask = torch.ones(1, 3, dtype=torch.bool)
        start = torch.tensor([[-80., -80., 80.]])
        end = torch.tensor([[80., -80., -80.]])
        lp = boundary_log_probs(start, end, start, end, mask)
        joint = joint_log_scores(lp, mask)
        q = expected_quality(joint, iou_grid(mask, torch.tensor([[0., 1.]])))
        self.assertTrue((q < 1e-10).all())
        s, e = decode(joint)
        self.assertTrue((s <= e).all())  # log-space argmax avoids underflow tie

    def test_single_clip_and_router_gradients(self):
        mask = torch.tensor([[True, False]])
        z = torch.tensor([[0., 999.]])
        lp = boundary_log_probs(z, z, z, z, mask)
        joint = joint_log_scores(lp, mask)
        q = expected_quality(joint, iou_grid(mask, torch.tensor([[0., 1.]])))
        self.assertTrue(torch.allclose(q, torch.ones(1, 4)))
        f = route_features(lp, mask, joint, torch.tensor([0.4]))
        self.assertTrue(torch.isfinite(f).all())
        router = BMCLRouter(hidden_dim=4, dropout=0)
        q.requires_grad_()
        loss = route_loss(router(f), q, 0.1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNone(q.grad)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in router.parameters()))

    def test_invalid_mask_and_temperature(self):
        z = torch.zeros(1, 3)
        for bad in (torch.tensor([[0, 0, 0]]), torch.tensor([[1, 0, 1]])):
            with self.assertRaises(ValueError):
                boundary_log_probs(z, z, z, z, bad)
        with self.assertRaises(ValueError):
            quality_target(torch.ones(1, 4), 0)

    def test_video_split_and_coordinate_check(self):
        records = [{"vid": i} for i in ("a", "a", "b", "c", "c")]
        train, val = video_split(records, 0.34, 515)
        self.assertFalse({r["vid"] for r in train} & {r["vid"] for r in val})
        self.assertEqual(len(train) + len(val), len(records))
        self.assertEqual((train, val), video_split(records, 0.34, 515))
        r = [{"vid": "a", "v_len": 4, "duration": 10., "s_time": 2.5, "e_time": 7.5}]
        gt = normalized_gt(r, torch.tensor([4]), torch.device("cpu"))
        self.assertTrue(torch.allclose(gt, torch.tensor([[0.25, 0.75]])))
        with self.assertRaises(ValueError):
            normalized_gt(r, torch.tensor([5]), torch.device("cpu"))


    def test_router_checkpoint_metadata_roundtrip(self):
        router = BMCLRouter(hidden_dim=8, dropout=0.1)
        meta = {"format_version": 1, "routes": list(ROUTES), "dropout": 0.1,
                "val_fraction": 0.1, "model_config": {"max_pos_len": 128}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "router.pt"
            save_router(path, router, meta)
            # Releases lacking weights_only altogether need explicit permission;
            # where supported, the new format must load in restricted mode.
            import inspect
            trust = "weights_only" not in inspect.signature(torch.load).parameters
            restored = read_router_checkpoint(path, trust=trust)
            self.assertEqual(restored["dropout"], 0.1)
            self.assertEqual(restored["model_config"], meta["model_config"])
            self.assertEqual(restored["routes"], list(ROUTES))
            for name, param in router.state_dict().items():
                self.assertTrue(torch.equal(restored["router_state"][name], param))

    def test_legacy_router_requires_explicit_trust(self):
        error = pickle.UnpicklingError("Unsupported operand 71")
        with mock.patch("bmcl.torch.load", side_effect=error) as loader:
            with self.assertRaisesRegex(RuntimeError, "--trust-router-checkpoint"):
                read_router_checkpoint("old.pt")
            self.assertEqual(loader.call_count, 1)
        legacy = {"format_version": 1, "dropout": 0.1, "router_state": {}}
        with mock.patch("bmcl.torch.load", side_effect=[error, legacy]) as loader:
            self.assertEqual(read_router_checkpoint("old.pt", trust=True), legacy)
            self.assertTrue(loader.call_args_list[0][1]["weights_only"])
            self.assertFalse(loader.call_args_list[-1][1]["weights_only"])


if __name__ == "__main__":
    unittest.main()
