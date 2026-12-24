"""CPU smoke tests; run in the repository's PyTorch environment."""
import unittest
from types import SimpleNamespace

import torch
from model.cdds import MomentCDDS, DistributionSampler, _text_modal_consistency


class CDDSTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        # Pin the pre-UNet regression checks (including exact parameter counts).
        self.cfg = SimpleNamespace(dim=8, cdds_arch="mlp", cdds_topk=3, cdds_noise_std=0.0)
        self.module = MomentCDDS(self.cfg)
        self.va = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]]).float()
        self.q = torch.tensor([[1, 1, 1], [1, 1, 0]]).float()
        self.inputs = [torch.randn(2, 5, 8, requires_grad=True),
                       torch.randn(2, 5, 8, requires_grad=True),
                       torch.randn(2, 3, 8, requires_grad=True),
                       torch.randn(2, 3, 8, requires_grad=True)]
        self.start = torch.tensor([1, 0])
        self.end = torch.tensor([3, 2])

    def test_pairwise_semantic_sharing(self):
        self.assertEqual(set(self.module.semantic.keys()), {"vt", "at"})
        self.assertEqual(set(self.module.private.keys()), {"v", "a", "t"})
        # Same semantic head, same input, no noise: same output within a pair.
        # The two pair heads must not share any trainable parameters.
        self.module.eval()
        x = torch.randn(2, 3, 8)
        branches = self.module(x, x, x, x, self.q, self.q)
        torch.testing.assert_close(branches["v"][1], branches["tv"][1])
        torch.testing.assert_close(branches["a"][1], branches["ta"][1])
        self.assertTrue(
            set(map(id, self.module.semantic["vt"].parameters())).isdisjoint(
                set(map(id, self.module.semantic["at"].parameters()))
            )
        )
        # Verify that every stream backpropagates into its own pair head only.
        for key, head, other in (("v", "vt", "at"), ("tv", "vt", "at"),
                                 ("a", "at", "vt"), ("ta", "at", "vt")):
            self.module.zero_grad(set_to_none=True)
            _, semantic, _ = self.module._split(x, self.q, key)
            semantic.square().mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0
                                for p in self.module.semantic[head].parameters()))
            self.assertTrue(all(p.grad is None for p in self.module.semantic[other].parameters()))

    def test_independent_head_ablation_and_parameter_count(self):
        independent = MomentCDDS(SimpleNamespace(dim=128, cdds_arch="mlp", cdds_semantic_sharing="independent"))
        pairwise = MomentCDDS(SimpleNamespace(dim=128, cdds_arch="mlp"))
        self.assertEqual(set(independent.semantic.keys()), {"v", "a", "tv", "ta"})
        self.assertEqual(set(pairwise.semantic.keys()), {"vt", "at"})
        self.assertEqual(sum(p.numel() for p in independent.parameters()), 661120)
        self.assertEqual(sum(p.numel() for p in pairwise.parameters()), 528768)

    def test_shapes_padding_and_gradients(self):
        branches = self.module(*self.inputs, self.va, self.q)
        self.assertEqual(set(self.module.private.keys()), {"v", "a", "t"})
        for key, mask in zip(("v", "a", "tv", "ta"), (self.va, self.va, self.q, self.q)):
            original, semantic, private = branches[key]
            self.assertEqual(original.shape, semantic.shape)
            self.assertEqual(semantic.shape, private.shape)
            self.assertTrue(torch.equal(semantic[~mask.bool()], torch.zeros_like(semantic[~mask.bool()])))
            self.assertTrue(torch.equal(private[~mask.bool()], torch.zeros_like(private[~mask.bool()])))
        losses = self.module.compute_losses(
            branches, self.va, self.q, self.start, self.end, torch.ones(2)
        )
        total = sum(value for key, value in losses.items() if key != "audio_fraction")
        self.assertTrue(torch.isfinite(total).item())
        total.backward()
        for x in self.inputs:
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all().item())
        for sampler in (self.module.vt_sampler, self.module.at_sampler):
            self.assertIsNotNone(sampler.threshold_scale.grad)
            self.assertTrue(torch.isfinite(sampler.threshold_scale.grad).all().item())

    def test_no_relevant_audio(self):
        branches = self.module(*self.inputs, self.va, self.q)
        losses = self.module.compute_losses(
            branches, self.va, self.q, self.start, self.end, torch.zeros(2)
        )
        self.assertEqual(losses["at"].item(), 0.0)
        self.assertEqual(losses["audio_fraction"].item(), 0.0)
        self.assertTrue(all(torch.isfinite(value).item() for value in losses.values()))

    def test_moment_excludes_background_from_sampling(self):
        branches = self.module(*self.inputs, self.va, self.q)
        before = self.module.compute_losses(
            branches, self.va, self.q, self.start, self.end, torch.ones(2)
        )
        modified = dict(branches)
        v, vs, vm = branches["v"]
        vs_changed = vs.detach().clone()
        vs_changed[0, 0] += 1000.0  # valid context but outside first GT interval
        modified["v"] = v, vs_changed, vm
        after = self.module.compute_losses(
            modified, self.va, self.q, self.start, self.end, torch.ones(2)
        )
        torch.testing.assert_close(before["vt"], after["vt"])

    def test_shared_text_distribution(self):
        x = torch.randn(2, 3, 8)
        torch.testing.assert_close(_text_modal_consistency(x, x, self.q), torch.tensor(0.0))
        self.assertGreater(_text_modal_consistency(x, x + 1, self.q).item(), 0.0)

    def test_sampling_preserves_ranks_and_ties(self):
        sampler = DistributionSampler(1, topk=1)
        source = torch.tensor([[3.0], [1.0], [2.0]])
        target = torch.tensor([[30.0], [10.0], [20.0]])
        mapped = sampler._map(source, target, 0)
        torch.testing.assert_close(mapped, target)
        tied = sampler._map(torch.ones(3, 1), target, 0)
        torch.testing.assert_close(tied, torch.full((3, 1), 20.0))

    def test_empty_or_singleton_masks(self):
        sampler = DistributionSampler(8)
        x, y = self.inputs[0], self.inputs[2]
        singleton = torch.zeros_like(self.va)
        singleton[0, 0] = 1
        loss, mx, my = sampler(x, y, singleton, self.q)
        self.assertEqual(loss.item(), 0.0)
        self.assertIsNone(mx)
        self.assertIsNone(my)

    def test_eval_no_random_noise_or_sampling(self):
        self.module.noise_std = 0.1
        self.module.eval()
        with torch.no_grad():
            a = self.module(*self.inputs, self.va, self.q)
            b = self.module(*self.inputs, self.va, self.q)
        for key in a:
            torch.testing.assert_close(a[key][1], b[key][1])
            torch.testing.assert_close(a[key][2], b[key][2])


class IMGIntegrationTest(unittest.TestCase):
    def test_both_model_entry_points_and_baseline(self):
        from model.IMGNet import IMGNet, IMGNet4VLM
        torch.manual_seed(11)
        cfg = SimpleNamespace(
            dim=8, num_heads=2, drop_rate=0.0, max_pos_len=8,
            word_size=20, char_size=20, word_dim=12, char_dim=5,
            video_feature_dim=12, audio_feature_dim=6, text_feature_dim=10,
            event_num=2, slot_layers=1, layers=1, use_cdds=True,
            cdds_arch="unet", cdds_noise_std=0.05, cdds_topk=2,
        )
        video, audio = torch.randn(2, 6, 12), torch.randn(2, 6, 6)
        text = torch.randn(2, 3, 10)
        va = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]]).float()
        q = torch.tensor([[1, 1, 1], [1, 1, 0]]).float()
        words = torch.tensor([[2, 3, 4], [2, 5, 0]])
        chars = torch.randint(1, 19, (2, 3, 4))
        for cls, args in (
            (IMGNet, (words, chars, video, va, audio, q, 1.0)),
            (IMGNet4VLM, (video, va, audio, text, q, 1.0)),
        ):
            cfg.use_cdds = True
            model = cls(cfg, None).train()
            outputs = model(*args, return_aux=True)
            self.assertEqual(len(outputs), 11)
            self.assertEqual(outputs[0].shape, va.shape)
            self.assertEqual(outputs[10]["v"][1].shape, (2, 6, 8))
            loss = model.compute_loss(outputs[0], outputs[1],
                                      torch.tensor([1, 0]), torch.tensor([3, 2])).mean()
            aux_losses = model.cdds.compute_losses(outputs[-1], va, q,
                                                  torch.tensor([1, 0]), torch.tensor([3, 2]),
                                                  torch.ones(2))
            loss = loss + sum(v for k, v in aux_losses.items() if k != "audio_fraction")
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for p in model.cdds.noise_encoder.parameters()))
            model.eval()
            with torch.no_grad():
                self.assertEqual(len(model(*args)), 10)
            cfg.use_cdds = False
            baseline = cls(cfg, None).eval()
            with torch.no_grad():
                self.assertEqual(len(baseline(*args)), 10)
                self.assertIsNone(baseline(*args, return_aux=True)[-1])


if __name__ == "__main__":
    unittest.main()
