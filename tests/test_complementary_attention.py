"""CPU checks for complementary attention and its IMG wiring."""
import argparse
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from model.complementary import (
    CA_STAGES, add_ca_arguments, complementary_attention, get_ca_alpha,
    resolve_ca_config, set_ca_checkpoint_defaults,
)
from model.layers import (
    CQAttention, CrossMultiHeadAttentionBlock, EventAudioFusion,
    GlobalAudioFusion, MultiHeadAttentionBlock, SlotAttention, WeightedPool,
)


class TestComplementaryAttention(unittest.TestCase):
    def test_signed_formula_and_gradient(self):
        scores = torch.tensor([[1., 2., 3., 4.]], requires_grad=True)
        weights, positive = complementary_attention(scores, alpha=0.1)
        expected = 1.1 * scores.softmax(-1) - 0.1 * (-scores).softmax(-1)
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(weights.sum(-1), torch.ones(1))
        self.assertLess(weights[0, 0].item(), 0)
        torch.testing.assert_close(positive, scores.softmax(-1))
        (weights * scores.detach()).sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_mask_and_empty_slice(self):
        scores = torch.tensor([[1., 2., -1.e30], [4., 3., 2.]], requires_grad=True)
        mask = torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.bool)
        weights, positive = complementary_attention(scores, mask, alpha=0.4)
        expected = 1.4 * scores[0, :2].softmax(-1) - 0.4 * (-scores[0, :2]).softmax(-1)
        torch.testing.assert_close(weights[0, :2], expected)
        torch.testing.assert_close(weights[~mask], torch.zeros(4))
        torch.testing.assert_close(positive[~mask], torch.zeros(4))
        torch.testing.assert_close(weights.sum(-1), torch.tensor([1., 0.]))
        weights.square().sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        torch.testing.assert_close(scores.grad[~mask], torch.zeros(4))

    def test_uniform_and_disabled(self):
        scores = torch.ones(2, 5)
        for alpha in (0, 0.1, 1.0):
            weights, positive = complementary_attention(scores, alpha=alpha)
            torch.testing.assert_close(weights, positive)
        x = torch.randn(2, 3, 4)
        weights, _ = complementary_attention(x, dim=1, alpha=0)
        torch.testing.assert_close(weights, x.softmax(1))

    def test_half_precision(self):
        x = torch.tensor([[1., 2., 3.]], dtype=torch.float16)
        mask = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        weights, _ = complementary_attention(x, mask, alpha=0.1)
        self.assertEqual(weights.dtype, x.dtype)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertEqual(weights[0, 2].item(), 0.0)


class TestConfiguration(unittest.TestCase):
    def parser(self):
        parser = argparse.ArgumentParser()
        add_ca_arguments(parser)
        return parser

    def test_full_and_ablations(self):
        parser = self.parser()
        full = resolve_ca_config(parser.parse_args([]))
        self.assertTrue(all(get_ca_alpha(full, k) == 0.1 for k in CA_STAGES))
        only_t = resolve_ca_config(parser.parse_args(["--ca_alpha", "0", "--ca_alpha_t", "0.2"]))
        self.assertEqual(get_ca_alpha(only_t, "t"), 0.2)
        self.assertTrue(all(get_ca_alpha(only_t, k) == 0 for k in CA_STAGES if k != "t"))
        with self.assertRaises(ValueError):
            resolve_ca_config(parser.parse_args(["--ca_alpha_slot", "nan"]))

    def test_checkpoint_restore(self):
        parser = self.parser()
        saved = vars(resolve_ca_config(parser.parse_args(["--ca_alpha", "0.2", "--ca_alpha_slot", "0.05"])))
        set_ca_checkpoint_defaults(parser, saved, [])
        cfg = resolve_ca_config(parser.parse_args([]))
        self.assertEqual(get_ca_alpha(cfg, "slot"), 0.05)
        args = ["--ca_alpha", "0", "--ca_alpha_cross", "0.3"]
        set_ca_checkpoint_defaults(parser, saved, args)
        cfg = resolve_ca_config(parser.parse_args(args))
        self.assertEqual(get_ca_alpha(cfg, "slot"), 0.0)
        self.assertEqual(get_ca_alpha(cfg, "cross"), 0.3)
        set_ca_checkpoint_defaults(parser, {}, [])
        cfg = resolve_ca_config(parser.parse_args([]))
        self.assertTrue(all(get_ca_alpha(cfg, k) == 0 for k in CA_STAGES))
        self.assertEqual(get_ca_alpha(SimpleNamespace(), "q"), 0)


class TestLayers(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(515)
        self.context = torch.randn(2, 5, 8, requires_grad=True)
        self.query = torch.randn(2, 3, 8, requires_grad=True)
        self.c_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0.]])
        self.q_mask = torch.tensor([[1, 1, 1], [1, 1, 0.]])
        self.ap = torch.full((2, 1, 1), 0.5)

    def check_output(self, output, shape):
        self.assertEqual(tuple(output.shape), shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_cq_exact_formula(self):
        layer = CQAttention(8, 0.0, ca_alpha_q=0.2, ca_alpha_t=0.3)
        scores = layer.trilinear_attention(self.context, self.query)
        def pos_neg(dim, mask, alpha):
            p = scores.masked_fill(~mask.bool(), float("-inf")).softmax(dim)
            n = (-scores).masked_fill(~mask.bool(), float("-inf")).softmax(dim)
            return p + alpha * (p - n), p
        qw, qp = pos_neg(2, self.q_mask.unsqueeze(1), 0.2)
        tw, _ = pos_neg(1, self.c_mask.unsqueeze(2), 0.3)
        c2q = qw @ self.query
        q2c = qp @ (tw.transpose(1, 2) @ self.context)
        expected = layer.cqa_linear(torch.cat([
            self.context, c2q, self.context * c2q, self.context * q2c
        ], dim=2))
        out = layer(self.context, self.query, self.c_mask, self.q_mask)
        torch.testing.assert_close(out, expected)
        out.square().mean().backward()
        self.assertTrue(torch.isfinite(layer.w4mlu.grad).all())

    def test_cross_and_self(self):
        cross = CrossMultiHeadAttentionBlock(8, 2, 0.0, ca_alpha=0.1)
        out, prob = cross(self.context, self.query, self.c_mask.unsqueeze(1), self.q_mask.unsqueeze(1))
        self.check_output(out, (2, 5, 8))
        self.check_output(prob, (2, 2, 5, 3))
        self.assertTrue((prob >= 0).all())
        torch.testing.assert_close(prob[1, :, 3:], torch.zeros_like(prob[1, :, 3:]))
        torch.testing.assert_close(prob[1, :, :, 2], torch.zeros_like(prob[1, :, :, 2]))
        layer = MultiHeadAttentionBlock(8, 2, 0.0, ca_alpha=0.1)
        self_out = layer(self.context, self.c_mask)
        self.check_output(self_out, (2, 5, 8))
        (out.square().mean() + self_out.square().mean()).backward()
        self.assertTrue(torch.isfinite(self.context.grad).all())

    def test_event_slot_and_global_pool(self):
        pool = WeightedPool(8, ca_alpha=0.1)
        self.check_output(pool(self.context, self.c_mask), (2, 8))
        slot = SlotAttention(2, 3, 8, ca_alpha=0.1)
        self.check_output(slot(self.context, self.c_mask), (2, 3, 8))
        event = EventAudioFusion(8, 2, 3, 2, ca_alpha_event=0.2, ca_alpha_slot=0.1)
        glob = GlobalAudioFusion(8, 2, ca_alpha=0.1)
        event_out = event(self.context, self.context, self.ap, self.c_mask)
        glob_out = glob(self.context, self.context, self.ap, self.c_mask)
        self.check_output(event_out, (2, 5, 8))
        self.check_output(glob_out, (2, 5, 8))
        (event_out.square().mean() + glob_out.square().mean()).backward()
        self.assertTrue(torch.isfinite(self.context.grad).all())

    def test_no_new_parameters(self):
        for factory in (
            lambda a: CQAttention(8, ca_alpha_q=a, ca_alpha_t=a),
            lambda a: MultiHeadAttentionBlock(8, 2, 0.0, ca_alpha=a),
            lambda a: CrossMultiHeadAttentionBlock(8, 2, 0.0, ca_alpha=a),
            lambda a: WeightedPool(8, ca_alpha=a),
            lambda a: SlotAttention(2, 3, 8, ca_alpha=a),
        ):
            baseline, full = factory(0), factory(0.1)
            full.load_state_dict(baseline.state_dict(), strict=True)


class TestIMGWiring(unittest.TestCase):
    def test_both_model_variants(self):
        from model.IMGNet import IMGNet, IMGNet4VLM
        configs = SimpleNamespace(
            word_size=20, char_size=20, word_dim=12, char_dim=4, dim=8,
            drop_rate=0.0, video_feature_dim=6, audio_feature_dim=5,
            text_feature_dim=7, num_heads=2, max_pos_len=8,
            event_num=3, slot_layers=2, layers=1, ca_alpha=0.1,
        )
        vm = torch.tensor([[1., 1., 1., 1., 1.], [1., 1., 1., 0., 0.]])
        qm = torch.tensor([[1., 1., 1.], [1., 1., 0.]])
        v = torch.randn(2, 5, 6)
        a = torch.randn(2, 5, 5)
        words = torch.ones(2, 3, dtype=torch.long)
        chars = torch.ones(2, 3, 4, dtype=torch.long)
        text = torch.randn(2, 3, 7)
        for model_class in (IMGNet, IMGNet4VLM):
            with self.subTest(model=model_class.__name__):
                model = model_class(configs, word_vectors=None)
                for mod in ("v", "a"):
                    self.assertEqual(getattr(model, "transformer" + mod).ca_alpha, 0.1)
                    self.assertEqual(getattr(model, "cross_transformer" + mod).ca_alpha, 0.1)
                    self.assertEqual(getattr(model, "cq_attention" + mod).ca_alpha_q, 0.1)
                    self.assertEqual(getattr(model, "cq_attention" + mod).ca_alpha_t, 0.1)
                    self.assertEqual(getattr(model, "feature_encoder" + mod).attention_block.ca_alpha, 0.0)
                    self.assertEqual(getattr(model, "cq_concat" + mod).weighted_pool.ca_alpha, 0.0)
                self.assertEqual(model.PPmodule.weighted_poola.ca_alpha, 0.0)
                self.assertEqual(model.predictor_av.encoder.attention_block.ca_alpha, 0.0)
                self.assertEqual(model.event_audio_fusion.slot_attentiona.ca_alpha, 0.1)
                self.assertEqual(model.event_audio_fusion.cross_transformer_v.ca_alpha, 0.1)
                self.assertEqual(model.global_audio_fusion.global_audio.ca_alpha, 0.1)
                if model_class is IMGNet:
                    outputs = model(words, chars, v, vm, a, qm, 0.5)
                else:
                    outputs = model(v, vm, a, text, qm, 0.5)
                self.assertEqual(len(outputs), 10)
                for logits in outputs[:6]:
                    self.assertEqual(tuple(logits.shape), (2, 5))
                    self.assertTrue(torch.isfinite(logits).all())
                labels = torch.tensor([1, 1])
                loss = sum(F.cross_entropy(logits, labels) for logits in outputs[:6])
                loss.backward()
                self.assertTrue(torch.isfinite(model.cq_attentionv.w4mlu.grad).all())


if __name__ == "__main__":
    unittest.main()
