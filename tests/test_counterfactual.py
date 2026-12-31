"""Run: python -m unittest discover -s tests -p test_counterfactual.py -v."""
import math
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from warm_up import counterfactual_delta, ExpUp
from util.cf_config import counterfactual_objective

try:
    import torch
    from torch import nn
    from model.counterfactual import (
        DIRECTIONS, CounterfactualEvaluator, CounterfactualCorrector, CounterfactualMixin,
        parameter_supervision, correction_mask,
        candidate_weights, candidate_risks, select_candidate, search_candidates,
        gather_candidate, deterministic_modules, mix_modalities,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class ScheduleTests(unittest.TestCase):
    def test_warmup_and_first_active_epoch(self):
        self.assertEqual(counterfactual_delta(0), 0)
        self.assertEqual(counterfactual_delta(9), 0)
        self.assertAlmostEqual(counterfactual_delta(10), 0.05)
        self.assertAlmostEqual(counterfactual_delta(11), 0.095)
        self.assertAlmostEqual(ExpUp(10).get_value(10), 1.0)

    def test_schedule_is_monotonic_and_bounded(self):
        schedule = [counterfactual_delta(t, 15, 0.9, 0.75, ramp_epochs=0) for t in range(100)]
        self.assertEqual(schedule[:15], [0.0] * 15)
        self.assertTrue(all(a <= b for a, b in zip(schedule, schedule[1:])))
        self.assertLessEqual(max(schedule), 0.75)
        self.assertGreater(schedule[-1], 0.749)
        self.assertEqual(counterfactual_delta(10, beta=0, delta_max=1), 1)

    def test_plateau(self):
        self.assertAlmostEqual(counterfactual_delta(29), 0.5 * (1 - 0.9 ** 20))
        self.assertEqual(counterfactual_delta(29), counterfactual_delta(100))
        self.assertLess(counterfactual_delta(28), counterfactual_delta(29))

    def test_invalid_schedule(self):
        for kwargs in (dict(start_epoch=9), dict(beta=1), dict(beta=-0.1),
                       dict(beta=math.nan), dict(delta_max=0), dict(delta_max=1.1),
                       dict(delta_max=math.nan), dict(ramp_epochs=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                counterfactual_delta(0, **kwargs)


@unittest.skipIf(torch is None, "PyTorch required")
class CounterfactualTests(unittest.TestCase):
    def test_candidates(self):
        p0 = torch.tensor([0.4, 0.8]).reshape(2, 1, 1)
        candidates = candidate_weights(p0, 0.5)
        self.assertEqual(tuple(candidates.shape), (2, 27, 3))
        self.assertEqual(DIRECTIONS[0], (0, 0, 0))
        self.assertEqual(len(set(DIRECTIONS)), 27)
        self.assertEqual(sum(sum(x != 0 for x in d) == 1 for d in DIRECTIONS), 6)
        self.assertEqual(sum(sum(x != 0 for x in d) == 2 for d in DIRECTIONS), 12)
        self.assertEqual(sum(sum(x != 0 for x in d) == 3 for d in DIRECTIONS), 8)
        self.assertEqual(torch.unique(candidates[0], dim=0).size(0), 27)
        torch.testing.assert_close(candidates[:, 0], p0.reshape(2, 1).expand(-1, 3))
        torch.testing.assert_close(candidates[0, DIRECTIONS.index((-1, 0, 1))],
                                   torch.tensor([0.2, 0.4, 0.7]))
        extreme = candidate_weights(torch.tensor([0.0, 1.0]), 1)
        self.assertTrue(bool(((extreme >= 0) & (extreme <= 1)).all()))
        self.assertTrue(bool((candidate_weights(p0, 0) == p0.reshape(2, 1, 1)).all()))

    def test_joint_selection_and_factual_fallback(self):
        p = candidate_weights(torch.tensor([0.4, 0.4, 0.4]), 0.5)
        gain = -torch.ones(3, 27)
        gain[:, 0] = 0
        best = DIRECTIONS.index((1, -1, 1))
        gain[0, best] = 0.7
        gain[1, 1] = 0.01
        gain[2, 10] = 0.0
        self.assertEqual(select_candidate(gain, p).tolist(), [best, 1, 0])
        self.assertEqual(select_candidate(gain, p, margin=0.02).tolist(), [best, 0, 0])
        self.assertEqual(select_candidate(gain, p, l1=10).tolist(), [0, 0, 0])
        torch.testing.assert_close(gather_candidate(p, torch.tensor([best, 1, 0])),
                                   torch.stack((p[0, best], p[1, 1], p[2, 0])))
        degenerate = candidate_weights(torch.tensor([0.0]), 0.5)
        invalid_gain = torch.zeros(1, 27)
        invalid_gain[0, DIRECTIONS.index((-1, -1, -1))] = 1.0
        self.assertEqual(select_candidate(invalid_gain, degenerate).item(), 0)

    def test_chunk_search_matches_reference(self):
        torch.manual_seed(5)
        components = tuple((torch.randn(2, 4, 3), torch.randn(2, 4, 3)) for _ in range(3))
        candidates = candidate_weights(torch.tensor([0.3, 0.7]), 0.4)
        mask = torch.tensor([[1., 1., 1., 1.], [1., 1., 0., 0.]])

        def decode(a, b, c, m):
            f = a + 2 * b + 3 * c
            return f, f[..., 0].masked_fill(m == 0, -1e30), f[..., 1].masked_fill(m == 0, -1e30), f[..., 2]

        ref = search_candidates(components, candidates, mask, decode, 1)
        for chunk in (2, 3, 8, 27):
            actual = search_candidates(components, candidates, mask, decode, chunk)
            for observed, expected in zip(actual, ref):
                torch.testing.assert_close(observed, expected)
        simple = search_candidates(components, candidates, mask, decode, 3, collect_summaries=False)
        self.assertIsNone(simple[-1])
        for observed, expected in zip(simple[:3], ref[:3]):
            torch.testing.assert_close(observed, expected)
        starts, ends, _, summary = ref
        self.assertEqual(tuple(summary.shape), (2, 27, 3))
        labels = (torch.tensor([0, 1]), torch.tensor([3, 1]))
        risks = candidate_risks(starts, ends, labels)
        manual = torch.stack([
            nn.functional.cross_entropy(starts[:, k], labels[0], reduction='none')
            + nn.functional.cross_entropy(ends[:, k], labels[1], reduction='none')
            for k in range(27)], dim=1)
        torch.testing.assert_close(risks, manual)
        self.assertTrue(bool((starts[1, :, 2:] == -1e30).all()))

    def test_evaluator_checkpoint_and_gradient_isolation(self):
        evaluator = CounterfactualEvaluator(4)
        summary = torch.randn(2, 27, 4, requires_grad=True)
        candidates = candidate_weights(torch.tensor([0.2, 0.5], requires_grad=True), 0.5)
        predicted = evaluator(summary, candidates)
        self.assertTrue(bool((predicted == 0).all()))
        loss = nn.functional.smooth_l1_loss(predicted[:, 1:], torch.ones(2, 26))
        loss.backward()
        self.assertIsNone(summary.grad)
        self.assertIsNotNone(evaluator.net[-1].weight.grad)
        evaluator.active_delta.fill_(0.37)
        restored = CounterfactualEvaluator(4)
        restored.load_state_dict(evaluator.state_dict(), strict=True)
        self.assertAlmostEqual(restored.active_delta.item(), 0.37, places=6)

    def test_dropout_modes_restored_gru_stays_training(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            module = nn.Sequential(nn.Dropout(0.5), nn.GRU(4, 4, batch_first=True)).to(device)
            module.train()
            dropout, gru = module
            with deterministic_modules(module):
                self.assertFalse(dropout.training)
                self.assertTrue(gru.training)
                gru(torch.randn(2, 3, 4, device=device))[0].sum().backward()
            self.assertTrue(dropout.training)
            dropout.eval()
            with deterministic_modules(module):
                self.assertFalse(dropout.training)
            self.assertFalse(dropout.training)
            self.assertTrue(gru.training)

    def test_real_fusion_endpoints_reproduce_original(self):
        from model.layers import LocalAudioFusion, EventAudioFusion, GlobalAudioFusion
        modules = (LocalAudioFusion(4, 2, 0.3), EventAudioFusion(4, 2, 2, 1, 0.3),
                   GlobalAudioFusion(4, 2, 0.3))
        v, a = torch.randn(2, 4, 4), torch.randn(2, 4, 4)
        p, mask = torch.rand(2, 1, 1), torch.ones(2, 4)
        for module in modules:
            module.train()
            torch.manual_seed(9)
            original = module(v, a, p, mask)
            torch.manual_seed(9)
            x, y = module.fusion.normalized_modalities(*module.modalities(v, a, mask))
            torch.testing.assert_close((1 - p) * x + p * y, original)

    def test_independent_corrector_parameter_update_and_bounds(self):
        torch.manual_seed(17)
        corrector = CounterfactualCorrector(4)
        optimizer = torch.optim.SGD(corrector.parameters(), lr=0.5)
        components = tuple((torch.randn(1, 3, 4, requires_grad=True),
                            torch.randn(1, 3, 4, requires_grad=True)) for _ in range(3))
        p0 = torch.tensor([0.5], requires_grad=True)
        mask = torch.ones(1, 3)
        oracle = torch.tensor([[0.75, 0.25, 0.5]], requires_grad=True)
        before = corrector(components, p0, mask, 0.5)
        torch.testing.assert_close(before, torch.full((1, 3), 0.5))
        self.assertFalse(bool(correction_mask(before, p0).any()))
        loss = parameter_supervision(before, oracle, 0.5)
        old_bias = [head[-1].bias.detach().clone() for head in corrector.heads]
        optimizer.zero_grad()
        loss.backward()
        # The teacher and original anchor are not trained by the new p loss.
        self.assertIsNone(oracle.grad)
        self.assertIsNone(p0.grad)
        self.assertTrue(all(x.grad is None for pair in components for x in pair))
        self.assertLess(corrector.heads[0][-1].bias.grad.item(), 0)
        self.assertGreater(corrector.heads[1][-1].bias.grad.item(), 0)
        self.assertEqual(corrector.heads[2][-1].bias.grad.item(), 0)
        optimizer.step()
        after = corrector(components, p0, mask, 0.5)
        self.assertFalse(torch.equal(old_bias[0], corrector.heads[0][-1].bias))
        self.assertFalse(torch.equal(old_bias[1], corrector.heads[1][-1].bias))
        self.assertGreater(after[0, 0].item(), 0.5)
        self.assertLess(after[0, 1].item(), 0.5)
        self.assertEqual(after[0, 2].item(), 0.5)
        self.assertTrue(bool(((after >= 0.25) & (after <= 0.75)).all()))
        self.assertLess(parameter_supervision(after, oracle, 0.5).item(), loss.item())
        # Strong corrections stay inside each epoch's relative candidate bounds.
        with torch.no_grad():
            corrector.heads[0][-1].bias.fill_(100)
            corrector.heads[1][-1].bias.fill_(-100)
        for anchor in (0., 0.1, 0.9, 1.):
            p = torch.tensor([anchor])
            output = corrector(components, p, mask, 0.3)
            self.assertTrue(bool((output >= anchor * 0.7 - 1e-6).all()))
            self.assertTrue(bool((output <= anchor + 0.3 * (1-anchor) + 1e-6).all()))

    def test_oracle_training_and_label_free_inference(self):
        class IdentityNorm(nn.Module):
            def normalized_modalities(self, v, a):
                return v, a

        class Fusion(nn.Module):
            def __init__(self):
                super().__init__()
                self.fusion = IdentityNorm()
                self.calls = 0
            def modalities(self, v, a, mask):
                self.calls += 1
                return v, a
            def forward(self, v, a, p, mask):
                v, a = self.modalities(v, a, mask)
                return (1-p)*v+p*a

        class Down(nn.Module):
            def __init__(self):
                super().__init__()
                self.dropout = nn.Dropout(0.2)
            def forward(self, a, b, c, mask):
                return self.dropout(a+b+c)

        class Predictor(nn.Module):
            def forward(self, f, mask):
                logits = f[..., 0].masked_fill(mask == 0, -1e30)
                return logits, logits

        class Net(CounterfactualMixin, nn.Module):
            def __init__(self, mode="search"):
                super().__init__()
                self.configs = SimpleNamespace(dim=4, enable_cf=True, cf_chunk_size=3, cf_mode=mode)
                self.local_audio_fusion, self.event_audio_fusion, self.global_audio_fusion = (
                    Fusion(), Fusion(), Fusion())
                self.down_sample, self.predictor_av = Down(), Predictor()
                self.saliency_proj_av = nn.Linear(4, 1)
                self._init_counterfactual(self.configs)

        model = Net()
        v, a = torch.zeros(2, 3, 4), torch.zeros(2, 3, 4)
        a[:, 0, 0] = 1.0
        p = torch.full((2, 1, 1), 0.5, requires_grad=True)
        mask = torch.ones(2, 3)
        labels = (torch.tensor([0, 2]), torch.tensor([0, 2]))
        model.train()
        _, inactive = model._forward_av(v, a, p, mask)
        self.assertIsNone(inactive)
        model.set_cf_delta(0.5)
        _, info = model._forward_av(v, a, p, mask, labels)
        self.assertEqual(info['index'].tolist(),
                         [DIRECTIONS.index((1, 1, 1)), DIRECTIONS.index((-1, -1, -1))])
        torch.testing.assert_close(info['selected_p'], torch.tensor([[0.75]*3, [0.25]*3]))
        self.assertTrue(bool((info['oracle_gain'] > 0).all()))
        # One transform per granularity per call, not 27 event-slot samples.
        for module in (model.local_audio_fusion, model.event_audio_fusion, model.global_audio_fusion):
            self.assertEqual(module.calls, 2)
        self.assertTrue(model.down_sample.dropout.training)
        (info['evaluator_loss'] + info['refine_loss']).backward()
        self.assertTrue(bool(torch.isfinite(p.grad).all()))
        self.assertGreater(p.grad.abs().sum().item(), 0.0)
        model.eval()
        with torch.no_grad():
            _, predicted = model._forward_av(v, a, p, mask)
        # With no optimizer step, zero-initialized evaluator retains factual state.
        self.assertEqual(predicted['index'].tolist(), [0, 0])
        with self.assertRaises(ValueError):
            model._forward_av(v, a, p, mask, labels)

        # Learned mode: the oracle is supervision rather than the actual
        # training triple. Verify an optimizer step changes all three heads.
        for mode in ("learned", "simple"):
            model = Net(mode)
            if mode == "simple":
                self.assertIsNone(model.cf_evaluator)
                self.assertFalse(any(k.startswith("cf_evaluator.") for k in model.state_dict()))
                self.assertIn("cf_active_delta", model.state_dict())
                model.configs.cf_lamb = 0.5
            optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
            model.train()
            model.set_cf_delta(0.5)
            # Use one sample with consistently helpful audio to avoid two
            # conflicting labels cancelling the gradient of the identical features.
            anchor = torch.full((1, 1, 1), 0.5, requires_grad=True)
            args = (v[:1], a[:1], anchor, mask[:1])
            label = (labels[0][:1], labels[1][:1])
            out, learned = model._forward_av(*args, label)
            self.assertIsNone(learned['index'])
            torch.testing.assert_close(learned['oracle_p'], torch.tensor([[0.75]*3]))
            torch.testing.assert_close(learned['selected_p'], torch.tensor([[0.5]*3]))
            self.assertGreater(learned['parameter_loss'].item(), 0.)
            self.assertTrue(learned['refine_loss'].requires_grad)
            head_biases = [h[-1].bias for h in model.cf_corrector.heads]
            # Separately verify the extra localization CE reaches all correction
            # heads, not only the imitation objective.
            grads = torch.autograd.grad(learned['refine_loss'], head_biases, retain_graph=True)
            self.assertTrue(all(g.abs().item() > 0 for g in grads))
            before = [p.detach().clone() for p in head_biases]
            optimizer.zero_grad()
            if mode == "simple":
                self.assertEqual(learned['evaluator_loss'].item(), 0.)
                counterfactual_objective(model.configs, learned).backward()
            else:
                (learned['parameter_loss'] + learned['refine_loss'] + learned['evaluator_loss']).backward()
            self.assertTrue(all(p.grad is not None and p.grad.abs().item() > 0 for p in head_biases))
            self.assertIsNone(anchor.grad)
            optimizer.step()
            self.assertTrue(all(not torch.equal(x, y) for x, y in zip(before, head_biases)))
            if mode == "simple":
                restored = Net("simple")
                restored.load_state_dict(model.state_dict(), strict=True)
                self.assertAlmostEqual(restored.cf_active_delta.item(), 0.5)
            model.eval()
            with patch('model.counterfactual.search_candidates', side_effect=AssertionError('learned inference must not search')):
                with torch.no_grad():
                    _, inferred = model._forward_av(*args)
            self.assertEqual(inferred['method'], 'learned')
            self.assertIsNone(inferred['index'])
            self.assertNotIn('oracle_p', inferred)
            self.assertTrue(bool((inferred['selected_p'] > 0.5).all()))
            if mode == "simple":
                model.configs.cf_inference = "search"
                with self.assertRaisesRegex(ValueError, "no evaluator"):
                    model._forward_av(*args)
                continue
            # A learned checkpoint can still request legacy exact-candidate inference.
            model.configs.cf_inference = 'search'
            with torch.no_grad():
                _, exact = model._forward_av(*args)
            self.assertEqual(exact['method'], 'search')
            self.assertIsNotNone(exact['index'])
            torch.testing.assert_close(exact['selected_p'],
                gather_candidate(candidate_weights(anchor, 0.5), exact['index']))

    def test_full_model_interfaces(self):
        # Includes both query-feature paths, nontrivial padding and backward.
        try:
            from model.IMGNet import IMGNet, IMGNet4VLM
        except ModuleNotFoundError as exc:
            if exc.name not in ("transformers", "IPython", "numpy", "tqdm"):
                raise
            self.skipTest("IMG dependencies unavailable: " + str(exc))
        cfg = SimpleNamespace(
            word_size=12, char_size=12, word_dim=6, char_dim=4, dim=8, drop_rate=0.1,
            video_feature_dim=6, audio_feature_dim=5, text_feature_dim=7,
            num_heads=2, max_pos_len=8, event_num=2, slot_layers=1, layers=1,
            enable_cf=True, cf_mode="simple", cf_chunk_size=9, cf_margin=0.0, cf_l1=0.0)
        v, a = torch.randn(2, 4, 6), torch.randn(2, 4, 5)
        mask = torch.tensor([[1., 1., 1., 1.], [1., 1., 1., 0.]])
        qmask = torch.ones(2, 3)
        w, ch = torch.ones(2, 3, dtype=torch.long), torch.ones(2, 3, 4, dtype=torch.long)
        t = torch.randn(2, 3, 7)
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        for cls, args in ((IMGNet, (w, ch, v, mask, a, qmask)),
                          (IMGNet4VLM, (v, mask, a, t, qmask))):
            torch.manual_seed(23)
            baseline = cls(SimpleNamespace(**{**vars(cfg), "enable_cf": False}), None)
            torch.manual_seed(23)
            model = cls(cfg, None)
            self.assertEqual(set(baseline.state_dict()),
                             {k for k in model.state_dict() if k != "cf_active_delta" and not k.startswith("cf_corrector.")})
            self.assertIsNone(model.cf_evaluator)
            self.assertIn("cf_active_delta", model.state_dict())
            baseline.train()
            model.train()
            with torch.no_grad():
                torch.manual_seed(46)
                expected = baseline(*args, 0.2)
                torch.manual_seed(46)
                actual, inactive = model(*args, 0.2, return_cf=True)
            self.assertIsNone(inactive)
            for x, y in zip(expected, actual):
                torch.testing.assert_close(x, y)
            model.train()
            model.set_cf_delta(0.2)
            out, info = model(*args, 1.0, cf_labels=(torch.tensor([0, 0]), torch.tensor([1, 1])),
                              return_cf=True)
            self.assertEqual(len(out), 10)
            self.assertEqual(tuple(info['selected_p'].shape), (2, 3))
            loss = (info['evaluator_loss'] + info['refine_loss'] + info['parameter_loss'] +
                    model.compute_loss(*info['factual_av'][:2], torch.tensor([0, 0]), torch.tensor([1, 1])).mean())
            loss.backward()
            self.assertTrue(all(h[-1].bias.grad is not None for h in model.cf_corrector.heads))
            model.eval()
            with torch.no_grad():
                output, info = model(*args, 1.0, return_cf=True)
            self.assertEqual(tuple(output[0].shape), (2, 4))
            self.assertEqual(info['method'], 'learned')
            self.assertNotIn('oracle_gain', info)
            self.assertEqual(tuple(info['selected_p'].shape), (2, 3))


if __name__ == "__main__":
    unittest.main()

