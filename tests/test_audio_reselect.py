import importlib.util
import math
import unittest

import numpy as np

from model.audio_reselect import (AudioReselector, geometry_gain, geometry_stats,
                                  interval_fluctuation, loss_shift,
                                  compute_reselection_loss, exploration_loss, collect_train_snapshot)


def record_epoch(s, epoch, normal, a=None, v=None, order=None):
    n = len(s.ids)
    normal = np.asarray(normal, dtype=bool)
    a = np.arange(n, dtype=float) + 4 if a is None else np.asarray(a, dtype=float)
    v = np.arange(n, dtype=float) + 2 if v is None else np.asarray(v, dtype=float)
    order = np.arange(n) if order is None else np.asarray(order)
    s.begin_epoch(epoch)
    for idx in np.array_split(order, 2):
        shift = s.shifts(a[idx], v[idx])
        raw = 1. / (1. + np.exp((a[idx] - v[idx]) / 3.))
        adj = 1. / (1. + np.exp((a[idx] - v[idx] - shift) / 3.))
        trial = s.plan[idx] & ~normal[idx]
        s.record(idx, a[idx], v[idx], raw, adj, raw > .2, normal[idx], trial, shift)
    return s.end_epoch()


def synthetic_snapshot(n=8, moved=False):
    fg = np.array([[2.0, .0], [2.2, .1], [1.8, -.1], [1., 2.],
                   [1., -2.], [2., .9], [3., -.4], [2., 1.2]])[:n]
    bg = np.array([[-2., .1], [-1.9, .2], [-2.1, -.1], [-1., 1.],
                   [-1., -1.], [-2., -.2], [-3., .3], [-2., -.5]])[:n]
    intervals = np.tile([0., 2.], (n, 1))
    if moved:
        intervals[3:] += np.arange(1, n - 2)[:, None]
    return fg, bg, np.ones(n, dtype=bool), intervals


class CalibrationTests(unittest.TestCase):
    def test_leave_one_out_and_same_direction_strength(self):
        a, v = np.array([4., 8.]), np.array([1., 3.])
        # Previous means are [6,2]. The references for sample 0 are
        # 6.5 and 2.25, so both residuals are negative; half strength.
        # For sample 1, references 5.5 and 1.75, both positive.
        np.testing.assert_allclose(loss_shift(a, v, [6., 2.], .25, .5, 3.),
                                   [.625, -.625])
        np.testing.assert_allclose(loss_shift([4., 8.], [3., 1.], [6., 2.], .25, .5, 1.),
                                   [1., -1.])

    def test_singleton_and_clipping(self):
        np.testing.assert_array_equal(loss_shift([4.], [10.], [6., 2.]),
                                      [1.])
        np.testing.assert_array_equal(loss_shift([8.], [0.], [6., 2.]),
                                      [-1.])
        np.testing.assert_array_equal(loss_shift([50.], [1.], None), [0.])

    def test_previous_epoch_all_samples_and_warmup(self):
        s = AudioReselector(range(4), calibration=True, warmup_epochs=2)
        for epoch in (1, 2):
            s.begin_epoch(epoch)
            np.testing.assert_array_equal(s.shifts([1., 4., 7., 10.], [2., 3., 4., 8.]), 0.)
            s.record(np.arange(4), [1., 4., 7., 10.], [2., 3., 4., 8.],
                     [.4]*4, [.4]*4, [True]*4, [True, False, False, False], [False]*4, [0.]*4)
            m = s.end_epoch()
            self.assertEqual(m['audio_mean'], 5.5)
            self.assertEqual(m['visual_mean'], 4.25)
        np.testing.assert_array_equal(s.previous, [5.5, 4.25])
        s.begin_epoch(3)
        self.assertTrue(s.active_calibration)
        first = s.shifts([1., 7.], [2., 1.])
        prev = s.previous.copy()
        s.record(np.array([0,1]), [20., 30.], [10., 10.],
                 [.4]*2, [.4]*2, [True]*2, [True]*2, [False]*2, first)
        np.testing.assert_array_equal(s.previous, prev)
        np.testing.assert_array_equal(s.shifts([1., 7.], [2., 1.]), first)
        s.record(np.array([2,3]), [40., 50.], [10., 10.],
                 [.4]*2, [.4]*2, [True]*2, [True]*2, [False]*2, first)
        s.end_epoch()
        np.testing.assert_array_equal(s.previous, [35., 10.])

    def test_no_calibration_ablation(self):
        s = AudioReselector(range(4), explore=True, warmup_epochs=0)
        record_epoch(s, 1, [1, 0, 1, 0])
        s.begin_epoch(2)
        np.testing.assert_array_equal(s.shifts([1., 100.], [1., 1.]), 0.)

    def test_id_errors_and_incomplete_epoch(self):
        with self.assertRaises(ValueError):
            AudioReselector([1, 1])
        s = AudioReselector([10, 20])
        with self.assertRaises(ValueError):
            s.indices([30])
        with self.assertRaises(ValueError):
            s.indices([10, 10])
        s.begin_epoch(1)
        s.record(np.array([0]), [1.], [1.], [.5], [.5], [True], [True], [False], [0.])
        with self.assertRaises(ValueError):
            s.end_epoch()
        with self.assertRaises(ValueError):
            s.record(np.array([0]), [1.], [1.], [.5], [.5], [True], [True], [False], [0.])


class GeometryTests(unittest.TestCase):
    def test_gain_sign_and_exact_update(self):
        fg = np.array([[1., 0.], [1., 0.]])
        bg = np.array([[0., 1.], [0., 1.]])
        g = geometry_gain(fg, bg, [[1., -1.], [1., 1.]], [[0., 1.], [0., 1.]])
        self.assertGreater(g[0], 0.)
        self.assertLess(g[1], 0.)
        self.assertAlmostEqual(g[0], 1 / math.sqrt(10))

    def test_geometry_degenerate(self):
        a = np.ones((3,2))
        ratio, sep = geometry_stats(a, a)
        self.assertTrue(math.isnan(ratio))
        self.assertAlmostEqual(sep, 0.)
        ratio, sep = geometry_stats(a, -a)
        self.assertEqual(ratio, 0.)
        self.assertAlmostEqual(sep, 2.)
        self.assertTrue(np.isnan(geometry_gain(a*0, a, a, a)).all())

    def test_ff_inclusive_iou_and_missing(self):
        h = np.array([[[0, 0], [0, 3], [0, 3], [0, 0]],
                      [[0, 0], [2, 5], [4, 7], [np.nan, np.nan]]])
        ff = interval_fluctuation(h)
        np.testing.assert_allclose(ff[:3], [0., 2./3., 1.])
        self.assertTrue(np.isnan(ff[3]))

    def test_ff_average_not_argmax_count(self):
        h = np.array([[[0, 4]], [[0, 4]], [[5, 9]]])
        np.testing.assert_allclose(interval_fluctuation(h), [.5])


class SchedulingTests(unittest.TestCase):
    def selector(self, **kwargs):
        opts = dict(explore=True, probe_start=1, probe_every=1, explore_start=3,
                    history=4, stability_window=3, stability_tol=.2, min_reference=2,
                    fraction=1., rotation_fraction=.2)
        opts.update(kwargs)
        return AudioReselector(list(range(8)), **opts)

    def test_stability_and_late_schedule(self):
        s = self.selector()
        normal = np.array([1,1,1,0,0,0,0,0], dtype=bool)
        for e in (1,2,3):
            record_epoch(s, e, normal)
            d = s.refresh(*synthetic_snapshot(moved=e==3))
            if e < 3:
                self.assertEqual(d['planned'], 0)
                self.assertEqual(d['geometry_ready'], 0)
        self.assertEqual(d['geometry_ready'], 1)
        self.assertEqual(d['anchor'], 3)
        self.assertEqual(d['budget'], 5)
        self.assertEqual(d['rotation'], 1)
        self.assertEqual(d['geometric'], 4)
        self.assertEqual(d['planned'], 5)
        self.assertFalse((s.plan & normal).any())
        # A previously scheduled sample that passes normal selection later
        # should not be counted as exploration.
        new_normal = normal.copy()
        new_normal[3] = True
        m = record_epoch(s, 4, new_normal)
        self.assertEqual(m['explored'], 4)
        self.assertEqual(m['returned_normal'], 1)
        m = record_epoch(s, 5, np.ones(8, dtype=bool))
        self.assertEqual(m['explored_to_normal'], 4)
        self.assertEqual(m['explored'], 0)

    def test_unstable_geometry_rotation_only_and_fairness(self):
        s = self.selector(explore_start=1, fraction=.4, rotation_fraction=.5)
        normal = np.array([1,1,1,0,0,0,0,0], dtype=bool)
        fg, bg, valid, intervals = synthetic_snapshot()
        # Collapsed reference means invalidate geometry, but age-based
        # trial opportunity is not disabled permanently.
        bg[:] = fg
        selected = []
        for e in range(1,5):
            record_epoch(s, e, normal)
            d = s.refresh(fg, bg, valid, intervals)
            selected.extend(np.flatnonzero(s.plan).tolist())
            self.assertEqual(d['geometry_ready'], 0)
            self.assertEqual(d['geometric'], 0)
            self.assertEqual(d['rotation'], 1)
        self.assertEqual(selected, [3,4,5,6])

    def test_anchor_membership_frozen(self):
        s = self.selector()
        record_epoch(s, 1, [1,1,1,0,0,0,0,0])
        s.refresh(*synthetic_snapshot())
        anchor = s.anchor.copy()
        record_epoch(s, 2, [0,1,1,1,0,0,0,0])
        s.refresh(*synthetic_snapshot())
        np.testing.assert_array_equal(s.anchor, anchor)
        self.assertEqual(s.geometry_history[-1], s.geometry_history[0])

    def test_missing_background_not_used_in_geometry(self):
        s = self.selector(explore_start=1)
        fg,bg,valid,intervals = synthetic_snapshot()
        valid[:3] = False
        record_epoch(s, 1, [1,1,1,0,0,0,0,0])
        d = s.refresh(fg,bg,valid,intervals)
        self.assertEqual(d['reference'], 0)
        self.assertEqual(d['anchor'], 0)
        self.assertEqual(d['planned'], 1)

    def test_duplicate_and_unscheduled_snapshot(self):
        s = self.selector(probe_every=2)
        record_epoch(s, 1, [1,1,1,0,0,0,0,0])
        s.refresh(*synthetic_snapshot())
        with self.assertRaises(ValueError):
            s.refresh(*synthetic_snapshot())
        record_epoch(s, 2, [1,1,1,0,0,0,0,0])
        self.assertFalse(s.should_probe())
        with self.assertRaises(ValueError):
            s.refresh(*synthetic_snapshot())

    def test_shuffle_does_not_change_sample_identity(self):
        a = self.selector()
        b = self.selector()
        normal = [1,1,1,0,0,0,0,0]
        for e in (1,2,3):
            record_epoch(a, e, normal)
            record_epoch(b, e, normal, order=[7,3,0,1,5,2,4,6])
            a.refresh(*synthetic_snapshot(moved=e==3))
            b.refresh(*synthetic_snapshot(moved=e==3))
        np.testing.assert_array_equal(a.plan, b.plan)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class TorchTests(unittest.TestCase):
    def test_warmup_original_bce_and_gradients(self):
        import torch
        import torch.nn.functional as F
        s = AudioReselector(range(3), calibration=True)
        s.begin_epoch(1)
        a = torch.tensor([8., 2., 2.], requires_grad=True)
        v = torch.tensor([1., 9., 2.], requires_grad=True)
        p = torch.full((3,), .5, requires_grad=True)
        ga,label,keep,trial = compute_reselection_loss(s, a, v, p, .2, 3., list(range(3)))
        raw = torch.exp(v.detach()/3.)/(torch.exp(a.detach()/3.)+torch.exp(v.detach()/3.))
        b = (raw>.2).int()
        target = raw*b
        target[target>.8] = 1.
        self.assertTrue(torch.equal(label,target))
        self.assertTrue(torch.equal(keep,b))
        self.assertFalse(trial.any())
        self.assertTrue(torch.equal(ga,F.binary_cross_entropy(p,target)))
        ga.backward()
        self.assertIsNone(a.grad)
        self.assertIsNone(v.grad)
        self.assertIsNotNone(p.grad)
        s.end_epoch()

    def test_trial_mask_aip_and_ce_gradients(self):
        import torch
        s = AudioReselector(range(3), explore=True)
        s.plan[:] = [True, True, False]
        s.begin_epoch(1)
        a = torch.tensor([10., 1., 10.], requires_grad=True)
        v = torch.tensor([1., 1., 1.], requires_grad=True)
        p = torch.full((3,), .5, requires_grad=True)
        ga,label,keep,trial = compute_reselection_loss(s, a, v, p, .2, 3., list(range(3)))
        self.assertEqual(keep.tolist(), [0,1,0])
        self.assertEqual(trial.tolist(), [True,False,False])
        self.assertEqual(label[0].item(),0.)
        ga.backward()
        self.assertEqual(p.grad[0].item(),0.)
        self.assertIsNone(a.grad)
        self.assertIsNone(v.grad)
        exploration_loss(a, trial, .1).backward()
        np.testing.assert_allclose(a.grad.tolist(), [.1/3,0.,0.])
        s.end_epoch()

    def test_all_probes_never_cancel_weight_or_nan(self):
        import torch
        s = AudioReselector(range(2), explore=True)
        s.plan[:] = True
        s.begin_epoch(1)
        a = torch.tensor([10., 11.], requires_grad=True)
        v = torch.tensor([1.,1.], requires_grad=True)
        p = torch.full((2,), .5, requires_grad=True)
        ga,_,keep,trial = compute_reselection_loss(s, a, v, p, .2, 3., [0,1])
        self.assertEqual(ga.item(), 0.)
        (ga+exploration_loss(a,trial,.1)).backward()
        np.testing.assert_allclose(a.grad.tolist(), [.05,.05])
        self.assertEqual(p.grad.tolist(), [0.,0.])
        self.assertIsNone(v.grad)
        s.end_epoch()

    def test_frozen_snapshot_both_interfaces_and_rng_restore(self):
        import random
        import torch

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super(FakeModel, self).__init__()
                self.calls = 0

            def forward(self, *args, **kwargs):
                self.assert_probe = kwargs.get("audio_probe") and not self.training and not torch.is_grad_enabled()
                random.random()
                np.random.rand()
                torch.rand(1)
                self.calls += 1
                # Seven positional arguments in I3D; six in IV2.
                f = args[2] if len(args) == 7 else args[0]
                logits = torch.zeros(f.shape[:2])
                logits[:, 0] = 1.
                end = logits.clone()
                end[:, 0] = 0.
                end[:, 1] = 1.
                return f, logits, end

            def extract_index(self, s, e):
                return s.argmax(1), e.argmax(1)

        controller = AudioReselector([0,1,2,3], explore=True, probe_start=1,
                                    probe_every=1, explore_start=2, min_reference=2)
        record_epoch(controller, 1, [True, True, False, False])
        m = FakeModel().train()
        f = torch.tensor([[[2.,0.],[2.,0.],[-2.,0.],[-2.,0.]],
                          [[2.,1.],[2.,1.],[-2.,0.],[-2.,0.]]])
        lens = torch.tensor([4,4])
        q = torch.ones((2,2),dtype=torch.long)
        c = torch.ones((2,2,1),dtype=torch.long)
        starts, ends = torch.tensor([0,0]), torch.tensor([1,1])
        i3d = ([{'sample_id':0},{'sample_id':1}], f, lens, f, None, None, q, c, starts, ends)
        iv2 = ([{'sample_id':2},{'sample_id':3}], f, lens, f, f, lens, q, c, starts, torch.tensor([1,3]))
        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.get_rng_state().clone()
        d = collect_train_snapshot(m, [i3d, iv2], torch.device('cpu'), controller)
        self.assertEqual(m.calls,2)
        self.assertTrue(m.assert_probe)
        self.assertTrue(m.training)
        self.assertEqual(random.getstate(),py_state)
        np.testing.assert_array_equal(np.random.get_state()[1],np_state[1])
        self.assertTrue(torch.equal(torch.get_rng_state(),torch_state))
        self.assertEqual(d['geometry_valid'],3)
        self.assertEqual(d['reference'],2)
        self.assertEqual(d['planned'],0)
        np.testing.assert_array_equal(controller.history[-1],[[0,1]]*4)

    def test_overflow_stable(self):
        import torch
        s = AudioReselector(range(2), calibration=True)
        s.begin_epoch(1)
        _, label, keep, _ = compute_reselection_loss(
            s, torch.tensor([10000.,10000.]), torch.tensor([10000.,1.]),
            torch.full((2,),.5), .2, 3., [0,1])
        self.assertEqual(label.tolist(), [.5,0.])
        self.assertEqual(keep.tolist(), [1,0])
        s.end_epoch()


if __name__ == '__main__':
    unittest.main()
