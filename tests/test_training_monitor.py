"""Pure-Python regression tests for monitoring and checkpoint policies."""
import unittest

from util.training_monitor import choose_training_monitor, evaluation_due


class TrainingMonitorTests(unittest.TestCase):
    def test_charades_no_validation_restores_testing_without_selection(self):
        test = object()
        monitor = choose_training_monitor(True, None, test, checkpoint_selection="auto")
        self.assertIs(monitor.loader, test)
        self.assertEqual(monitor.split, 'test-monitor')
        self.assertFalse(monitor.save_best(True, True, 90, 10))
        self.assertFalse(monitor.save_latest(False, True))
        self.assertFalse(monitor.save_latest(True, False))
        self.assertTrue(monitor.save_latest(True, True))

    def test_strict_no_test_monitor_still_saves(self):
        monitor = choose_training_monitor(True, None, object(), True)
        self.assertIsNone(monitor.loader)
        self.assertTrue(monitor.save_latest(True, True))
        self.assertFalse(monitor.save_best(True, True, 90, 10))

    def test_validation_used_for_best(self):
        val, test = object(), object()
        monitor = choose_training_monitor(True, val, test, checkpoint_selection="val")
        self.assertIs(monitor.loader, val)
        self.assertEqual(monitor.split, 'val')
        self.assertFalse(monitor.save_latest(True, True))
        self.assertFalse(monitor.save_best(True, False, 90, 10))
        self.assertFalse(monitor.save_best(True, True, 10, 90))
        self.assertTrue(monitor.save_best(True, True, 90, 10))

    def test_cf_default_restores_test_best_even_with_validation(self):
        val, test = object(), object()
        for split in (val, None):
            monitor = choose_training_monitor(True, split, test)
            self.assertIs(monitor.loader, test)
            self.assertEqual(monitor.split, 'test')
            self.assertFalse(monitor.save_latest(True, True))
            self.assertFalse(monitor.save_best(True, False, 99, 10))
            self.assertTrue(monitor.save_best(True, True, 90, 80))
            self.assertFalse(monitor.save_best(True, True, 70, 80))
            self.assertTrue(monitor.save_best(True, True, 80, 80))  # original >=

    def test_auto_prefers_validation_and_latest_can_monitor_it(self):
        val, test = object(), object()
        auto = choose_training_monitor(True, val, test, checkpoint_selection='auto')
        self.assertIs(auto.loader, val)
        self.assertTrue(auto.select_by_metric)
        latest = choose_training_monitor(True, val, test, checkpoint_selection='latest')
        self.assertIs(latest.loader, val)
        self.assertEqual(latest.split, 'val-monitor')
        self.assertFalse(latest.save_best(True, True, 100, 10))
        self.assertTrue(latest.save_latest(True, True))

    def test_val_requires_validation_and_no_test_overrides_default(self):
        with self.assertRaises(ValueError):
            choose_training_monitor(True, None, object(), checkpoint_selection='val')
        val = object()
        monitor = choose_training_monitor(True, val, object(), no_test_monitor=True)
        self.assertIs(monitor.loader, val)
        self.assertEqual(monitor.split, 'val')
        self.assertTrue(monitor.select_by_metric)

    def test_baseline_schedule_and_selection_unchanged(self):
        val, test = object(), object()
        monitor = choose_training_monitor(False, val, test)
        self.assertIs(monitor.loader, test)
        self.assertEqual(monitor.split, 'test')
        self.assertTrue(monitor.save_best(False, False, 90, 10))
        self.assertTrue(evaluation_due(False, 5, 10, 5))
        self.assertTrue(evaluation_due(False, 10, 10, 5))
        self.assertFalse(evaluation_due(False, 6, 10, 5))

    def test_cf_only_evaluates_completed_epochs(self):
        self.assertEqual([step for step in range(1, 31)
                          if evaluation_due(True, step, 10, 5)], [10, 20, 30])


if __name__ == '__main__':
    unittest.main()

