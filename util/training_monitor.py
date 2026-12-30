"""Training-time monitoring policy, independent of model and dataset code."""
from typing import NamedTuple


class TrainingMonitor(NamedTuple):
    loader: object
    split: str
    select_by_metric: bool

    def save_latest(self, cf_active, epoch_finished):
        return not self.select_by_metric and cf_active and epoch_finished

    def save_best(self, cf_enabled, cf_active, score, best_score):
        return self.select_by_metric and (not cf_enabled or cf_active) and score >= best_score


def choose_training_monitor(cf_enabled, val_loader, test_loader, no_test_monitor=False):
    if not cf_enabled:
        return TrainingMonitor(test_loader, "test", True)
    if val_loader is not None:
        return TrainingMonitor(val_loader, "val", True)
    # Monitor the test split if requested, but never use its score to choose
    # CF checkpoints in the absence of a validation split.
    return TrainingMonitor(None if no_test_monitor else test_loader, "test-monitor", False)


def evaluation_due(cf_enabled, global_step, num_train_batches, eval_period):
    """CF monitors once per full epoch; preserve the baseline schedule."""
    epoch_finished = global_step % num_train_batches == 0
    return epoch_finished or (not cf_enabled and global_step % eval_period == 0)
