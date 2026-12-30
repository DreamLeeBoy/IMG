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


def choose_training_monitor(cf_enabled, val_loader, test_loader, no_test_monitor=False,
                            checkpoint_selection="test"):
    """Choose evaluation split and checkpoint policy independently of model code.

    For CF, restore the historical test-best policy by default. Explicit strict
    no-test monitoring overrides the test policy and uses auto instead.
    """
    if not cf_enabled:
        return TrainingMonitor(test_loader, "test", True)
    if checkpoint_selection not in ("test", "val", "latest", "auto"):
        raise ValueError("unknown CF checkpoint selection: " + str(checkpoint_selection))
    if no_test_monitor and checkpoint_selection == "test":
        checkpoint_selection = "auto"
    if checkpoint_selection == "test":
        return TrainingMonitor(test_loader, "test", True)
    if checkpoint_selection == "val":
        if val_loader is None:
            raise ValueError("CF checkpoint selection 'val' requires a validation split; use auto or latest")
        return TrainingMonitor(val_loader, "val", True)
    if checkpoint_selection == "auto" and val_loader is not None:
        return TrainingMonitor(val_loader, "val", True)
    # 'latest', or 'auto' without validation: monitor, never select by score.
    if val_loader is not None:
        return TrainingMonitor(val_loader, "val-monitor", False)
    return TrainingMonitor(None if no_test_monitor else test_loader, "test-monitor", False)


def evaluation_due(cf_enabled, global_step, num_train_batches, eval_period):
    """CF monitors once per full epoch; preserve the baseline schedule."""
    epoch_finished = global_step % num_train_batches == 0
    return epoch_finished or (not cf_enabled and global_step % eval_period == 0)

