from __future__ import annotations

from pathlib import Path

from torch import nn

from src.logging_utils import CustomSummaryWriter
from src.training.callbacks.callback import Callback
from src.training.train_state import TrainState


class LogMetricsCallback(Callback):
    def __init__(self, log_dir: Path, results_dir: Path):
        super().__init__()
        self.summary_writer = CustomSummaryWriter(log_dir, results_dir)

    def on_train_epoch_end(self, state: TrainState, model: nn.Module):
        self.summary_writer.add_scalars("train", state.training_style.train_metrics.compute(),
                                        global_step=state.current_epoch)

    def on_validation_epoch_end(self, state: TrainState, model: nn.Module):
        self.summary_writer.add_scalars("val", state.training_style.val_metrics.compute(),
                                        global_step=state.current_epoch)

    def on_test_epoch_end(self, state: TrainState, model: nn.Module):
        self.summary_writer.add_scalars("test", state.training_style.test_metrics.compute(),
                                        global_step=state.current_epoch)

    def on_train_end(self, state: TrainState, model: nn.Module):
        self.summary_writer.close()
