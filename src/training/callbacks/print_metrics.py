from __future__ import annotations

import logging
from typing import Literal, Optional

import numpy as np
from torch import nn

from src.training.callbacks.callback import Callback, interval_checked
from src.training.train_state import TrainState

_logger = logging.getLogger(__name__)


class PrintMetricsCallback(Callback):
    def __init__(self, interval=1, console=True, logger=False, exclude: Optional[list[str]] = None):
        super().__init__(interval)
        self.console = console
        self.logger = logger
        self.exclude = exclude or []

    def _text_to_log(self, state: TrainState, phase: Literal["train", "val", "test"]):
        if phase == "train":
            metrics = state.training_style.train_metrics.compute()
        elif phase == "val":
            metrics = state.training_style.val_metrics.compute()
        else:
            metrics = state.training_style.test_metrics.compute()

        metrics = {
            name: f"{value:.3f}"
            for name, value in metrics.items()
            if name not in self.exclude and np.ndim(value) == 0
        }

        return f"{state.training_style.name}|{state.model_spec.name}[epoch={state.current_epoch}]({phase}): {metrics}"

    @interval_checked
    def on_train_epoch_end(self, state: TrainState, model: nn.Module):
        text_to_log = self._text_to_log(state, "train")
        if self.console:
            print(text_to_log)
        if self.logger:
            _logger.info(text_to_log)

    @interval_checked
    def on_validation_epoch_end(self, state: TrainState, model: nn.Module):
        text_to_log = self._text_to_log(state, "val")
        if self.console:
            print(text_to_log)
        if self.logger:
            _logger.info(text_to_log)

    @interval_checked
    def on_test_epoch_end(self, state: TrainState, model: nn.Module):
        text_to_log = self._text_to_log(state, "test")
        if self.console:
            print(text_to_log)
        if self.logger:
            _logger.info(text_to_log)
