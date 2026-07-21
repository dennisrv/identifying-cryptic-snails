from __future__ import annotations

from abc import ABC
from functools import wraps

from torch import nn

from src.training.train_state import TrainState


def interval_checked(method):
    @wraps(method)
    def wrapper(self, state: TrainState, model: nn.Module):
        if state.current_epoch % self.interval == 0:
            return method(self, state, model)

    return wrapper


class Callback(ABC):
    def __init__(self, interval=1):
        self.interval = interval

    def on_train_start(self, state: TrainState, model: nn.Module):
        pass

    def on_train_end(self, state: TrainState, model: nn.Module):
        pass

    def on_train_epoch_end(self, state: TrainState, model: nn.Module):
        pass

    def on_validation_epoch_end(self, state: TrainState, model: nn.Module):
        pass

    def on_test_epoch_end(self, state: TrainState, model: nn.Module):
        pass
