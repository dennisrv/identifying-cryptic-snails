from __future__ import annotations

import logging
import math

import torch
from torch import nn

from src.models.model_spec import ModelWithEncoder
from src.training.callbacks.callback import Callback, interval_checked
from src.training.train_state import TrainState

logger = logging.getLogger(__name__)


class SaveModelStateCallback(Callback):
    MODEL_WEIGHTS_FILE = "model.weights.pt"

    def __init__(self, out_dir, interval=math.inf, encoder_only=False):
        super().__init__(interval)
        self.out_dir = out_dir
        self.model_states = {}
        self.epoch_str_format = None
        self.encoder_only = encoder_only

    @interval_checked
    def on_train_epoch_end(self, state: TrainState, model: nn.Module):
        self._save(state, model)

    def on_train_end(self, state: TrainState, model: nn.Module):
        # if model snapshot for final epoch does not exist,
        # create one
        if state.total_epochs % self.interval != 0:
            self._save(state, model)

    def _save(self, state: TrainState, model):
        if self.epoch_str_format is None:
            self.epoch_str_format = f"{{:0{len(str(state.total_epochs))}}}"
        logger.info("writing model snapshot to file.")
        epoch_str = self.epoch_str_format.format(state.current_epoch)
        if self.encoder_only and isinstance(model, ModelWithEncoder):
            params_to_save = model.get_encoder().state_dict()
        else:
            params_to_save = model.state_dict()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(params_to_save, self.out_dir / f"epoch{epoch_str}-{self.MODEL_WEIGHTS_FILE}")
