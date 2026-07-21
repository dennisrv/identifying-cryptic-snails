import logging
from abc import ABC, abstractmethod

import torch.nn as nn
import torch.optim
from torchvision import transforms

from src.logging_utils.metrics import Tracker
from src.models import ModelSpec
from src.training.optimizer_config import OptimizerConfig, WeightDecayScheduler
from src.training.train_state import TrainState

logger = logging.getLogger(__name__)


class TrainingBase(ABC):
    train_metrics: Tracker
    val_metrics: Tracker
    test_metrics: Tracker

    def __init__(
            self,
            training_augmentations: transforms.Compose | list[transforms.Compose],
            test_augmentations: transforms.Compose | list[transforms.Compose],
    ) -> None:
        self.training_augmentations = training_augmentations
        self.test_augmentations = test_augmentations

        self.train_metrics = Tracker()
        # ``val_metrics`` accumulates the per-epoch validation pass (drives model selection);
        # ``test_metrics`` accumulates the single final test pass. Styles that evaluate override both
        # (usually with the same metric set); the defaults are empty so styles with no eval still work.
        self.val_metrics = Tracker()
        self.test_metrics = Tracker()

    def on_train_epoch_start(self, state: TrainState, model: nn.Module):
        pass

    def train_sampler(self, dataset, train_indices, batch_size: int, target_length: int = None):
        """Optional custom sampler for the train dataloader (e.g. class-balanced sampling for
        metric learning). Returning None falls back to the default shuffling sampler.

        ``train_indices`` are the *original* (deduplicated) train indices. ``target_length`` is the
        number of samples the sampler should draw per epoch — the Trainer passes the balanced dataset
        size here, so a balancing sampler reproduces the balanced epoch length without the split having
        to oversample the data as well."""
        return None

    @abstractmethod
    def training_step(self, model, augmented_data, target):
        raise NotImplementedError

    def on_train_batch_end(self, state: TrainState, model: nn.Module):
        pass

    def on_validation_epoch_end(self, state: TrainState, model: nn.Module):
        pass

    def validation_step(self, model, augmented_data, target):
        pass

    def on_test_epoch_end(self, state: TrainState, model: nn.Module):
        pass

    def test_step(self, model, augmented_data, target):
        pass

    def fit_calibration(self, state: TrainState, model: nn.Module):
        """Optional post-hoc calibration step, called by the Trainer after restoring the best-
        validation weights and before the single final test evaluation (only when the split has a
        validation set). Default no-op; classification styles override it to fit temperature scaling
        on the validation set. Whatever it writes into the model is reflected by the test pass."""
        pass

    def wrap_backbone_spec(self, backbone_spec: ModelSpec):
        return backbone_spec

    def configure(self, model: nn.Module, optimizer_config: OptimizerConfig) -> tuple[
        torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, WeightDecayScheduler | None]:
        optimizer = optimizer_config.make_optimizer(model)
        lr_scheduler = optimizer_config.make_lr_scheduler(optimizer)
        weight_decay_scheduler = optimizer_config.make_weight_decay_scheduler(optimizer)
        return optimizer, lr_scheduler, weight_decay_scheduler

    @property
    def name(self):
        return str(self.__class__.__name__).removesuffix("Training")
