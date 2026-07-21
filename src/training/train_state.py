from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader, Dataset

    from src.training.optimizer_config import WeightDecayScheduler
    from src.training.styles import TrainingBase
    from src.training.validation.validation_strategy import DataSplit
    from src.models import ModelSpec


@dataclass
class TrainState:
    """Per-run mutable training state, built by ``Trainer.setup`` and passed to every hook.

    This separates *the run* (this model x this split) from the ``Trainer``'s static config
    (``epochs``, ``batch_size``, ``device``, ``optimizer_config``). Training-style and callback hooks
    receive this object instead of the ``Trainer`` itself, so the set of fields they may read is explicit
    and typed rather than "whatever happens to be on the trainer".

    It is a single **mutable, shared** instance: the ``Trainer``'s loop reads and updates the same object
    the hooks see. The loop advances ``current_epoch`` on it each epoch, and any field a hook reassigns
    (e.g. wrapping ``train_dataloader``) is in turn visible to the loop.

    ``current_epoch`` is 0 during ``on_train_start`` and then 1..``total_epochs`` during the loop. The
    model is **not** stored here; it is passed to hooks as a separate explicit argument so there is a
    single source of truth for it.

    ``val_dataloader`` is None for splits without a validation set; in that case the loop keeps its
    legacy behaviour (one test pass per epoch, final model = last epoch). When it is present the loop
    validates each epoch (driving model selection) and evaluates the test set only once at the end.
    ``current_phase`` is set by the loop ("train"/"val"/"test") so callbacks can log/act per phase.
    """

    training_style: "TrainingBase"
    model_spec: "ModelSpec"  # the *wrapped* spec (see TrainingBase.wrap_backbone_spec)
    dataset: "Dataset"
    split: "DataSplit"
    total_epochs: int
    optimizer: "torch.optim.Optimizer"
    lr_scheduler: Optional["torch.optim.lr_scheduler.LRScheduler"]
    weight_decay_scheduler: Optional["WeightDecayScheduler"]
    train_dataloader: "DataLoader"
    test_dataloader: "DataLoader"
    val_dataloader: Optional["DataLoader"] = None
    current_epoch: int = 0
    current_phase: str = "train"
