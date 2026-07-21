from __future__ import annotations

import copy
import logging
import math
from typing import Callable, Literal

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.datasets import apply_multimodal_augs
from src.models import ModelSpec
from src.training.callbacks.callback import Callback
from src.training.optimizer_config import OptimizerConfig
from src.training.styles import TrainingBase
from src.training.train_state import TrainState
from src.training.validation.validation_strategy import DataSplit

logger = logging.getLogger(__name__)


class Trainer:
    """Owns the training loop and the static training config (``epochs``, ``batch_size``, ``device``,
    ``optimizer_config``).

    Per-run mutable state (optimizer, dataloaders, ``current_epoch``, the wrapped ``model_spec``, ...)
    lives in a :class:`TrainState` built by :meth:`setup`, not on the ``Trainer``. Training-style and
    callback hooks receive that ``TrainState`` plus the model; the loop reads and updates the same
    ``TrainState`` instance (it advances ``state.current_epoch`` each epoch), so any field a hook
    reassigns is seen by the loop.

    Hook firing order per :meth:`train_model` call depends on whether the split has a validation set
    (``split.has_validation``).

    *Without* a validation set (legacy behaviour, final model = last epoch)::

        on_train_start
        for each epoch (state.current_epoch = 1..total_epochs):
            _train_one_epoch -> training_style.on_train_epoch_start / training_step / on_train_batch_end
            callbacks.on_train_epoch_end
            _evaluate(test) -> training_style.test_step, then training_style.on_test_epoch_end
            callbacks.on_test_epoch_end
        on_train_end

    *With* a validation set, the per-epoch eval is the **validation** set (used for model selection),
    and the test set is evaluated exactly once at the end with the best-validation weights restored::

        on_train_start
        for each epoch:
            _train_one_epoch ...; callbacks.on_train_epoch_end
            _evaluate(val) -> training_style.validation_step / on_validation_epoch_end
            callbacks.on_validation_epoch_end   # best model (by monitor_metric) tracked here
        restore best-validation weights
        training_style.fit_calibration(state, model)   # optional, e.g. temperature scaling on val
        _evaluate(test) -> training_style.test_step / on_test_epoch_end; callbacks.on_test_epoch_end
        on_train_end
    """

    def __init__(self, epochs: int, batch_size: int, optimizer_config: OptimizerConfig,
                 device: str = "cpu", monitor_metric: str = "f1_macro",
                 monitor_mode: Literal["max", "min"] = "max"):
        self.epochs = epochs
        self.batch_size = batch_size
        self.optimizer_config = optimizer_config
        self.device = device
        # Model-selection criterion for splits that have a validation set. ``monitor_metric`` must be a
        # key produced by the training style's ``val_metrics.compute()``; if it is absent, selection is
        # skipped and the final model is the last-epoch model (logged once).
        self.monitor_metric = monitor_metric
        self.monitor_mode = monitor_mode
        self.snapshot_interval = math.inf

        self.dataloader_kwargs = {
            'train': {
                'batch_size': self.batch_size,
                'shuffle': True,
            },
            'test': {
                'batch_size': self.batch_size,
                'shuffle': False,
            }
        }

    def train_model(
            self,
            model_spec: ModelSpec,
            training_style: TrainingBase,
            dataset: Dataset,
            split: DataSplit,
            callbacks: list[Callback] = None,
            include_unlabeled_train_data: bool = False,
    ) -> nn.Module:
        if callbacks is None:
            callbacks = []
        model, state = self.setup(model_spec, training_style, dataset, split,
                                  include_unlabeled_train_data=include_unlabeled_train_data)
        has_validation = state.val_dataloader is not None

        for callback in callbacks:
            callback.on_train_start(state, model)

        best_metric = None
        best_epoch = None
        best_state_dict = None
        for epoch in range(1, self.epochs + 1):
            state.current_epoch = epoch
            state.current_phase = "train"
            model = self._train_one_epoch(state, model)
            for callback in callbacks:
                callback.on_train_epoch_end(state, model)

            if has_validation:
                state.current_phase = "val"
                self._evaluate(
                    state, model, state.val_dataloader,
                    training_style.val_metrics, training_style.validation_step,
                    training_style.on_validation_epoch_end,
                )
                for callback in callbacks:
                    callback.on_validation_epoch_end(state, model)
                best_metric, best_epoch, best_state_dict = self._track_best(
                    state, model, best_metric, best_epoch, best_state_dict)
            else:
                # legacy: the per-epoch eval is the test set, final model = last epoch
                state.current_phase = "test"
                self._evaluate(
                    state, model, state.test_dataloader,
                    training_style.test_metrics, training_style.test_step,
                    training_style.on_test_epoch_end,
                )
                for callback in callbacks:
                    callback.on_test_epoch_end(state, model)

        if has_validation:
            # restore the best-validation weights, then evaluate the test set exactly once so the
            # reported test/* metrics describe the selected model rather than the last-epoch model.
            if best_state_dict is not None:
                model.load_state_dict(best_state_dict)
                logger.info("selected model: best validation %s=%.4f at epoch %d (of %d); "
                            "test metrics below describe this model.",
                            self.monitor_metric, best_metric, best_epoch, self.epochs)
            else:
                logger.info("no model selected on validation %s; using last-epoch (%d) model.",
                            self.monitor_metric, self.epochs)
            # post-hoc calibration (e.g. temperature scaling) is fitted on the validation set now,
            # so the single final test pass below reflects the calibrated model.
            state.training_style.fit_calibration(state, model)
            state.current_phase = "test"
            state.current_epoch = self.epochs
            self._evaluate(
                state, model, state.test_dataloader,
                training_style.test_metrics, training_style.test_step,
                training_style.on_test_epoch_end,
            )
            for callback in callbacks:
                callback.on_test_epoch_end(state, model)

        for callback in callbacks:
            callback.on_train_end(state, model)
        return model

    def _track_best(self, state: TrainState, model: nn.Module, best_metric, best_epoch, best_state_dict):
        """Keep a snapshot of the weights with the best validation ``monitor_metric`` so far.

        If the metric is not produced by the training style, selection is skipped (best_state_dict
        stays None) and the final model ends up being the last-epoch model."""
        metrics = state.training_style.val_metrics.compute()
        if self.monitor_metric not in metrics:
            if state.current_epoch == 1:
                logger.warning(
                    "monitor_metric '%s' not in validation metrics %s; "
                    "model selection disabled, using last-epoch model.",
                    self.monitor_metric, list(metrics.keys()),
                )
            return best_metric, best_epoch, best_state_dict

        value = metrics[self.monitor_metric]
        improved = (
                best_metric is None
                or (self.monitor_mode == "max" and value > best_metric)
                or (self.monitor_mode == "min" and value < best_metric)
        )
        if improved:
            best_metric = value
            best_epoch = state.current_epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            logger.debug("new best %s=%.4f at epoch %d", self.monitor_metric, value, state.current_epoch)
        return best_metric, best_epoch, best_state_dict

    def _train_one_epoch(self, state: TrainState, model: nn.Module) -> nn.Module:
        state.training_style.train_metrics.reset()
        state.training_style.on_train_epoch_start(state, model)
        model.train()

        for data, target in state.train_dataloader:
            data, target = self._move_to_device(
                data, target
            )
            augmented_data = apply_multimodal_augs(state.training_style.training_augmentations, data)
            # zero the parameter gradients
            state.optimizer.zero_grad()

            with torch.set_grad_enabled(True):
                loss = state.training_style.training_step(model, augmented_data, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               max_norm=self.optimizer_config.gradient_clip_value)
                state.optimizer.step()

            state.training_style.on_train_batch_end(state, model)

        if state.lr_scheduler is not None:
            state.lr_scheduler.step()

        if state.weight_decay_scheduler is not None:
            state.weight_decay_scheduler.step()

        return model

    @torch.no_grad()
    def _evaluate(self, state: TrainState, model: nn.Module, dataloader: DataLoader,
                  metrics, step_fn: Callable, epoch_end_fn: Callable) -> None:
        """Run one evaluation pass over ``dataloader`` (validation or test).

        ``step_fn`` (``validation_step``/``test_step``) accumulates into ``metrics`` (the matching
        ``val_metrics``/``test_metrics`` tracker), then ``epoch_end_fn`` finalises the phase. The phase
        is recorded on ``state.current_phase`` by the caller. Validation and test both use
        ``test_augmentations`` (i.e. no train-time augmentation)."""
        metrics.reset()
        model.eval()

        for data, target in dataloader:
            data, target = self._move_to_device(
                data, target
            )
            augmented_data = apply_multimodal_augs(state.training_style.test_augmentations, data)

            step_fn(model, augmented_data, target)

        epoch_end_fn(state, model)

    @staticmethod
    def _unlabeled_train_view(dataset: Dataset, unlabeled_indices) -> Dataset:
        """A train-only copy of ``dataset`` whose targets are flipped to the ``-(x + 1)`` unknown
        encoding at ``unlabeled_indices`` (only the labeled ``>= 0`` entries, so it is idempotent).

        Only the 1-D target tensor is cloned; the (large) image/tabular tensors are shared, so this is
        cheap. The original ``dataset`` is left untouched -- test/val evals and the kNN probe still read
        the true labels from it."""
        assert hasattr(dataset, "tensors"), (
            "include_unlabeled_train_data requires a TensorDataset-shaped dataset (with a `.tensors` "
            f"tuple, targets last); got {type(dataset).__name__}.")
        targets = dataset.tensors[-1].clone()
        idx = torch.as_tensor(np.asarray(unlabeled_indices), device=targets.device, dtype=torch.long)
        labeled = targets[idx] >= 0
        flip = idx[labeled]
        targets[flip] = -(targets[flip] + 1)
        return type(dataset)(*dataset.tensors[:-1], targets)

    def _move_to_device(self, *tensors):
        def __move(obj, device):
            if type(obj) in [list, tuple]:
                return tuple(__move(x, device) for x in obj)
            else:
                return obj.to(device)

        return tuple(__move(t, self.device) for t in tensors)

    def setup(self, model_spec: ModelSpec, training_style: TrainingBase, dataset: Dataset,
              split: DataSplit, include_unlabeled_train_data: bool = False) -> tuple[nn.Module, TrainState]:
        wrapped_model_spec = training_style.wrap_backbone_spec(model_spec)
        model = wrapped_model_spec.build().to(self.device)

        optimizer, lr_scheduler, weight_decay_scheduler = training_style.configure(model,
                                                                                   self.optimizer_config)
        # Transductive SSL: a run may additionally train on the split's held-out ``unlabeled_indices``
        # with the ``-(x + 1)`` unknown encoding. We materialise a *train-only* dataset view whose target
        # tensor is negated at those indices (sharing the image/tabular tensors, cloning only the 1-D
        # targets) and append them to the train indices. ``test``/``val`` and the kNN probe keep reading
        # the original ``dataset`` and ``split.train_indices``, so they always see the true labels and a
        # labeled-only fit -- the labeled split is identical to the supervised / SSL-labeled-only runs.
        use_unlabeled = include_unlabeled_train_data and split.has_unlabeled
        train_dataset = self._unlabeled_train_view(dataset, split.unlabeled_indices) if use_unlabeled else dataset
        train_indices = (np.concatenate((split.train_indices, np.asarray(split.unlabeled_indices)))
                         if use_unlabeled else split.train_indices)

        train_kwargs = dict(self.dataloader_kwargs['train'])
        train_kwargs['drop_last'] = len(train_indices) % self.batch_size == 1
        # A custom sampler (e.g. MPerClassSampler) already balances classes, so it would double-balance
        # data that the split has oversampled by repeating indices. When a sampler is used we therefore
        # train over the *original* (deduplicated) indices but keep the epoch length equal to the
        # balanced dataset size, so the sampler draws as many samples as the balanced dataset would have.
        balanced_train_indices = train_indices
        unbalanced_train_indices = np.unique(balanced_train_indices)
        train_sampler = training_style.train_sampler(
            train_dataset, unbalanced_train_indices, self.batch_size,
            target_length=len(balanced_train_indices))
        # A label-assuming sampler (e.g. MPerClassSampler) would treat the pool's negative ``-(x + 1)``
        # targets as distinct classes; the two are mutually exclusive. SSL runs (the only ``+unlabeled``
        # consumers) use no sampler, so this only trips if a sampler-based unlabeled run is configured.
        assert not (use_unlabeled and train_sampler is not None), (
            "include_unlabeled_train_data is incompatible with a custom train_sampler: the unlabeled "
            "pool's negative targets would be fed to a label-assuming sampler.")
        if train_sampler is not None:
            # a custom sampler (e.g. MPerClassSampler) is mutually exclusive with shuffle
            train_kwargs['sampler'] = train_sampler
            train_kwargs.pop('shuffle', None)
            train_dataloader = split.train_dataloader(train_dataset, indices=unbalanced_train_indices,
                                                      **train_kwargs)
        else:
            train_dataloader = split.train_dataloader(train_dataset, indices=train_indices, **train_kwargs)
        test_dataloader = split.test_dataloader(dataset, **self.dataloader_kwargs['test'])
        val_dataloader = (
            split.val_dataloader(dataset, **self.dataloader_kwargs['test'])
            if split.has_validation else None
        )

        state = TrainState(
            training_style=training_style,
            model_spec=wrapped_model_spec,
            dataset=dataset,
            split=split,
            total_epochs=self.epochs,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            weight_decay_scheduler=weight_decay_scheduler,
            train_dataloader=train_dataloader,
            test_dataloader=test_dataloader,
            val_dataloader=val_dataloader,
            current_epoch=0,
        )
        return model, state
