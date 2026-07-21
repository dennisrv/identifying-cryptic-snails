from copy import deepcopy

import numpy as np
import torch
from pytorch_metric_learning.samplers import MPerClassSampler
from torch import nn
from torchvision import transforms

from src.logging_utils.metrics import Tracker, MeanMetric
from src.models.backbone import BackboneSpec
from src.training.optimizer_config import OptimizerConfig, WeightDecayScheduler
from src.training.styles.embedding_strategies.strategy_base import StrategyBase
from src.training.styles.training_base import TrainingBase
from src.training.styles.vicreg import vicreg_variance_covariance


class EmbeddingTraining(TrainingBase):
    def __init__(
            self,
            embedding_strategy: StrategyBase,
            embedding_dim: int,
            normalize_embeddings: bool | None = None,
            variance_weight: float = 1.0,
            covariance_weight: float = 0.04,
            variance_target_std: float = 1.0,
            samples_per_class: int | None = 4,
            training_augmentations: transforms.Compose = None,
            test_augmentations: transforms.Compose = None,
    ) -> None:
        super().__init__(
            training_augmentations,
            test_augmentations,
        )

        self.embedding_strategy = embedding_strategy
        self.embedding_dim = embedding_dim
        # single source of truth: whether the embedding head normalizes its output is dictated
        # by the strategy's distance metric (e.g. LpDistance(normalize_embeddings=True)). An
        # explicit argument can still override it.
        self.normalize_embeddings = (
            embedding_strategy.distance_metric.normalize_embeddings
            if normalize_embeddings is None else normalize_embeddings
        )

        # VICReg anti-collapse regularization weights (set to 0 to disable); see
        # _vicreg_regularization. Defaults follow VICReg's published ratio (variance:covariance
        # = 25:1) normalized to the metric loss acting as the similarity term at weight 1.
        # samples_per_class enables a class-balanced batch sampler (MPerClassSampler) so every
        # batch has enough positives/negatives for mining; None falls back to plain shuffling.
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight
        self.variance_target_std = variance_target_std
        self.samples_per_class = samples_per_class
        # most recent regularization terms, exposed so a wrapping training style can log them
        self.last_variance_loss = torch.zeros(())
        self.last_covariance_loss = torch.zeros(())

        self.miner = None
        self.embedding_loss = None
        self.train_metrics = Tracker(
            MeanMetric("loss"),
            MeanMetric("loss_variance"),
            MeanMetric("loss_covariance"),
        )
        self.test_metrics = Tracker()

    def configure(
            self,
            model: nn.Module,
            optimizer_config: OptimizerConfig
    ) -> tuple[
        torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None, WeightDecayScheduler | None]:
        self.miner = self.embedding_strategy.get_miner()
        self.embedding_loss = self.embedding_strategy.get_embedding_loss()

        optimizer = optimizer_config.make_optimizer(model)
        self.embedding_strategy.setup(optimizer, self.embedding_loss)

        learning_rate_scheduler = optimizer_config.make_lr_scheduler(optimizer)
        weight_decay_scheduler = optimizer_config.make_weight_decay_scheduler(optimizer)
        return optimizer, learning_rate_scheduler, weight_decay_scheduler

    def training_step(self, model: nn.Module, augmented_data, target, return_embeddings=False):
        embeddings = model(augmented_data)
        miner_output = self.miner(embeddings, target)
        loss = self.embedding_loss(embeddings, labels=target, indices_tuple=miner_output)

        if self.variance_weight > 0 or self.covariance_weight > 0:
            variance_loss, covariance_loss = self._vicreg_regularization(embeddings)
            loss = loss + self.variance_weight * variance_loss + self.covariance_weight * covariance_loss
            self.last_variance_loss = variance_loss.detach()
            self.last_covariance_loss = covariance_loss.detach()
            self.train_metrics.update(
                loss_variance=variance_loss,
                loss_covariance=covariance_loss,
                batch_size=target.size(0)
            )

        self.train_metrics.update(
            loss=loss,
            batch_size=target.size(0)
        )
        if return_embeddings:
            return loss, embeddings
        else:
            return loss

    def _vicreg_regularization(self, embeddings: torch.Tensor, eps: float = 1e-8):
        """VICReg variance + covariance anti-collapse regularization (see
        :func:`vicreg_variance_covariance`); shared with the self-supervised embedding trainings."""
        return vicreg_variance_covariance(embeddings, self.variance_target_std, eps)

    def train_sampler(self, dataset, train_indices, batch_size: int, target_length: int = None):
        if self.samples_per_class is None:
            return None
        labels = dataset.targets[train_indices]
        if self.samples_per_class * len(np.unique(labels)) < batch_size:
            return None
        # class-balanced batches: m samples per class so each batch yields enough positive
        # pairs (same class) and diverse negatives for the metric loss / miner. The sampler itself
        # balances classes, so it draws from the original (unbalanced) ``labels`` and we set its epoch
        # length to the balanced dataset size (``target_length``) rather than re-oversampling the data.
        return MPerClassSampler(
            labels,
            m=self.samples_per_class,
            batch_size=batch_size,
            length_before_new_iter=target_length if target_length is not None else len(labels),
        )

    def test_step(self, model, augmented_data, target):
        pass

    def wrap_backbone_spec(self, backbone_spec: BackboneSpec):
        spec = deepcopy(backbone_spec)
        spec.n_outputs = self.embedding_dim
        spec.norm_outputs = self.normalize_embeddings
        return spec

    @property
    def name(self):
        return f"embedding ({self.embedding_strategy.__class__.__name__})"
