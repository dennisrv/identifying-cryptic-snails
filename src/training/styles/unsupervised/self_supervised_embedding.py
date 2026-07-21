from copy import deepcopy

import torch
import torch.nn as nn
import torchvision.transforms.v2 as transforms
from pytorch_metric_learning.losses import NTXentLoss, SelfSupervisedLoss

from src.datasets import apply_multimodal_augs
from src.logging_utils.metrics import Tracker, MeanMetric
from src.models import ModelSpec
from src.training.styles.training_base import TrainingBase
from src.training.styles.unsupervised import IMAGENET_NORMALIZATION, VALUE_AUGMENTATION
from src.training.styles.vicreg import VicRegRegularization


class SelfSupervisedEmbeddingTraining(TrainingBase):
    """Self-supervised metric-learning sibling of :class:`EmbeddingTraining`.

    Instead of a *supervised* metric loss + miner, it draws two augmented views of every sample,
    embeds both with the shared encoder and applies pytorch-metric-learning's ``SelfSupervisedLoss``
    wrapper (default: InfoNCE / ``NTXentLoss``) treating the two views as the positive pair. The
    embedding is the encoder output
    itself (no projection head), so it feeds a classifier head directly, just like the supervised
    embedding training.

    It implements the same pluggable "self-supervised method" interface as BYOL/DINO -- a
    ``training_step`` that optionally returns the view embeddings (``return_embeddings``), a
    ``wrap_backbone_spec``, an ``embedding_dim`` and a ``loss`` metric (``configure`` is inherited).
    So it drops into :class:`SelfSupervisedClassificationTraining` as a contrastive alternative to
    BYOL/DINO, and -- because all three expose the same contract -- the contrastive and BYOL/DINO
    terms are interchangeable.
    """

    def __init__(
            self,
            embedding_dim: int,
            loss=None,
            temperature: float = 0.1,
            symmetric: bool = True,
            normalize_embeddings: bool = True,
            crop_scale=(0.7, 1),
            normalization: nn.Module | None = IMAGENET_NORMALIZATION,
            variance_weight: float = 0.1,
            covariance_weight: float = 1.0,
            variance_target_std: float = 1.0,
            multimodal: bool = False,
    ) -> None:
        # training_augmentations=None: the two contrastive views are built here (self.augment), and the
        # encoder embeddings are returned for an optional classifier head to reuse (see training_step).
        super().__init__(None, None)
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        self.symmetric = symmetric
        self.normalize_embeddings = normalize_embeddings

        # VICReg anti-collapse regularization on the view embeddings (set weights to 0 to disable).
        self.vicreg = VicRegRegularization(variance_weight, covariance_weight, variance_target_std)

        # the base metric loss wrapped so the two augmented views form the positive pair; kept around
        # separately only to name the run (SelfSupervisedLoss does not expose the wrapped loss).
        self.base_loss = loss if loss is not None else NTXentLoss(temperature=temperature)
        self.criterion = SelfSupervisedLoss(self.base_loss, symmetric=symmetric)

        # default (omitted) -> ImageNet normalization; explicit None -> no normalization, e.g. when the
        # network normalizes its inputs itself with a front BatchNorm (as the supervised embedding setup does).
        if normalization is None:
            normalization = nn.Identity()
        # the NTXent view distribution used throughout this repo.
        self.augment = transforms.Compose([
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.075),
            ], p=0.9),
            transforms.RandomApply([
                transforms.GaussianNoise(mean=0, sigma=0.05)
            ], p=0.5),
            transforms.RandomRotation(degrees=(0, 360)),
            transforms.RandomResizedCrop((224, 224), scale=crop_scale, ratio=(0.98, 1.02),
                                         interpolation=transforms.InterpolationMode.BILINEAR),
            normalization,
        ])
        if multimodal:
            self.augment = (self.augment, VALUE_AUGMENTATION)

        self.train_metrics = Tracker(MeanMetric("loss"), *VicRegRegularization.metrics())
        self.test_metrics = Tracker()

    def training_step(self, model: nn.Module, augmented_data, target, return_embeddings=False):
        view1 = apply_multimodal_augs(self.augment, augmented_data)
        view2 = apply_multimodal_augs(self.augment, augmented_data)

        embedding1 = model(view1)
        embedding2 = model(view2)
        # SelfSupervisedLoss treats the two views as the positive pair (InfoNCE/NTXent by default).
        loss = self.criterion(embedding1, embedding2)

        # VICReg anti-collapse on both views' embeddings (stacked [view1 batch; view2 batch]).
        embeddings = torch.cat([embedding1, embedding2], dim=0)
        loss = self.vicreg.apply(loss, embeddings, self.train_metrics, target.size(0))

        # note to self: mean_metric requires batch_size
        self.train_metrics.update(loss=loss, batch_size=target.size(0))
        if return_embeddings:
            # stacked as [view1 batch; view2 batch]; the consumer repeats the targets to match.
            return loss, embeddings
        return loss

    def wrap_backbone_spec(self, backbone_spec: ModelSpec):
        # mirror EmbeddingTraining: the encoder output *is* the embedding. EmbeddingClassifierSpec
        # rebuilds this with n_outputs=embedding_dim, but set it here too so the spec is self-consistent.
        spec = deepcopy(backbone_spec)
        spec.n_outputs = self.embedding_dim
        spec.norm_outputs = self.normalize_embeddings
        return spec

    @property
    def name(self):
        return f"self_supervised_embedding({type(self.base_loss).__name__})"
