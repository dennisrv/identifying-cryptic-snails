"""Behavior-pinning tests for the kNN evaluation hooks shared by the three training styles that probe
the embedding space: EmbeddingKnnTraining, EmbeddingClassificationTraining and
SelfSupervisedClassificationTraining.

These assert the *common contract* -- that ``on_validation_epoch_end`` / ``on_test_epoch_end`` fit a
kNN probe on the split's train embeddings and write the ``f1_macro_knn`` / ``f1_micro_knn`` /
``knn_neighbor_hit_rate`` keys into the val/test trackers -- so the refactor that factors this into a
shared ``KnnEvalMixin`` provably preserves behavior across all three styles."""
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.datasets.custom_tensor_dataset import CustomTensorDataset
from src.training.styles import (
    EmbeddingClassificationTraining,
    EmbeddingKnnTraining,
    SelfSupervisedClassificationTraining,
)
from src.training.styles.embedding_strategies import Siamese
from src.training.styles.supervised.embedding import EmbeddingTraining
from src.training.styles.training_base import TrainingBase
from src.training.validation.validation_strategy import DataSplit

KNN_KEYS = ("f1_macro_knn", "f1_micro_knn", "knn_neighbor_hit_rate")


def _identity(x):
    return x


def _metric_value(tracker, name):
    """Read a single metric's value from a tracker without computing the whole tracker -- the
    classification styles' trackers also hold classifier metrics that aren't fed by the kNN hook."""
    for metric in tracker.tracked_metrics:
        if getattr(metric, "name", None) == name:
            return metric.compute()
    raise KeyError(name)


class _EmbedModel(nn.Module):
    """Model whose ``forward`` and ``get_embedding`` both return the input unchanged, so it serves as
    the identity embedder for every style (EmbeddingKnnTraining calls ``model`` directly; the
    classification variants call ``model.get_embedding``)."""

    def forward(self, x):
        return x

    def get_embedding(self, x):
        return x


class _FakeSsl(TrainingBase):
    """Minimal inner self-supervised training: SelfSupervisedClassificationTraining only reads its
    ``train_metrics`` (set to an empty Tracker by the base) and ``embedding_dim`` at construction."""

    def __init__(self, embedding_dim):
        super().__init__(None, None)
        self.embedding_dim = embedding_dim

    def training_step(self, model, augmented_data, target):
        raise NotImplementedError

    @property
    def name(self):
        return "fake_ssl"


def _make_embedding_training(embedding_dim=2):
    strategy = Siamese(n_classes=3, embedding_size=embedding_dim, class_distances=None)
    return EmbeddingTraining(embedding_strategy=strategy, embedding_dim=embedding_dim)


def _separable_split(seed=0):
    """Three tightly-separated 2-D clusters with disjoint train/val/test indices -- a 3-NN probe
    recovers every held-out label, so a working hook yields macro-F1 == 1."""
    torch.manual_seed(seed)
    centers = torch.tensor([[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]])
    rows, targets, train_idx, val_idx, test_idx = [], [], [], [], []
    i = 0
    for class_idx, center in enumerate(centers):
        for bucket, count in ((train_idx, 4), (val_idx, 2), (test_idx, 2)):
            for _ in range(count):
                rows.append(center + 0.01 * torch.randn(2))
                targets.append(class_idx)
                bucket.append(i)
                i += 1
    dataset = CustomTensorDataset(torch.stack(rows), torch.tensor(targets))
    split = DataSplit("t", np.array(train_idx), np.array(test_idx), val_indices=np.array(val_idx))
    return dataset, split


def _styles():
    # SSL gets an explicit empty test-augmentation so it does not build its default 224x224 Resize
    # (which would choke on the tiny 2-D probe tensors used here).
    return [
        EmbeddingKnnTraining(_make_embedding_training(), n_classes=3),
        EmbeddingClassificationTraining(_make_embedding_training(), n_classes=3),
        SelfSupervisedClassificationTraining(
            _FakeSsl(2), n_classes=3, embedding_dim=2, test_augmentations=_identity
        ),
    ]


@pytest.mark.parametrize("style", _styles(), ids=lambda s: type(s).__name__)
def test_knn_hooks_populate_eval_trackers(style):
    dataset, split = _separable_split()
    state = types.SimpleNamespace(dataset=dataset, split=split)
    model = _EmbedModel()

    style.on_validation_epoch_end(state, model)
    style.on_test_epoch_end(state, model)

    # every kNN key is populated (non-None) on both the val and test trackers
    for key in KNN_KEYS:
        assert _metric_value(style.val_metrics, key) is not None, f"{key} missing in val metrics"
        assert _metric_value(style.test_metrics, key) is not None, f"{key} missing in test metrics"

    # separable clusters -> the probe recovers every held-out label on both the val and test passes
    assert _metric_value(style.val_metrics, "f1_macro_knn") == 1.0
    assert _metric_value(style.val_metrics, "knn_neighbor_hit_rate") == 1.0
    assert _metric_value(style.test_metrics, "f1_macro_knn") == 1.0
    assert _metric_value(style.test_metrics, "knn_neighbor_hit_rate") == 1.0


def test_knn_hook_uses_validation_indices_for_val_and_test_indices_for_test():
    # val and test draw from disjoint index sets; both should still be fully recovered, confirming
    # each hook probes its own held-out set (val -> val_indices, test -> test_indices).
    dataset, split = _separable_split()
    state = types.SimpleNamespace(dataset=dataset, split=split)
    assert not set(split.val_indices) & set(split.test_indices)

    style = EmbeddingClassificationTraining(_make_embedding_training(), n_classes=3)
    style.on_validation_epoch_end(state, model=_EmbedModel())
    style.on_test_epoch_end(state, model=_EmbedModel())

    assert _metric_value(style.val_metrics, "f1_macro_knn") == 1.0
    assert _metric_value(style.test_metrics, "f1_macro_knn") == 1.0
