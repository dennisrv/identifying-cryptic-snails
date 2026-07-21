from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn import metrics
from sklearn.neighbors import KNeighborsClassifier
from torchvision import transforms

from src.datasets import apply_multimodal_augs
from src.logging_utils.metrics import ScalarValue


@dataclass
class KnnProbeResult:
    """Outcome of a single kNN probe fit: the held-out true labels, the majority-vote predictions,
    and the labels of each eval sample's ``k`` nearest train neighbors (shape ``(n_eval, k)``).
    Fitting once and deriving every metric from this avoids re-embedding the data per metric."""
    eval_targets: np.ndarray
    preds: np.ndarray
    neighbor_labels: np.ndarray

    def f1(self, average: str | None = "macro"):
        """kNN macro-F1 (``average="macro"``) or the per-class F1 array (``average=None``)."""
        return metrics.f1_score(self.eval_targets, self.preds, average=average, zero_division=0.0)

    def confusion_matrix(self):
        return metrics.confusion_matrix(self.eval_targets, self.preds)

    def neighbor_hit_rate(self) -> float:
        """Fraction of eval samples whose true class appears among their ``k`` nearest neighbors.

        A relaxed accuracy: it credits the embedding whenever the correct class is retrievable in the
        local neighborhood, even when the majority-vote prediction (``preds``) is wrong. Always >= the
        kNN accuracy; the gap over accuracy is exactly the share of samples whose top prediction is
        wrong but whose correct class is still present among the neighbors."""
        return float((self.neighbor_labels == self.eval_targets[:, None]).any(axis=1).mean())


@torch.no_grad()
def knn_probe(
        embed_fn: Callable[..., torch.Tensor],
        dataset,
        train_indices,
        eval_indices,
        test_augmentations: transforms.Compose,
        n_neighbors: int = 3,
) -> KnnProbeResult:
    """Fit a kNN classifier on the train embeddings and evaluate it on the held-out embeddings -- a
    label-free probe of how well-separated the learned embedding space is. Fits once and returns
    everything the metrics need (see :class:`KnnProbeResult`).

    ``embed_fn`` maps a (possibly multimodal) data batch to embeddings; callers pass whatever yields
    embeddings for their model (``model.get_embedding`` for an encoder+head network, or the model
    itself when its ``forward`` already returns embeddings). The caller is responsible for putting the
    model in ``eval()`` mode beforehand."""
    unique_train_indices = np.unique(train_indices)
    unique_eval_indices = np.unique(eval_indices)
    train_data, train_targets = dataset[unique_train_indices]
    eval_data, eval_targets = dataset[unique_eval_indices]

    train_embeddings = embed_fn(apply_multimodal_augs(test_augmentations, train_data)).cpu().numpy()
    eval_embeddings = embed_fn(apply_multimodal_augs(test_augmentations, eval_data)).cpu().numpy()
    train_targets = train_targets.cpu().numpy()
    eval_targets = eval_targets.cpu().numpy()

    knn_classifier = KNeighborsClassifier(n_neighbors=n_neighbors).fit(train_embeddings, train_targets)
    # kneighbors gives the indices of the k nearest train samples for each eval sample; mapping them
    # back through train_targets yields the neighbor *classes* the hit-rate metric inspects.
    neighbor_indices = knn_classifier.kneighbors(eval_embeddings, return_distance=False)
    neighbor_labels = train_targets[neighbor_indices]
    preds = knn_classifier.predict(eval_embeddings)
    return KnnProbeResult(eval_targets=eval_targets, preds=preds, neighbor_labels=neighbor_labels)


class KnnEvalMixin:
    """Shared kNN-probe evaluation for training styles that score the learned embedding space at the
    end of each validation and test pass (EmbeddingKnnTraining, EmbeddingClassificationTraining,
    SelfSupervisedClassificationTraining).

    It owns the otherwise-identical ``on_validation_epoch_end`` / ``on_test_epoch_end`` hooks and the
    probe call; subclasses customise only the small variation points:

      * :meth:`_knn_embed_fn` -- the callable mapping a data batch to embeddings. Defaults to
        ``model.get_embedding`` (an encoder+head network); EmbeddingKnnTraining overrides it to return
        ``model`` itself, whose ``forward`` already returns embeddings.
      * :meth:`_record_knn` -- writes the probe's metrics into the eval tracker. The default records
        ``f1_macro_knn`` / ``f1_micro_knn`` / ``knn_neighbor_hit_rate`` and the per-class ``f1_all_knn``
        array (macro F1 == its mean); override to add more.
      * :attr:`n_neighbors` -- the kNN size (default 3); set it as an instance attribute to expose it.

    The host class must provide ``test_augmentations``, ``val_metrics`` and ``test_metrics`` (all part
    of the :class:`TrainingBase` contract). Put the mixin **before** ``TrainingBase`` in the bases so
    these hooks win over the base no-ops in the MRO."""

    n_neighbors: int = 3

    def _knn_embed_fn(self, model: nn.Module) -> Callable[..., torch.Tensor]:
        return model.get_embedding

    def _record_knn(self, result: KnnProbeResult, eval_metrics) -> None:
        eval_metrics.update(
            f1_macro_knn=result.f1(average="macro"),
            f1_micro_knn=result.f1(average="micro"),
            knn_neighbor_hit_rate=result.neighbor_hit_rate(),
            f1_all_knn=result.f1(average=None),
            confusion_matrix_knn=result.confusion_matrix(),
        )

    @staticmethod
    def knn_eval_metrics() -> tuple[ScalarValue, ...]:
        """The kNN ``ScalarValue`` metrics every host exposes; spread into the host's eval Tracker so
        the tracked names can't drift from what :meth:`_record_knn` writes."""
        return (
            ScalarValue("f1_macro_knn"),
            ScalarValue("f1_micro_knn"),
            ScalarValue("knn_neighbor_hit_rate"),
            ScalarValue("f1_all_knn"),
            ScalarValue("confusion_matrix_knn")
        )

    @torch.no_grad()
    def _knn_epoch_end(self, state, model: nn.Module, eval_indices, eval_metrics) -> None:
        """Fit a kNN classifier on the train embeddings and score it on the held-out embeddings,
        recording the probe metrics into ``eval_metrics`` (shared by the val and test passes)."""
        model.eval()
        result = knn_probe(
            self._knn_embed_fn(model), state.dataset, state.split.train_indices, eval_indices,
            self.test_augmentations, self.n_neighbors,
        )
        self._record_knn(result, eval_metrics)

    def on_validation_epoch_end(self, state, model: nn.Module) -> None:
        self._knn_epoch_end(state, model, state.split.val_indices, self.val_metrics)

    def on_test_epoch_end(self, state, model: nn.Module) -> None:
        self._knn_epoch_end(state, model, state.split.test_indices, self.test_metrics)
