from abc import ABC, abstractmethod
from typing import Literal, Optional

import numpy as np
import sklearn
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix


class Metric(ABC):
    name: str

    @abstractmethod
    def reset(self) -> None:
        ...

    @abstractmethod
    def update(self, **kwargs) -> None:
        ...

    @abstractmethod
    def compute(self) -> float:
        ...


class MeanAggregationMetric(Metric, ABC):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agg_value = 0
        self.n_elements = 0

    def reset(self) -> None:
        self.agg_value = 0
        self.n_elements = 0

    def compute(self) -> float:
        # n_elements is 0 until the metric is updated (e.g. an empty epoch, or a
        # metric whose kwargs never appeared); report 0.0 rather than divide by zero.
        if self.n_elements == 0:
            return 0.0
        return self.agg_value / self.n_elements


class MeanMetric(MeanAggregationMetric):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def update(self, **kwargs) -> None:
        if self.name in kwargs.keys() and "batch_size" in kwargs.keys():
            values = kwargs[self.name]
            batch_size = kwargs["batch_size"]
            self.n_elements += batch_size
            self.agg_value += values.item() * batch_size


class Accuracy(MeanAggregationMetric):
    name = "accuracy"

    def __init__(self) -> None:
        super().__init__()

    def update(self, **kwargs) -> None:
        if "predictions" in kwargs.keys() and "targets" in kwargs.keys():
            predictions = kwargs["predictions"]
            targets = kwargs["targets"]
            predicted = predictions.argmax(dim=1)
            self.n_elements += targets.size(0)
            self.agg_value += (predicted == targets).sum().item()


class TopKAccuracy(MeanAggregationMetric):
    def __init__(self, k: int) -> None:
        super().__init__()
        self.k = k
        self.name = f"top{k}_accuracy"

    def update(self, **kwargs) -> None:
        if "predictions" in kwargs.keys() and "targets" in kwargs.keys():
            predictions = kwargs["predictions"]
            targets = kwargs["targets"]
            topk = predictions.topk(self.k, dim=1).indices
            self.n_elements += targets.size(0)
            self.agg_value += (topk == targets[:, None]).any(dim=1).sum().item()


class FullAggregationMetric(Metric, ABC):
    def __init__(self, *args, **kwargs):
        self.preds = []
        self.targets = []

    def reset(self) -> None:
        self.preds = []
        self.targets = []

    def update(self, **kwargs) -> None:
        if "predictions" in kwargs.keys() and "targets" in kwargs.keys():
            predictions = kwargs["predictions"]
            targets = kwargs["targets"]
            predicted_class = predictions.argmax(dim=1)
            self.preds.append(predicted_class)
            self.targets.append(targets)


class SklearnMetric(FullAggregationMetric):
    def __init__(self, name, function=None, **kwargs):
        super().__init__()
        self.name = name
        if function is None:
            self.function = getattr(sklearn.metrics, name)
        self.function = function
        self.kwargs = kwargs

    def compute(self) -> float:
        preds = torch.concat(self.preds, dim=0).cpu().numpy()
        targets = torch.concat(self.targets, dim=0).cpu().numpy()
        return self.function(targets, preds, **self.kwargs)


class ConfidenceAggregationMetric(Metric, ABC):
    """Like ``FullAggregationMetric``, but also keeps each sample's confidence -- the max
    softmax probability of the predicted class -- so subclasses can threshold on it.

    ``predictions`` are expected to be raw logits (as fed to ``CrossEntropyLoss``); they are
    softmaxed here to recover probabilities.
    """

    def __init__(self, *args, **kwargs):
        self.preds = []
        self.targets = []
        self.confidences = []

    def reset(self) -> None:
        self.preds = []
        self.targets = []
        self.confidences = []

    def update(self, **kwargs) -> None:
        if "predictions" in kwargs.keys() and "targets" in kwargs.keys():
            probs = kwargs["predictions"].softmax(dim=1)
            confidence, predicted_class = probs.max(dim=1)
            self.preds.append(predicted_class)
            self.targets.append(kwargs["targets"])
            self.confidences.append(confidence)

    def _gather(self):
        preds = torch.concat(self.preds, dim=0).cpu().numpy()
        targets = torch.concat(self.targets, dim=0).cpu().numpy()
        confidences = torch.concat(self.confidences, dim=0).cpu().numpy()
        return preds, targets, confidences


class ConfidentSklearnMetric(ConfidenceAggregationMetric):
    """An sklearn metric computed only over predictions whose confidence is ``>= threshold``.

    Returns ``0.0`` for an epoch in which no prediction clears the threshold (mirrors the
    empty-epoch convention of ``MeanAggregationMetric``).
    """

    def __init__(self, name, function, threshold: float = 0.8, **kwargs):
        super().__init__()
        self.name = name
        self.function = function
        self.threshold = threshold
        self.kwargs = kwargs

    def compute(self) -> float:
        preds, targets, confidences = self._gather()
        mask = confidences >= self.threshold
        if mask.sum() == 0:
            return 0.0
        return self.function(targets[mask], preds[mask], **self.kwargs)


class HighConfidenceRate(ConfidenceAggregationMetric):
    """Fraction of predictions whose confidence is ``>= threshold`` (its complement is the
    low-confidence rate)."""

    def __init__(self, threshold: float = 0.8, name: str | None = None):
        super().__init__()
        self.threshold = threshold
        self.name = name or f"high_conf_rate@{threshold}"

    def compute(self) -> float:
        _, _, confidences = self._gather()
        if len(confidences) == 0:
            return 0.0
        return float((confidences >= self.threshold).mean())


class ExpectedCalibrationError(ConfidenceAggregationMetric):
    """Expected Calibration Error (Guo et al. 2017): the gap between confidence and accuracy,
    averaged over ``n_bins`` equal-width confidence bins and weighted by bin population.

    0 is perfectly calibrated. Sensitive to the confidence distribution, so -- unlike argmax metrics
    -- it moves under temperature scaling, which is the point of tracking it here.
    """

    def __init__(self, n_bins: int = 15, name: str = "ece"):
        super().__init__()
        self.n_bins = n_bins
        self.name = name

    def compute(self) -> float:
        preds, targets, confidences = self._gather()
        if len(confidences) == 0:
            return 0.0
        accuracies = (preds == targets)
        bin_edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        n = len(confidences)
        ece = 0.0
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            in_bin = (confidences > lo) & (confidences <= hi)
            count = in_bin.sum()
            if count > 0:
                bin_acc = accuracies[in_bin].mean()
                bin_conf = confidences[in_bin].mean()
                ece += abs(bin_acc - bin_conf) * count / n
        return float(ece)


class NegativeLogLikelihood(MeanAggregationMetric):
    """Mean negative log-likelihood (cross-entropy) over the epoch. ``predictions`` are raw logits;
    the NLL is computed against them, so -- like ECE -- it reflects temperature scaling at test time."""

    name = "nll"

    def update(self, **kwargs) -> None:
        if "predictions" in kwargs.keys() and "targets" in kwargs.keys():
            logits = kwargs["predictions"]
            targets = kwargs["targets"]
            self.agg_value += F.cross_entropy(logits, targets, reduction="sum").item()
            self.n_elements += targets.size(0)


class ConfusionMatrix(FullAggregationMetric):
    name = "confusion_matrix"

    def compute(self) -> float:
        preds = torch.concat(self.preds, dim=0).cpu().numpy()
        targets = torch.concat(self.targets, dim=0).cpu().numpy()
        return confusion_matrix(targets, preds)


class F1Score(FullAggregationMetric):
    def __init__(self, average: Optional[Literal['micro', 'macro', 'samples', 'weighted', 'binary']]):
        super().__init__()
        suffix = average or "all"
        self.name = f"f1_{suffix}"
        self.average = average

    def compute(self) -> float:
        preds = torch.concat(self.preds, dim=0).cpu().numpy()
        targets = torch.concat(self.targets, dim=0).cpu().numpy()
        return f1_score(targets, preds, average=self.average)


class ScalarValue(Metric):
    def __init__(self, name):
        self.name = name
        self.value = None

    def reset(self) -> None:
        self.value = None

    def update(self, **kwargs):
        if self.name in kwargs.keys():
            val = kwargs[self.name]
            # collapse a single-element tensor/array to a Python scalar, but keep multi-element
            # values as-is (e.g. a per-class F1 array, which .item() can't convert) -- the same array
            # values F1Score(None) already carries through the tracker.
            if hasattr(val, "item"):
                try:
                    val = val.item()
                except (ValueError, RuntimeError):
                    pass
            self.value = val

    def compute(self) -> float:
        return self.value


class Tracker:
    """Collects a set of metrics and, optionally, other trackers' metrics.

    ``include`` lets a tracker re-expose the metrics of trackers owned elsewhere
    (e.g. a wrapping training style surfacing the metrics of the inner training it
    delegates to). The contract is deliberately asymmetric:

      * ``reset`` and ``compute`` cascade into the included trackers, so resetting
        or reading this tracker also resets/reads the children.
      * ``update`` does **not** cascade -- an included tracker is updated at its own
        source (whoever owns it calls ``update`` there). Cascading would double count.

    ``prefixes`` namespaces the included trackers' metric names as ``"<prefix>/<name>"``
    to avoid collisions. It must be either length 1 (the same prefix for every included
    tracker) or one prefix per included tracker. A falsy prefix leaves names untouched.
    """

    def __init__(self, *metrics, include: tuple["Tracker", ...] = (),
                 prefixes: tuple[str | None, ...] | None = None):
        self.tracked_metrics = metrics
        self.included = tuple(include)
        self.prefixes = self._normalize_prefixes(prefixes, len(self.included))
        self.buffer = None

    @staticmethod
    def _normalize_prefixes(prefixes, n_included) -> tuple[str | None, ...]:
        if prefixes is None:
            return (None,) * n_included
        if n_included == 0:
            raise ValueError("prefixes given but there are no included trackers")
        prefixes = tuple(prefixes)
        if len(prefixes) == 1:
            return prefixes * n_included
        if len(prefixes) != n_included:
            raise ValueError(
                f"expected 1 or {n_included} prefixes (one per included tracker), "
                f"got {len(prefixes)}"
            )
        return prefixes

    def reset(self) -> None:
        for metric in self.tracked_metrics:
            metric.reset()
        for tracker in self.included:
            tracker.reset()
        self.buffer = None

    def update(self, **kwargs) -> None:
        for metric in self.tracked_metrics:
            metric.update(**kwargs)

    def compute(self) -> dict[str, float]:
        if self.buffer is None:
            buffer = {
                metric.name: metric.compute()
                for metric in self.tracked_metrics
            }
            for tracker, prefix in zip(self.included, self.prefixes):
                for name, value in tracker.compute().items():
                    key = f"{prefix}/{name}" if prefix else name
                    if key in buffer:
                        raise ValueError(
                            f"metric name collision on '{key}'; use prefixes to disambiguate"
                        )
                    buffer[key] = value
            self.buffer = buffer
        return self.buffer
