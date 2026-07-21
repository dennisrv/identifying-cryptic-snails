from abc import ABC, abstractmethod
from typing import Callable

import torch
from pytorch_metric_learning import distances, losses, miners


class StrategyBase(ABC):
    default_margin: float | None = None
    default_distance_metric: distances.BaseDistance | None = None

    def __init__(self, margin: float | None = None, distance_metric: distances.BaseDistance | None = None,
                 class_distances: torch.Tensor | None = None, n_classes: int | None = None,
                 embedding_size: int | None = None):
        self.margin = margin or self.default_margin
        self.distance_metric = distance_metric or self.default_distance_metric
        self.n_classes = n_classes
        self.embedding_size = embedding_size
        self.class_distances = class_distances
        if self.class_distances is not None:
            self.margin = (self.margin / self.class_distances.mean()).item()
        if self.class_distances is None and self.n_classes is not None:
            self.class_distances = self.class_distances = torch.ones((n_classes, n_classes), device="cuda")

    def setup(self, optimizer: torch.optim.Optimizer, embedding_loss: losses.BaseMetricLossFunction):
        pass

    def get_miner(self) -> miners.BaseMiner | Callable:
        return lambda x, y: None

    @abstractmethod
    def get_embedding_loss(self) -> losses.BaseMetricLossFunction:
        raise NotImplementedError


class StrategyWithLearnableParameters(StrategyBase, ABC):
    def setup(self, optimizer: torch.optim.Optimizer, embedding_loss: losses.BaseMetricLossFunction):
        optimizer.add_param_group({
            'params': embedding_loss.parameters()
        })


class DynamicMarginMixin:
    class _Dummy:
        def __getitem__(self, key):
            return 1.

    def __init__(self, class_distances=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if class_distances is None:
            class_distances = DynamicMarginMixin._Dummy()
        self.class_distances = class_distances
