from __future__ import annotations

from pytorch_metric_learning import distances
from pytorch_metric_learning.losses import SupConLoss

from src.training.styles.embedding_strategies.strategy_base import StrategyBase


class SupCon(StrategyBase):
    default_distance_metric = distances.CosineSimilarity()
    default_margin = 1.

    def get_embedding_loss(self) -> SupConLoss:
        return SupConLoss()
