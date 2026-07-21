from pytorch_metric_learning import losses, distances

from src.training.styles.embedding_strategies.strategy_base import StrategyWithLearnableParameters


class CosFace(StrategyWithLearnableParameters):
    default_margin = 0.35
    default_distance_metric = distances.CosineSimilarity()

    def get_embedding_loss(self) -> losses.BaseMetricLossFunction:
        return losses.CosFaceLoss(
            self.n_classes,
            self.embedding_size,
            margin=self.margin,
            distance=self.distance_metric,
        ).cuda()
