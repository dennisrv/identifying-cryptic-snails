from pytorch_metric_learning import losses, distances

from src.training.styles.embedding_strategies.strategy_base import StrategyWithLearnableParameters


class NormalizedSoftmax(StrategyWithLearnableParameters):
    default_margin = 0.01
    default_distance_metric = distances.DotProductSimilarity()

    def get_embedding_loss(self) -> losses.BaseMetricLossFunction:
        return losses.NormalizedSoftmaxLoss(
            self.n_classes,
            self.embedding_size,
            distance=self.distance_metric,
        ).cuda()
