from pytorch_metric_learning import losses, distances

from src.training.styles.embedding_strategies.strategy_base import StrategyWithLearnableParameters


class ArcFace(StrategyWithLearnableParameters):
    default_margin = 28.6
    default_distance_metric = distances.CosineSimilarity()

    def get_embedding_loss(self) -> losses.BaseMetricLossFunction:
        return losses.ArcFaceLoss(
            self.n_classes,
            self.embedding_size,
            margin=self.margin,
            distance=self.distance_metric,
        ).cuda()
