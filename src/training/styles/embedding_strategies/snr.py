from pytorch_metric_learning import losses, distances, miners

from src.training.styles.embedding_strategies.strategy_base import StrategyBase


class Snr(StrategyBase):
    default_margin = 1.0
    default_distance_metric = distances.SNRDistance

    def get_miner(self):
        return miners.PairMarginMiner(
            pos_margin=0,
            neg_margin=self.margin,
            distance=self.distance_metric
        )

    def get_embedding_loss(self) -> losses.BaseMetricLossFunction:
        return losses.SignalToNoiseRatioContrastiveLoss(
            distance=self.distance_metric,
            pos_margin=0,
            neg_margin=self.margin,
        )
