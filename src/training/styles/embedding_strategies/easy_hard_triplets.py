from pytorch_metric_learning import losses, distances, miners

from src.training.styles.embedding_strategies.strategy_base import StrategyBase


class EasyHardTriplet(StrategyBase):
    default_margin = 0.5
    default_distance_metric = distances.LpDistance(normalize_embeddings=True, p=2, power=1)

    def get_miner(self) -> miners.BaseMiner:
        return miners.BatchEasyHardMiner(
            pos_strategy=miners.BatchEasyHardMiner.EASY,
            neg_strategy=miners.BatchEasyHardMiner.SEMIHARD,
            allowed_pos_range=None,
            allowed_neg_range=None,
            distance=self.distance_metric,
        )

    def get_embedding_loss(self) -> losses.BaseMetricLossFunction:
        return losses.NTXentLoss(temperature=0.1, distance=self.distance_metric)
