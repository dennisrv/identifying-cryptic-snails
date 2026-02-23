from pytorch_metric_learning import losses, miners, distances

from src.experiments.training.online_embedding_classification import OnlineEmbeddingClassification


class OnlineSNRClassification(OnlineEmbeddingClassification):

    def get_miner(self):
        return miners.PairMarginMiner(
            pos_margin=0, neg_margin=self.margin, distance=self.distance_metric
        )

    def get_embedding_loss(self):
        return losses.SignalToNoiseRatioContrastiveLoss(
            distance=self.distance_metric,
            pos_margin=0, neg_margin=self.margin,
        )

    @property
    def default_distance_metric(self):
        return distances.SNRDistance()

    @property
    def default_margin(self):
        return 1.0
