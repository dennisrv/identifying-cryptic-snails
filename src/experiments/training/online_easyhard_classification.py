from pytorch_metric_learning import losses, miners, distances

from src.experiments.training.online_embedding_classification import OnlineEmbeddingClassification


class OnlineEasyHardClassification(OnlineEmbeddingClassification):

    def get_embedding_loss(self):
        return losses.NTXentLoss(temperature=0.1, distance=self.distance_metric)

    def get_miner(self):
        return miners.BatchEasyHardMiner(
            pos_strategy=miners.BatchEasyHardMiner.EASY,
            neg_strategy=miners.BatchEasyHardMiner.SEMIHARD,
            allowed_pos_range=None,
            allowed_neg_range=None,
            distance=self.distance_metric,
        )

    @property
    def default_distance_metric(self):
        return distances.LpDistance(normalize_embeddings=True, p=2, power=1)

    @property
    def default_margin(self):
        return 0.5
