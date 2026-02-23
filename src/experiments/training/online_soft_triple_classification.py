from pytorch_metric_learning import losses, distances

from src.experiments.training.online_embedding_classification import OnlineEmbeddingClassification
from src.models import EmbeddingClassifierNetwork


class OnlineSoftTripleClassification(OnlineEmbeddingClassification):

    def _setup_training_parameters(
            self,
            model: EmbeddingClassifierNetwork,
    ):
        super()._setup_training_parameters(model)
        self.optimizer.add_param_group({'params': self.embedding_loss.parameters()})

    def get_embedding_loss(self):
        return losses.SoftTripleLoss(
            self.num_classes,
            self.embedding_size,
            margin=self.margin,
            distance=self.distance_metric,
        ).cuda()

    def get_miner(self):
        return lambda x, y: None

    @property
    def default_distance_metric(self):
        return distances.CosineSimilarity()

    @property
    def default_margin(self):
        return 0.01
