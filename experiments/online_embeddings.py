from experiments.experiment_base import ExperimentBase, ExperimentSettings
from src.training.styles import embedding_strategies as strats
from src.training.styles.unsupervised.byol import ByolTraining
from src.training.styles.unsupervised.dino import DinoTraining
from src.training.styles.unsupervised.self_supervised_embedding import SelfSupervisedEmbeddingTraining
from src.training.validation import CrossValidation


class OnlineEmbeddingExperiment(ExperimentBase):
    DEFAULT_EXPERIMENT_NAME = "embeddings"

    run_settings = ExperimentSettings(
        baseline=False,
        sup_embeddings=True,
        sup_embeddings_classification=True,
        ssl_embeddings=True,
        ssl_embeddings_classification=True,
    )

    embedding_strategies_supervised = [
        ('siamese', strats.Siamese, False),
        ('siamese_dyn', strats.Siamese, True),
        ('triplet', strats.Triplet, False),
        ('triplet_dyn', strats.Triplet, True),
        ('margin', strats.Margin, False),
        ('easyhard', strats.EasyHardTriplet, False),
        ('soft_triple', strats.SoftTriple, False),
        ('n_softmax', strats.NormalizedSoftmax, False),
        ('cos_face', strats.CosFace, False),
        ('arc_face', strats.ArcFace, False),
        ('sup_con', strats.SupCon, False),
    ]

    embedding_strategies_unsupervised = [
        ("info_nce", SelfSupervisedEmbeddingTraining, False),
        ("info_nce", SelfSupervisedEmbeddingTraining, True),
        ('byol', ByolTraining, False),
        ('byol', ByolTraining, True),
        ('dino', DinoTraining, False),
        ('dino', DinoTraining, True),
    ]

    def get_validation(self):
        return CrossValidation(n_splits=self.folds, repeats=self.repeats, balance="train",
                               stratify="target", random_state=self.random_state)


if __name__ == "__main__":
    OnlineEmbeddingExperiment.run_experiment()
