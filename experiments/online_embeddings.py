from experiments.experiment_run import Experiment
from src.experiments import Crossvalidation
from src.experiments.training.online_arc_face_classification import OnlineArcFaceClassification
from src.experiments.training.online_cos_face_classification import OnlineCosFaceClassification
from src.experiments.training.online_easyhard_classification import OnlineEasyHardClassification
from src.experiments.training.online_margin_classification import OnlineMarginClassification
from src.experiments.training.online_normalized_softmax_classification import OnlineNormalizedSoftmaxClassification
from src.experiments.training.online_siamese_classification import OnlineSiameseClassification
from src.experiments.training.online_soft_triple_classification import OnlineSoftTripleClassification
from src.experiments.training.online_triplet_classification import OnlineTripletClassification


class OnlineEmbeddingExperiment(Experiment):
    DEFAULT_EXPERIMENT_NAME = "embeddings"

    def get_validation(self, targets, collection_sites):
        return Crossvalidation(k=self.repeats, targets=targets, balanced=True, random_state=self.random_state)

    @property
    def embedding_models_configs(self):
        return [
            ('siamese', OnlineSiameseClassification, False),
            ('siamese_dyn', OnlineSiameseClassification, True),
            ('triplet', OnlineTripletClassification, False),
            ('triplet_dyn', OnlineTripletClassification, True),
            ('margin', OnlineMarginClassification, False),
            ('easyhard', OnlineEasyHardClassification, False),
            ('soft_triple', OnlineSoftTripleClassification, False),
            ('n_softmax', OnlineNormalizedSoftmaxClassification, False),
            ('cos_face', OnlineCosFaceClassification, False),
            ('arc_face', OnlineArcFaceClassification, False),
        ]

    def create_training_configurations(self, image_dataset, multimodal_dataset, species_distances, validation,
                                       experiment_path):
        return self.create_embedding_experiments(image_dataset, multimodal_dataset, species_distances, validation,
                                                 experiment_path)


if __name__ == "__main__":
    OnlineEmbeddingExperiment.run_experiment()
