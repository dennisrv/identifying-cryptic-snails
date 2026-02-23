from experiments.experiment_run import Experiment
from src.experiments.training.online_siamese_classification import OnlineSiameseClassification
from src.experiments.training.online_triplet_classification import OnlineTripletClassification
from src.experiments.validation.holdout import Holdout


class NewSiteExperiment(Experiment):
    DEFAULT_EXPERIMENT_NAME = "new_site"

    @property
    def embedding_models_configs(self):
        return [
            ('siamese', OnlineSiameseClassification, False),
            ('siamese_dyn', OnlineSiameseClassification, True),
            ('triplet', OnlineTripletClassification, False),
            ('triplet_dyn', OnlineTripletClassification, True),
        ]

    def get_validation(self, targets, collection_sites):
        return Holdout(
            targets=targets,
            holdout_classes=[6, 7, 15, 18, 23, 27],
            holdout_attribute=collection_sites,
            repeats=self.repeats,
            balance=True,
            random_state=self.random_state
        )


if __name__ == "__main__":
    NewSiteExperiment.run_experiment()
