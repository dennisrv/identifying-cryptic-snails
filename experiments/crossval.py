from experiments.experiment_base import ExperimentBase, ExperimentSettings
from src.training.validation import CrossValidation


class CrossValidationExperiment(ExperimentBase):
    DEFAULT_EXPERIMENT_NAME = "crossval"

    run_settings = ExperimentSettings(
        baseline=True,
        sup_embeddings_classification=True,
        ssl_embeddings_classification=True
    )

    def get_validation(self):
        return CrossValidation(n_splits=self.folds, repeats=self.repeats, stratify="target",
                               balance="train", random_state=self.random_state)


if __name__ == "__main__":
    CrossValidationExperiment.run_experiment()
