from experiments.experiment_base import ExperimentSettings
from experiments.iterative_retrain import IterativeRetrainExperiment
from src.training.validation import ReducedSizeFullRetrainingHoldout


class ReducedSizeRetrainExperiment(IterativeRetrainExperiment):
    DEFAULT_EXPERIMENT_NAME = "reduced_size_retrain"

    # Restated rather than inherited from IterativeRetrainExperiment on purpose: the two experiments'
    # run selections are decoupled, so changing the parent's settings does not silently alter this one.
    run_settings = ExperimentSettings(
        baseline=True,
        sup_embeddings_classification=True,
        ssl_embeddings_classification=True
    )

    def get_validation(self):
        return ReducedSizeFullRetrainingHoldout(
            holdout_attribute="site",
            holdout_classes=[5, 14],
            n_holdout_samples=[0, 1, 2, 3],
            max_sites_per_class=2,
            max_samples_per_site=5,
            folds=self.folds,
            repeats=self.repeats,
            balance="train",
            random_state=self.random_state
        )


if __name__ == "__main__":
    ReducedSizeRetrainExperiment.run_experiment()
