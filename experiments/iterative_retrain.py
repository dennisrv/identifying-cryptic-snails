from experiments.experiment_base import ExperimentBase, ExperimentSettings
from src.training.validation import RetrainingHoldout


class IterativeRetrainExperiment(ExperimentBase):
    """Iteratively retrain as labeled samples from an unseen held-out site are added one at a time.

    ``RetrainingHoldout`` exposes the not-yet-promoted held-out remainder as a per-split unlabeled pool,
    so on *identical* splits the default run set runs the supervised baselines/embedding runs, the
    self-supervised runs trained on the labeled selection only, and a ``+unlabeled`` variant of each
    self-supervised run that additionally trains (transductively) on the unlabeled remainder. The paired
    ``+unlabeled`` vs. labeled-only delta tests whether the unlabeled target-site samples help few-shot
    adaptation as the labeled budget grows.
    """
    DEFAULT_EXPERIMENT_NAME = "iterative_retrain"

    run_settings = ExperimentSettings(
        baseline=True,
        sup_embeddings_classification=True,
        ssl_embeddings_classification=True
    )

    def get_validation(self):
        return RetrainingHoldout(
            holdout_attribute="site",
            holdout_classes=[5, 14],
            n_holdout_samples=[1, 2, 3, 4, 5],
            folds=self.folds,
            repeats=self.repeats,
            balance="train",
            random_state=self.random_state
        )


if __name__ == "__main__":
    IterativeRetrainExperiment.run_experiment()
