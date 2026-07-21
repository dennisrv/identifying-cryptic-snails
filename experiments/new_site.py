from experiments.experiment_base import ExperimentBase, ExperimentSettings
from src.training.validation import Holdout


class NewSiteExperiment(ExperimentBase):
    """Cross-site generalization: whole collection sites are held out as the test set. The held-out
    species are still labeled at other sites, so they are scored as known classes at test time.

    ``Holdout`` exposes the held-out site as a per-split unlabeled pool, so the default run set runs,
    on *identical* splits: the supervised baselines/embedding runs, the self-supervised runs trained on
    labeled data only, and a ``+unlabeled`` variant of each self-supervised run that additionally trains
    (transductively) on the unlabeled held-out-site samples. The paired ``+unlabeled`` vs. labeled-only
    delta isolates the value of the unlabeled target-site data -- the variant-A transductive SSL setup
    that previously lived in the separate ``self_supervised_site`` experiment.
    """
    DEFAULT_EXPERIMENT_NAME = "new_site"

    run_settings = ExperimentSettings(
        baseline=True,
        sup_embeddings_classification=True,
        ssl_embeddings_classification=True,
    )

    def get_validation(self):
        return Holdout(
            holdout_attribute="site",
            holdout_classes=[6, 7, 15, 18, 23, 27],
            folds=self.folds,
            repeats=self.repeats,
            balance="train",
            random_state=self.random_state
        )


if __name__ == "__main__":
    NewSiteExperiment.run_experiment()
