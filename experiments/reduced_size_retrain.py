import functools

from experiments.experiment_run import Experiment
from src.experiments.validation.reduced_size_full_retraining import ReducedSizeFullRetrainingHoldout


class ReducedSizeFullRetrainingExperiment(Experiment):
    DEFAULT_EXPERIMENT_NAME = "reduced_size_retrain"

    def get_validation(self, targets, collection_sites):
        return functools.partial(ReducedSizeFullRetrainingHoldout,
                                 targets=targets,
                                 holdout_attribute=collection_sites,
                                 n_holdout_samples=[0, 1, 2, 3],
                                 max_sites_per_class=2,
                                 max_samples_per_site=5,
                                 repeats=self.repeats,
                                 balance=False,
                                 random_state=self.random_state
                                 )

    def create_training_configurations(self, image_dataset, multimodal_dataset, species_distances, validation,
                                       experiment_path):
        all_experiments = []
        for holdout_class in [5, 6, 14, 15]:
            _validation = validation(holdout_class=holdout_class)
            experiments = super().create_training_configurations(image_dataset, multimodal_dataset, species_distances,
                                                                 _validation, experiment_path)
            for ex in experiments:
                ex.name = f"{ex.name}-{holdout_class}"

            all_experiments += experiments
        return all_experiments


if __name__ == "__main__":
    ReducedSizeFullRetrainingExperiment.run_experiment()
