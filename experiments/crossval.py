from experiments.experiment_run import Experiment
from src.experiments import Crossvalidation


class CrossvalidationExperiment(Experiment):
    DEFAULT_EXPERIMENT_NAME = "crossval"

    def get_validation(self, targets, collection_sites):
        return Crossvalidation(k=self.repeats, targets=targets, balanced=True, random_state=self.random_state)


if __name__ == "__main__":
    CrossvalidationExperiment.run_experiment()
