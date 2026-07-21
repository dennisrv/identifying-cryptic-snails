from experiments.crossval import CrossValidationExperiment
from experiments.iterative_retrain import IterativeRetrainExperiment
from experiments.new_site import NewSiteExperiment
from experiments.online_embeddings import OnlineEmbeddingExperiment
from experiments.reduced_size_retrain import ReducedSizeRetrainExperiment

if __name__ == "__main__":

    experiments = [
        CrossValidationExperiment,
        OnlineEmbeddingExperiment,
        NewSiteExperiment,
        ReducedSizeRetrainExperiment,
        IterativeRetrainExperiment,
    ]

    for experiment in experiments:
        experiment.run_experiment()
