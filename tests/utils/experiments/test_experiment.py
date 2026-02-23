import numpy as np
import pytest
import torch.nn as nn
import torch.optim as optim

from src.experiments import (
    Classification,
    TrainingConfiguration,
    Crossvalidation,
)
from src.models.pretrained import ResNetConfig


@pytest.fixture
def classification_goal(num_classes):
    return Classification(epochs=2, batch_size=16, num_classes=num_classes, optimized_criterion=nn.CrossEntropyLoss,
                          optimizer_class=optim.Adam, optimizer_kwargs={"lr": 0.001},
                          learning_rate_scheduler_class=optim.lr_scheduler.StepLR,
                          learning_rate_scheduler_kwargs={"step_size": 1, "gamma": 0.5})


@pytest.fixture(scope="module")
def validation_strategy_cv():
    return Crossvalidation(k=3, targets=np.array([1, 1, 1, 2, 2, 2, 3, 3, 3]), balanced=True, random_state=12345)


def test_classification_experiment(
        dataset, classification_goal, validation_strategy_cv, tmp_path, monkeypatch_resnet
):
    results_dir = tmp_path / "results"
    log_dir = tmp_path / "logs"
    experiment = TrainingConfiguration(
        name="classification",
        dataset=dataset,
        training_goal=classification_goal,
        validation_strategy=validation_strategy_cv,
        results_root_dir=results_dir,
        log_root_dir=log_dir,
    )

    experiment.model_configs = [ResNetConfig(ResNetConfig.Size.rn18)]

    experiment.run()

    assert (experiment.results_root_dir / experiment.name / experiment.model_configs[
        0].name / "model.conf.json").exists(), "model.conf.json not found"
    assert (experiment.results_root_dir / experiment.name / experiment.model_configs[
        0].name / "split=1").exists(), "model parameters file not found"
    assert len(list((experiment.log_root_dir / experiment.name / experiment.model_configs[0].name).rglob("event*"))) > 0
