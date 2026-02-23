from pathlib import Path

from src.datasets import CustomTensorDataset
from src.experiments.training import TrainingGoal
from src.experiments.validation import ValidationStrategy
from src.models import ModelConfig


class TrainingConfiguration:
    name: str
    dataset: CustomTensorDataset
    training_goal: TrainingGoal
    validation_strategy: ValidationStrategy
    labels: list[str] | None = None

    model_configs: list[ModelConfig]
    results_dir: Path
    log_dir: Path

    random_state: int
    MODEL_CONFIG_FILE = "model.conf.json"
    SPLIT_INFO_FILE = "split_info.json"

    def __init__(
            self,
            name: str,
            dataset: CustomTensorDataset,
            training_goal: TrainingGoal,
            validation_strategy: ValidationStrategy,
            labels: list[str] = None,
            results_root_dir: Path = Path("results"),
            log_root_dir: Path = Path("logs"),
    ) -> None:
        self.name = name
        self.dataset = dataset
        self.training_goal = training_goal
        self.validation_strategy = validation_strategy
        self.labels = labels

        self.model_configs: list[ModelConfig] = []

        self.results_root_dir = results_root_dir
        self.log_root_dir = log_root_dir

    def run(self):
        for model_config in self.model_configs:
            results_dir = self.results_root_dir / self.name / f"{model_config.name}"
            log_dir = self.log_root_dir / self.name / f"{model_config.name}"
            results_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)

            self.validation_strategy.validate(
                model_config, self.training_goal, self.dataset, results_dir, log_dir
            )

            config_file_path = results_dir / f"{self.MODEL_CONFIG_FILE}"
            model_config.save_to_file(config_file_path)

        self.validation_strategy.save_to_file(self.results_root_dir / self.name / self.SPLIT_INFO_FILE)
