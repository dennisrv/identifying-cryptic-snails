from pathlib import Path

import numpy as np
from torch.utils.data import Subset

from src.datasets import CustomTensorDataset
from src.experiments import ValidationStrategy, TrainingGoal
from src.models import ModelConfig


class NoValidation(ValidationStrategy):
    def __init__(self, balance=False) -> None:
        super().__init__()
        self.balance = balance
        self.train_indices = None

    def setup(self, training_goal: TrainingGoal, dataset: CustomTensorDataset) -> None:
        self.training_goal = training_goal
        self.dataset = dataset

        targets = np.array(self.dataset.targets)
        num_samples = len(targets)
        self.train_indices = np.arange(num_samples)
        if self.balance:
            train_targets = targets[self.train_indices]
            self.train_indices = self.balance_indices(self.train_indices, train_targets)

    def validate(self, model_config: ModelConfig,
                 results_dir: Path, log_dir: Path) -> None:
        train_dataset = Subset(self.dataset, self.train_indices)
        test_dataset = Subset(self.dataset, [])
        self._do_validation(model_config=model_config, train_dataset=train_dataset,
                            test_dataset=test_dataset, results_dir=results_dir, log_dir=log_dir)

    def _get_param_dict(self) -> dict:
        return {
            'train': self.train_indices,
            'test': [],
        }
