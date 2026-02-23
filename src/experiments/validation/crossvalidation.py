from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Subset

from src.datasets import CustomTensorDataset
from src.experiments.training import TrainingGoal
from src.models import ModelConfig
from .validation_strategy import ValidationStrategy


class Crossvalidation(ValidationStrategy):
    def __init__(
            self, k: int, targets=None, balanced=True, random_state=12345
    ):
        super().__init__(random_state)

        num_samples = len(targets)

        self.split_indices = list(
            StratifiedKFold(
                n_splits=k, random_state=self.random_state, shuffle=True
            ).split(np.arange(num_samples), targets)
        )
        if balanced:
            for i in range(len(self.split_indices)):
                train_indices, test_indices = self.split_indices[i]
                train_targets = targets[train_indices]
                balanced_train_indices = self.balance_indices(train_indices, train_targets)
                self.split_indices[i] = balanced_train_indices, test_indices

    def validate(
            self,
            model_config: ModelConfig,
            training_goal: TrainingGoal,
            dataset: CustomTensorDataset,
            results_dir: Path,
            log_dir: Path,
    ) -> None:

        for split_index, (train_indices, test_indices) in enumerate(
                self.split_indices, start=1
        ):
            train_dataset = Subset(dataset, train_indices)
            test_dataset = Subset(dataset, test_indices)

            suffix = f"split={split_index}"
            self._do_validation(model_config=model_config, training_goal=training_goal, train_dataset=train_dataset,
                                test_dataset=test_dataset, results_dir=results_dir / suffix, log_dir=log_dir / suffix)

    def _get_param_dict(self) -> dict:
        return {
            f"split{i}": {
                'train': self.split_indices[i][0],
                'test': self.split_indices[i][1]
            } for i in range(len(self.split_indices))
        }
