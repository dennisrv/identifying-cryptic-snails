from pathlib import Path

import numpy as np
from torch.utils.data import Subset

from src.datasets import CustomTensorDataset
from src.experiments.training import TrainingGoal
from src.models import ModelConfig
from .validation_strategy import ValidationStrategy


class Holdout(ValidationStrategy):
    def __init__(
            self,
            targets=None,
            holdout_classes=None,
            holdout_attribute=None,
            repeats=None,
            balance=True,
            random_state=12345,
    ):
        """
        Splits the dataset into train / test based on classes, so that all members of a class are either in
        train or test dataset.

        :param holdout_classes: classes to exclude from training
        :param holdout_attribute: optional np.ndarray used to determine holdout. if None, dataset.target is used
        """
        super().__init__(random_state)

        self.repeats = repeats

        if holdout_attribute is None:
            holdout_attribute = targets.copy()

        holdout_mask = (holdout_attribute[:, None] == holdout_classes).any(axis=1)

        self.train_indices = np.where(np.logical_not(holdout_mask))[0]
        self.test_indices = np.where(holdout_mask)[0]

        if balance:
            train_targets = targets[self.train_indices]
            self.train_indices = self.balance_indices(self.train_indices, train_targets)

    def validate(
            self,
            model_config: ModelConfig,
            training_goal: TrainingGoal,
            dataset: CustomTensorDataset,
            results_dir: Path,
            log_dir: Path,
    ) -> None:
        train_dataset = Subset(dataset, self.train_indices)
        test_dataset = Subset(dataset, self.test_indices)

        if self.repeats is not None:
            for i in range(1, self.repeats + 1):
                suffix = f"repeat={i}"
                self._do_validation(model_config=model_config, training_goal=training_goal,
                                    train_dataset=train_dataset, test_dataset=test_dataset,
                                    results_dir=results_dir / suffix, log_dir=log_dir / suffix)
        else:
            self._do_validation(model_config=model_config, training_goal=training_goal, train_dataset=train_dataset,
                                test_dataset=test_dataset, results_dir=results_dir, log_dir=log_dir)

    def _get_param_dict(self) -> dict:
        return {
            'train': self.train_indices,
            'test': self.test_indices,
        }
