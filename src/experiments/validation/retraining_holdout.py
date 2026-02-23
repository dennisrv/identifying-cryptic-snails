import logging
from abc import ABC
from collections import defaultdict

import numpy as np

from .validation_strategy import ValidationStrategy

logger = logging.getLogger(__name__)


class RetrainingHoldout(ValidationStrategy, ABC):
    def __init__(
            self,
            targets=None,
            holdout_class=None,
            holdout_attribute=None,
            n_holdout_samples=None,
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

        if holdout_attribute is None:
            holdout_attribute = targets.copy()

        self.split_indices = defaultdict(list)
        self.n_holdout_samples = n_holdout_samples

        assert holdout_class in holdout_attribute, f"Class {holdout_class} not found in holdout attribute"
        holdout_mask = (holdout_attribute[:, None] == holdout_class)

        initial_train_indices = np.where(np.logical_not(holdout_mask))[0]
        initial_test_indices = np.where(holdout_mask)[0]

        initial_train_indices = initial_train_indices
        initial_test_indices = initial_test_indices

        for i in range(repeats):
            n_recent = 0
            train_indices = initial_train_indices.copy()
            test_indices = initial_test_indices.copy()
            for n_samples in n_holdout_samples:
                n_to_draw = n_samples - n_recent
                additional_train_indices = np.random.choice(test_indices, size=n_to_draw, replace=False)
                train_indices = np.concatenate((train_indices, additional_train_indices))
                test_indices = np.setdiff1d(test_indices, additional_train_indices)

                self.split_indices[i].append((train_indices, test_indices,))
                n_recent = n_samples
        if balance:
            for repeat, indices in self.split_indices.items():
                balanced_split_indices = []
                for train_indices, test_indices in indices:
                    train_targets = targets[train_indices]
                    balanced_train_indices = self.balance_indices(train_indices, train_targets)
                    balanced_split_indices.append((balanced_train_indices, test_indices,))
                self.split_indices[repeat] = balanced_split_indices

    def _get_param_dict(self) -> dict:
        return {
            f"repeat={repeat}": {
                f"n_samples={n_samples}": {
                    'train': train_indices,
                    'test': test_indices,
                }
            }
            for repeat, indices in self.split_indices.items()
            for n_samples, (train_indices, test_indices) in zip(self.n_holdout_samples, indices)
        }
