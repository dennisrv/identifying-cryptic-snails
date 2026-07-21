import logging
from typing import Iterator

import numpy as np

from .retraining_holdout import ValidHoldoutAttribute, RetrainingHoldout
from .validation_strategy import ValidBalanceValue, DataSplit
from ...datasets.radomaniola import SnailDataModule

logger = logging.getLogger(__name__)


class ReducedSizeFullRetrainingHoldout(RetrainingHoldout):
    def __init__(
            self,
            holdout_attribute: ValidHoldoutAttribute = "site",
            holdout_classes: list[int] = None,
            n_holdout_samples: list[int] = None,
            max_sites_per_class=1,
            max_samples_per_site=5,
            folds: int = 0,
            repeats: int = 1,
            n_val_specimens: int = 5,
            balance: ValidBalanceValue = "none",
            random_state=12345,
    ):
        super().__init__(holdout_attribute, holdout_classes, n_holdout_samples, folds, repeats,
                         n_val_specimens, balance, random_state)
        self.max_sites_per_class = max_sites_per_class
        self.max_samples_per_site = max_samples_per_site
        self.validate_literals()

    def split(self, data_module: SnailDataModule) -> Iterator[DataSplit]:
        holdout_attribute = data_module.targets if self.holdout_attribute == "target" else data_module.collection_sites
        for holdout_class in self.holdout_classes:
            holdout_mask = (holdout_attribute[:, None] == holdout_class)

            holdout_indices = np.where(holdout_mask)[0]

            subset_indices = np.random.permutation(holdout_indices)[:self.max_samples_per_site]
            for value in np.unique(data_module.targets):
                class_indices = np.where(data_module.targets == value)[0]
                class_sites = np.unique(holdout_attribute[class_indices])
                class_sites = np.setdiff1d(class_sites, holdout_class, assume_unique=True)

                for selected_site in np.random.permutation(class_sites)[:self.max_sites_per_class]:
                    site_indices = np.where(holdout_attribute == selected_site)[0]
                    selected_sample_indices = np.random.permutation(site_indices)[:self.max_samples_per_site]

                    subset_indices = np.append(subset_indices, selected_sample_indices)

            full_train_indices = np.where(np.logical_not(holdout_mask))[0]
            full_test_indices = np.where(holdout_mask)[0]
            subset_train_indices = np.intersect1d(full_train_indices, subset_indices)
            subset_test_indices = np.intersect1d(full_test_indices, subset_indices)
            # The reduced experiment only restricts *training* data; reserve the novel validation samples
            # from the full held-out site (outside the reduced subset), so the tiny addable subset is not
            # consumed by the validation reservation.
            novel_val_candidates = np.setdiff1d(full_test_indices, subset_test_indices)
            yield from self._sample(data_module, subset_train_indices, subset_test_indices, holdout_class,
                                    novel_val_candidates=novel_val_candidates)
