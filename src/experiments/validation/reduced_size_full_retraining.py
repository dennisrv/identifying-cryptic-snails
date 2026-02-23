import logging

import numpy as np

from .full_retrain_holdout import FullRetrainHoldout

logger = logging.getLogger(__name__)


class ReducedSizeFullRetrainingHoldout(FullRetrainHoldout):
    def __init__(
            self,
            targets=None,
            holdout_class=None,
            holdout_attribute=None,
            n_holdout_samples=None,
            max_sites_per_class=1,
            max_samples_per_site=5,
            repeats=None,
            balance=False,
            random_state=12345,
    ):
        self.random_state = random_state

        holdout_mask = (holdout_attribute[:, None] == holdout_class)

        holdout_indices = np.where(holdout_mask)[0]

        subset_indices = np.random.permutation(holdout_indices)[:max_samples_per_site]
        for value in np.unique(targets):
            class_indices = np.where(targets == value)[0]
            class_sites = np.unique(holdout_attribute[class_indices])
            class_sites = np.setdiff1d(class_sites, holdout_class, assume_unique=True)

            for selected_site in np.random.permutation(class_sites)[:max_sites_per_class]:
                site_indices = np.where(holdout_attribute == selected_site)[0]
                selected_sample_indices = np.random.permutation(site_indices)[:max_samples_per_site]

                subset_indices = np.append(subset_indices, selected_sample_indices)

        subset_targets = targets[subset_indices]
        subset_holdout_attribute = holdout_attribute[subset_indices]
        logger.info(f"dataset size: {len(subset_holdout_attribute)}")
        # use partitioning logic implemented in RetrainingHoldout
        super().__init__(subset_targets, holdout_class, subset_holdout_attribute, n_holdout_samples, repeats, balance,
                         random_state)

        # indices are now based on position in subset,
        # we need to correct indices so they are based on position in original dataset
        for repeat, indices in self.split_indices.items():
            self.split_indices[repeat] = [(subset_indices[train], subset_indices[test]) for (train, test) in indices]
