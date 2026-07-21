import logging
from typing import Literal, Iterator

import numpy as np

from .validation_strategy import ValidationStrategy, DataSplit, ValidBalanceValue
from ...datasets.radomaniola import SnailDataModule

logger = logging.getLogger(__name__)

ValidHoldoutAttribute = Literal["target", "site"]


class RetrainingHoldout(ValidationStrategy):
    def __init__(
            self,
            holdout_attribute: ValidHoldoutAttribute = "target",
            holdout_classes: list[int] = None,
            n_holdout_samples: list[int] = None,
            folds: int = None,
            repeats: int = 1,
            n_val_specimens: int = 5,
            balance: ValidBalanceValue = "none",
            random_state=12345,
    ):
        """
        Splits the dataset into train / val / test based on classes, so that all members of a holdout
        class are in the (shrinking) test set.

        The held-out class starts wholly in test; ``n_holdout_samples`` of it are progressively moved
        into train and the model retrained at each step. Validation has two parts: (1) the *known* data
        is partitioned into ``folds`` k-folds (stratified by ``holdout_attribute``), each fold being a
        fold's known validation set; (2) ``n_val_specimens`` of the held-out class are reserved for
        validation as well, so model selection can actually track held-out-class performance. The
        validation set is fixed across all ``n_holdout_samples`` steps of a fold, and its reserved
        held-out samples are disjoint from the samples that get added to train. The whole k-fold is
        re-run ``repeats`` times with a different fold shuffle each time, yielding
        ``repeats * folds * len(n_holdout_samples)`` splits per holdout class.

        :param holdout_classes: classes whose samples form the (initial) test set
        :param holdout_attribute: attribute determining the holdout ("target" or "site")
        :param folds: number of train/val cross-validation folds over the known data (the k in k-fold)
        :param repeats: number of times to repeat the k-fold with a different shuffle
        :param n_val_specimens: number of held-out-class samples reserved (per fold) for validation,
            disjoint from the samples added to train
        """
        super().__init__(balance, repeats, random_state)
        self.holdout_attribute = holdout_attribute
        self.holdout_classes = holdout_classes
        self.n_holdout_samples = n_holdout_samples
        self.folds = folds
        self.n_val_specimens = n_val_specimens
        self.validate_literals()

    def split(self, data_module: SnailDataModule) -> Iterator[DataSplit]:
        holdout_attribute = data_module.targets if self.holdout_attribute == "target" else data_module.collection_sites
        for holdout_class in self.holdout_classes:
            holdout_mask = (holdout_attribute[:, None] == holdout_class)

            initial_train_indices = np.where(np.logical_not(holdout_mask))[0]
            initial_test_indices = np.where(holdout_mask)[0]

            # the held-out test pool doubles as the pool to reserve novel validation samples from
            yield from self._sample(data_module, initial_train_indices, initial_test_indices, holdout_class,
                                    novel_val_candidates=initial_test_indices)

    def _sample(self, data_module, initial_train_indices, addable_test_indices, holdout_class,
                novel_val_candidates) -> Iterator[DataSplit]:
        # Each fold is a k-fold over the known data (a different, disjoint known-validation fold) plus a
        # reserved set of held-out (novel) samples for validation. Both are fixed across the
        # n_holdout_samples steps of the fold and reserved before any samples are added to train / before
        # balancing, so nothing that drives selection leaks into train. The whole k-fold is repeated
        # ``repeats`` times with a different shuffle (per-repeat seed) for tighter error bars.
        if len(novel_val_candidates) < self.n_val_specimens:
            raise ValueError(
                f"holdout class {holdout_class}: only {len(novel_val_candidates)} held-out samples "
                f"available to reserve for validation, need n_val_specimens={self.n_val_specimens}.")
        for repeat in range(self.repeats):
            folds = self._train_val_folds(initial_train_indices, data_module.targets[initial_train_indices],
                                          self.folds, random_state=self._repeat_seed(repeat))
            for fold, (train_base_indices, known_val_indices) in enumerate(folds):
                novel_val_indices = np.random.choice(novel_val_candidates, size=self.n_val_specimens,
                                                     replace=False)
                val_indices = self._combine_validation(known_val_indices, novel_val_indices)
                # held-out samples reserved for validation are never available to add to train
                addable_indices = np.setdiff1d(addable_test_indices, novel_val_indices)

                n_recent = 0
                train_indices = train_base_indices.copy()
                test_indices = addable_indices.copy()
                fold_tag = f"{self._repeat_tag(repeat)}{fold}"
                for n_samples in self.n_holdout_samples:
                    n_to_draw = n_samples - n_recent
                    additional_train_indices = np.random.choice(test_indices, size=n_to_draw, replace=False)
                    train_indices = np.concatenate((train_indices, additional_train_indices))
                    test_indices = np.setdiff1d(test_indices, additional_train_indices)

                    balanced_train_indices, balanced_test_indices = self._balance(
                        data_module, train_indices, test_indices)
                    # The not-yet-promoted held-out remainder (``test_indices``: excludes both the samples
                    # added to the labeled train set and the reserved novel-validation samples) is the
                    # unlabeled pool for transductive SSL runs -- the raw, pre-balance indices. Runs that
                    # don't consume it train on the labeled selection only, so the labeled split is identical
                    # across the supervised / SSL-labeled-only / SSL-+unlabeled run families.
                    yield DataSplit(
                        name=f"holdout_class,fold,n_samples={holdout_class},{fold_tag},{n_samples}",
                        train_indices=balanced_train_indices,
                        val_indices=val_indices,
                        test_indices=balanced_test_indices,
                        unlabeled_indices=test_indices.copy())
                    n_recent = n_samples
