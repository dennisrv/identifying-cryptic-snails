from typing import Iterator

import numpy as np

from .retraining_holdout import ValidHoldoutAttribute
from .validation_strategy import ValidationStrategy, ValidBalanceValue, DataSplit
from ...datasets.radomaniola import SnailDataModule


class Holdout(ValidationStrategy):
    def __init__(
            self,
            holdout_attribute: ValidHoldoutAttribute = "target",
            holdout_classes=None,
            folds: int = 1,
            repeats: int = 1,
            balance: ValidBalanceValue = "none",
            random_state=12345,
    ):
        """
        Splits the dataset into train / val / test based on classes, so that all members of a holdout
        class are in the (static) test set.

        The held-out classes form a fixed test set; the remaining *known* data is partitioned into
        ``folds`` folds (k-fold cross-validation, stratified by ``holdout_attribute``). Each fold is
        the validation set once while the other folds are the train set, so every known sample is used
        for validation exactly once and the implied validation fraction is ``1 / folds``. ``folds``
        therefore acts as ``k``. With ``folds < 2`` k-fold is undefined, so a single split with no
        validation set is produced (the Trainer then keeps its last-epoch model). The whole k-fold is
        re-run ``repeats`` times with a different fold shuffle each time (the test set stays fixed by
        construction, so repeats vary the train/val partition), yielding ``repeats * folds`` splits.

        :param holdout_classes: classes to exclude from training (the test set)
        :param holdout_attribute: attribute determining the holdout ("target" or "site")
        :param folds: number of train/val cross-validation folds over the known data (the k in k-fold)
        :param repeats: number of times to repeat the k-fold with a different shuffle
        """
        super().__init__(balance, repeats, random_state)
        self.holdout_attribute = holdout_attribute
        self.holdout_classes = holdout_classes
        self.folds = folds

    def split(self, data_module: SnailDataModule) -> Iterator[DataSplit]:
        holdout_attribute = data_module.targets if self.holdout_attribute == "target" else data_module.collection_sites

        holdout_mask = np.isin(holdout_attribute, self.holdout_classes)
        known_indices = np.where(np.logical_not(holdout_mask))[0]
        test_indices = np.where(holdout_mask)[0]

        for repeat in range(self.repeats):
            for fold_idx, (train_indices, val_indices) in enumerate(self._train_val_folds(
                    known_indices, data_module.targets[known_indices], self.folds,
                    random_state=self._repeat_seed(repeat))):
                # Balancing happens after the fold split and only ever touches train/test (never the
                # validation fold), so no oversampled sample can leak into the set that drives selection.
                train_indices, balanced_test_indices = self._balance(data_module, train_indices, test_indices)
                # The held-out classes double as the unlabeled pool for transductive SSL runs (the raw,
                # pre-balance indices so the pool is not oversampled). Runs that don't consume it train on
                # the labeled folds only, so the labeled split stays identical (see DataSplit.unlabeled_indices).
                # ``.copy()`` so each split owns its array: ``test_indices`` is loop-invariant and (under
                # balance="train") aliases ``balanced_test_indices``, so sharing it would couple every fold's
                # test set and pool to one buffer -- matches RetrainingHoldout, which already copies.
                yield DataSplit(name=f"fold={self._repeat_tag(repeat)}{fold_idx}", train_indices=train_indices,
                                val_indices=val_indices, test_indices=balanced_test_indices,
                                unlabeled_indices=test_indices.copy())
