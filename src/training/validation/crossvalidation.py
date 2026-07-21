from typing import Iterator

import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold

from .validation_strategy import ValidationStrategy, DataSplit, ValidStratifyValue, ValidBalanceValue
from ...datasets.radomaniola import SnailDataModule


class CrossValidation(ValidationStrategy):
    def __init__(
            self, n_splits: int, stratify: ValidStratifyValue = "none",
            balance: ValidBalanceValue = "none", repeats: int = 1, random_state=12345
    ):
        super().__init__(balance, repeats, random_state)
        self.stratify = stratify
        self.n_splits = n_splits
        self.validate_literals()

    def split(self, data_module: SnailDataModule) -> Iterator[DataSplit]:
        value_indices = np.arange(len(data_module))
        stratify_target = (data_module.targets if self.stratify == "target"
                           else data_module.collection_sites if self.stratify == "site" else None)

        # Repeat the whole k-fold CV ``repeats`` times with a different fold shuffle each time (a
        # per-repeat seed), so every repeat produces a different train/val/test partitioning. ``repeats``
        # is orthogonal to ``n_splits`` (the k): repeats=10, n_splits=5 -> 50 splits.
        for repeat in range(self.repeats):
            seed = self._repeat_seed(repeat)
            if self.stratify == "none":
                splitter = KFold(n_splits=self.n_splits, shuffle=True, random_state=seed)
                split_indices = splitter.split(value_indices)
            else:
                splitter = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=seed)
                split_indices = splitter.split(value_indices, stratify_target)

            # Each fold serves as the test set exactly once; the *next* fold (cyclically)
            # is the validation set, and the remaining folds are the training set. So for
            # n_splits=5 every split is 3 folds train / 1 fold val / 1 fold test, with all
            # three sets disjoint. We materialise the per-fold index arrays first so we can
            # assemble train from "all folds except test and val".
            folds = [test_fold_indices for _, test_fold_indices in split_indices]
            n_folds = len(folds)
            for idx in range(n_folds):
                test_indices = folds[idx]
                val_indices = folds[(idx + 1) % n_folds]
                train_indices = np.concatenate(
                    [folds[j] for j in range(n_folds) if j not in (idx, (idx + 1) % n_folds)]
                )
                # Transductive SSL pool: the raw (pre-balance) test indices, exposed so a run flagged
                # ``include_unlabeled_train_data`` can train on the test *inputs* unlabeled (the ``-(x+1)``
                # encoding -- labels never used), while the labeled split stays bit-identical to the
                # labeled-only run. Captured before balancing so no oversampled/duplicated sample seeds
                # the pool (see DataSplit.unlabeled_indices).
                unlabeled_indices = test_indices.copy()
                # Split *before* balancing. ``balance`` ("train"/"test"/"all"/"none") still controls
                # whether train and/or test get oversampled; the validation set is intentionally never
                # balanced, so no oversampled sample can leak into the set that drives model selection.
                train_indices, test_indices = self._balance(data_module, train_indices, test_indices)
                # ``_repeat_tag`` keeps the name (and result dir) ``split=<idx>`` when repeats=1 and
                # disambiguates per repeat (``split=rN_<idx>``) otherwise.
                yield DataSplit(name=f"split={self._repeat_tag(repeat)}{idx}", train_indices=train_indices,
                                val_indices=val_indices, test_indices=test_indices,
                                unlabeled_indices=unlabeled_indices)
