import logging
from abc import ABC, abstractmethod
from typing import get_type_hints, Literal, get_args, Iterator

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from torch.utils.data import DataLoader, Subset

from ..util.data import BatchDataLoader
from ...datasets.radomaniola import SnailDataModule

logger = logging.getLogger(__name__)


class CheckedLiteralsMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def validate_literals(self):
        hints = get_type_hints(type(self).__init__)
        for name, hint in hints.items():
            if getattr(hint, "__origin__", None) is Literal:
                value = getattr(self, name)
                allowed = get_args(hint)
                if value not in allowed:
                    raise ValueError(f"{name} '{value}' must be one of {allowed}")


class DataSplit:
    def __init__(self, name, train_indices, test_indices, val_indices=None, unlabeled_indices=None):
        self.name = name
        self.train_indices = train_indices
        self.test_indices = test_indices
        # ``val_indices`` is optional: strategies that only produce a train/test
        # split (Holdout, retraining, ...) leave it None and the Trainer falls
        # back to its legacy single-eval-per-epoch behaviour. When present, the
        # Trainer validates on it every epoch (for model selection) and keeps the
        # test set strictly for a single final evaluation of the selected model.
        self.val_indices = val_indices
        # ``unlabeled_indices`` is the (deterministic) pool of held-out samples a run *may* train on
        # *unlabeled* -- the transductive SSL setup. It is kept separate from ``train_indices`` so the
        # labeled split (and thus the kNN probe / test / val evals, which read ``train_indices``) is
        # bit-identical whether or not a run consumes the unlabeled pool: only runs flagged
        # ``include_unlabeled_train_data`` add these samples to the *train dataloader* (with the
        # ``-(x + 1)`` unknown encoding), so the same splits drive a paired supervised-vs-SSL comparison.
        # ``None`` for strategies with no held-out pool (e.g. CrossValidation).
        self.unlabeled_indices = unlabeled_indices

    @property
    def has_unlabeled(self) -> bool:
        return self.unlabeled_indices is not None and len(self.unlabeled_indices) > 0

    @property
    def has_validation(self) -> bool:
        return self.val_indices is not None

    @property
    def eval_indices(self) -> np.ndarray:
        """The held-out set used for per-epoch monitoring (embedding plots, etc.):
        the validation set when one exists, otherwise the test set."""
        return self.val_indices if self.has_validation else self.test_indices

    def train_dataloader(self, dataset, indices=None, **kwargs) -> DataLoader:
        # ``indices`` lets the Trainer override the train subset (e.g. the deduplicated indices used
        # together with a class-balancing sampler, to avoid double-balancing); defaults to the split's
        # (possibly oversampled) train indices.
        if indices is None:
            indices = self.train_indices
        return BatchDataLoader(Subset(dataset, indices), **kwargs)

    def val_dataloader(self, dataset, **kwargs) -> DataLoader:
        return BatchDataLoader(Subset(dataset, self.val_indices), **kwargs)

    def test_dataloader(self, dataset, **kwargs) -> DataLoader:
        return BatchDataLoader(Subset(dataset, self.test_indices), **kwargs)

    def to_dict(self) -> dict[str, dict[str, np.ndarray]]:
        indices = {
            'train': self.train_indices,
            'test': self.test_indices,
        }
        if self.has_validation:
            indices['val'] = self.val_indices
        if self.has_unlabeled:
            indices['unlabeled'] = self.unlabeled_indices
        return {self.name: indices}

    @classmethod
    def from_dict(cls, data: dict[str, dict[str, list]]) -> "DataSplit":
        """Inverse of :meth:`to_dict`: rebuild a split from one ``{name: {train, test, [val]}}``
        entry (e.g. an element of the saved ``split_info.json`` list). Indices are restored as
        numpy arrays; ``val`` is optional."""
        (name, indices), = data.items()
        val = indices.get('val')
        unlabeled = indices.get('unlabeled')
        return cls(
            name=name,
            train_indices=np.asarray(indices['train']),
            test_indices=np.asarray(indices['test']),
            val_indices=np.asarray(val) if val is not None else None,
            unlabeled_indices=np.asarray(unlabeled) if unlabeled is not None else None,
        )


ValidBalanceValue = Literal["train", "test", "all", "none"]
ValidStratifyValue = Literal["target", "site", "none"]


class ValidationStrategy(CheckedLiteralsMixin, ABC):

    def __init__(self, balance: ValidBalanceValue = "none", repeats: int = 1, random_state=12345):
        super().__init__()
        self.balance = balance
        # ``repeats`` is the number of times the whole cross-validation is re-run with a *different*
        # fold shuffle, orthogonal to the number of folds ``k`` (``n_splits`` / ``folds`` on the
        # subclasses). So ``repeats=10`` with ``folds=5`` yields 5-fold CV repeated 10 times = 50 splits,
        # each with a different train/val(/test) partition. This buys more (correlated) performance
        # samples for tighter error bars without needing a larger ``k`` -- useful when the smallest class
        # has too few specimens to support more folds. ``repeats=1`` reproduces the single-CV behaviour
        # exactly (repeat 0 keeps the base ``random_state``; see ``_repeat_seed``).
        self.repeats = repeats
        self.random_state = random_state

    def _repeat_seed(self, repeat: int) -> int:
        """Per-repeat RNG seed for the fold shuffle. Repeat 0 keeps the base ``random_state``, so a
        single-repeat run is bit-identical to the pre-``repeats`` behaviour; later repeats offset it so
        each repeat reshuffles into a different fold partition."""
        return self.random_state + repeat

    def _repeat_tag(self, repeat: int) -> str:
        """Split-name fragment identifying the repeat. Empty for single-repeat runs so existing split
        names -- and the ``collect_results`` path parsing that reads them -- are unchanged when
        ``repeats == 1``; ``rN_`` otherwise, keeping every repeat's split names (and thus result
        directories) distinct."""
        return "" if self.repeats < 2 else f"r{repeat}_"

    @abstractmethod
    def split(self, dataset: SnailDataModule) -> Iterator[DataSplit]:
        ...

    def _balance(self, datamodule: SnailDataModule, train_indices: np.ndarray, test_indices: np.ndarray) -> tuple[
        np.ndarray, np.ndarray]:
        if self.balance in ["train", "all"]:
            train_targets = datamodule.targets[train_indices]
            train_indices = self.balance_indices(train_indices, train_targets)
        if self.balance in ["test", "all"]:
            test_targets = datamodule.targets[test_indices]
            test_indices = self.balance_indices(test_indices, test_targets)
        return train_indices, test_indices

    def _train_val_folds(self, known_indices: np.ndarray, stratify_values: np.ndarray, n_splits: int,
                         random_state=None):
        """Yield ``(train_indices, val_indices)`` for each of ``n_splits`` k-folds over ``known_indices``.

        The known data is partitioned into ``n_splits`` stratified folds (by ``stratify_values``, with an
        unstratified ``KFold`` fallback when a stratum has fewer than ``n_splits`` members); each fold is
        the validation set once, so within one repeat each known sample is validated exactly once.
        ``random_state`` overrides the shuffle seed (defaults to ``self.random_state``); callers pass a
        per-repeat seed (see ``_repeat_seed``) so each repeat partitions into a *different* set of folds.
        ``n_splits < 2`` makes k-fold undefined, so a single ``(known_indices, None)`` split (all train,
        no validation) is produced and the Trainer keeps its last-epoch model. Must be called **before**
        balancing so no oversampled sample reaches the validation fold."""
        if random_state is None:
            random_state = self.random_state
        if n_splits < 2:
            yield known_indices, None
            return
        try:
            folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                         .split(known_indices, stratify_values))
        except ValueError:
            logger.warning(
                "could not stratify train/val folds (a stratum has fewer than %d members); "
                "falling back to an unstratified KFold.", n_splits)
            folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                         .split(known_indices))
        for train_positions, val_positions in folds:
            yield known_indices[train_positions], known_indices[val_positions]

    @staticmethod
    def _combine_validation(known_val_indices, novel_val_indices):
        """Combine a known-class k-fold validation fold (from ``_train_val_folds``) with reserved
        held-out (novel) validation samples. ``known_val_indices`` is ``None`` when k-fold is disabled
        (``repeats < 2``), in which case the validation set is the novel reservation only."""
        if known_val_indices is None:
            return novel_val_indices
        return np.concatenate((known_val_indices, novel_val_indices))

    @staticmethod
    def balance_indices(indices: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """
        Create approximately balanced dataset by repeating all indices of underrepresented
        classes until all classes have approximately the same number of samples
        """
        unique_targets, sample_counts = np.unique(targets, return_counts=True)
        max_count = max(sample_counts)

        # for each class $i$ with sample_count $n_i$
        # select multiplier $k_i$, so that k_i*n_i <= max < (k_i+1) * n_i
        # in this way, every class has approximately the same number of elements
        # in the final dataset, and every element in the class is repeated the
        # same number of times as every other element in the same class
        class_multipliers = np.rint(max_count / sample_counts)
        index_list = []

        for target_class, multiplier in zip(unique_targets, class_multipliers):
            class_indices = indices[np.argwhere(targets == target_class)]

            index_list.append(np.repeat(class_indices, multiplier))

        balanced_indices = np.concatenate(index_list)
        return balanced_indices
