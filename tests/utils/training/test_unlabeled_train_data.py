"""Tests for the transductive-SSL extension: a run may train on a split's held-out
``unlabeled_indices`` with the ``-(x + 1)`` unknown encoding, while the labeled split (train/test/val
and the kNN probe) stays identical to the labeled-only counterpart.

Covered:
  * ``Trainer._unlabeled_train_view`` clones only the targets, negates labeled entries, is idempotent,
    and shares the (large) feature tensors / leaves the original dataset untouched.
  * ``Trainer.setup(include_unlabeled_train_data=...)`` adds the unlabeled pool to the *train* loader
    (negated) only when asked, while the test loader keeps the true labels.
  * The Holdout / retraining strategies populate ``unlabeled_indices`` (and CrossValidation does not).
"""
import numpy as np
import torch
import torch.nn as nn

from src.datasets.custom_tensor_dataset import CustomTensorDataset
from src.models import ModelSpec
from src.training.optimizer_config import OptimizerConfig
from src.training.styles.training_base import TrainingBase
from src.training.trainer import Trainer
from src.training.validation.crossvalidation import CrossValidation
from src.training.validation.holdout import Holdout
from src.training.validation.retraining_holdout import RetrainingHoldout
from src.training.validation.validation_strategy import DataSplit


class TinySpec(ModelSpec):
    def __init__(self, n_outputs=3, weights_path=None):
        super().__init__(n_outputs=n_outputs, weights_path=weights_path)

    @property
    def name(self):
        return "tiny"

    def _build_model(self):
        return nn.Linear(4, self.n_outputs)


class TinyTraining(TrainingBase):
    def __init__(self):
        super().__init__(training_augmentations=None, test_augmentations=None)
        self.loss = nn.CrossEntropyLoss()

    def training_step(self, model, augmented_data, target):
        return self.loss(model(augmented_data), target)


def _trainer():
    return Trainer(
        epochs=1,
        batch_size=2,
        optimizer_config=OptimizerConfig(optimizer_class=torch.optim.SGD, optimizer_kwargs={"lr": 0.01}),
        device="cpu",
    )


def _dataset():
    torch.manual_seed(0)
    features = torch.randn(8, 4)
    targets = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    return CustomTensorDataset(features, targets)


def _loader_targets(dataloader):
    return torch.cat([target for _, target in dataloader]).tolist()


# --- _unlabeled_train_view ------------------------------------------------------------------------

def test_unlabeled_view_negates_only_labeled_and_leaves_original_untouched():
    dataset = _dataset()
    original_targets = dataset.tensors[-1].clone()

    view = Trainer._unlabeled_train_view(dataset, [4, 5])

    # the held-out indices are flipped to the -(x + 1) encoding in the view ...
    assert view.tensors[-1][4].item() == -(original_targets[4].item() + 1)
    assert view.tensors[-1][5].item() == -(original_targets[5].item() + 1)
    # ... everything else in the view is unchanged ...
    untouched = [i for i in range(8) if i not in (4, 5)]
    assert torch.equal(view.tensors[-1][untouched], original_targets[untouched])
    # ... the original dataset's targets are not mutated ...
    assert torch.equal(dataset.tensors[-1], original_targets)
    # ... and the feature tensor is shared (only the 1-D targets are cloned).
    assert view.tensors[0] is dataset.tensors[0]


def test_unlabeled_view_is_idempotent_on_already_unlabeled():
    # an already-negative (unknown-encoded) target must be left as-is, not flipped back to labeled.
    dataset = CustomTensorDataset(torch.randn(3, 4), torch.tensor([0, -2, 2]))
    view = Trainer._unlabeled_train_view(dataset, [0, 1, 2])
    assert view.tensors[-1].tolist() == [-1, -2, -3]


# --- Trainer.setup ---------------------------------------------------------------------------------

def test_setup_adds_unlabeled_pool_to_train_loader_when_flagged():
    dataset = _dataset()
    split = DataSplit(name="s", train_indices=np.array([0, 1, 2, 3]),
                      test_indices=np.array([6, 7]), unlabeled_indices=np.array([4, 5]))

    _, state = _trainer().setup(TinySpec(), TinyTraining(), dataset, split,
                                include_unlabeled_train_data=True)

    train_targets = _loader_targets(state.train_dataloader)
    # labeled train (0,1,2,3 -> 0,1,2,0) plus the unlabeled pool (4,5 -> targets 1,2 negated to -2,-3)
    assert sorted(train_targets) == sorted([0, 1, 2, 0, -2, -3])
    # the test loader keeps the true (positive) labels -- it reads the untouched original dataset
    assert _loader_targets(state.test_dataloader) == [0, 1]
    # TrainState carries the original dataset (so the kNN probe / scoring see true labels)
    assert state.dataset is dataset


def test_setup_ignores_unlabeled_pool_when_not_flagged():
    dataset = _dataset()
    split = DataSplit(name="s", train_indices=np.array([0, 1, 2, 3]),
                      test_indices=np.array([6, 7]), unlabeled_indices=np.array([4, 5]))

    _, state = _trainer().setup(TinySpec(), TinyTraining(), dataset, split,
                                include_unlabeled_train_data=False)

    train_targets = _loader_targets(state.train_dataloader)
    # only the labeled selection is trained on; no negative (unlabeled) targets appear
    assert sorted(train_targets) == [0, 0, 1, 2]
    assert all(t >= 0 for t in train_targets)


def test_setup_flag_is_noop_without_unlabeled_pool():
    dataset = _dataset()
    split = DataSplit(name="s", train_indices=np.array([0, 1, 2, 3]), test_indices=np.array([6, 7]))

    _, state = _trainer().setup(TinySpec(), TinyTraining(), dataset, split,
                                include_unlabeled_train_data=True)

    assert sorted(_loader_targets(state.train_dataloader)) == [0, 0, 1, 2]


# --- strategies populate the pool ------------------------------------------------------------------

class _FakeDataModule:
    def __init__(self, targets, sites=None):
        self.targets = np.asarray(targets)
        self.collection_sites = np.asarray(sites) if sites is not None else self.targets

    def __len__(self):
        return len(self.targets)

    def unlabel_target(self, mask):
        mask = np.asarray(mask)
        self.targets = np.where(mask, -(self.targets + 1), self.targets)


def test_holdout_exposes_heldout_class_as_unlabeled_pool():
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = _FakeDataModule(targets)
    heldout = set(np.where(targets == 9)[0])
    splits = list(Holdout(holdout_attribute="target", holdout_classes=[9],
                          folds=5, balance="train").split(dm))
    for split in splits:
        assert split.has_unlabeled
        # the unlabeled pool is exactly the held-out class, and (raw / pre-balance) carries no repeats
        assert set(split.unlabeled_indices) == heldout
        assert len(split.unlabeled_indices) == len(np.unique(split.unlabeled_indices))


def test_retraining_holdout_unlabeled_pool_is_the_remainder_minus_reserved_val():
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = _FakeDataModule(targets)
    splits = list(RetrainingHoldout(
        holdout_attribute="target", holdout_classes=[9], n_holdout_samples=[1, 2],
        folds=3, n_val_specimens=5, balance="none").split(dm))
    for split in splits:
        # the unlabeled pool is the not-yet-promoted, not-reserved remainder == the test set,
        # disjoint from both the labeled train selection and the (reserved) validation set
        assert set(split.unlabeled_indices) == set(split.test_indices)
        assert set(split.unlabeled_indices).isdisjoint(set(split.train_indices))
        assert set(split.unlabeled_indices).isdisjoint(set(split.val_indices))


def test_crossvalidation_exposes_test_set_as_unlabeled_pool():
    targets = np.repeat(np.arange(5), 5)
    dm = _FakeDataModule(targets)
    for split in CrossValidation(n_splits=5, stratify="target", balance="none").split(dm):
        # the held-out test fold is exposed unlabeled for transductive SSL; the labeled split
        # (train/val) stays disjoint from it
        assert split.has_unlabeled
        assert set(split.unlabeled_indices) == set(split.test_indices)
        assert set(split.unlabeled_indices).isdisjoint(set(split.train_indices))
        assert set(split.unlabeled_indices).isdisjoint(set(split.val_indices))


def test_crossvalidation_unlabeled_pool_is_raw_pre_balance():
    # with test-set balancing, the unlabeled pool must still carry the raw (un-oversampled) indices
    targets = np.concatenate([np.repeat(np.arange(4), 12), np.repeat(4, 6)])
    dm = _FakeDataModule(targets)
    for split in CrossValidation(n_splits=3, stratify="target", balance="all").split(dm):
        assert len(split.unlabeled_indices) == len(np.unique(split.unlabeled_indices))
