"""Tests for the train/val/test restructure: 3-way CrossValidation splits (balance train/test
only, never val) and the Trainer's validation-based model selection (final model = best-val, not
last-epoch, with a single final test pass)."""
import copy

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.datasets.custom_tensor_dataset import CustomTensorDataset
from src.models import ModelSpec
from src.training.callbacks.callback import Callback
from src.training.optimizer_config import OptimizerConfig
from src.training.styles.training_base import TrainingBase
from src.training.trainer import Trainer
from src.training.validation.crossvalidation import CrossValidation
from src.training.validation.holdout import Holdout
from src.training.validation.reduced_size_full_retraining import ReducedSizeFullRetrainingHoldout
from src.training.validation.retraining_holdout import RetrainingHoldout
from src.training.validation.validation_strategy import DataSplit


# --- CrossValidation 3/1/1 -----------------------------------------------------------------------

class FakeDataModule:
    """Minimal stand-in exposing what the validation strategies touch."""

    def __init__(self, targets, sites=None):
        self.targets = np.asarray(targets)
        self.collection_sites = np.asarray(sites) if sites is not None else self.targets

    def __len__(self):
        return len(self.targets)

    def unlabel_target(self, mask):
        # mirror SnailDataModule's reversible unknown-encoding (-(x + 1))
        mask = np.asarray(mask)
        self.targets = np.where(mask, -(self.targets + 1), self.targets)


def test_crossval_yields_three_way_disjoint_splits():
    # 5 classes x 5 samples, stratified 5-fold -> each fold one per class.
    targets = np.repeat(np.arange(5), 5)
    dm = FakeDataModule(targets)
    splits = list(CrossValidation(n_splits=5, stratify="target", balance="none").split(dm))

    assert len(splits) == 5
    all_indices = set(range(len(targets)))
    for split in splits:
        assert split.has_validation
        train, val, test = set(split.train_indices), set(split.val_indices), set(split.test_indices)
        # every sample assigned, the three sets pairwise disjoint, 3/1/1 fold ratio
        assert train | val | test == all_indices
        assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
        assert len(test) == 5 and len(val) == 5 and len(train) == 15


def test_crossval_test_set_rotates_through_all_folds():
    targets = np.repeat(np.arange(5), 5)
    dm = FakeDataModule(targets)
    splits = list(CrossValidation(n_splits=5, stratify="target", balance="none").split(dm))

    # the union of every split's test fold is the whole dataset, each sample tested exactly once
    test_union = np.sort(np.concatenate([s.test_indices for s in splits]))
    assert np.array_equal(test_union, np.arange(len(targets)))
    # val of split i is exactly the test fold of split i+1 (cyclic)
    for i, split in enumerate(splits):
        assert set(split.val_indices) == set(splits[(i + 1) % len(splits)].test_indices)


def test_crossval_balances_train_only_never_validation():
    # class 2 is the minority; balance="train" must oversample it in train but leave val/test raw.
    targets = np.array([0] * 10 + [1] * 10 + [2] * 5)
    dm = FakeDataModule(targets)
    splits = list(CrossValidation(n_splits=5, stratify="target", balance="train").split(dm))

    for split in splits:
        # validation indices are never repeated (untouched by balancing)
        assert len(split.val_indices) == len(np.unique(split.val_indices))
        # train was oversampled: minority indices repeat, so it has more rows than unique indices
        assert len(split.train_indices) > len(np.unique(split.train_indices))


# --- repeats: re-run the whole k-fold CV with a different shuffle --------------------------------

def test_crossval_repeats_yield_repeats_times_folds_splits():
    targets = np.repeat(np.arange(5), 5)
    dm = FakeDataModule(targets)
    splits = list(CrossValidation(n_splits=5, stratify="target", balance="none", repeats=3).split(dm))
    # repeats * folds total splits, every one a 3/1/1 partition of the whole dataset
    assert len(splits) == 3 * 5
    # split names are unique (so result directories don't collide) and tagged per repeat
    names = [s.name for s in splits]
    assert len(set(names)) == len(names)
    assert sum(name.startswith("split=r0_") for name in names) == 5


def test_crossval_repeats_produce_different_partitions():
    targets = np.repeat(np.arange(5), 5)
    dm = FakeDataModule(targets)
    splits = list(CrossValidation(n_splits=5, stratify="target", balance="none", repeats=2).split(dm))
    # the first fold of repeat 0 vs repeat 1 must differ (different shuffle seed)
    repeat0_test = [s.test_indices for s in splits[:5]]
    repeat1_test = [s.test_indices for s in splits[5:]]
    assert not np.array_equal(np.sort(repeat0_test[0]), np.sort(repeat1_test[0]))


def test_crossval_single_repeat_is_unchanged():
    # repeats=1 must reproduce the no-repeats behaviour bit-for-bit (names and indices)
    targets = np.repeat(np.arange(5), 5)
    one = list(CrossValidation(n_splits=5, stratify="target", balance="none").split(FakeDataModule(targets)))
    explicit = list(CrossValidation(n_splits=5, stratify="target", balance="none", repeats=1)
                    .split(FakeDataModule(targets)))
    assert [s.name for s in one] == [s.name for s in explicit] == [f"split={i}" for i in range(5)]
    for a, b in zip(one, explicit):
        assert np.array_equal(a.test_indices, b.test_indices)
        assert np.array_equal(a.val_indices, b.val_indices)


def test_holdout_repeats_keep_test_static_but_vary_train_val():
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = FakeDataModule(targets)
    static_test = set(np.where(targets == 9)[0])
    splits = list(Holdout(holdout_attribute="target", holdout_classes=[9],
                          folds=5, repeats=3, balance="none").split(dm))
    assert len(splits) == 3 * 5
    assert len(set(s.name for s in splits)) == len(splits)  # unique names
    for split in splits:
        assert set(split.test_indices) == static_test  # test is fixed by the holdout
    # the validation fold for fold 0 differs between repeat 0 and repeat 1
    assert not np.array_equal(np.sort(splits[0].val_indices), np.sort(splits[5].val_indices))


def test_retraining_holdout_repeats_multiply_split_count():
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = FakeDataModule(targets)
    splits = list(RetrainingHoldout(
        holdout_attribute="target", holdout_classes=[9], n_holdout_samples=[1, 2],
        folds=3, repeats=2, n_val_specimens=5, balance="none").split(dm))
    # repeats x folds x n_holdout_samples steps, all with distinct names
    assert len(splits) == 2 * 3 * 2
    assert len(set(s.name for s in splits)) == len(splits)


# --- Holdout: fixed test, k-fold train/val --------------------------------------------------------

def test_holdout_kfolds_known_data_against_static_test():
    # 4 known classes x 10 + holdout class 9 x 10 (the static test set)
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = FakeDataModule(targets)
    known = set(np.where(targets != 9)[0])
    static_test = set(np.where(targets == 9)[0])
    splits = list(Holdout(holdout_attribute="target", holdout_classes=[9],
                          folds=5, balance="none").split(dm))

    assert len(splits) == 5  # folds == k
    for split in splits:
        assert split.has_validation
        train, val, test = set(split.train_indices), set(split.val_indices), set(split.test_indices)
        # the held-out class is the test set, identical (static) across every fold
        assert test == static_test
        # train + val partition exactly the known data; all three sets disjoint
        assert train | val == known
        assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
        # implied val fraction 1/folds = 0.2 -> 8 of 40 known, stratified 2 per known class
        assert len(split.val_indices) == 8
        _, counts = np.unique(targets[split.val_indices], return_counts=True)
        assert list(counts) == [2, 2, 2, 2]


def test_holdout_every_known_sample_validated_exactly_once():
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = FakeDataModule(targets)
    splits = list(Holdout(holdout_attribute="target", holdout_classes=[9],
                          folds=5, balance="none").split(dm))
    all_val = np.concatenate([s.val_indices for s in splits])
    # disjoint val folds whose union is exactly the known data (each known sample is val once)
    assert len(all_val) == len(np.unique(all_val))
    assert set(all_val) == set(np.where(targets != 9)[0])


def test_holdout_single_fold_has_no_validation():
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = FakeDataModule(targets)
    (split,) = list(Holdout(holdout_attribute="target", holdout_classes=[9],
                            folds=1, balance="none").split(dm))
    assert not split.has_validation
    assert split.val_indices is None
    # with no validation fold, all known data is train
    assert set(split.train_indices) == set(np.where(targets != 9)[0])


def test_holdout_balances_train_only_not_validation():
    # minority class 2 in known data; balance='train' must not touch the validation fold
    targets = np.concatenate([np.repeat(0, 20), np.repeat(1, 20), np.repeat(2, 10), np.repeat(9, 10)])
    dm = FakeDataModule(targets)
    splits = list(Holdout(holdout_attribute="target", holdout_classes=[9],
                          folds=5, balance="train").split(dm))
    for split in splits:
        assert len(split.val_indices) == len(np.unique(split.val_indices))
        assert len(split.train_indices) > len(np.unique(split.train_indices))


# --- RetrainingHoldout train/val/test -------------------------------------------------------------

def _group_retrain_splits_by_fold(splits):
    by_fold = {}
    for split in splits:
        fold = split.name.split("=")[1].split(",")[1]  # holdout_class,fold,n_samples
        by_fold.setdefault(fold, []).append(split)
    return by_fold


def test_retraining_holdout_reserves_novel_samples_for_validation():
    # known classes 0-3 (x10 each) + held-out class 9 (x10, the retraining pool/test)
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = FakeDataModule(targets)
    known = set(np.where(targets != 9)[0])
    novel = set(np.where(targets == 9)[0])
    n_val_specimens = 5
    splits = list(RetrainingHoldout(
        holdout_attribute="target", holdout_classes=[9], n_holdout_samples=[1, 2],
        folds=3, n_val_specimens=n_val_specimens, balance="none").split(dm))

    assert len(splits) == 3 * 2  # folds x n_holdout_samples steps
    by_fold = _group_retrain_splits_by_fold(splits)
    assert len(by_fold) == 3

    for fold_splits in by_fold.values():
        val_sets = [tuple(np.sort(s.val_indices)) for s in fold_splits]
        assert val_sets[0] == val_sets[1]  # val fixed across the retraining steps within a fold
        for split in fold_splits:
            assert split.has_validation
            val = set(split.val_indices)
            val_novel, val_known = val & novel, val & known
            # validation mixes the known k-fold fold with exactly n_val_specimens reserved novel samples
            assert len(val_novel) == n_val_specimens
            assert len(val_known) > 0
            # reserved novel-val samples never get added to train and are not in the test pool
            assert val_novel.isdisjoint(set(split.train_indices))
            assert val_novel.isdisjoint(set(split.test_indices))
            # the whole validation set is held out from train and test
            assert val.isdisjoint(set(split.train_indices))
            assert val.isdisjoint(set(split.test_indices))
            # test consists of held-out samples that were not reserved for validation
            assert set(split.test_indices) <= (novel - val_novel)


def test_retraining_holdout_known_val_partitions_across_folds():
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 10)])
    dm = FakeDataModule(targets)
    known = set(np.where(targets != 9)[0])
    splits = list(RetrainingHoldout(
        holdout_attribute="target", holdout_classes=[9], n_holdout_samples=[1, 2],
        folds=3, n_val_specimens=5, balance="none").split(dm))

    by_fold = _group_retrain_splits_by_fold(splits)
    # the known part of validation is a k-fold partition: disjoint across folds, covering all known data
    known_val_per_fold = [set(fs[0].val_indices) & known for fs in by_fold.values()]
    all_known_val = np.concatenate([list(v) for v in known_val_per_fold])
    assert len(all_known_val) == len(np.unique(all_known_val))
    assert set(all_known_val) == known


def test_reduced_size_reserves_novel_val_from_outside_the_reduced_subset():
    # 4 known species, each at its own site (10 each); novel species 9 lives only at the held-out site 99
    targets = np.concatenate([np.repeat(np.arange(4), 10), np.repeat(9, 20)])
    sites = np.concatenate([np.repeat([10, 11, 12, 13], 10), np.repeat(99, 20)])
    dm = FakeDataModule(targets, sites=sites)
    novel = set(np.where(sites == 99)[0])
    n_val_specimens = 5
    splits = list(ReducedSizeFullRetrainingHoldout(
        holdout_attribute="site", holdout_classes=[99], n_holdout_samples=[1, 2],
        max_sites_per_class=1, max_samples_per_site=5, folds=3,
        n_val_specimens=n_val_specimens, balance="none").split(dm))

    assert len(splits) == 3 * 2
    for split in splits:
        assert split.has_validation
        val_novel = set(split.val_indices) & novel
        # novel validation is reserved from the held-out site, disjoint from the (reduced) train and test
        assert len(val_novel) == n_val_specimens
        assert val_novel.isdisjoint(set(split.train_indices))
        assert val_novel.isdisjoint(set(split.test_indices))
        assert set(split.test_indices) <= novel
        # the reduced training subset keeps at most max_samples_per_site novel samples addable
        assert len(set(split.test_indices)) <= 5


# --- Trainer validation-based model selection ----------------------------------------------------

class TinySpec(ModelSpec):
    def __init__(self, n_outputs=3, weights_path=None):
        super().__init__(n_outputs=n_outputs, weights_path=weights_path)

    @property
    def name(self):
        return "tiny"

    def _build_model(self):
        return nn.Linear(4, self.n_outputs)


class ScriptedMetrics:
    """Tracker stand-in returning a scripted monitor value once per evaluation pass."""

    def __init__(self, per_epoch_scores):
        self.per_epoch_scores = per_epoch_scores
        self._idx = -1

    def reset(self):
        self._idx += 1

    def update(self, **kwargs):
        pass

    def compute(self):
        return {"score": self.per_epoch_scores[self._idx]}


class ScriptedValTraining(TrainingBase):
    """Trains a real Linear each step but reports a scripted validation 'score' so we can assert
    which epoch's weights get selected."""

    def __init__(self, per_epoch_scores):
        super().__init__(training_augmentations=None, test_augmentations=None)
        self.loss = nn.CrossEntropyLoss()
        self.val_metrics = ScriptedMetrics(per_epoch_scores)

    def training_step(self, model, augmented_data, target):
        return self.loss(model(augmented_data), target)


class RecordingCallback(Callback):
    def __init__(self):
        super().__init__()
        self.events = []
        self.val_snapshots = {}

    def on_train_epoch_end(self, state, model):
        self.events.append(("train", state.current_epoch))

    def on_validation_epoch_end(self, state, model):
        self.events.append(("val", state.current_epoch))
        self.val_snapshots[state.current_epoch] = copy.deepcopy(model.state_dict())

    def on_test_epoch_end(self, state, model):
        self.events.append(("test", state.current_epoch))

    def on_train_end(self, state, model):
        self.events.append("train_end")


@pytest.fixture
def dataset():
    torch.manual_seed(0)
    return CustomTensorDataset(torch.randn(9, 4), torch.randint(0, 3, (9,)))


@pytest.fixture
def val_split():
    return DataSplit(
        name="split=0",
        train_indices=np.arange(5),
        val_indices=np.array([5, 6]),
        test_indices=np.array([7, 8]),
    )


def make_trainer(epochs):
    return Trainer(
        epochs=epochs,
        batch_size=2,
        optimizer_config=OptimizerConfig(optimizer_class=torch.optim.SGD, optimizer_kwargs={"lr": 0.5}),
        device="cpu",
        monitor_metric="score",
        monitor_mode="max",
    )


def test_validation_runs_each_epoch_test_runs_once(dataset, val_split):
    cb = RecordingCallback()
    make_trainer(epochs=3).train_model(
        TinySpec(), ScriptedValTraining([0.1, 0.2, 0.3]), dataset, val_split, callbacks=[cb])

    # validation fires every epoch; test fires exactly once, after the loop
    assert cb.events == [
        ("train", 1), ("val", 1),
        ("train", 2), ("val", 2),
        ("train", 3), ("val", 3),
        ("test", 3),
        "train_end",
    ]


def test_final_model_is_best_validation_not_last_epoch(dataset, val_split):
    cb = RecordingCallback()
    # best validation score is at epoch 2, not the last epoch
    model = make_trainer(epochs=3).train_model(
        TinySpec(), ScriptedValTraining([0.1, 0.9, 0.5]), dataset, val_split, callbacks=[cb])

    best_epoch_weights = cb.val_snapshots[2]
    last_epoch_weights = cb.val_snapshots[3]
    for name, param in model.state_dict().items():
        assert torch.equal(param, best_epoch_weights[name]), name
    # sanity: training actually moved the weights, so best != last
    assert any(
        not torch.equal(best_epoch_weights[name], last_epoch_weights[name])
        for name in best_epoch_weights
    )
