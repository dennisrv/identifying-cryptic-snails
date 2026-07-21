"""Tests for avoiding double class-balancing: when a class-balancing sampler is used, training runs
over the original (deduplicated) indices while the sampler reproduces the balanced epoch length."""
import numpy as np
import torch

from src.training.styles.supervised.embedding import EmbeddingTraining
from src.training.validation.validation_strategy import DataSplit


class _FakeDataset:
    def __init__(self, targets):
        self.targets = torch.as_tensor(targets)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return idx, self.targets[idx]


def _make_embedding_training(samples_per_class):
    # skip the heavy __init__ (which needs a real embedding strategy); train_sampler only reads
    # self.samples_per_class and the dataset's targets.
    training = object.__new__(EmbeddingTraining)
    training.samples_per_class = samples_per_class
    return training


def test_sampler_epoch_length_matches_balanced_target():
    targets = [0, 0, 0, 1, 1, 2, 2, 2, 2]  # unbalanced, 3 classes
    dataset = _FakeDataset(targets)
    unbalanced_indices = np.arange(len(targets))
    balanced_size = 60  # what the split would have oversampled to

    sampler = _make_embedding_training(samples_per_class=2).train_sampler(
        dataset, unbalanced_indices, batch_size=6, target_length=balanced_size)

    assert sampler is not None
    # epoch length follows the balanced target, not the (smaller) deduplicated index count
    assert len(sampler) == balanced_size
    drawn = list(iter(sampler))
    assert len(drawn) == balanced_size
    # sampler indexes positions into the deduplicated subset
    assert max(drawn) < len(unbalanced_indices)


def test_sampler_defaults_to_index_count_without_target():
    targets = [0, 0, 1, 1, 2, 2]
    dataset = _FakeDataset(targets)
    indices = np.arange(len(targets))

    sampler = _make_embedding_training(samples_per_class=2).train_sampler(
        dataset, indices, batch_size=6, target_length=None)

    assert len(sampler) == len(indices)


def test_no_sampler_when_samples_per_class_none():
    dataset = _FakeDataset([0, 0, 1, 1])
    sampler = _make_embedding_training(samples_per_class=None).train_sampler(
        dataset, np.arange(4), batch_size=4, target_length=100)
    assert sampler is None


def test_train_dataloader_indices_override():
    split = DataSplit(name="x", train_indices=np.array([0, 0, 1, 1, 2]),  # "balanced" (repeated)
                      test_indices=np.array([3, 4]))
    dataset = _FakeDataset([10, 11, 12, 13, 14])
    override = np.array([0, 1, 2])  # deduplicated

    loader = split.train_dataloader(dataset, indices=override, batch_size=2)
    assert list(loader.dataset.indices) == [0, 1, 2]

    # without an override it falls back to the split's (oversampled) indices
    default_loader = split.train_dataloader(dataset, batch_size=2)
    assert list(default_loader.dataset.indices) == [0, 0, 1, 1, 2]
