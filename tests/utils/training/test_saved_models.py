"""Tests for the saved-model discovery/reload helpers (src/experiments/saved_models.py)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models import ModelSpec, EmbeddingClassifierSpec
from src.models.temperature import find_temperature_scaler
from src.training.saved_models import SavedModel, list_saved_models
from src.training.training_run import TrainingRun
from src.training.validation import DataSplit


class TinyEmbeddingSpec(ModelSpec):
    def __init__(self, in_features: int = 8, n_outputs: int = None, weights_path=None):
        super().__init__(n_outputs, weights_path)
        self.in_features = in_features

    @property
    def name(self):
        return f"tiny(in={self.in_features})"

    def _build_model(self) -> nn.Module:
        return nn.Linear(self.in_features, self.n_outputs)


def _spec():
    return EmbeddingClassifierSpec(
        embedding_spec=TinyEmbeddingSpec(in_features=8),
        embedding_dim=4, n_outputs=3, temperature_scaling=True)


def _fake_run(tmp_path, splits=("split=0", "split=1"), epochs=(10, 20)):
    """Lay out a run dir the way TrainingRun + SaveModelStateCallback would, with a distinct
    trained model per (split, epoch) so we can tell snapshots apart on reload."""
    run_dir = tmp_path / "run"
    spec = _spec()
    model_dir = run_dir / spec.name
    model_dir.mkdir(parents=True)
    spec.save_to_file(model_dir / ModelSpec.MODEL_CONFIG_FILE)

    saved_states = {}
    split_infos = []
    for s_idx, split in enumerate(splits):
        split_dir = model_dir / split
        split_dir.mkdir()
        for epoch in epochs:
            model = spec.build()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(torch.randn_like(p))
                find_temperature_scaler(model).log_temperature.fill_(0.1 * epoch)
            epoch_str = f"{epoch:0{len(str(max(epochs)))}}"
            path = split_dir / f"epoch{epoch_str}-model.weights.pt"
            torch.save(model.state_dict(), path)
            saved_states[(split, epoch)] = model.state_dict()
        split_infos.append({split: {
            "train": np.arange(s_idx, s_idx + 4).tolist(),
            "test": [10 + s_idx, 11 + s_idx],
            "val": [20 + s_idx],
        }})
    (run_dir / TrainingRun.SPLIT_INFO_FILE).write_text(json.dumps(split_infos))
    return run_dir, saved_states


def _fake_run_split_trees(tmp_path, splits=("split=0", "split=1"), epochs=(10, 20)):
    """Lay out a run the way the reorganized TrainingRun does: the spec + split_info under
    ``run_metadata/<run>/...`` and the weight snapshots in the sibling ``model_snapshots/<run>/...``
    tree. Returns the results-root and the per-(split, epoch) state dicts."""
    results_root = tmp_path / "20260101-000000"
    spec = _spec()
    run_name = "run"

    meta_model_dir = results_root / TrainingRun.METADATA_DIR / run_name / spec.name
    meta_model_dir.mkdir(parents=True)
    spec.save_to_file(meta_model_dir / ModelSpec.MODEL_CONFIG_FILE)

    saved_states = {}
    split_infos = []
    for s_idx, split in enumerate(splits):
        split_dir = results_root / TrainingRun.SNAPSHOTS_DIR / run_name / spec.name / split
        split_dir.mkdir(parents=True)
        for epoch in epochs:
            model = spec.build()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(torch.randn_like(p))
                find_temperature_scaler(model).log_temperature.fill_(0.1 * epoch)
            epoch_str = f"{epoch:0{len(str(max(epochs)))}}"
            path = split_dir / f"epoch{epoch_str}-model.weights.pt"
            torch.save(model.state_dict(), path)
            saved_states[(split, epoch)] = model.state_dict()
        split_infos.append({split: {
            "train": np.arange(s_idx, s_idx + 4).tolist(),
            "test": [10 + s_idx, 11 + s_idx],
            "val": [20 + s_idx],
        }})
    # one shared split_info.json at the run_metadata root (all runs share the same splits)
    (results_root / TrainingRun.METADATA_DIR
     / TrainingRun.SPLIT_INFO_FILE).write_text(json.dumps(split_infos))
    return results_root, saved_states


def test_split_tree_layout_discovers_loads_and_resolves_split(tmp_path):
    results_root, saved_states = _fake_run_split_trees(tmp_path)
    models = list_saved_models(results_root)

    assert len(models) == 1
    sm = models[0]
    # snapshots are discovered across the sibling model_snapshots tree
    assert sm.split_names == ["split=0", "split=1"]
    assert sm.epochs("split=1") == [10, 20]

    # weights reload correctly from the bridged tree
    model, _ = sm.load("split=1", epoch=10)
    expected = saved_states[("split=1", 10)]
    for k, v in model.state_dict().items():
        assert torch.equal(v, expected[k]), k

    # split_info.json is resolved from run_metadata/<run>/
    split = sm.load_split("split=0")
    np.testing.assert_array_equal(split.test_indices, np.array([10, 11]))


def test_list_discovers_model_and_snapshots(tmp_path):
    run_dir, _ = _fake_run(tmp_path)
    models = list_saved_models(run_dir)

    assert len(models) == 1
    sm = models[0]
    assert isinstance(sm, SavedModel)
    assert sm.name == "embedding_classifier(tiny(in=8))"
    assert sm.split_names == ["split=0", "split=1"]
    assert sm.epochs("split=0") == [10, 20]


def test_list_is_recursive_over_an_experiment_root(tmp_path):
    # two runs under one experiment root -> both models found
    _fake_run(tmp_path / "expA")
    _fake_run(tmp_path / "expB")
    models = list_saved_models(tmp_path)
    assert len(models) == 2


def test_load_defaults_to_highest_epoch(tmp_path):
    run_dir, saved_states = _fake_run(tmp_path)
    sm = list_saved_models(run_dir)[0]

    model, spec = sm.load("split=0")  # default epoch = 20 (highest)
    assert isinstance(spec, EmbeddingClassifierSpec)
    assert not model.training  # eval mode
    expected = saved_states[("split=0", 20)]
    for k, v in model.state_dict().items():
        assert torch.equal(v, expected[k]), k
    # temperature rode in via the weights (T = exp(0.1 * 20))
    assert torch.isclose(find_temperature_scaler(model).temperature,
                         torch.tensor(0.1 * 20).exp())


def test_load_specific_epoch_and_split(tmp_path):
    run_dir, saved_states = _fake_run(tmp_path)
    sm = list_saved_models(run_dir)[0]

    model, _ = sm.load("split=1", epoch=10)
    expected = saved_states[("split=1", 10)]
    for k, v in model.state_dict().items():
        assert torch.equal(v, expected[k]), k


def test_load_split_returns_indices(tmp_path):
    run_dir, _ = _fake_run(tmp_path)
    sm = list_saved_models(run_dir)[0]

    split = sm.load_split("split=1")
    assert isinstance(split, DataSplit)
    assert split.name == "split=1"
    assert split.has_validation
    np.testing.assert_array_equal(split.train_indices, np.array([1, 2, 3, 4]))
    np.testing.assert_array_equal(split.test_indices, np.array([11, 12]))
    np.testing.assert_array_equal(split.val_indices, np.array([21]))


def test_helpful_errors(tmp_path):
    run_dir, _ = _fake_run(tmp_path)
    sm = list_saved_models(run_dir)[0]

    with pytest.raises(KeyError, match="no snapshots for split"):
        sm.load("nope")
    with pytest.raises(KeyError, match="no epoch 999"):
        sm.load("split=0", epoch=999)
    with pytest.raises(KeyError, match="not found"):
        sm.load_split("nope")
