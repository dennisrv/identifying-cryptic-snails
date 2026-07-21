"""Verify a model saved during a training run can be reloaded *only* from the saved files
(model.conf.json + model.weights.pt), reproducing the original network and its weights.

This mirrors the on-disk contract: TrainingRun writes the *wrapped* spec to model.conf.json and
SaveModelStateCallback writes the state_dict to <split>/epochNN-model.weights.pt. A later consumer
should be able to do ModelSpec.from_file(conf, weights_path=weights).build() and get an identical,
ready-to-eval model.
"""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn

import src.models.backbone.backbone as backbone_mod
from src.models import ModelSpec, EmbeddingClassifierSpec, MultimodalSpec
from src.models.backbone.cnn.mobilenet import MobileNetTimmSpec
from src.models.model_spec import building_for_reload
from src.models.temperature import find_temperature_scaler


# --- a minimal, network-free backbone spec so the build/reload cycle needs no timm download ---
class TinyEmbeddingSpec(ModelSpec):
    def __init__(self, in_features: int = 8, n_outputs: int = None, weights_path=None):
        super().__init__(n_outputs, weights_path)
        self.in_features = in_features

    @property
    def name(self):
        return f"tiny(in={self.in_features})"

    def _build_model(self) -> nn.Module:
        return nn.Linear(self.in_features, self.n_outputs)


def _save_like_training_run(tmp_path, wrapped_spec, model):
    """Reproduce exactly what TrainingRun + SaveModelStateCallback write to disk."""
    conf_path = tmp_path / ModelSpec.MODEL_CONFIG_FILE
    weights_path = tmp_path / "epoch20-model.weights.pt"
    wrapped_spec.save_to_file(conf_path)
    torch.save(model.state_dict(), weights_path)
    return conf_path, weights_path


def _assert_state_dicts_equal(a: dict, b: dict):
    assert a.keys() == b.keys(), (set(a) ^ set(b))
    for k in a:
        assert torch.equal(a[k], b[k]), f"tensor mismatch at {k}"


def test_full_save_and_reload_cycle(tmp_path):
    """Build -> mutate weights (simulate training) -> save -> reload from files only -> identical."""
    spec = EmbeddingClassifierSpec(
        embedding_spec=TinyEmbeddingSpec(in_features=8),
        embedding_dim=4,
        n_outputs=3,
        temperature_scaling=True,
    )
    model = spec.build()

    # simulate training having changed every parameter (incl. a non-trivial temperature)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
        find_temperature_scaler(model).log_temperature.fill_(0.7)
    original_state = deepcopy(model.state_dict())

    conf_path, weights_path = _save_like_training_run(tmp_path, spec, model)

    # the actual reload: ONLY the two files, no in-memory spec reused
    reloaded_spec = ModelSpec.from_file(conf_path, weights_path=weights_path)
    reloaded = reloaded_spec.build()

    _assert_state_dicts_equal(original_state, reloaded.state_dict())

    # temperature rode in via the weights, not the conf
    assert torch.isclose(find_temperature_scaler(reloaded).temperature,
                         torch.tensor(0.7).exp())

    # and the reloaded model produces identical outputs in eval mode
    model.eval(); reloaded.eval()
    x = torch.randn(5, 8)
    assert torch.allclose(model(x), reloaded(x), atol=1e-6)


def test_reload_skips_pretrained_download(tmp_path, monkeypatch):
    """A spec with weights_path set must build its timm backbone with pretrained=False, so reload is
    self-contained (no network / cache dependency) -- the saved state_dict provides every parameter.
    Through-and-through real path: build, save weights, reload, asserting the download decision."""
    captured = []
    real_create_model = backbone_mod.timm.create_model

    def spy(name, *args, pretrained=True, **kwargs):
        captured.append(pretrained)
        # never actually download in the test; the saved state_dict supplies real weights on reload
        return real_create_model(name, *args, pretrained=False, **kwargs)

    monkeypatch.setattr(backbone_mod.timm, "create_model", spy)

    spec = EmbeddingClassifierSpec(
        embedding_spec=MultimodalSpec(
            image_backbone=MobileNetTimmSpec(size="small", prepend_batch_norm=True),
            image_embedding_dim=16, num_tabular_features=6),
        embedding_dim=16, n_outputs=4, temperature_scaling=True)

    # fresh build (no weights_path) -> pretrained download requested
    model = spec.build()
    assert captured == [True]
    assert building_for_reload() is False  # flag cleared after build

    weights_path = tmp_path / "epoch20-model.weights.pt"
    torch.save(model.state_dict(), weights_path)

    # reload build (weights_path set) -> pretrained download skipped, state_dict still loads cleanly
    captured.clear()
    reloaded_spec = ModelSpec.from_file(
        _save_conf(tmp_path, spec), weights_path=weights_path)
    reloaded = reloaded_spec.build()
    assert captured == [False]
    assert building_for_reload() is False  # flag reset after build
    _assert_state_dicts_equal(model.state_dict(), reloaded.state_dict())


def _save_conf(tmp_path, spec):
    conf_path = tmp_path / ModelSpec.MODEL_CONFIG_FILE
    spec.save_to_file(conf_path)
    return conf_path


def test_embedding_classifier_wrap_roundtrip_preserves_n_outputs():
    """EmbeddingClassificationTraining.wrap_backbone_spec passes n_outputs to the constructor,
    so it must survive serialization."""
    spec = EmbeddingClassifierSpec(
        embedding_spec=TinyEmbeddingSpec(in_features=8),
        embedding_dim=4,
        n_outputs=7,
        temperature_scaling=True,
    )
    restored = ModelSpec.from_json(spec.to_json())
    assert restored.n_outputs == 7
    assert restored.embedding_dim == 4
    assert restored.temperature_scaling is True
    assert restored.to_params_dict() == spec.to_params_dict()


def test_classification_wrap_loses_n_outputs():
    """ClassificationTraining.wrap_backbone_spec sets spec.n_outputs *after* construction via
    attribute assignment, which does NOT update _init_params -> serialization drops it.

    This reproduces the suspected reload bug for the plain-classification path.
    """
    backbone = TinyEmbeddingSpec(in_features=8)  # constructed with n_outputs=None
    wrapped = deepcopy(backbone)
    wrapped.n_outputs = 5  # exactly what ClassificationTraining.wrap_backbone_spec does

    # the live object is fine...
    assert wrapped.n_outputs == 5
    # ...but what gets serialized to model.conf.json is not:
    params = wrapped.to_params_dict()["params"]
    serialized_n_outputs = params.get("n_outputs")

    restored = ModelSpec.from_json(wrapped.to_json())
    # demonstrate the consequence: reloaded spec cannot rebuild without n_outputs
    if restored.n_outputs is None:
        import pytest
        with pytest.raises(ValueError, match="n_outputs"):
            restored.build()
    # surface the actual serialized value for the report
    assert serialized_n_outputs == restored.n_outputs
