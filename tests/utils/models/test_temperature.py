import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from src.models import (
    EmbeddingClassifierNetwork,
    EmbeddingClassifierSpec,
    ModelSpec,
    TemperatureScaler,
    find_temperature_scaler,
    fit_temperature,
)


def _make_net(temperature_scaling=True, embedding_dim=4, n_outputs=3):
    embedding_network = nn.Sequential(nn.Flatten(), nn.Linear(6, embedding_dim))
    return EmbeddingClassifierNetwork(
        n_outputs=n_outputs,
        embedding_network=embedding_network,
        embedding_dim=embedding_dim,
        temperature_scaling=temperature_scaling,
    )


def test_scaler_is_identity_at_init():
    scaler = TemperatureScaler()
    assert scaler.temperature.item() == 1.0
    logits = torch.randn(5, 3)
    assert torch.allclose(scaler(logits), logits)


def test_scaler_divides_by_temperature():
    scaler = TemperatureScaler()
    scaler.log_temperature.data.fill_(math.log(2.0))
    logits = torch.randn(5, 3)
    assert torch.allclose(scaler(logits), logits / 2.0)


def test_log_temperature_not_trained_by_default():
    # excluded from the main optimizer: a no-op at training time until explicitly fitted.
    scaler = TemperatureScaler()
    assert scaler.log_temperature.requires_grad is False


def test_network_has_scaler_only_when_enabled():
    assert find_temperature_scaler(_make_net(temperature_scaling=True)) is not None
    assert find_temperature_scaler(_make_net(temperature_scaling=False)) is None


def test_network_forward_applies_temperature():
    net = _make_net(temperature_scaling=True)
    net.eval()
    x = torch.randn(8, 6)
    raw = net.classifier(net.embedding_network(x))
    find_temperature_scaler(net).log_temperature.data.fill_(math.log(3.0))
    assert torch.allclose(net(x), raw / 3.0, atol=1e-5)


def test_get_embedding_bypasses_temperature():
    # the embedding space (and the kNN probe that reads it) must be untouched by calibration.
    net = _make_net(temperature_scaling=True)
    net.eval()
    x = torch.randn(8, 6)
    before = net.get_embedding(x)
    find_temperature_scaler(net).log_temperature.data.fill_(math.log(5.0))
    after = net.get_embedding(x)
    assert torch.allclose(before, after)


class _FixedLogits(nn.Module):
    """Emits the same (overconfident) logits for every sample, behind a TemperatureScaler."""

    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", logits)
        self.temperature = TemperatureScaler()

    def forward(self, x):
        batch = self.logits.unsqueeze(0).expand(x.shape[0], -1)
        return self.temperature(batch)


def _loader(data, targets, batch_size=4):
    return [
        (data[i:i + batch_size], targets[i:i + batch_size])
        for i in range(0, len(targets), batch_size)
    ]


def test_fit_temperature_returns_none_without_scaler():
    model = nn.Linear(6, 3)
    loader = _loader(torch.randn(8, 6), torch.zeros(8, dtype=torch.long))
    assert fit_temperature(model, loader, None, device="cpu") is None


def test_fit_temperature_softens_overconfident_logits():
    # strongly confident toward class 0, but only half the labels are class 0 -> the un-scaled model
    # is over-confident, so the NLL-optimal temperature is > 1 (softening).
    model = _FixedLogits(torch.tensor([6.0, 0.0, 0.0]))
    targets = torch.tensor([0, 0, 1, 2, 0, 1, 2, 0])
    loader = _loader(torch.randn(8, 6), targets)

    fitted = fit_temperature(model, loader, None, device="cpu")

    assert fitted is not None and math.isfinite(fitted)
    assert fitted > 1.0
    assert model.temperature.log_temperature.requires_grad is False


def test_fitted_temperature_round_trips_through_state_dict():
    model = _FixedLogits(torch.tensor([6.0, 0.0, 0.0]))
    targets = torch.tensor([0, 0, 1, 2, 0, 1, 2, 0])
    fitted = fit_temperature(model, _loader(torch.randn(8, 6), targets), None, device="cpu")

    reloaded = _FixedLogits(torch.tensor([6.0, 0.0, 0.0]))
    assert reloaded.temperature.temperature.item() == 1.0  # fresh model is uncalibrated
    reloaded.load_state_dict(model.state_dict())
    assert reloaded.temperature.temperature.item() == fitted


class _DummySpec(ModelSpec):
    def __init__(self, n_outputs: int = None, weights_path=None):
        super().__init__(n_outputs, weights_path)

    def _build_model(self) -> nn.Module:
        return nn.Linear(6, self.n_outputs)

    @property
    def name(self):
        return "dummy"


def test_spec_round_trip_preserves_temperature_flag():
    spec = EmbeddingClassifierSpec(
        embedding_spec=_DummySpec(), embedding_dim=4, n_outputs=3, temperature_scaling=True,
    )
    restored: Any = ModelSpec.from_params_dict(spec.to_params_dict())
    assert restored.temperature_scaling is True
    assert find_temperature_scaler(restored.build()) is not None


def test_spec_defaults_to_no_temperature():
    spec = EmbeddingClassifierSpec(embedding_spec=_DummySpec(), embedding_dim=4, n_outputs=3)
    assert spec.temperature_scaling is False
    assert find_temperature_scaler(spec.build()) is None


def test_end_to_end_reload_restores_fitted_temperature(tmp_path):
    # the contract TrainingRun relies on: a saved conf.json + weights rebuild a *calibrated* model.
    spec = EmbeddingClassifierSpec(
        embedding_spec=_DummySpec(), embedding_dim=4, n_outputs=3, temperature_scaling=True,
    )
    model = spec.build()
    find_temperature_scaler(model).log_temperature.data.fill_(math.log(2.5))  # pretend-fitted T

    conf_path = tmp_path / "model.conf.json"
    weights_path = tmp_path / "model.weights.pt"
    spec.save_to_file(conf_path)
    torch.save(model.state_dict(), weights_path)

    restored_spec = EmbeddingClassifierSpec.from_file(conf_path, weights_path=weights_path)
    restored = restored_spec.build()  # build() loads weights_path into the rebuilt network

    assert find_temperature_scaler(restored).temperature.item() == pytest.approx(2.5)
