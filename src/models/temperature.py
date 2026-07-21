from __future__ import annotations

import logging

import torch
import torch.nn as nn

from src.datasets import apply_multimodal_augs

logger = logging.getLogger(__name__)


class TemperatureScaler(nn.Module):
    """A single-scalar temperature layer (Guo et al. 2017, "On Calibration of Modern Neural
    Networks"): divides logits by a learned temperature ``T``.

    ``T`` is stored in log space (``log_temperature``) so it stays strictly positive, and starts at
    ``log T = 0`` i.e. ``T = 1`` -- an exact identity, so an un-fitted scaler is a no-op and does not
    affect training. It is a ``Parameter`` (so it rides in ``state_dict`` and reloads automatically)
    with ``requires_grad=False`` (so the *main* optimizer never touches it); :func:`fit_temperature`
    flips grad on only for its post-hoc LBFGS fit on the validation set.
    """

    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


def find_temperature_scaler(model: nn.Module) -> TemperatureScaler | None:
    """Return the (single) :class:`TemperatureScaler` submodule of ``model``, or ``None``."""
    for module in model.modules():
        if isinstance(module, TemperatureScaler):
            return module
    return None


def _move_to_device(obj, device):
    if isinstance(obj, (list, tuple)):
        return tuple(_move_to_device(x, device) for x in obj)
    return obj.to(device)


@torch.no_grad()
def _collect_logits(model, dataloader, augmentations, device):
    model.eval()
    logits, targets = [], []
    for data, target in dataloader:
        data = _move_to_device(data, device)
        target = target.to(device)
        data = apply_multimodal_augs(augmentations, data)
        logits.append(model(data))
        targets.append(target)
    return torch.cat(logits), torch.cat(targets)


def fit_temperature(model: nn.Module, dataloader, augmentations, device,
                    max_iter: int = 50, lr: float = 0.01) -> float | None:
    """Post-hoc temperature scaling: fit a single ``T`` by minimising NLL over ``dataloader`` (the
    validation set) and write it into ``model``'s :class:`TemperatureScaler`.

    Returns the fitted ``T`` (or ``None`` if the model has no temperature layer). No-ops gracefully
    when there is no scaler. Reverts to ``T = 1`` if the fit fails to improve NLL or diverges, so a
    bad fit never *worsens* calibration.
    """
    scaler = find_temperature_scaler(model)
    if scaler is None:
        return None

    # start from T = 1 so the collected logits are the raw (un-scaled) logits.
    scaler.log_temperature.data.zero_()
    logits, targets = _collect_logits(model, dataloader, augmentations, device)
    if logits.numel() == 0:
        return 1.0

    # plain NLL (no label smoothing) is the calibration objective.
    nll = nn.functional.cross_entropy
    before = nll(logits, targets).item()

    scaler.log_temperature.requires_grad_(True)
    optimizer = torch.optim.LBFGS([scaler.log_temperature], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = nll(logits / scaler.temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    scaler.log_temperature.requires_grad_(False)

    after = nll(logits / scaler.temperature, targets).item()
    fitted_t = scaler.temperature.item()
    if not torch.isfinite(scaler.log_temperature).all() or after > before:
        logger.warning("temperature fit did not improve NLL (%.4f -> %.4f, T=%.3f); reverting to T=1.",
                       before, after, fitted_t)
        scaler.log_temperature.data.zero_()
        return 1.0

    logger.info("fitted temperature T=%.3f (val NLL %.4f -> %.4f).", fitted_t, before, after)
    return fitted_t
