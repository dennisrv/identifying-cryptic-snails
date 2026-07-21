"""Discover and reload models written during a training run.

A run lays out results across per-artifact subtrees (see ``TrainingRun``)::

    run_metadata/<run>/
        split_info.json                       # train/test/val indices per split
        <model_name>/
            model.conf.json                   # the (wrapped) spec -> rebuilds the net
    model_snapshots/<run>/<model_name>/
        <split_name>/
            epoch<NN>-model.weights.pt        # one or more epoch snapshots

The ``model.conf.json`` and its weight snapshots therefore live in sibling trees that share the same
``<run>/<model>`` suffix; :func:`_snapshots_dir` bridges the two. (The pre-reorg layout kept the spec,
split snapshots and ``split_info.json`` in one ``<run>/<model>`` tree -- that is still discovered, via
the fallback in :func:`_snapshots_dir`.)

These helpers walk that layout: :func:`list_saved_models` finds every saved model under a root
(recursively, so the root can be a whole experiment/run dir or a single model dir), and the returned
:class:`SavedModel` handles reload a chosen split/epoch into a ready-to-eval network. Reloading goes
through ``ModelSpec.from_file(...).build()``, which loads the saved weights and skips the pretrained
backbone download (see ``ModelSpec.build``), so it is self-contained and needs no network.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch.nn as nn

from src.models import ModelSpec
from src.training.callbacks.save_model_state import SaveModelStateCallback
from src.training.training_run import TrainingRun
from src.training.validation import DataSplit

# matches the filenames SaveModelStateCallback writes: "epoch<NN>-model.weights.pt"
_WEIGHTS_RE = re.compile(rf"^epoch(\d+)-{re.escape(SaveModelStateCallback.MODEL_WEIGHTS_FILE)}$")


@dataclass(frozen=True)
class SavedModel:
    """A single saved model (one ``model.conf.json``) and its available split/epoch snapshots."""

    name: str
    directory: Path
    config_path: Path
    snapshots: dict[str, dict[int, Path]]  # split_name -> {epoch: weights_path}

    @property
    def split_names(self) -> list[str]:
        return sorted(self.snapshots)

    def epochs(self, split: str) -> list[int]:
        """Available epoch snapshots for ``split``, ascending."""
        return sorted(self._split(split))

    def load(self, split: str, epoch: Optional[int] = None) -> tuple[nn.Module, ModelSpec]:
        """Reload the network for ``split`` at ``epoch`` (default: the highest available epoch).

        Returns the eval-mode ``nn.Module`` (weights loaded, calibrated, no pretrained download) and
        the reconstructed :class:`ModelSpec` it was built from.
        """
        weights_path = self._weights_path(split, epoch)
        spec = ModelSpec.from_file(self.config_path, weights_path=weights_path)
        model = spec.build()
        model.eval()
        return model, spec

    def load_split(self, split: str) -> DataSplit:
        """Load the train/test/val indices for ``split`` from the experiment's ``split_info.json``, so
        the saved model's performance can be reproduced on the exact same data."""
        info_path = self._find_split_info()
        if info_path is None:
            raise FileNotFoundError(
                f"no {TrainingRun.SPLIT_INFO_FILE} above {self.directory}")
        for entry in json.loads(info_path.read_text()):
            if split in entry:
                return DataSplit.from_dict({split: entry[split]})
        raise KeyError(f"split {split!r} not found in {info_path}")

    def _find_split_info(self) -> Optional[Path]:
        """Locate the experiment's ``split_info.json`` by walking up from the model dir, returning the
        closest match. Handles the current shared layout (``run_metadata/split_info.json``, one per
        experiment) as well as the legacy per-run layout (``<run>/split_info.json``)."""
        for parent in self.directory.parents:
            candidate = parent / TrainingRun.SPLIT_INFO_FILE
            if candidate.exists():
                return candidate
        return None

    def _split(self, split: str) -> dict[int, Path]:
        if split not in self.snapshots:
            raise KeyError(f"no snapshots for split {split!r} in {self.directory}; "
                           f"available: {self.split_names}")
        return self.snapshots[split]

    def _weights_path(self, split: str, epoch: Optional[int]) -> Path:
        epochs = self._split(split)
        if epoch is None:
            epoch = max(epochs)
        if epoch not in epochs:
            raise KeyError(f"no epoch {epoch} snapshot for split {split!r}; "
                           f"available: {sorted(epochs)}")
        return epochs[epoch]


def list_saved_models(root: Union[str, Path]) -> list[SavedModel]:
    """Find every saved model under ``root`` (recursively), one per ``model.conf.json``.

    ``root`` may be a whole experiment/run directory (containing several models) or a single model's
    directory. Models with no weight snapshots yet are still listed (empty ``snapshots``).
    """
    root = Path(root)
    models = []
    for config_path in sorted(root.rglob(ModelSpec.MODEL_CONFIG_FILE)):
        model_dir = config_path.parent
        models.append(SavedModel(
            name=model_dir.name,
            directory=model_dir,
            config_path=config_path,
            snapshots=_discover_snapshots(_snapshots_dir(model_dir)),
        ))
    return models


def _snapshots_dir(config_dir: Path) -> Path:
    """Map a model's metadata dir (``run_metadata/<run>/<model>``) to the sibling tree holding its
    weight snapshots (``model_snapshots/<run>/<model>``). Falls back to ``config_dir`` for the legacy
    layout where the spec and its split snapshots shared one directory."""
    parts = config_dir.parts
    if TrainingRun.METADATA_DIR not in parts:
        return config_dir
    # swap the last METADATA_DIR segment (the one closest to <model>) for SNAPSHOTS_DIR
    idx = len(parts) - 1 - parts[::-1].index(TrainingRun.METADATA_DIR)
    return Path(*parts[:idx], TrainingRun.SNAPSHOTS_DIR, *parts[idx + 1:])


def _discover_snapshots(model_dir: Path) -> dict[str, dict[int, Path]]:
    snapshots: dict[str, dict[int, Path]] = {}
    for split_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
        epochs = {}
        for weights in split_dir.iterdir():
            match = _WEIGHTS_RE.match(weights.name)
            if match:
                epochs[int(match.group(1))] = weights
        if epochs:
            snapshots[split_dir.name] = epochs
    return snapshots
