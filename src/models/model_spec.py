from __future__ import annotations

import contextvars
import inspect
import json
from abc import ABC, abstractmethod
from copy import deepcopy
from itertools import chain
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Set for the duration of a ``build()`` that will load a saved state_dict (``weights_path`` is set).
# Backbone specs read it to skip downloading pretrained weights they are about to overwrite: the
# signal lives on the *outer* spec being reloaded, but the download happens in a *nested* backbone
# spec whose own ``weights_path`` is None, so it cannot decide this locally (see ``build``).
_reloading_weights: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "reloading_weights", default=False)


def building_for_reload() -> bool:
    """True while inside a ``ModelSpec.build()`` that will load weights from ``weights_path``."""
    return _reloading_weights.get()


class ModelWithEncoder(ABC, nn.Module):

    @abstractmethod
    def get_encoder(self) -> nn.Module:
        ...

    def forward(self, x):
        # default: a ModelWithEncoder forwards to its encoder embedding. Subclasses that add a head
        # (e.g. EmbeddingClassifierNetwork) override this; wrappers whose forward would otherwise be
        # undefined (BYOL/DINO networks, driven via their online/target sub-networks) get a
        # usable forward so they can be plugged in as the embedding network of a classifier.
        return self.get_embedding(x)

    def get_embedding(self, x):
        return self.get_encoder()(x)

    def get_embeddings(self, *els):
        return (self.get_embedding(el) for el in els)


class LpNormLayer(nn.Module):
    def __init__(self, p=2., dim=1):
        super().__init__()
        self.p = p
        self.dim = dim

    def forward(self, x):
        return F.normalize(x, p=self.p, dim=self.dim)


class Mlp(nn.Module):
    def __init__(self, in_features: int, out_features: int, hidden_dim: int, hidden_layers: int = 1,
                 dropout: float = 0.2, activation: type[nn.Module] = nn.SiLU,
                 norm_outputs=False, weight_norm=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_dim = hidden_dim
        self.activation = activation
        self.dropout = dropout
        self.net = nn.Sequential(
            nn.Linear(
                in_features=self.in_features, out_features=self.hidden_dim
            ),
            nn.BatchNorm1d(num_features=self.hidden_dim),
            self.activation(),
            nn.Dropout(p=self.dropout, inplace=True),
            *list(chain.from_iterable([self.hidden_layer() for _ in range(hidden_layers)])),
        )
        if weight_norm:
            last_layer = torch.nn.utils.parametrizations.weight_norm(
                nn.Linear(self.hidden_dim, self.out_features, bias=False))
            last_layer.parametrizations.weight.original0.data = 1
            last_layer.parametrizations.weight.requires_grad = False
        else:
            last_layer = nn.Linear(in_features=self.hidden_dim, out_features=self.out_features)
        self.net.append(last_layer)
        if norm_outputs:
            self.net.append(LpNormLayer(p=2., dim=1))

    def hidden_layer(self):
        return [
            nn.Linear(in_features=self.hidden_dim, out_features=self.hidden_dim),
            self.activation(),
            nn.Dropout(p=self.dropout)
        ]

    def forward(self, x):
        return self.net(x)


class ModelSpec(ABC):
    """Serializable description of a model; ``build()`` turns it into the actual ``nn.Module``.

    Two implicit contracts that subclasses MUST honour (both enforced invisibly via
    ``__init_subclass__`` below, so they are easy to violate without noticing):

      1. A spec must be fully reconstructible from its ``__init__`` arguments alone.
         ``__init_subclass__`` wraps every subclass ``__init__`` to snapshot its bound arguments into
         ``self._init_params``; ``to_params_dict()`` serializes exactly those, and
         ``from_params_dict()`` re-instantiates by calling ``__init__(**params)``. Therefore any state
         needed to rebuild the model must be derivable from constructor args. Do not require attributes
         that are set after construction or computed from external resources. Nested specs (a spec
         passed as another spec's argument) are (de)serialized recursively and are fine.

      2. The ``name`` property is part of the on-disk contract, not just a label. ``name`` is used as a
         results/logs directory-name component (see ``TrainingRun`` and ``collect_results``), and the
         subclass *class name* is the lookup key in ``_existing_configs_by_name`` used during
         deserialization. Renaming a spec class, or changing how ``name`` is composed, changes output
         paths and can break loading of previously-saved ``model.conf.json`` files.
    """

    name: str
    _existing_configs_by_name: dict = dict()
    TYPE_KEY = "type"
    PARAMETERS_KEY = "params"
    MODEL_CONFIG_FILE = "model.conf.json"

    def __init__(self, n_outputs: int = None, weights_path: Optional[Union[str, Path]] = None):
        self.n_outputs = n_outputs
        self.weights_path = weights_path
        self._init_params = None

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls._existing_configs_by_name[cls.__name__] = cls

        # assumption: init parameters are enough to de-serialize object successfully
        # create wrapper around init method of subclasses, that automatically stores
        # init parameters in self._init_params so they can be easily reused for
        # serialization
        old_init = cls.__init__

        def wrapped_init(self, *args, **kwargs):
            old_init(self, *args, **kwargs)
            bound_arguments = inspect.signature(old_init).bind(self, *args, **kwargs)
            bound_arguments.apply_defaults()
            self._init_params = {
                k: v for k, v in bound_arguments.arguments.items() if k != "self"
            }

        cls.__init__ = wrapped_init

    def save_to_file(self, file_path: Path) -> None:
        if file_path.is_dir():
            file_path = file_path / self.MODEL_CONFIG_FILE
        file_path.write_text(self.to_json())

    def to_json(self) -> str:
        return json.dumps(self.to_params_dict())

    @classmethod
    def from_file(cls, json_file_path: Path, weights_path=None) -> ModelSpec:
        config = cls.from_json(json_file_path.read_text())
        config.weights_path = weights_path
        return config

    @classmethod
    def from_json(cls, json_str: str) -> ModelSpec:
        return cls.from_params_dict(json.loads(json_str))

    def to_params_dict(self) -> dict[str, Any]:
        params = {}
        for k, v in self._init_params.items():
            params[k] = v.to_params_dict() if hasattr(v, "to_params_dict") else v
        return {
            self.TYPE_KEY: self.__class__.__name__,
            self.PARAMETERS_KEY: params
        }

    @classmethod
    def from_params_dict(cls, params: dict[str, Any]) -> ModelSpec:
        class_name = params[cls.TYPE_KEY]
        class_params = params[cls.PARAMETERS_KEY]
        for k, v in class_params.items():
            if isinstance(v, dict) and cls.TYPE_KEY in v and cls.PARAMETERS_KEY in v:
                class_params[k] = cls.from_params_dict(class_params[k])

        clas = cls._existing_configs_by_name[class_name]

        return clas(**class_params)

    @property
    @abstractmethod
    def name(self):
        ...

    @abstractmethod
    def _build_model(self) -> nn.Module:
        ...

    def build(self, **overwrite_args) -> nn.Module:
        """
            build model specified by spec
            providing additional arguments (i.e. n_outputs=5) allows temporarily overwriting
            spec parameters with the given values
        """
        build_spec = deepcopy(self)
        for key, val in overwrite_args.items():
            setattr(build_spec, key, val)

        if build_spec.n_outputs is None:
            raise ValueError(
                f"n_outputs in {type(self)} must be set before calling build()")

        # When reloading, the saved state_dict overwrites every parameter, so downloading pretrained
        # backbone weights is wasted work and the only thing that can make an otherwise self-contained
        # reload fail (no network / no cache). Signal the whole build subtree to skip it. Nested
        # build() calls have weights_path=None, so they don't disturb this flag.
        token = _reloading_weights.set(True) if self.weights_path is not None else None
        try:
            model = build_spec._build_model()
        finally:
            if token is not None:
                _reloading_weights.reset(token)

        if self.weights_path is not None:
            model.load_state_dict(torch.load(self.weights_path, map_location="cpu"))

        return model

    def __repr__(self):
        return f"<ModelConfig '{self.name}'>"
