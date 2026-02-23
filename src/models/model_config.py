from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn


class ModelConfig(ABC):
    name: str
    _existing_configs_by_name: dict = dict()
    TYPE_KEY = "type"
    PARAMETERS_KEY = "params"

    def __init__(self, weights_path: Optional[Union[str, Path]] = None):
        self.weights_path = weights_path

    def __init_subclass__(cls, **kwargs) -> None:
        res = super().__init_subclass__(**kwargs)
        cls._existing_configs_by_name[cls.__name__] = cls
        return res

    def _to_params_dict_with_type(self) -> dict[str, Any]:
        return {
            self.TYPE_KEY: self.__class__.__name__,
            self.PARAMETERS_KEY: self.to_params_dict(),
        }

    def save_to_file(self, file_path: Path) -> None:
        file_path.write_text(self.to_json())

    def to_json(self) -> str:
        return json.dumps(self._to_params_dict_with_type())

    @classmethod
    def _from_params_dict_with_type(cls, values: dict[str, Any]) -> ModelConfig:
        class_name = values[cls.TYPE_KEY]
        clas = cls._existing_configs_by_name[class_name]

        return clas.from_params_dict(values[cls.PARAMETERS_KEY])

    @classmethod
    def from_file(cls, json_file_path: Path, weights_path=None) -> ModelConfig:
        config = cls.from_json(json_file_path.read_text())
        config.weights_path = weights_path
        return config

    @classmethod
    def from_json(cls, json_str: str) -> ModelConfig:
        return cls._from_params_dict_with_type(json.loads(json_str))

    @abstractmethod
    def to_params_dict(self) -> dict[str, Any]:
        pass

    @classmethod
    @abstractmethod
    def from_params_dict(cls, params: dict[str, Any]) -> ModelConfig:
        pass

    @property
    @abstractmethod
    def name(self):
        pass

    @abstractmethod
    def _get_model(self, num_classes: int) -> nn.Module:
        pass

    def get_model(self, num_classes: int):
        model = self._get_model(num_classes=num_classes)
        if self.weights_path is not None:
            model.load_state_dict(torch.load(self.weights_path, map_location="cpu"))
        return model

    def __repr__(self):
        return f"ModelConfig: {self.name}"
