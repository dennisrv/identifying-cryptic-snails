from __future__ import annotations

from abc import abstractmethod
from collections import OrderedDict
from enum import Enum

import torch.nn as nn
from torchvision import models

from src.models.model_config import ModelConfig


class PretrainedConvModelConfig(ModelConfig):
    name: str
    num_conv_features: int
    size: Size

    class Size(str, Enum):
        pass

    SIZE_KEY = "size"
    USE_BATCH_NORM_KEY = "use_batch_norm"

    def __init__(
            self, num_conv_features: int, size: PretrainedConvModelConfig.Size, use_batch_norm: bool = False,
            weights_path=None
    ):
        self.num_conv_features = num_conv_features
        self.size = size
        self.use_batch_norm = use_batch_norm
        super().__init__()

    def _get_model(self, num_classes: int) -> nn.Module:
        layers = [
            ("conv_features", self.get_feature_extractor()),
            # needed to process outputs of global avg / max pooling
            ("flatten", nn.Flatten()),
            ("classifier", self.get_classifier_module(num_classes))
        ]
        if self.use_batch_norm:
            layers = [("batch_norm", nn.BatchNorm2d(num_features=3))] + layers
        return nn.Sequential(OrderedDict(layers))

    def get_feature_extractor(self) -> nn.Module:
        pretrained_model = self._get_pretrained_model()
        named_model_layers = list(pretrained_model.named_children())
        return nn.Sequential(OrderedDict(named_model_layers[:-1]))

    def _get_pretrained_model(self):
        return getattr(models, self.name)(weights="DEFAULT")

    @abstractmethod
    def get_classifier_module(self, num_classes: int) -> nn.Module:
        pass

    def to_params_dict(self) -> dict[str, any]:
        return {self.SIZE_KEY: self.size.value, self.USE_BATCH_NORM_KEY: self.use_batch_norm}

    @classmethod
    def from_params_dict(cls, params: dict[str, any]) -> PretrainedConvModelConfig:
        return cls(cls.Size(params[cls.SIZE_KEY]), use_batch_norm=params[cls.USE_BATCH_NORM_KEY])
