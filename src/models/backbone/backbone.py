from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import get_args, Any

import timm
import torch.nn as nn
from torchvision import models

from src.models.model_spec import ModelSpec, Mlp, building_for_reload


class BackboneSpec(ModelSpec, ABC):
    name: str
    n_image_features: int
    valid_size = Any

    def __init__(self, n_image_features: int, size: valid_size, n_outputs: int = None, prepend_batch_norm: bool = False,
                 additional_projection_layers: int = 1, norm_outputs=False, freeze_pretrained_weights=False,
                 train_from_layer: str = None, weights_path=None):
        if size not in get_args(type(self).valid_size):
            raise ValueError(f"invalid size {size}. permitted values are {get_args(type(self).valid_size)}")
        super().__init__(n_outputs, weights_path)
        self.n_image_features = n_image_features
        self.size = size
        self.prepend_batch_norm = prepend_batch_norm
        self.norm_outputs = norm_outputs
        self.additional_projection_layers = additional_projection_layers
        self.freeze_pretrained_weights = freeze_pretrained_weights
        self.train_from_layer = train_from_layer

    def _build_model(self) -> nn.Module:
        layers = [
            ("image_features", self.get_feature_extractor()),
            # needed to process outputs of global avg / max pooling
            ("classifier", self.get_classifier_module())
        ]
        if self.prepend_batch_norm:
            layers = [("batch_norm", nn.BatchNorm2d(num_features=3))] + layers
        return nn.Sequential(OrderedDict(layers))

    def get_feature_extractor(self) -> nn.Module:
        model = self._get_pretrained_feature_extractor()
        if self.freeze_pretrained_weights or self.train_from_layer is not None:
            for p in model.parameters():
                p.requires_grad = False
        if self.train_from_layer is not None:
            use_grad = False
            for (n, p) in model.named_parameters():
                if (not use_grad) and n.startswith(self.train_from_layer):
                    use_grad = True
                p.requires_grad = use_grad
        return model

    def get_classifier_module(self) -> nn.Module:
        return Mlp(in_features=self.n_image_features, out_features=self.n_outputs,
                   hidden_dim=min(self.n_image_features, self.n_outputs * 2),
                   hidden_layers=self.additional_projection_layers,
                   norm_outputs=self.norm_outputs)

    @abstractmethod
    def _get_pretrained_feature_extractor(self):
        raise NotImplementedError


class TimmSpec(BackboneSpec):
    pretrained_cfg = None
    final_layer_name = None

    def _build_model(self) -> nn.Module:
        layers = [
            ("image_features", self.get_feature_extractor()),
        ]
        if self.prepend_batch_norm:
            layers = [("batch_norm", nn.BatchNorm2d(num_features=3))] + layers
        return nn.Sequential(OrderedDict(layers))

    def get_feature_extractor(self) -> nn.Module:
        model = timm.create_model(self.name, pretrained=not building_for_reload(),
                                  pretrained_cfg=self.pretrained_cfg, num_classes=self.n_outputs)
        if self.freeze_pretrained_weights or self.train_from_layer is not None:
            for p in model.parameters():
                p.requires_grad = False
        if self.train_from_layer is not None:
            use_grad = False
            for (n, p) in model.named_parameters():
                if (not use_grad) and n.startswith(self.train_from_layer):
                    use_grad = True
                p.requires_grad = use_grad
        getattr(model, self.final_layer_name).requires_grad_(True)
        return model

    def _get_pretrained_feature_extractor(self):
        raise NotImplementedError


class PytorchSpec(BackboneSpec):
    def _get_pretrained_feature_extractor(self):
        weights = None if building_for_reload() else "DEFAULT"
        pretrained_model = getattr(models, self.name)(weights=weights)
        named_model_layers = list(pretrained_model.named_children())
        model = nn.Sequential(OrderedDict(
            named_model_layers[:-1] +
            [('flatten', nn.Flatten(start_dim=1))]
        ))
        return model
