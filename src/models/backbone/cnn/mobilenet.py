from __future__ import annotations

from typing import Literal

from torch import nn

from src.models.backbone.backbone import TimmSpec, PytorchSpec


class MobileNetSpec(PytorchSpec):
    valid_size = Literal["small", "large"]

    def __init__(self, size: valid_size, n_outputs: int = None, prepend_batch_norm: bool = False,
                 freeze_pretrained_weights=False, additional_projection_layers=0, norm_outputs=False,
                 train_from_layer: str = None, weights_path=None):
        self.size = size
        match size:
            case "small":
                num_conv_features = 576
            case "large":
                num_conv_features = 960
            case _:
                raise ValueError(f"size {size} is an invalid mobilenet size.")
        super().__init__(num_conv_features, size, n_outputs, prepend_batch_norm=prepend_batch_norm,
                         freeze_pretrained_weights=freeze_pretrained_weights,
                         additional_projection_layers=additional_projection_layers,
                         train_from_layer=train_from_layer,
                         norm_outputs=norm_outputs, weights_path=weights_path)

    def get_classifier_module(self) -> nn.Module:
        match self.size:
            case "small":
                out_features = 1024
            case "large":
                out_features = 1280
            case _:
                raise ValueError(f"size {self.size} is an invalid mobilenet size.")
        return nn.Sequential(
            nn.Linear(in_features=self.n_image_features, out_features=out_features),
            nn.Hardswish(),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features=out_features, out_features=128),
            nn.Hardswish(),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features=128, out_features=self.n_outputs),
        )

    @property
    def name(self):
        return f"mobilenet_v3_{self.size}"


class MobileNetTimmSpec(TimmSpec):
    valid_size = Literal["small", "large"]
    final_layer_name = "classifier"

    def __init__(self, size: valid_size, n_outputs: int = None, prepend_batch_norm: bool = False,
                 freeze_pretrained_weights=False, additional_projection_layers=0, norm_outputs=False,
                 train_from_layer: str = None, weights_path=None):
        self.size = size
        self.suffix = ""
        match size:
            case "small":
                num_conv_features = 1024
                self.pretrain_cfg = "lamb_in1k"
            case "large":
                num_conv_features = 1280
                self.pretrain_cfg = "miil_in21k_ft_in1k"
            case _:
                raise ValueError(f"size {size} is an invalid mobilenet size.")
        super().__init__(num_conv_features, size, n_outputs, prepend_batch_norm=prepend_batch_norm,
                         freeze_pretrained_weights=freeze_pretrained_weights,
                         additional_projection_layers=additional_projection_layers,
                         train_from_layer=train_from_layer,
                         norm_outputs=norm_outputs, weights_path=weights_path)

    @property
    def name(self):
        return f"mobilenetv3_{self.size}_100.{self.pretrain_cfg}"
