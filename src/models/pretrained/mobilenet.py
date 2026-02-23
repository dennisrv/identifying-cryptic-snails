from __future__ import annotations

import torch.nn as nn

from .pretrained import PretrainedConvModelConfig


class MobileNetConfig(PretrainedConvModelConfig):
    class Size(PretrainedConvModelConfig.Size):
        small = "small"
        large = "large"

    def __init__(self, size: MobileNetConfig.Size, use_batch_norm: bool = False, weights_path=None):
        self.size = size
        match size:
            case self.Size.small:
                num_conv_features = 576
            case self.Size.large:
                num_conv_features = 960
            case _:
                raise NotImplementedError()
        super().__init__(num_conv_features, size, use_batch_norm=use_batch_norm, weights_path=weights_path)

    @property
    def name(self):
        return f"mobilenet_v3_{self.size.value}"

    def get_classifier_module(self, num_classes: int) -> nn.Module:
        match self.size:
            case self.Size.small:
                out_features = 1024
            case self.Size.large:
                out_features = 1280
        return nn.Sequential(
            nn.Linear(in_features=self.num_conv_features, out_features=out_features),
            nn.Hardswish(),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features=out_features, out_features=128),
            nn.Hardswish(),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features=128, out_features=num_classes),
        )
