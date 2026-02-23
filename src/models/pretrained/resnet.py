from __future__ import annotations

import torch.nn as nn

from .pretrained import PretrainedConvModelConfig


class ResNetConfig(PretrainedConvModelConfig):
    class Size(PretrainedConvModelConfig.Size):
        rn18 = "18"
        rn34 = "34"
        rn50 = "50"
        rn101 = "101"
        rn152 = "152"

    def __init__(self, size: ResNetConfig.Size, use_batch_norm: bool = False, weights_path=None):
        match size:
            case self.Size.rn18 | self.Size.rn34:
                num_conv_features = 512
            case self.Size.rn50 | self.Size.rn101 | self.Size.rn152:
                num_conv_features = 2048
            case _:
                raise NotImplementedError()

        super().__init__(num_conv_features, size, use_batch_norm=use_batch_norm, weights_path=weights_path)

    @property
    def name(self):
        return f"resnet{self.size.value}"

    def get_classifier_module(self, num_classes: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_features=self.num_conv_features, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=num_classes),
        )
