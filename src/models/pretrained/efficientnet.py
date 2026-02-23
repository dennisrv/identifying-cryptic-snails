from __future__ import annotations

import torch.nn as nn

from .pretrained import PretrainedConvModelConfig


class EfficientNetConfig(PretrainedConvModelConfig):
    class Size(PretrainedConvModelConfig.Size):
        s = "s"
        m = "m"
        l = "l"

    def __init__(self, size: EfficientNetConfig.Size, use_batch_norm: bool = False, weights_path=None):
        num_conv_features = 1280
        super().__init__(num_conv_features, size, use_batch_norm=use_batch_norm, weights_path=weights_path)

    @property
    def name(self):
        return f"efficientnet_v2_{self.size.value}"

    def get_classifier_module(self, num_classes: int) -> nn.Module:
        return nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features=self.num_conv_features, out_features=128),
            nn.SiLU(),
            nn.Linear(in_features=128, out_features=num_classes, bias=True),
        )
