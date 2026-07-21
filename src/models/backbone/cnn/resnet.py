from __future__ import annotations

from typing import Literal

from src.models.backbone.backbone import PytorchSpec


class ResNetSpec(PytorchSpec):
    valid_size = Literal[18, 34, 50, 101, 152]

    def __init__(self, size: valid_size, n_outputs: int = None, prepend_batch_norm: bool = False,
                 freeze_pretrained_weights=False, additional_projection_layers=0,
                 train_from_layer: str = None, weights_path=None):
        match size:
            case 18 | 34:
                num_conv_features = 512
            case 50 | 101 | 152:
                num_conv_features = 2048
            case _:
                raise NotImplementedError()

        super().__init__(num_conv_features, size, n_outputs, prepend_batch_norm=prepend_batch_norm,
                         freeze_pretrained_weights=freeze_pretrained_weights,
                         train_from_layer=train_from_layer,
                         additional_projection_layers=additional_projection_layers, weights_path=weights_path)

    @property
    def name(self):
        return f"resnet{self.size}"
