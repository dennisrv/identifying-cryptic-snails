from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.pretrained.pretrained import PretrainedConvModelConfig
from .model_config import ModelConfig


class MultimodalNetwork(nn.Module):
    embedding_network: nn.Module
    embedding_dimension: int
    num_tabular_features: int
    num_outputs: int

    def __init__(
            self,
            embedding_network: nn.Module,
            embedding_dimension: int,
            num_tabular_features: int,
            num_outputs: int,
    ):
        super().__init__()
        self.embedding_network = embedding_network
        self.embedding_dimension = embedding_dimension
        self.num_tabular_features = num_tabular_features
        self.num_outputs = num_outputs
        self.classifier = nn.Sequential(
            nn.Linear(
                in_features=embedding_dimension + num_tabular_features, out_features=64
            ),
            nn.SiLU(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=64, out_features=64),
            nn.SiLU(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=64, out_features=num_outputs),
        )
        self.feature_batch_norm = nn.BatchNorm1d(num_tabular_features)

    def forward(self, *x):
        """
        Can either put in a tuple of (image, features) or 2 parameters image, features
        """
        if len(x) == 1:
            x = x[0]
        image = x[0]
        features = x[1]
        embedding = self.embedding_network(image)
        features = self.feature_batch_norm(features)
        embedding_with_features = torch.cat((embedding, features), dim=1)
        return self.classifier(embedding_with_features)


class MultimodalConfig(ModelConfig):
    EMBEDDING_NETWORK_KEY = "embedding_network"
    EMBEDDING_DIMENSION_KEY = "embedding_dimension"
    NUM_TABULAR_FEATURES_KEY = "num_tabular_features"

    def __init__(
            self,
            embedding_network_config: PretrainedConvModelConfig,
            embedding_dimension: int,
            num_tabular_features: int,
            weights_path=None
    ):
        self.embedding_network_config = embedding_network_config
        self.embedding_dimension = embedding_dimension
        self.num_tabular_features = num_tabular_features
        super().__init__(weights_path)

    @property
    def name(self):
        return f"multimodal({self.embedding_network_config.name},emb={self.embedding_dimension},feats={self.num_tabular_features})"

    def _get_model(self, num_classes: int = None) -> MultimodalNetwork:
        embedding_network = self.embedding_network_config._get_model(
            self.embedding_dimension
        )
        return MultimodalNetwork(
            embedding_network,
            self.embedding_dimension,
            self.num_tabular_features,
            num_classes,
        )

    def to_params_dict(self) -> dict[str, Any]:
        return {
            self.EMBEDDING_NETWORK_KEY: self.embedding_network_config._to_params_dict_with_type(),
            self.EMBEDDING_DIMENSION_KEY: self.embedding_dimension,
            self.NUM_TABULAR_FEATURES_KEY: self.num_tabular_features,
        }

    @classmethod
    def from_params_dict(cls, params: dict[str, Any]) -> MultimodalConfig:
        return cls(
            ModelConfig._from_params_dict_with_type(params["embedding_network"]),
            params["embedding_dimension"],
            params["num_tabular_features"]
        )
