from __future__ import annotations

import torch.nn as nn

from .embedding import EmbeddingNetwork, EmbeddingConfig
from .model_config import ModelConfig


class EmbeddingClassifierNetwork(EmbeddingNetwork):
    embedding_network: nn.Module
    normalize: bool
    num_classes: int

    def __init__(
            self,
            embedding_network: nn.Module,
            embedding_dimension: int,
            num_classes: int,
            normalize=False,
            hidden_layer_size=64,
    ):
        super().__init__(embedding_network=embedding_network, normalize=normalize)
        self.num_classes = num_classes
        self.embedding_dimension = embedding_dimension
        self.classifier = nn.Sequential(
            nn.Linear(
                in_features=self.embedding_dimension, out_features=hidden_layer_size
            ),
            nn.SiLU(),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features=hidden_layer_size, out_features=num_classes),
        )

    def forward(self, x):
        embedding = self.get_embedding(x)
        return self.classifier(embedding)


class EmbeddingClassifierConfig(EmbeddingConfig):

    def __init__(
            self,
            embedding_network_config: ModelConfig,
            embedding_dimension: int,
            normalize_embeddings: bool,
            weights_path=None
    ) -> None:
        super().__init__(embedding_network_config, embedding_dimension, normalize_embeddings, weights_path)

    def _get_model(self, num_classes: int = None) -> EmbeddingClassifierNetwork:
        embedding_network = self.embedding_network_config._get_model(
            self.embedding_dimension
        )
        return EmbeddingClassifierNetwork(
            embedding_network,
            embedding_dimension=self.embedding_dimension,
            num_classes=num_classes,
            normalize=self.normalize_embeddings,
        )

    @property
    def name(self):
        return f"embedding_classifier({self.embedding_network_config.name},dim={self.embedding_dimension},n={self.normalize_embeddings})"
