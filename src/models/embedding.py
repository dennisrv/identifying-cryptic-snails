from __future__ import annotations

from enum import Enum
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_config import ModelConfig


class EmbeddingNetwork(nn.Module):
    embedding_network: nn.Module
    normalize: bool

    def __init__(self, embedding_network: nn.Module, normalize=False):
        super(EmbeddingNetwork, self).__init__()
        self.embedding_network = embedding_network
        self.normalize = normalize

    def forward(self, x):
        return self.get_embedding(x)

    def get_embedding(self, x):
        emb = self.embedding_network(x)
        if self.normalize:
            emb = F.normalize(emb)
        return emb

    def get_embeddings(self, *els):
        return (self.get_embedding(el) for el in els)


class EmbeddingDistance(Enum):
    euclidean = "euclidean"
    cosine = "cosine"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        returns pairwise distance matrix for entries in x
        x is assumed to be of shape (N, D)
        with N = number of samples, D = dimension of sample
        """
        match self:
            case EmbeddingDistance.euclidean:
                return torch.cdist(x, x)
            case EmbeddingDistance.cosine:
                # see https://github.com/pytorch/pytorch/issues/48306
                return 1.0 - torch.nn.functional.cosine_similarity(
                    x[:, :, None], x.t()[None, :, :]
                )
            case _:
                raise ValueError(f"Unknown distance metric {self}")

    def get_triplet_loss(self, margin: float = 1.0) -> nn.Module:
        match self:
            case EmbeddingDistance.euclidean:
                return nn.TripletMarginLoss(margin, reduction="sum", swap=True)
            case EmbeddingDistance.cosine:
                def cosine_distance(x1, x2):
                    return 1 - F.cosine_similarity(x1, x2)

                return nn.TripletMarginWithDistanceLoss(
                    distance_function=cosine_distance,
                    margin=margin,
                    reduction="sum",
                    swap=True,
                )
            case _:
                raise ValueError(f"Unknown distance metric {self}")


class EmbeddingConfig(ModelConfig):
    embedding_network_config: ModelConfig
    embedding_dimension: int

    EMBEDDING_NETWORK_KEY = "embedding_network"
    EMBEDDING_DIMENSION_KEY = "embedding_dimension"
    NORMALIZE_EMBEDDINGS_KEY = "normalize_embeddings"

    def __init__(
            self,
            embedding_network_config: ModelConfig,
            embedding_dimension: int,
            normalize_embeddings: bool,
            weights_path=None
    ):
        self.embedding_network_config = embedding_network_config
        self.embedding_dimension = embedding_dimension
        self.normalize_embeddings = normalize_embeddings
        super().__init__(weights_path=weights_path)

    def _get_model(self, num_classes: int = None) -> EmbeddingNetwork:
        embedding_network = self.embedding_network_config._get_model(
            self.embedding_dimension
        )
        return EmbeddingNetwork(embedding_network, self.normalize_embeddings)

    @property
    def name(self):
        return f"embedding({self.embedding_network_config.name},dim={self.embedding_dimension},n={self.normalize_embeddings})"

    def to_params_dict(self) -> dict[str, Any]:
        return {
            self.EMBEDDING_NETWORK_KEY: self.embedding_network_config._to_params_dict_with_type(),
            self.EMBEDDING_DIMENSION_KEY: self.embedding_dimension,
            self.NORMALIZE_EMBEDDINGS_KEY: self.normalize_embeddings,
        }

    @classmethod
    def from_params_dict(cls, params: dict[str, Any]) -> EmbeddingConfig:
        return cls(
            ModelConfig._from_params_dict_with_type(params[cls.EMBEDDING_NETWORK_KEY]),
            params[cls.EMBEDDING_DIMENSION_KEY],
            params[cls.NORMALIZE_EMBEDDINGS_KEY],
        )
