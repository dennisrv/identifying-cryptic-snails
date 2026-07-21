from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from .model_spec import ModelSpec, ModelWithEncoder


class EmbeddingNetwork(ModelWithEncoder):
    embedding_network: nn.Module
    normalize: bool

    def __init__(self, embedding_network: nn.Module, normalize=False):
        super(EmbeddingNetwork, self).__init__()
        self.embedding_network = embedding_network
        self.normalize = normalize

    def get_encoder(self) -> nn.Module:
        return self.embedding_network

    def forward(self, x):
        return self.get_embedding(x)

    def get_embedding(self, x):
        emb = self.embedding_network(x)
        if self.normalize:
            emb = F.normalize(emb)
        return emb

    def get_embeddings(self, *els):
        return (self.get_embedding(el) for el in els)


class EmbeddingSpec(ModelSpec):
    backbone_spec: ModelSpec

    def __init__(
            self,
            embedding_dim: int,
            backbone_spec: ModelSpec,
            normalize_embeddings: bool,
            weights_path=None
    ):
        super().__init__(n_outputs=embedding_dim, weights_path=weights_path)
        self.embedding_dim = embedding_dim
        self.backbone_spec = backbone_spec
        self.normalize_embeddings = normalize_embeddings

    def _build_model(self) -> EmbeddingNetwork:
        backbone_network = self.backbone_spec.build(n_outputs=self.embedding_dim)
        return EmbeddingNetwork(backbone_network, self.normalize_embeddings)

    @property
    def name(self):
        return f"embedding({self.backbone_spec.name},dim={self.embedding_dim},n={self.normalize_embeddings})"
