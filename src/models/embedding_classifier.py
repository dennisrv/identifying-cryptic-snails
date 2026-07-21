from __future__ import annotations

import torch.nn as nn

from .model_spec import ModelSpec, ModelWithEncoder
from .temperature import TemperatureScaler


class EmbeddingClassifierNetwork(ModelWithEncoder):
    embedding_network: nn.Module
    normalize: bool
    n_outputs: int

    def __init__(
            self,
            n_outputs: int,
            embedding_network: nn.Module,
            embedding_dim: int,
            temperature_scaling: bool = False,
    ):
        super().__init__()
        self.n_outputs = n_outputs
        self.embedding_dim = embedding_dim
        self.embedding_network = embedding_network
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(num_features=self.embedding_dim),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=self.embedding_dim, out_features=self.n_outputs),
        )
        # post-hoc calibration layer (Guo et al. 2017). A no-op (T=1) until fitted on the validation
        # set; the fitted value lives in the state_dict, so a reloaded model is calibrated automatically.
        # ``get_embedding``/``get_encoder`` bypass it, so the embedding space (and kNN probe) is unaffected.
        self.temperature = TemperatureScaler() if temperature_scaling else nn.Identity()

    def get_encoder(self):
        return self.embedding_network

    def forward(self, x):
        embedding = self.embedding_network(x)
        return self.temperature(self.classifier(embedding))


class EmbeddingClassifierSpec(ModelSpec):

    def __init__(self, embedding_spec: ModelSpec, embedding_dim: int = None, n_outputs: int = None,
                 temperature_scaling: bool = False, weights_path=None) -> None:
        super().__init__(n_outputs, weights_path)
        self.embedding_spec = embedding_spec
        self.embedding_dim = embedding_dim
        self.temperature_scaling = temperature_scaling

    def _build_model(self) -> EmbeddingClassifierNetwork:
        embedding_network = self.embedding_spec.build(n_outputs=self.embedding_dim)

        return EmbeddingClassifierNetwork(
            n_outputs=self.n_outputs,
            embedding_network=embedding_network,
            embedding_dim=self.embedding_dim,
            temperature_scaling=self.temperature_scaling,
        )

    @property
    def name(self):
        return f"embedding_classifier({self.embedding_spec.name})"
