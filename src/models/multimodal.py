from __future__ import annotations

import torch
import torch.nn as nn

from src.models.backbone.backbone import BackboneSpec
from .model_spec import ModelSpec


class MultimodalNetwork(nn.Module):
    embedding_network: nn.Module
    image_embedding_dim: int
    num_tabular_features: int
    n_outputs: int

    def __init__(
            self,
            n_outputs: int,
            embedding_network: nn.Module,
            image_embedding_dim: int,
            num_tabular_features: int,
            n_numerical_features: int = 6,
            p_drop_image: float = 0.0,
            p_drop_tabular: float = 0.0,
    ):
        super().__init__()
        self.embedding_network = embedding_network
        self.image_embedding_dim = image_embedding_dim
        self.num_tabular_features = num_tabular_features
        self.p_drop_image = p_drop_image
        self.p_drop_tabular = p_drop_tabular
        n_upscaled_features = self.image_embedding_dim // 2
        self.upscale_head = nn.Sequential(
            nn.Linear(in_features=self.num_tabular_features, out_features=n_upscaled_features),
            nn.BatchNorm1d(num_features=n_upscaled_features),
            nn.SiLU(),
            nn.Dropout(p=0.2)
        )
        self.projection_head = nn.Sequential(
            nn.Linear(in_features=image_embedding_dim + n_upscaled_features,
                      out_features=image_embedding_dim),
            nn.SiLU(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=image_embedding_dim, out_features=n_outputs)
        )
        self.n_numerical_features = n_numerical_features
        self.feature_batch_norm = nn.BatchNorm1d(n_numerical_features)

    def forward(self, *x):
        """
        Can either put in a tuple of (image, features) or 2 parameters image, features
        """
        if len(x) == 1:
            x = x[0]
        image = x[0]
        features = x[1]
        embedding = self.embedding_network(image)
        features = torch.concat([
            self.feature_batch_norm(features[:, :self.n_numerical_features]),
            features[:, self.n_numerical_features:]
        ], dim=1)
        features = self.upscale_head(features)
        if self.training:
            embedding, features = self._apply_modality_dropout(embedding, features)
        embedding_with_features = torch.cat((embedding, features), dim=1)
        return self.projection_head(embedding_with_features)

    def _apply_modality_dropout(self, image_emb, tabular_emb):
        """Per-sample modality dropout: randomly zero one modality (post-encoding, before the concat)
        so the projection head cannot assume both branches are present. Never drops both modalities for
        the same sample. Zeroing happens after the tabular BatchNorm so it does not pollute running
        stats; applies only in training mode, so a saved model behaves identically at inference."""
        if self.p_drop_image == 0.0 and self.p_drop_tabular == 0.0:
            return image_emb, tabular_emb
        b, dev = image_emb.shape[0], image_emb.device
        drop_image = torch.rand(b, device=dev) < self.p_drop_image
        drop_tabular = torch.rand(b, device=dev) < self.p_drop_tabular
        # resolve "drop both" by randomly keeping exactly one modality
        conflict = drop_image & drop_tabular
        flip = torch.rand(b, device=dev) < 0.5
        drop_image = drop_image & ~(conflict & flip)
        drop_tabular = drop_tabular & ~(conflict & ~flip)
        image_emb = image_emb * (~drop_image).float().unsqueeze(1)
        tabular_emb = tabular_emb * (~drop_tabular).float().unsqueeze(1)
        return image_emb, tabular_emb


class MultimodalSpec(ModelSpec):

    def __init__(self, image_backbone: BackboneSpec, image_embedding_dim: int, num_tabular_features: int,
                 n_outputs: int = None, norm_outputs=False, weights_path=None,
                 p_drop_image: float = 0.0, p_drop_tabular: float = 0.0):
        super().__init__(n_outputs, weights_path)
        self.image_backbone = image_backbone
        self.image_embedding_dim = image_embedding_dim
        self.num_tabular_features = num_tabular_features
        self.norm_outputs = norm_outputs
        self.p_drop_image = p_drop_image
        self.p_drop_tabular = p_drop_tabular

    @property
    def name(self):
        return f"multimodal({self.image_backbone.name},emb={self.image_embedding_dim},feats={self.num_tabular_features})"

    def _build_model(self) -> MultimodalNetwork:
        embedding_network = self.image_backbone.build(
            n_outputs=self.image_embedding_dim,
            additional_projection_layers=0,
        )
        if self.num_tabular_features == 0:
            # workaround to get experiments on only images running
            # with a network with approx. same number of parameters
            return nn.Sequential(
                embedding_network,
                nn.Linear(in_features=self.image_embedding_dim, out_features=self.image_embedding_dim),
                nn.SiLU(),
                nn.Dropout(p=0.2),
                nn.Linear(in_features=self.image_embedding_dim, out_features=self.n_outputs)
            )
        return MultimodalNetwork(
            n_outputs=self.n_outputs,
            embedding_network=embedding_network,
            image_embedding_dim=self.image_embedding_dim,
            num_tabular_features=self.num_tabular_features,
            p_drop_image=self.p_drop_image,
            p_drop_tabular=self.p_drop_tabular,
        )
