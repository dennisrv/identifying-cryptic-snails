from collections import OrderedDict

from torch import nn

from src.models import ModelSpec
from src.models.model_spec import ModelWithEncoder


class ByolNetwork(ModelWithEncoder):
    def __init__(self, backbone_spec: ModelSpec,
                 embedding_dim: int, projection_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim
        self.hidden_dim = hidden_dim
        self.backbone_spec = backbone_spec
        self.online_network = nn.Sequential(OrderedDict([
            ('encoder', self._make_encoder()),
            ('projector', self._make_projector()),
            ('predictor', self._make_predictor())
        ]))
        self.target_network = nn.Sequential(OrderedDict([
            ('encoder', self._make_encoder()),
            ('projector', self._make_projector())
        ]))
        # for online_param, target_param in zip(self.online_network.parameters(), self.target_network.parameters()):
        #     target_param.data.copy_(online_param.data)
        for p in self.target_network.parameters():
            p.requires_grad = False

    def get_encoder(self) -> nn.Module:
        return self.online_network.encoder

    def _make_encoder(self):
        # return nn.Sequential(
        #     self.backbone_spec.get_feature_extractor(),
        #     nn.Flatten()
        # )
        return self.backbone_spec.build(n_outputs=self.embedding_dim)

    def mlp(self, in_features: int):
        return nn.Sequential(
            nn.Linear(in_features=in_features, out_features=self.hidden_dim),
            nn.BatchNorm1d(num_features=self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=self.hidden_dim, out_features=self.projection_dim)
        )

    def _make_projector(self):
        return self.mlp(in_features=self.embedding_dim)

    def _make_predictor(self):
        return self.mlp(in_features=self.projection_dim)


class ByolWrapperSpec(ModelSpec):
    def __init__(
            self,
            backbone_spec: ModelSpec,
            embedding_dim: int,
            projection_dim: int,
            hidden_dim: int,
            weights_path=None
    ):
        super().__init__(n_outputs=embedding_dim, weights_path=weights_path)
        self.backbone_spec = backbone_spec
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim
        self.hidden_dim = hidden_dim

    def _build_model(self) -> nn.Module:
        return ByolNetwork(
            backbone_spec=self.backbone_spec,
            embedding_dim=self.embedding_dim,
            projection_dim=self.projection_dim,
            hidden_dim=self.hidden_dim
        )

    @property
    def name(self):
        return f"byol_wrapper({self.backbone_spec.name},proj={self.projection_dim},hid={self.hidden_dim})"
