from collections import OrderedDict

from torch import nn

from src.models import ModelSpec
from src.models.model_spec import ModelWithEncoder, LpNormLayer


class DinoNetwork(ModelWithEncoder):
    def __init__(self, backbone_spec: ModelSpec,
                 embedding_dim: int, bottleneck_dim: int, prediction_dim: int,
                 hidden_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.bottleneck_dim = bottleneck_dim
        self.hidden_dim = hidden_dim
        self.prediction_dim = prediction_dim
        self.backbone_spec = backbone_spec
        self.student = nn.Sequential(OrderedDict([
            ('encoder', self._make_encoder()),
            ('predictor', self._dino_head(norm=False))
        ]))
        self.teacher = nn.Sequential(OrderedDict([
            ('encoder', self._make_encoder()),
            ('predictor', self._dino_head(norm=True))
        ]))
        # for online_param, target_param in zip(self.online_network.parameters(), self.target_network.parameters()):
        #     target_param.data.copy_(online_param.data)
        for p in self.teacher.parameters():
            p.requires_grad = False

    def get_encoder(self):
        return self.student.encoder

    def _make_encoder(self):
        return self.backbone_spec.build(n_outputs=self.embedding_dim)

    def _dino_head(self, norm):
        net = nn.Sequential(
            nn.Linear(self.embedding_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.bottleneck_dim),
            LpNormLayer(p=2, dim=-1)
        )
        last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(self.bottleneck_dim, self.prediction_dim, bias=False))
        last_layer.parametrizations.weight.original0.data.fill_(1)
        if norm:
            last_layer.parametrizations.weight.requires_grad = False
        net.append(last_layer)

        return net


class DinoWrapperSpec(ModelSpec):
    def __init__(
            self,
            backbone_spec: ModelSpec,
            embedding_dim: int,
            hidden_dim: int,
            bottleneck_dim: int,
            prediction_dim: int,
            weights_path=None
    ):
        super().__init__(n_outputs=embedding_dim, weights_path=weights_path)
        self.backbone_spec = backbone_spec
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.prediction_dim = prediction_dim

    def _build_model(self) -> nn.Module:
        return DinoNetwork(
            backbone_spec=self.backbone_spec,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            bottleneck_dim=self.bottleneck_dim,
            prediction_dim=self.prediction_dim,
        )

    @property
    def name(self):
        return f"dino_wrapper({self.backbone_spec.name},h={self.hidden_dim},b={self.bottleneck_dim},p={self.prediction_dim})"
