import pytest
from torchvision import models

from src.models import ModelConfig
from src.models.pretrained import ResNetConfig, EfficientNetConfig, MobileNetConfig, PretrainedConvModelConfig


@pytest.fixture
def pretrained_configurations():
    return [ResNetConfig(ResNetConfig.Size.rn18), EfficientNetConfig(EfficientNetConfig.Size.s),
            MobileNetConfig(MobileNetConfig.Size.small)]


@pytest.fixture
def do_not_download_weights(monkeypatch):
    def do_not_download_weights(self):
        return getattr(models, self.name)(weights=None)

    monkeypatch.setattr(PretrainedConvModelConfig, "_get_pretrained_model", do_not_download_weights)


def test_initialization(do_not_download_weights):
    for model_config_type in [ResNetConfig, EfficientNetConfig, MobileNetConfig]:
        configs = [model_config_type(s) for s in model_config_type.Size]
        configs_with_batch_norm = [model_config_type(s, use_batch_norm=True) for s in model_config_type.Size]
        for config in configs:
            model = config._get_model(num_classes=10)
            assert model is not None
            named_children = list(model.named_children())
            assert len(named_children) == 3
            assert named_children[0][0] != "batch_norm"

        for config in configs_with_batch_norm:
            model = config._get_model(num_classes=10)
            assert model is not None
            named_children = list(model.named_children())
            assert len(named_children) == 4
            assert named_children[0][0] == "batch_norm"


def test_json_string_serialization(pretrained_configurations):
    for config in pretrained_configurations:
        conf_str = config.to_json()
        deserialized_config = ModelConfig.from_json(conf_str)

        assert type(deserialized_config) == type(config)
        assert deserialized_config.size == config.size


def test_json_file_serialization(pretrained_configurations, tmp_path):
    for config in pretrained_configurations:
        json_file_path = tmp_path / f"{config.name}.json"
        config.save_to_file(json_file_path)
        deserialized_config = ModelConfig.from_file(json_file_path)

        assert type(deserialized_config) == type(config)
        assert deserialized_config.size == config.size
