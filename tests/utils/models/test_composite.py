import pytest

from src.models import ModelConfig, EmbeddingConfig
from src.models import ResNetConfig
from src.models.embedding_classifier import EmbeddingClassifierConfig


@pytest.fixture
def composite_configurations():
    embedding_config = ResNetConfig(ResNetConfig.Size.rn18)
    return [
        EmbeddingConfig(
            embedding_network_config=embedding_config,
            embedding_dimension=32,
            normalize_embeddings=True,
        ),
        EmbeddingClassifierConfig(
            embedding_network_config=embedding_config,
            embedding_dimension=32,
            normalize_embeddings=True,
        )
    ]


def test_json_string_serialization(composite_configurations):
    for config in composite_configurations:
        conf_str = config.to_json()
        deserialized_config = ModelConfig.from_json(conf_str)

        assert type(deserialized_config) == type(config)
        assert type(deserialized_config.embedding_network_config) == type(config.embedding_network_config)
        assert deserialized_config.embedding_network_config.size == config.embedding_network_config.size
        assert deserialized_config.embedding_dimension == config.embedding_dimension
        assert deserialized_config.normalize_embeddings == config.normalize_embeddings


def test_json_file_serialization(composite_configurations, tmp_path):
    for config in composite_configurations:
        json_file_path = tmp_path / f"{config.name}.json"
        config.save_to_file(json_file_path)
        deserialized_config = ModelConfig.from_file(json_file_path)

        assert type(deserialized_config) == type(config)
        assert type(deserialized_config.embedding_network_config) == type(config.embedding_network_config)
        assert deserialized_config.embedding_network_config.size == config.embedding_network_config.size
        assert deserialized_config.embedding_dimension == config.embedding_dimension
        assert deserialized_config.normalize_embeddings == config.normalize_embeddings
