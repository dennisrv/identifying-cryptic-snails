from typing import Any

from torch import nn as nn

from src.models import ModelConfig


def test_subclass_adds_name_to_lookup_table():
    class TestSub(ModelConfig):
        @classmethod
        def from_params_dict(cls, params: dict[str, Any]):
            pass

        def _get_model(self, num_classes: int) -> nn.Module:
            pass

        def to_params_dict(self) -> dict[str, Any]:
            pass

        def __init__(self):
            super().__init__()

    assert TestSub.__name__ == "TestSub"

    assert len(ModelConfig._existing_configs_by_name) != 0
    assert TestSub in ModelConfig._existing_configs_by_name.values()
    assert "TestSub" in ModelConfig._existing_configs_by_name.keys()

    assert ModelConfig._existing_configs_by_name["TestSub"] == TestSub
