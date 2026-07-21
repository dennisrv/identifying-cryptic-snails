from typing import Any

from torch import nn as nn

from src.models import ModelSpec


def test_subclass_adds_name_to_lookup_table():
    class TestSub(ModelSpec):
        @classmethod
        def from_params_dict(cls, params: dict[str, Any]):
            pass

        def _build_model(self, num_classes: int) -> nn.Module:
            pass

        def to_params_dict(self) -> dict[str, Any]:
            pass

        def __init__(self):
            super().__init__()

    assert TestSub.__name__ == "TestSub"

    assert len(ModelSpec._existing_configs_by_name) != 0
    assert TestSub in ModelSpec._existing_configs_by_name.values()
    assert "TestSub" in ModelSpec._existing_configs_by_name.keys()

    assert ModelSpec._existing_configs_by_name["TestSub"] == TestSub
