"""Host checks for the opt-in RLlib configuration conversion."""

from dataclasses import dataclass
from types import MappingProxyType

import pytest

from tools.rllib_config import torch_model_config


@pytest.mark.parametrize(
    "key",
    [
        "fcnet_activation",
        "head_fcnet_activation",
        "conv_activation",
        "hidden_layer_activation",
        "feature_net_activation",
        "inverse_net_activation",
        "forward_net_activation",
    ],
)
@pytest.mark.parametrize("name, expected", [("relu", "ReLU"), ("elu", "ELU"), ("silu", "SiLU")])
def test_explicit_activation_classes(key, name, expected):
    source = {key: name, "custom_name": name, "head_fcnet_hiddens": [64, 64]}
    converted = torch_model_config(source)
    assert converted == {**source, key: expected}
    assert source[key] == name
    assert torch_model_config(converted) == converted


@pytest.mark.parametrize("value", [None, "linear", "ReLU", "tanh", "custom", abs])
def test_unrelated_activation_preserved(value):
    source = {"fcnet_activation": value}
    assert torch_model_config(source) == source
    assert torch_model_config({}) == {}


def test_model_dataclass_keeps_user_objects_and_defaults():
    @dataclass(frozen=True)
    class Model:
        fcnet_kernel_initializer: object
        conv_activation: str = "relu"
        fcnet_activation: str = "tanh"

    marker = object()
    config = Model(marker)
    result = torch_model_config(config)
    assert result["fcnet_kernel_initializer"] is marker
    assert result["conv_activation"] == "ReLU"
    assert result["fcnet_activation"] == "tanh"
    assert config.conv_activation == "relu"


def test_read_only_settings_do_not_rewrite_nested_models():
    nested = {"fcnet_activation": "relu"}
    config = MappingProxyType({"custom_model_config": nested, "fcnet_activation": "silu"})
    result = torch_model_config(config)
    assert result["custom_model_config"] is nested
    assert nested["fcnet_activation"] == "relu"
    assert result["fcnet_activation"] == "SiLU"
    assert config["fcnet_activation"] == "silu"


@pytest.mark.parametrize("config", [None, "relu", object()])
def test_model_settings_required(config):
    with pytest.raises(TypeError):
        torch_model_config(config)
