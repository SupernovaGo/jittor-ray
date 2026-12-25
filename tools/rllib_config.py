"""Explicit activation classes for Ray 2.48 Torch model configurations."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass


def torch_model_config(config) -> dict:
    """Copy flat RLlib model settings and disambiguate function/layer names."""
    if isinstance(config, Mapping):
        result = dict(config)
    elif is_dataclass(config) and not isinstance(config, type):
        result = {field.name: getattr(config, field.name) for field in fields(config)}
    else:
        raise TypeError("Expected a model configuration mapping or dataclass instance")
    layers = {"relu": "ReLU", "elu": "ELU", "silu": "SiLU"}
    for field in (
        "fcnet_activation",
        "head_fcnet_activation",
        "conv_activation",
        "hidden_layer_activation",
        "feature_net_activation",
        "inverse_net_activation",
        "forward_net_activation",
    ):
        value = result.get(field)
        if isinstance(value, str) and value in layers:
            result[field] = layers[value]
    return result
