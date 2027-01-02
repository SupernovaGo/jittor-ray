"""Driver-only configuration overrides. Keep official Ray files byte identical."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import is_dataclass
from unittest.mock import patch

from jittor_ray.rllib import torch_model_config


@contextmanager
def explicit_layer_names():
    from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
    from ray.rllib.algorithms.cql.cql import CQLConfig
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec

    changes = []

    def convert(config):
        if not (isinstance(config, Mapping) or is_dataclass(config)):
            return config
        converted = torch_model_config(config)
        edits = {}
        for key, val in converted.items():
            original = config[key] if isinstance(config, Mapping) else getattr(config, key)
            if isinstance(original, str) and original != val:
                edits[key] = [original, val]
        if edits:
            changes.append(edits)
            return converted
        return config

    rl_module = AlgorithmConfig.rl_module
    post = RLModuleSpec.__post_init__
    training = CQLConfig.training

    def module(self, *args, **kwargs):
        if "model_config" in kwargs:
            kwargs["model_config"] = convert(kwargs["model_config"])
        return rl_module(self, *args, **kwargs)

    def spec(self):
        post(self)
        self.model_config = convert(self.model_config)

    def train(self, *args, **kwargs):
        for field in ("q_model_config", "policy_model_config"):
            if field in kwargs:
                kwargs[field] = convert(kwargs[field])
        return training(self, *args, **kwargs)

    with (
        patch.object(AlgorithmConfig, "rl_module", module),
        patch.object(RLModuleSpec, "__post_init__", spec),
        patch.object(CQLConfig, "training", train),
    ):
        yield changes
