from collections.abc import Mapping
from copy import deepcopy
from typing import Optional

import yaml

from .default_config import DEFAULT_CONFIG


class AttrDict(dict):
    """
    A dictionary that allows attribute-style access and recursive wrapping.
    Example:
        cfg = AttrDict({'font': {'size': 14}})
        cfg.font.size == 14
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.update(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(f"'AttrDict' object has no attribute '{name}'") from e

    def __setattr__(self, name, value):
        self[name] = value

    def update(self, *args, **kwargs):
        """Override update to wrap nested dictionaries recursively."""
        data = dict(*args, **kwargs)
        for key, value in data.items():
            if isinstance(value, Mapping):
                self[key] = AttrDict(value)
            else:
                self[key] = value

    def to_dict(self):
        """Recursively convert AttrDict back to normal dict."""
        result = {}
        for key, value in self.items():
            if isinstance(value, AttrDict):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def __repr__(self):
        return f"AttrDict({dict.__repr__(self)})"


class Config:
    def __init__(self, yaml_path: Optional[str] = None):
        self.config = AttrDict(deepcopy(DEFAULT_CONFIG))
        if yaml_path:
            with open(yaml_path, "r") as f:
                user_config = yaml.safe_load(f)
                self._merge(self.config, user_config)

    def _merge(self, base: AttrDict, override: dict):
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                self._merge(base[key], value)
            else:
                base[key] = AttrDict(value) if isinstance(value, dict) else value

    def __getattr__(self, name):
        return getattr(self.config, name)

    def __getitem__(self, key):
        return self.config[key]

    def to_dict(self):
        return self.config.to_dict()

    def __repr__(self):
        return f"Config({self.config})"
