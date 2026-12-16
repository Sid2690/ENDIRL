"""Configuration loading. Every tunable lives in config.yaml, not in code.

Also defines the repo, data and output paths shared by the other modules.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "outputs"
CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass
class Config:
    """Nested dict wrapper — keeps attribute access without a schema per section."""

    dam: dict[str, Any] = field(default_factory=dict)
    env: dict[str, Any] = field(default_factory=dict)
    reward: dict[str, Any] = field(default_factory=dict)
    inflow: dict[str, Any] = field(default_factory=dict)
    forecast: dict[str, Any] = field(default_factory=dict)
    demand: dict[str, Any] = field(default_factory=dict)
    flood: dict[str, Any] = field(default_factory=dict)
    train: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str = CONFIG_PATH) -> "Config":
        """Read a YAML config, ignoring unknown top-level sections.

        Args:
            path: path to the YAML file.

        Returns:
            A Config holding each known section as a dict.
        """
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})


def load_config(path: Path | str = CONFIG_PATH) -> Config:
    """Load the project config.

    Args:
        path: path to the YAML file.

    Returns:
        A Config holding each known section as a dict.
    """
    return Config.load(path)
