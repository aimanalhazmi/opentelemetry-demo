"""Load the YAML config that drives training, tracking, and serving."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from fraud_shared.dataset import splitsDir

defaultPath = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass
class Config:
    mlflow: dict
    data: dict
    features: dict
    training: dict
    hyperparameters: dict
    optuna: dict
    serving: dict

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        source = Path(path or defaultPath)
        raw = yaml.safe_load(source.read_text()) or {}
        return cls(**{name: raw.get(name, {}) for name in cls.__dataclass_fields__})

    def split(self, name: str) -> str:
        return self.data.get(name) or str(splitsDir / f"{name}.jsonl")

    @property
    def mode(self) -> str:
        return self.features.get("mode", "extended")
