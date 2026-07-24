"""Manually export the mlflow champion to the serving model file.

Training already exports the champion automatically (see train.py). Use this
only to re-export without retraining, e.g. after moving the `champion` alias.
Run on the machine that trained, where mlflow's local artifact paths are valid.

    uv run python export_serving_model.py        # -> serving_model.joblib
"""

import os

import joblib

from fraud_detection.config import Config
from fraud_detection.ml_detector import registry


def main() -> None:
    model = registry.loadChampion(Config.load().mlflow)
    out = os.environ.get("EXPORT_PATH", str(registry.projectRoot / "serving_model.joblib"))
    joblib.dump(model, out)
    print(f"exported champion -> {out}")


if __name__ == "__main__":
    main()
