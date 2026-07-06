"""MLflow tracking and Model Registry helpers.

configure points MLflow at the local SQLite store. registerModel logs a fitted
pipeline as a new version; promoteChampion tags the best version with an alias.
loadChampion resolves that alias at inference and falls back to the version with
the highest logged PR-AUC.
"""

from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

projectRoot = Path(__file__).resolve().parents[2]


def configure(mlflowCfg: dict) -> None:
    uri = mlflowCfg["tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        rel = uri.removeprefix("sqlite:///")
        uri = "sqlite:///" + (projectRoot / rel).resolve().as_posix()
    mlflow.set_tracking_uri(uri)

    name = mlflowCfg["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name,
                                 artifact_location=(projectRoot / "mlruns").as_uri())
    mlflow.set_experiment(name)


def registerModel(pipe, name: str) -> str:
    info = mlflow.sklearn.log_model(pipe, name="model",
                                    registered_model_name=name,
                                    serialization_format="cloudpickle")
    return info.registered_model_version


def promoteChampion(name: str, version: str, alias: str = "champion") -> None:
    MlflowClient().set_registered_model_alias(name, alias, version)


def bestVersion(name: str, metric: str = "pr_auc") -> str:
    client = MlflowClient()
    best, bestScore = None, float("-inf")
    for version in client.search_model_versions(f"name='{name}'"):
        run = client.get_run(version.run_id)
        score = run.data.metrics.get(metric)
        if score is not None and score > bestScore:
            best, bestScore = version.version, score
    if best is None:
        raise RuntimeError(f"No registered versions of {name!r} carry metric {metric!r}")
    return best


def loadChampion(mlflowCfg: dict):
    configure(mlflowCfg)
    name = mlflowCfg["registered_model"]
    alias = mlflowCfg.get("champion_alias", "champion")
    try:
        return mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    except Exception:
        return mlflow.sklearn.load_model(f"models:/{name}/{bestVersion(name)}")
