"""Train the configured models, pick the best on the validation split, log
everything to MLflow, and register the best model as the champion. Each model runs
in the pipeline DictVectorizer -> StandardScaler -> SMOTE -> estimator.

  uv run python -m fraud_detection.ml_detector.train
  uv run python -m fraud_detection.ml_detector.train --limit 20000
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler

from fraud_detection.config import Config
from fraud_detection.features import featurize
from fraud_detection.ml_detector import models as zoo
from fraud_detection.ml_detector import registry, reporting
from fraud_detection.ml_detector.tuning import tuneXgboost

reportsDir = Path(__file__).resolve().parents[2] / "reports"


def load(path: str, mode: str, limit: int | None = None):
    features, labels = [], []
    with open(path) as handle:
        for line in handle:
            if limit is not None and len(labels) >= limit:
                break
            record = json.loads(line)
            features.append(featurize(record, mode))
            labels.append(1 if record["label"] == "fraud" else 0)
    return features, labels


def makePipeline(estimator) -> Pipeline:
    return Pipeline([
        ("vec", DictVectorizer(sparse=True)),
        ("scaler", StandardScaler(with_mean=False)),
        ("smote", SMOTE(random_state=42)),
        ("clf", estimator),
    ])


def saveReports(rows, curves, best, yVal, threshold, outDir):
    outDir.mkdir(parents=True, exist_ok=True)
    (outDir / "metrics.json").write_text(json.dumps(rows, indent=2))
    (outDir / f"classification_{best}.txt").write_text(
        reporting.classificationText(yVal, curves[best], threshold))
    roc = reporting.saveRoc(curves, yVal, outDir / "roc.png")
    pr = reporting.savePr(curves, yVal, outDir / "pr.png")
    cm = reporting.saveConfusion(best, yVal, curves[best],
                                 outDir / f"confusion_{best}.png", threshold)
    return [outDir / "metrics.json", outDir / f"classification_{best}.txt", roc, pr, cm]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None, help="cap training rows")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    mode = cfg.mode
    jobs = cfg.training.get("jobs", 2)
    threshold = cfg.training.get("threshold", 0.5)
    selectMetric = cfg.training.get("select_metric", "pr_auc")
    outDir = reportsDir / mode

    xTrain, yTrain = load(cfg.split("train"), mode, args.limit)
    xVal, yVal = load(cfg.split("val"), mode)
    import numpy as np
    yValArr = np.asarray(yVal)
    positives = sum(yTrain) or 1
    spw = (len(yTrain) - positives) / positives
    print(f"Features={mode} | training on {len(yTrain)} rows, validating on {len(yVal)} "
          f"(jobs={jobs}, torch={zoo.torchAvailable})")

    registry.configure(cfg.mlflow)
    with mlflow.start_run(run_name=f"train_{mode}"):
        mlflow.log_params({"mode": mode, "threshold": threshold, "jobs": jobs,
                           "train_rows": len(yTrain), "select_metric": selectMetric})

        override = None
        if cfg.optuna.get("enabled"):
            base = zoo.xgboostParams(cfg.hyperparameters, jobs, spw)
            override = tuneXgboost(makePipeline, base, xTrain, yTrain, xVal, yValArr,
                                   cfg.optuna.get("n_trials", 30), cfg.optuna.get("timeout"))
            mlflow.log_params({f"xgb_{k}": v for k, v in override.items()})

        rows, curves, fitted = [], {}, {}
        for name, estimator in zoo.buildEstimators(
                cfg.training.get("models", []), cfg.hyperparameters, jobs, spw, override).items():
            pipe = makePipeline(estimator)
            pipe.fit(xTrain, yTrain)
            prob = pipe.predict_proba(xVal)[:, 1]
            row = reporting.evaluate(name, yValArr, prob, threshold)
            rows.append(row); curves[name] = prob; fitted[name] = pipe
            with mlflow.start_run(nested=True, run_name=name):
                mlflow.log_metrics({k: v for k, v in row.items() if k != "model"})
            print(f"  {name:14s} PR-AUC={row['pr_auc']:.3f} "
                  f"ROC-AUC={row['roc_auc']:.3f} F1={row['f1']:.3f}")

        rows.sort(key=lambda r: r[selectMetric], reverse=True)
        best = rows[0]["model"]
        print(f"\nBest model by {selectMetric}: {best}")

        artifacts = saveReports(rows, curves, best, yValArr, threshold, outDir)
        for path in artifacts:
            mlflow.log_artifact(str(path), artifact_path="reports")
        mlflow.log_metrics({k: v for k, v in rows[0].items() if k != "model"})

        version = registry.registerModel(fitted[best], cfg.mlflow["registered_model"])
        registry.promoteChampion(cfg.mlflow["registered_model"], version,
                                 cfg.mlflow.get("champion_alias", "champion"))
        print(f"Registered {cfg.mlflow['registered_model']} v{version} as champion")

        # Export the champion as a portable file so the serving container loads it
        # directly (MODEL_PATH) without needing the mlflow registry at serve time.
        servingPath = registry.projectRoot / "serving_model.joblib"
        joblib.dump(fitted[best], servingPath)
        print(f"Exported serving model -> {servingPath}")
        print(f"Reports -> {outDir}/")


if __name__ == "__main__":
    main()
