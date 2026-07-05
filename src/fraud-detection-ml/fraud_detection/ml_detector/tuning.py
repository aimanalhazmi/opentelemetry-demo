"""Optuna hyperparameter search for the XGBoost model, optimising validation
PR-AUC. Returns the best parameters to build the final estimator.
"""

import mlflow
import optuna
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)


def searchSpace(trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 700),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.5, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }


def tuneXgboost(makePipeline, base: dict, xTrain, yTrain, xVal, yVal,
                nTrials: int, timeout: int | None = None) -> dict:
    def objective(trial):
        params = {**base, **searchSpace(trial)}
        pipe = makePipeline(XGBClassifier(**params))
        pipe.fit(xTrain, yTrain)
        prob = pipe.predict_proba(xVal)[:, 1]
        score = average_precision_score(yVal, prob)
        with mlflow.start_run(nested=True, run_name=f"optuna_trial_{trial.number}"):
            mlflow.log_params(trial.params)
            mlflow.log_metric("val_pr_auc", score)
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=nTrials, timeout=timeout)
    print(f"Optuna best val PR-AUC={study.best_value:.3f}")
    return {**base, **study.best_params}
