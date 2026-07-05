"""Model families for the ML detector, built from the config hyperparameters:
logreg, random forest, xgboost, a stacking ensemble, and an optional PyTorch MLP.
Each is a bare estimator that train.py wraps in the shared pipeline.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

try:
    import torch
    from torch import nn
    torchAvailable = True
except ImportError:
    torchAvailable = False


def xgboostParams(hyper: dict, jobs: int, scalePosWeight: float) -> dict:
    return {**hyper.get("xgboost", {}), "n_jobs": jobs,
            "scale_pos_weight": scalePosWeight}


def baseEstimators(hyper: dict, jobs: int, scalePosWeight: float) -> dict:
    return {
        "logreg": LogisticRegression(**hyper.get("logreg", {})),
        "random_forest": RandomForestClassifier(n_jobs=jobs,
                                                **hyper.get("random_forest", {})),
        "xgboost": XGBClassifier(**xgboostParams(hyper, jobs, scalePosWeight)),
    }


def stackingEnsemble(base: dict) -> StackingClassifier:
    return StackingClassifier(
        estimators=list(base.items()),
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3, n_jobs=1, stack_method="predict_proba")


def buildEstimators(names: list, hyper: dict, jobs: int, scalePosWeight: float,
                    xgboostOverride: dict | None = None) -> dict:
    base = baseEstimators(hyper, jobs, scalePosWeight)
    if xgboostOverride is not None:
        base["xgboost"] = XGBClassifier(**xgboostOverride)
    estimators = {}
    for name in names:
        if name == "ensemble":
            estimators["ensemble"] = stackingEnsemble(base)
        elif name == "torch_mlp" and torchAvailable:
            estimators["torch_mlp"] = TorchMLPClassifier()
        elif name in base:
            estimators[name] = base[name]
    return estimators


if torchAvailable:

    class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
        """Small feed-forward net (ReLU + BatchNorm + Dropout), sklearn-compatible."""

        def __init__(self, hidden=(128, 64), epochs=30, batchSize=256,
                     lr=1e-3, dropout=0.3, seed=42):
            self.hidden = hidden
            self.epochs = epochs
            self.batchSize = batchSize
            self.lr = lr
            self.dropout = dropout
            self.seed = seed

        def build(self, inputDim: int) -> "nn.Module":
            layers, prev = [], inputDim
            for width in self.hidden:
                layers += [nn.Linear(prev, width), nn.ReLU(),
                           nn.BatchNorm1d(width), nn.Dropout(self.dropout)]
                prev = width
            layers += [nn.Linear(prev, 1), nn.Sigmoid()]
            return nn.Sequential(*layers)

        def fit(self, x, y):
            torch.manual_seed(self.seed)
            x = np.asarray(x, dtype=np.float32)
            y = np.asarray(y, dtype=np.float32)
            self.classes = np.array([0, 1])
            self.net = self.build(x.shape[1])
            optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
            lossFn = nn.BCELoss()
            inputs = torch.from_numpy(x)
            target = torch.from_numpy(y).view(-1, 1)

            self.net.train()
            for _ in range(self.epochs):
                order = torch.randperm(len(x))
                for start in range(0, len(x), self.batchSize):
                    idx = order[start:start + self.batchSize]
                    if len(idx) < 2:
                        continue
                    optimizer.zero_grad()
                    loss = lossFn(self.net(inputs[idx]), target[idx])
                    loss.backward()
                    optimizer.step()
            return self

        def predict_proba(self, x):
            x = np.asarray(x, dtype=np.float32)
            self.net.eval()
            with torch.no_grad():
                prob = self.net(torch.from_numpy(x)).numpy().ravel()
            return np.column_stack([1.0 - prob, prob])

        def predict(self, x):
            return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)

else:
    TorchMLPClassifier = None
