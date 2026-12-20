"""Model selection and evaluation without presentation logic."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV

from .models import make_model


def metrics(y: pd.Series, pred: np.ndarray) -> dict[str, float]:
    """Return fractions for a single prediction task."""
    return {
        "Accuracy": accuracy_score(y, pred),
        "BalancedAcc": balanced_accuracy_score(y, pred),
        "MacroF1": f1_score(y, pred, average="macro", zero_division=0),
    }


class ModelManager:
    """Manage one tuned estimator and its timing information."""

    def __init__(self, name: str, quick: bool = False, jobs: int = 1) -> None:
        self.name = name
        pipe, grid = make_model(name, quick)
        self.search = GridSearchCV(
            pipe,
            grid,
            cv=5,
            scoring="balanced_accuracy",
            n_jobs=jobs,
            error_score="raise",
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ModelManager":
        """Time the search including refitting on all training rows."""
        start = perf_counter()
        self.search.fit(X, y)
        self.training_time = perf_counter() - start
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using the refitted pipeline."""
        return self.search.predict(X)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Collect test metrics and search metadata."""
        start = perf_counter()
        pred = self.predict(X)
        elapsed = perf_counter() - start
        return dict(
            Model=self.name,
            CV_Score=self.search.best_score_,
            Training_Time=self.training_time,
            Test_Time=elapsed,
            Best_Params=self.search.best_params_,
            **{"Test_" + k: v for k, v in metrics(y, pred).items()},
        )
