"""Hierarchical classification with independent component evaluation."""

from typing import Protocol

import numpy as np
import pandas as pd

from .manager import metrics


class Classifier(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> object: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


class TwoStageClf:
    """Route predictions through two independent classifiers."""

    def __init__(self, stage1: Classifier, stage2: Classifier) -> None:
        self.stage1, self.stage2 = stage1, stage2

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TwoStageClf":
        sick = y > 0
        self.stage1.fit(X, sick.astype(int))
        self.stage2.fit(X.loc[sick], y.loc[sick])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Only rows flagged positive reach the severity model."""
        mask = np.asarray(self.stage1.predict(X)) == 1
        pred = np.zeros(len(X), dtype=int)
        if mask.any():
            pred[mask] = self.stage2.predict(X.loc[mask])
        return pred

    def evaluate_stage2_on_true_sick(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Bypass the gate to measure severity performance independently."""
        sick = y > 0
        return metrics(y.loc[sick], self.stage2.predict(X.loc[sick]))

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Score every row, including errors introduced by the gate."""
        scores = metrics(y, self.predict(X))
        return {
            "Stage1": getattr(self.stage1, "name", type(self.stage1).__name__),
            "Stage2": getattr(self.stage2, "name", type(self.stage2).__name__),
            "System_Global_Accuracy[%]": 100 * scores["Accuracy"],
            "System_BalancedAcc[%]": 100 * scores["BalancedAcc"],
            "System_MacroF1[%]": 100 * scores["MacroF1"],
        }
