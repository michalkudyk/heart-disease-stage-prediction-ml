"""Cleveland data and split-preserving transformations."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted, validate_data
from ucimlrepo import fetch_ucirepo


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    data = fetch_ucirepo(id=45).data
    return data.features, data.targets["num"].astype(int)


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split on original labels before any aggregation."""
    return tuple(train_test_split(X, y, test_size=0.25, random_state=42, stratify=y))


def aggregate_stages(y: pd.Series) -> pd.Series:
    return y.map({0: 0, 1: 1, 2: 1, 3: 2, 4: 2}).astype(int)


def select_features_by_correlation(
    X_train: pd.DataFrame, y_train: pd.Series, threshold: float = 0.2
) -> list[str]:
    """Return column names passing the strict absolute Pearson cutoff."""
    scores = X_train.corrwith(y_train).abs()
    return scores.index[scores > threshold].tolist()


class CorrelationSelector(TransformerMixin, BaseEstimator):
    """Learn a Pearson filter on each training fold of a DataFrame pipeline."""

    def __init__(self, threshold: float = 0.2):
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CorrelationSelector":
        """Match labels positionally, as in scikit-learn, and retain column names."""
        validate_data(self, X, y, skip_check_array=True)
        target = pd.Series(list(y), index=X.index)
        selected = select_features_by_correlation(X, target, self.threshold)
        if not selected:
            raise ValueError("No features exceeded the correlation threshold.")
        self.selected_features_ = selected
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted subset without recalculating correlations."""
        check_is_fitted(self, "selected_features_")
        validate_data(self, X, reset=False, skip_check_array=True)
        return X.loc[:, self.selected_features_]
