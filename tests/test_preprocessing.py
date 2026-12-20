import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline

from src.data import (
    CorrelationSelector,
    aggregate_stages,
    select_features_by_correlation,
    split_data,
)
from src.models import make_model


def test_train_statistics_are_independent_of_holdout():
    train = pd.DataFrame({"a": [1, 2, np.nan, 4], "b": [0, 1, 2, 3]})
    pipe, _ = make_model("SVM")
    pipe.fit(train, [0, 0, 1, 1])
    for extreme in (-1e6, 1e6):
        pipe.predict(pd.DataFrame({"a": [extreme], "b": [np.nan]}))
        np.testing.assert_allclose(pipe["imputer"].statistics_, [2, 1.5])
        np.testing.assert_allclose(pipe["scaler"].mean_, [2.25, 1.5])


def test_fresh_preprocessing():
    a, _ = make_model("MLP")
    b, _ = make_model("SVM")
    for step in ("imputer", "scaler"):
        assert a[step] is not b[step]


def test_selection_ignores_holdout_correlation():
    X = pd.DataFrame({"signal": [3, 2, 1, 0, 4, 5], "spurious": [1, 0, 0, 1, 100, 200]})
    y = pd.Series(range(6))
    assert select_features_by_correlation(X.iloc[:4], y.iloc[:4]) == ["signal"]
    assert "spurious" in select_features_by_correlation(X, y)


def test_mapping():
    assert aggregate_stages(pd.Series(range(5))).tolist() == [0, 1, 1, 2, 2]


def test_stratification():
    y = pd.Series(np.repeat(range(5), [40, 24, 16, 12, 8]))
    train, test, a, b = split_data(y.to_frame(), y)
    assert (len(train), len(test)) == (75, 25)
    assert train.index.intersection(test.index).empty
    for part in (a, b):
        pd.testing.assert_series_equal(
            part.value_counts(normalize=True), y.value_counts(normalize=True)
        )


def test_pipeline_uses_fitted_columns_on_extreme_holdout():
    train = pd.DataFrame({"signal": [3, 2, 1, 0], "noise": [1, 0, 0, 1]})
    pipe = make_pipeline(CorrelationSelector())
    pipe.fit(train, pd.Series(range(4)))
    test = pd.DataFrame({"signal": [7, 7], "noise": [-1e9, 1e9]}, index=[4, 5])
    pd.testing.assert_frame_equal(pipe.transform(test), test[["signal"]])
    assert pipe[0].selected_features_ == ["signal"]


def test_pipeline_relearns_columns_in_each_fold():
    signal = [0, 0, 1, 1]
    noise = [0, 1, 1, 0]
    X = pd.DataFrame({"first": signal + noise, "second": noise + signal})
    pipe = make_pipeline(CorrelationSelector(), DummyClassifier())
    runs = cross_validate(pipe, X, pd.Series(signal * 2), cv=2, return_estimator=True)
    assert [model[0].selected_features_ for model in runs["estimator"]] == [
        ["second"],
        ["first"],
    ]
