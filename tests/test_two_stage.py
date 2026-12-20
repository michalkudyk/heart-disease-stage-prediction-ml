from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.two_stage import TwoStageClf

X = pd.DataFrame({"feature": [4, 5, 6, 7]}, index=[9, 2, 8, 1])
Y = pd.Series([0, 2, 0, 1], index=X.index)


def test_routing_preserves_positions():
    gate, stage = Mock(), Mock()
    gate.predict.return_value = np.array([1, 0, 0, 1])
    stage.predict.return_value = np.array([2, 1])
    np.testing.assert_array_equal(TwoStageClf(gate, stage).predict(X), [2, 0, 0, 1])
    pd.testing.assert_frame_equal(stage.predict.call_args.args[0], X.iloc[[0, 3]])


def test_no_predicted_positives():
    gate, stage = Mock(), Mock()
    gate.predict.return_value = np.zeros(4)
    np.testing.assert_array_equal(TwoStageClf(gate, stage).predict(X), np.zeros(4))
    stage.predict.assert_not_called()


def test_positive_training_only():
    gate, stage = Mock(), Mock()
    TwoStageClf(gate, stage).fit(X, Y)
    pd.testing.assert_series_equal(gate.fit.call_args.args[1], (Y > 0).astype(int))
    rows, labels = stage.fit.call_args.args
    pd.testing.assert_frame_equal(rows, X.iloc[[1, 3]])
    pd.testing.assert_series_equal(labels, Y.iloc[[1, 3]])


def test_isolated_stage_bypasses_gate():
    gate, stage = Mock(), Mock()
    stage.predict.return_value = np.array([2, 1])
    assert TwoStageClf(gate, stage).evaluate_stage2_on_true_sick(X, Y)["Accuracy"] == 1
    gate.predict.assert_not_called()
    pd.testing.assert_frame_equal(stage.predict.call_args.args[0], X.iloc[[1, 3]])
