"""Refit the original winning configurations without repeating the grid search."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import aggregate_stages, load_data, split_data
from src.models import make_model
from src.two_stage import TwoStageClf
from src.visualization import confusion, correlation, distribution

OUT = ROOT / "reports" / "figures"
LABELS = ["Healthy", "Mild–Moderate", "Severe"]


def mlp(alpha: float):
    pipe, _ = make_model("MLP")
    return pipe.set_params(
        scaler=MinMaxScaler(),
        clf__activation="tanh",
        clf__alpha=alpha,
        clf__hidden_layer_sizes=(100,),
    )


def main():
    X, y = load_data()
    distribution(y, list("01234"), OUT / "original.png")
    distribution(aggregate_stages(y), LABELS, OUT / "aggregated.png")
    correlation(X, OUT / "correlation.png")
    train, test, a, b = split_data(X, y)
    binary, _ = make_model("XGBoost")
    binary.set_params(clf__max_depth=3, clf__learning_rate=0.1, clf__n_estimators=50)
    binary.fit(train, (a > 0).astype(int))
    system = TwoStageClf(mlp(0.1), mlp(0.01)).fit(train, aggregate_stages(a))
    for truth, pred, labels, title, file in [
        (
            (b > 0).astype(int),
            binary.predict(test),
            ["Healthy", "Disease"],
            "Stage 1 • XGBoost",
            "binary",
        ),
        (
            aggregate_stages(b),
            system.predict(test),
            LABELS,
            "End-to-end • MLP + MLP",
            "system",
        ),
    ]:
        print(title, pd.crosstab(truth, pred), sep="\n")
        confusion(truth, pred, labels, title, OUT / f"{file}.png")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
