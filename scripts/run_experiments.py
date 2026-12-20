"""Run original model comparisons, sharing identical fits across scenarios."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import parallel_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import (
    aggregate_stages,
    load_data,
    select_features_by_correlation,
    split_data,
)
from src.manager import ModelManager
from src.models import FAMILIES
from src.two_stage import TwoStageClf

PAIRS = [
    ("RandomForest", "SVM"),
    ("XGBoost", "RandomForest"),
    ("NaiveBayes", "ExtraTrees"),
    ("SVM", "SVM"),
    ("MLP", "SVM"),
    ("RandomForest", "MLP"),
]


def run(quick: bool, jobs: int) -> None:
    train, test, original_train, original_test = split_data(*load_data())
    selected = select_features_by_correlation(train, original_train)
    folder = ROOT / "reports" / ("quick" if quick else "")
    folder.mkdir(parents=True, exist_ok=True)
    results, systems = [], []
    for subset in ("all", "selected"):
        X_train, X_test = (
            (train, test) if subset == "all" else (train[selected], test[selected])
        )
        gates = {}
        for classes in [3, 5] if subset == "all" else [3]:
            y_train, y_test = (
                (aggregate_stages(original_train), aggregate_stages(original_test))
                if classes == 3
                else (original_train, original_test)
            )
            pairs = PAIRS + [
                ("MLP", "MLP") if classes == 3 else ("RandomForest", "RandomForest")
            ]
            stages = {}
            context = {"Features": subset, "Classes": classes}
            for name in FAMILIES:
                print(subset, classes, name, flush=True)

                flat = ModelManager(name, quick, jobs).fit(X_train, y_train)
                results.append(
                    {**context, "Task": "flat", **flat.evaluate(X_test, y_test)}
                )
                if any(first == name for first, _ in pairs) and name not in gates:
                    gates[name] = ModelManager(name, quick, jobs).fit(
                        X_train, (y_train > 0).astype(int)
                    )
                    results.append(
                        dict(
                            Features=subset,
                            Classes=2,
                            Task="binary",
                            **gates[name].evaluate(X_test, (y_test > 0).astype(int)),
                        )
                    )
                if any(second == name for _, second in pairs):
                    stages[name] = ModelManager(name, quick, jobs).fit(
                        X_train.loc[y_train > 0], y_train[y_train > 0]
                    )
                    results.append(
                        {
                            **context,
                            "Task": "stage2_true_sick",
                            **stages[name].evaluate(
                                X_test.loc[y_test > 0], y_test[y_test > 0]
                            ),
                        }
                    )
            for first, second in pairs:
                system = TwoStageClf(gates[first], stages[second])
                systems.append(
                    dict(
                        Features=subset,
                        Classes=classes,
                        Training_Time=gates[first].training_time
                        + stages[second].training_time,
                        **system.evaluate(X_test, y_test),
                    )
                )
            pd.DataFrame(results).to_csv(
                folder / "models.csv", index=False, float_format="%.6f"
            )
            pd.DataFrame(systems).to_csv(
                folder / "systems.csv", index=False, float_format="%.4f"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="Use one candidate per family"
    )
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        run(args.quick, args.jobs)
