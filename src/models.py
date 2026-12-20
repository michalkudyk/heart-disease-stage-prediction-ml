"""Independent pipelines and search spaces from the academic experiments."""

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

FAMILIES = ("SVM", "MLP", "XGBoost", "NaiveBayes", "RandomForest", "ExtraTrees")


def make_model(name: str, quick: bool = False) -> tuple[Pipeline, dict]:
    """Build fresh transformers and a grid for one family."""
    scales = [StandardScaler(), MinMaxScaler()]
    if name == "SVM":
        clf = SVC(random_state=42)
        grid = {
            "scaler": scales,
            "clf__C": [0.1, 1, 10],
            "clf__kernel": ["linear", "rbf"],
            "clf__gamma": ["scale", "auto"],
            "clf__class_weight": ["balanced"],
        }
    elif name == "MLP":
        clf = MLPClassifier(random_state=42, max_iter=2000)
        grid = {
            "clf__hidden_layer_sizes": [(100,), (64, 32), (100, 50)],
            "clf__activation": ["relu", "tanh"],
            "clf__alpha": [0.0001, 0.01, 0.1],
            "clf__solver": ["adam"],
            "scaler": scales,
        }
    elif name == "NaiveBayes":
        clf = GaussianNB()
        grid = {"scaler": scales, "clf__var_smoothing": [1e-9, 1e-8, 1e-7]}
    elif name == "XGBoost":
        from xgboost import XGBClassifier

        clf = XGBClassifier(random_state=42, eval_metric="mlogloss", n_jobs=1)
        grid = {
            "clf__n_estimators": [50, 100, 150],
            "clf__learning_rate": [0.01, 0.1, 0.2],
            "clf__max_depth": [3, 5],
        }
    elif name in ("RandomForest", "ExtraTrees"):
        forest = name == "RandomForest"
        clf = (RandomForestClassifier if forest else ExtraTreesClassifier)(
            random_state=42
        )
        grid = {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [10, 15, None] if forest else [None, 10, 15],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__class_weight": ["balanced", "balanced_subsample"],
        }
    else:
        raise ValueError(f"Unknown family: {name}")
    if quick:
        grid = {k: v[:1] for k, v in grid.items()}
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    ), grid
