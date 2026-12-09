"""Classical baselines (fitted on the last flow of each window, or on the flattened window)."""
from __future__ import annotations

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


def build_classical(name: str, params: dict, seed: int = 0):
    p = dict(params or {})
    if name == "logreg":
        return LogisticRegression(random_state=seed, **p)
    if name == "dtree":
        return DecisionTreeClassifier(random_state=seed, **p)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, **p)
    if name == "extratrees":
        return ExtraTreesClassifier(random_state=seed, **p)
    if name == "mlp":
        p["hidden_layer_sizes"] = tuple(p.get("hidden_layer_sizes", (128, 64)))
        return MLPClassifier(random_state=seed, **p)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=-1, **p)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(random_state=seed, **p)
    if name == "catboost":
        from catboost import CatBoostClassifier  # optional dependency

        return CatBoostClassifier(random_seed=seed, verbose=0, **p)
    raise ValueError(name)


TREE_MODELS = {"dtree", "rf", "extratrees", "xgboost", "lightgbm", "catboost"}
