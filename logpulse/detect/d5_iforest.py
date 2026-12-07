"""D5 - IsolationForest on log(1 + counts): units that are easy to isolate from the rest are unusual.
Score = -score_samples (higher = more anomalous). Explained with SHAP (TreeExplainer)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

NAME, NEEDS_LABELS = "D5", False
DESCRIPTION = "IsolationForest on the event-count vector (explained with SHAP)"


def fit(X_train: pd.DataFrame, ctx: dict):
    m = IsolationForest(n_estimators=200, max_samples=min(256, len(X_train)), random_state=ctx["seed"], n_jobs=1)
    m.fit(np.log1p(X_train.to_numpy(dtype=float)))
    return {"model": m, "cols": list(X_train.columns)}


def transform(model, X: pd.DataFrame) -> np.ndarray:
    return np.log1p(X.reindex(columns=model["cols"], fill_value=0).to_numpy(dtype=float))


def score(model, X: pd.DataFrame, ctx: dict) -> pd.Series:
    return pd.Series(-model["model"].score_samples(transform(model, X)), index=X.index)
