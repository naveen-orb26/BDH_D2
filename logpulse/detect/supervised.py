"""SUP - LightGBM trained on the labelled train split (HDFS, BGL only). Score = probability of "anomalous".
Shown beside the unsupervised detectors so the judges can compare."""
import lightgbm as lgb
import numpy as np
import pandas as pd

NAME, NEEDS_LABELS = "SUP", True
DESCRIPTION = "supervised LightGBM on the event-count vector (labelled datasets only)"


def fit(X_train: pd.DataFrame, ctx: dict):
    y = ctx["units_train"]["label"].astype(int).to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        return None
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                           random_state=ctx["seed"], deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
    m.fit(np.log1p(X_train.to_numpy(dtype=float)), y)
    return {"model": m, "cols": list(X_train.columns)}


def transform(model, X: pd.DataFrame) -> np.ndarray:
    return np.log1p(X.reindex(columns=model["cols"], fill_value=0).to_numpy(dtype=float))


def score(model, X: pd.DataFrame, ctx: dict) -> pd.Series:
    return pd.Series(model["model"].predict_proba(transform(model, X))[:, 1], index=X.index)
