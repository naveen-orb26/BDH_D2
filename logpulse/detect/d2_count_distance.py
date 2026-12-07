"""D2 - count-vector distance: how far the unit's event mix is from the "normal" mixes seen in train.
We learn the normal subspace with PCA on log(1 + counts) of normal train units (enough components for 95% of the
variance, max 20). Score = squared distance between the unit and its projection on that subspace (PCA residual)."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

NAME, NEEDS_LABELS = "D2", False
DESCRIPTION = "unusual event mix (distance from the normal count pattern, PCA residual)"


def fit(X_train: pd.DataFrame, ctx: dict):
    Z = np.log1p(X_train.to_numpy(dtype=float))
    full = PCA(random_state=ctx["seed"]).fit(Z)
    k = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), 0.95) + 1)
    k = max(1, min(k, 20, Z.shape[1] - 1))
    return {"pca": PCA(n_components=k, random_state=ctx["seed"]).fit(Z), "cols": list(X_train.columns), "k": k}


def score(model, X: pd.DataFrame, ctx: dict) -> pd.Series:
    Z = np.log1p(X.reindex(columns=model["cols"], fill_value=0).to_numpy(dtype=float))
    rec = model["pca"].inverse_transform(model["pca"].transform(Z))
    return pd.Series(((Z - rec) ** 2).sum(axis=1), index=X.index)
