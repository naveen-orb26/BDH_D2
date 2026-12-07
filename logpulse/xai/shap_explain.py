"""SHAP for the tree models (D5 IsolationForest, SUP LightGBM).
Values are signed so that POSITIVE = pushes the unit towards "anomalous"."""
import numpy as np
import pandas as pd
import shap


def shap_values(model_name: str, model: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Rows = units (X.index), columns = template_id, values = contribution towards anomalous."""
    from logpulse.detect import d5_iforest, supervised
    if model_name == "D5":
        Z = d5_iforest.transform(model, X)
        vals = shap.TreeExplainer(model["model"]).shap_values(Z)
        vals = -np.asarray(vals)            # IsolationForest output = path length (high = normal), so flip the sign
    elif model_name == "SUP":
        Z = supervised.transform(model, X)
        vals = shap.TreeExplainer(model["model"]).shap_values(Z)
        if isinstance(vals, list):          # older shap: one array per class
            vals = vals[1]
        vals = np.asarray(vals)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
    else:
        raise ValueError(model_name)
    return pd.DataFrame(vals, index=X.index, columns=model["cols"])


def top_k(row: pd.Series, counts: pd.Series, k: int = 5) -> list[tuple[str, float, float]]:
    """(template_id, shap value, count) for the k largest positive contributions."""
    pos = row[row > 0].sort_values(ascending=False).head(k)
    return [(t, float(v), float(counts.get(t, 0))) for t, v in pos.items()]
