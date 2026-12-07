"""D3 - spike: robust z-score of the unit's volume and error count against the train baseline.
z = (x - median) / (1.4826 * MAD), MAD floored at 1 line. Score = max(z_volume, z_errors).
An "error spike" is when the error z-score is the one above threshold."""
import pandas as pd

NAME, NEEDS_LABELS = "D3", False
DESCRIPTION = "volume or error spike (robust z-score vs train baseline)"


def _robust(s: pd.Series):
    med = float(s.median())
    mad = float((s - med).abs().median())
    return med, max(1.4826 * mad, 1.0)


def fit(X_train: pd.DataFrame, ctx: dict):
    u = ctx["units_train"]
    return {"n_lines": _robust(u["n_lines"]), "n_error": _robust(u["n_error"])}


def zscores(model, units: pd.DataFrame) -> pd.DataFrame:
    z = pd.DataFrame(index=units.index)
    for m in ["n_lines", "n_error"]:
        med, scale = model[m]
        z["z_" + m] = (units[m] - med) / scale
    return z


def score(model, X: pd.DataFrame, ctx: dict) -> pd.Series:
    z = zscores(model, ctx["units"].loc[X.index])
    return z.max(axis=1)
