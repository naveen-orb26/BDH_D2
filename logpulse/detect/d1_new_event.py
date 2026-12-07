"""D1 - new event type: the unit contains an event type that never appeared in the train period.
Score = number of lines of new event types. No threshold to tune: any new line fires."""
import pandas as pd

NAME, NEEDS_LABELS = "D1", False
DESCRIPTION = "new event type (not seen in the train period)"


def fit(X_train: pd.DataFrame, ctx: dict):
    return {"new_cols": [c for c in X_train.columns if c.startswith("N")]}


def score(model, X: pd.DataFrame, ctx: dict) -> pd.Series:
    cols = [c for c in model["new_cols"] if c in X.columns] + [c for c in X.columns if c.startswith("N")
                                                                and c not in model["new_cols"]]
    return X[cols].sum(axis=1).astype(float) if cols else pd.Series(0.0, index=X.index)
