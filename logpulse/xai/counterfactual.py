"""Counterfactual: the smallest set of changes (greedy) that brings the unit back under the detector threshold.
We walk the event types in order of blame (e.g. SHAP) and set each one to its train median, re-scoring after each
step, until the score is below the threshold or we run out of steps."""
import pandas as pd


def greedy(x: pd.Series, order: list[str], score_fn, threshold: float, target: pd.Series, max_steps: int = 5) -> dict:
    cur = x.astype(float).copy()
    before = float(score_fn(cur))
    steps, after = [], before
    for t in order[:max_steps]:
        if after < threshold:
            break
        new = float(round(target.get(t, 0.0)))
        if cur[t] == new:
            continue
        steps.append({"template_id": t, "from_count": float(cur[t]), "to_count": new})
        cur[t] = new
        after = float(score_fn(cur))
    return {"steps": steps, "score_before": round(before, 4), "score_after": round(after, 4),
            "threshold": round(float(threshold), 4), "reached_normal": bool(after < threshold)}
