"""Day 2 checks (design v2). Needs `correlate` + `analyse` to have run for openssh.
    .venv\Scripts\python -m pytest tests -q
"""
import numpy as np

from logpulse.agents.critic import critic
from logpulse.agents.gate import gate
from logpulse.common.config import artifacts
from logpulse.xai.causal import LAGS, all_pairs, granger_F, series


def _facts():
    import json
    return json.loads((artifacts("openssh") / "facts.json").read_text())


def test_granger_matches_statsmodels():
    import warnings
    from statsmodels.tsa.stattools import grangercausalitytests
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    b = np.r_[0, a[:-1]] * 0.5 + rng.normal(size=500)
    ref = grangercausalitytests(np.column_stack([b, a]), maxlag=2)
    for L in (1, 2):
        F, p, _ = granger_F(a, b, L)
        assert abs(F - ref[L][0]["ssr_ftest"][0]) < 1e-8 and abs(p - ref[L][0]["ssr_ftest"][1]) < 1e-12


def test_fast_all_pairs_equals_slow_test():
    grid, types, X, V = series("openssh")
    n = int((grid["split"] != "test").sum())
    P, Lb, R2, F = all_pairs(X[:n], V[:n])
    Lm = max(LAGS)
    for i, j in [(0, 1), (3, 7), (10, 2)]:
        L = int(Lb[i, j])
        f = granger_F(X[Lm - L:n, i], X[Lm - L:n, j], L, z=V[Lm - L:n])
        assert abs(F[i, j] - f[0]) < 1e-6


def _state(facts, chains=None, risk=None):
    return {"dataset": "openssh", "facts": facts, "critic_rounds": 0, "done": ["log_analysis", "correlation", "prediction"],
            "drafts": {"top_anomalies": [], "early_signals": [], "event_chains": chains or [], "risk": risk or []}}


def test_skeptic_refutes_a_weak_edge_and_gate_drops_it():
    facts = _facts()
    c = facts["correlation"]["chains"][0]
    # E13 -> E14 is significant but fails the common-driver test on OpenSSH (E11 explains E14 better)
    bad = [{"text": f"Incident {c['incident_id']}: E13 precedes and predicts E14.", "evidence_ids": c["evidence_ids"],
            "incident_id": c["incident_id"], "claims": [{"cause": "E13", "effect": "E14"}]}]
    out = critic(_state(facts, chains=bad))
    assert out["verdict"] == "revise" and ["E13", "E14"] in out["refuted"]
    assert "correlation" not in out["done"]                  # sent back to its owner
    g = gate({**_state(facts, chains=bad), "refuted": out["refuted"], "drafted_by": "llm:test"})
    assert g["gate"]["passed"] is False
    assert all("E13 '" not in f["text"] or "-> E14" not in f["text"] for f in g["findings"]["event_chains"])


def test_unlabelled_risk_must_say_unsupervised():
    facts = _facts()
    eid = facts["prediction"]["risk_now"]["evidence_id"]
    out = critic(_state(facts, risk=[{"text": "Risk at the end of the log is Low.", "evidence_ids": [eid]}]))
    assert any("UNSUPERVISED" in p for i in out["critic_issues"] for p in i["problems"])


if __name__ == "__main__":
    test_granger_matches_statsmodels()
    test_fast_all_pairs_equals_slow_test()
    test_skeptic_refutes_a_weak_edge_and_gate_drops_it()
    test_unlabelled_risk_must_say_unsupervised()
    print("day 2 checks passed")
