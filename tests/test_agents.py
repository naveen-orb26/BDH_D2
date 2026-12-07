"""The Critic and the code gate must reject a number that is not in the facts.
    .venv\Scripts\python -m pytest tests -q        (needs `analyse` to have run for openssh)
"""
import json

from logpulse.agents.critic import critic, fact_index
from logpulse.agents.gate import gate
from logpulse.common.config import artifacts


def _facts():
    return json.loads((artifacts("openssh") / "facts.json").read_text())


def test_validator_rejects_invented_number():
    facts = _facts()
    idx = fact_index("openssh", facts)
    t = facts["top_anomalies"][0]
    assert idx.check(f"{t['unit_id']} had 987654 failed logins.", t["evidence_ids"]) == ["number 987654 not in facts"]
    assert idx.check(f"{t['unit_id']} had {t['baseline']['n_lines']} lines.", t["evidence_ids"]) == []
    assert "no evidence id" in idx.check("no proof here", [])


def test_critic_asks_for_revision_and_gate_falls_back():
    facts = _facts()
    t = facts["top_anomalies"][0]
    bad = {"top_anomalies": [{"text": f"{t['severity']} anomaly: this proves 987654 attacks.",
                              "evidence_ids": t["evidence_ids"], "anomaly_id": t["anomaly_id"]}], "early_signals": []}
    out = critic({"dataset": "openssh", "facts": facts, "drafts": bad, "critic_rounds": 0, "done": []})
    assert out["verdict"] == "revise"
    probs = out["critic_issues"][0]["problems"]
    assert any("987654" in x for x in probs) and any("overstated" in x for x in probs)
    g = gate({"dataset": "openssh", "facts": facts, "drafts": bad, "drafted_by": "llm:test", "done": []})
    assert g["gate"]["passed"] is False and g["findings"]["generated_by"] == "rules (gate fallback)"


if __name__ == "__main__":       # no pytest needed:  python -m tests.test_agents   (then re-run `analyse`)
    test_validator_rejects_invented_number()
    test_critic_asks_for_revision_and_gate_falls_back()
    print("agent checks passed: invented number + 'proves' rejected by Critic; gate fell back to rules")
