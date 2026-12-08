r"""Agent, Critic, Code Gate, and LLM-agnostic layer tests (no real model or network required).
    .venv\Scripts\python -m pytest tests -q        (needs `analyse` to have run for openssh)
"""
import json
from types import SimpleNamespace

import pytest

from logpulse.agents import llm
from logpulse.agents.critic import critic, fact_index
from logpulse.agents.gate import gate
from logpulse.agents.graph import run_agents
from logpulse.agents.validator import SECTION_AGENTS, register_section
from logpulse.common.config import artifacts


def _facts():
    p = artifacts("openssh") / "facts.json"
    if not p.exists():
        pytest.skip("openssh facts.json not present locally")
    return json.loads(p.read_text())


class FakeChatModel:
    """Deterministic scripted fake chat model recording every prompt it receives."""

    def __init__(self, responses: list[str], support_structured: bool = False):
        self._responses = list(responses)
        self._support_structured = support_structured
        self.prompts: list[list[str]] = []

    def invoke(self, messages):
        self.prompts.append([str(getattr(m, "content", m)) for m in messages])
        if not self._responses:
            raise RuntimeError("No more scripted responses")
        val = self._responses.pop(0)
        if isinstance(val, Exception):
            raise val
        return SimpleNamespace(content=val)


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
    assert out["critic_revisions_by_agent"]["log_analysis"] == 1
    g = gate({"dataset": "openssh", "facts": facts, "drafts": bad, "drafted_by": "llm", "done": []})
    assert g["gate"]["passed"] is False and g["findings"]["generated_by"] == "rules (gate fallback)"
    assert g["findings"]["rejections"]["gate_rejections_by_agent"]["log_analysis"] == 1


def test_multi_section_facts_and_extension_point():
    facts = _facts()
    t = facts["top_anomalies"][0]
    facts_day2 = {"predictions": [{"horizon_min": 30, "risk_score": 0.875}]}
    idx = fact_index("openssh", [facts, facts_day2])

    # Number from facts_day2 passes; number in no section fails
    assert idx.check(f"Horizon 30 min risk 0.875 for {t['unit_id']}.", t["evidence_ids"]) == []
    assert idx.check(f"Horizon 30 min risk 0.999 for {t['unit_id']}.", t["evidence_ids"]) == [
        "number 0.999 not in facts"
    ]

    # Extension point: register a Day 2 section & agent, validate Critic + Gate attribute per agent
    try:
        register_section("predictions", "prediction")
        bad_drafts = {
            "top_anomalies": [{"text": f"{t['severity']} anomaly in {t['unit_id']}.",
                               "evidence_ids": t["evidence_ids"], "anomaly_id": t["anomaly_id"]}],
            "early_signals": [],
            "predictions": [{"text": "Risk 0.999 in 30 min.", "evidence_ids": t["evidence_ids"], "anomaly_id": None}],
        }
        c_out = critic({
            "dataset": "openssh", "facts": facts, "facts_sections": [facts, facts_day2],
            "drafts": bad_drafts, "critic_rounds": 0, "done": [],
        })
        assert c_out["verdict"] == "revise"
        assert c_out["critic_revisions_by_agent"]["prediction"] == 1
        g_out = gate({
            "dataset": "openssh", "facts": facts, "facts_sections": [facts, facts_day2],
            "drafts": bad_drafts, "drafted_by": "llm", "done": [],
        })
        assert g_out["gate"]["passed"] is False
        assert g_out["findings"]["rejections"]["gate_rejections_by_agent"]["prediction"] == 1
    finally:
        SECTION_AGENTS.pop("predictions", None)


def test_masking_remote_vs_local_ollama(monkeypatch):
    remote_fake = FakeChatModel(['{"plan": ["parser", "log_analysis", "critic", "gate"]}'])
    local_fake = FakeChatModel(['{"plan": ["parser", "log_analysis", "critic", "gate"]}'])

    from logpulse.agents.orchestrator import OrchestratorPlan

    monkeypatch.setenv("LLM_MODEL", "remote_provider:model-x")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "")
    monkeypatch.setattr(llm, "_init_chat_model", lambda name: remote_fake)
    res_r = llm.call_structured(
        OrchestratorPlan,
        "system check",
        "Login from 192.168.10.55 on host db01.corp.com:5432",
    )
    assert res_r.parsed.plan == ["parser", "log_analysis", "critic", "gate"]
    joined_remote = "\n".join(remote_fake.prompts[0])
    assert "192.168.10.55" not in joined_remote
    assert "db01.corp.com" not in joined_remote
    assert "<IP>" in joined_remote and "<HOST>" in joined_remote

    monkeypatch.setenv("LLM_MODEL", "ollama:local-model")
    monkeypatch.setattr(llm, "_init_chat_model", lambda name: local_fake)
    res_l = llm.call_structured(
        OrchestratorPlan,
        "system check",
        "Login from 192.168.10.55 on host db01.corp.com:5432",
    )
    assert res_l.parsed.plan == ["parser", "log_analysis", "critic", "gate"]
    joined_local = "\n".join(local_fake.prompts[0])
    assert "192.168.10.55" in joined_local


def test_fallback_chain_malformed_json_repair_and_invented_number_gate(monkeypatch):
    facts = _facts()
    t = facts["top_anomalies"][0]
    ev_id = t["evidence_ids"][0]

    # Primary raises ImportError (missing package); fallback returns malformed JSON then repaired JSON,
    # then template names, then log_analysis response containing an invented number (777666).
    fallback_fake = FakeChatModel([
        "NOT VALID JSON {{{",                                           # orchestrator attempt -> malformed
        '{"plan": ["parser", "log_analysis", "critic", "gate"]}',       # orchestrator repair retry -> valid
        '{"templates": [{"template_id": "E1", "name": "auth ok", "category": "auth"}]}',  # parser naming
        json.dumps({
            "top_anomalies": [{
                "anomaly_id": t["anomaly_id"],
                "text": f"{t['severity']} anomaly in {t['unit_id']} had 777666 bad lines.",
                "evidence_ids": [ev_id],
            }],
            "early_signals": [],
        }),
    ])

    def fake_init(name: str):
        if name == "missing_provider:model-a":
            raise ImportError("No module named 'missing_provider'")
        if name == "fake_remote:model-b":
            return fallback_fake
        raise RuntimeError(f"Unexpected model {name}")

    monkeypatch.setenv("LLM_MODEL", "missing_provider:model-a")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "fake_remote:model-b")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    monkeypatch.setattr(llm, "_init_chat_model", fake_init)

    tpl_llm = artifacts("openssh") / "template_names_llm.json"
    existed = tpl_llm.exists()
    try:
        findings = run_agents("openssh", no_llm=False)
        # Critic caught invented 777666 on round 1 -> log_analysis replaced with rules -> round 2 approved
        assert findings["rejections"]["total_critic_revisions"] >= 1
        assert findings["rejections"]["critic_revisions_by_agent"]["log_analysis"] >= 1
        assert any(fb["model"] == "missing_provider:model-a" for fb in findings["fallbacks_tried"])
        assert findings["model_used"] == "fake_remote:model-b"
        assert findings["agent_latencies_s"]["log_analysis"] >= 0.0
        assert findings["gate"]["passed"] is True
        assert findings["generated_by"] == "rules (critic fallback)"
    finally:
        if not existed and tpl_llm.exists():
            tpl_llm.unlink()
        # Restore clean rules findings on openssh
        clean = run_agents("openssh", no_llm=True)
        assert clean["generated_by"] == "rules"


def test_structured_output_and_gate_rejection_with_fake_model(monkeypatch):
    facts = _facts()
    t = facts["top_anomalies"][0]
    ev_id = t["evidence_ids"][0]

    class FakeStructuredModel:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, schema):
            outer = self

            class _Runner:
                def invoke(self_inner, messages):
                    outer.calls += 1
                    name = schema.__name__
                    if name == "OrchestratorPlan":
                        return schema(plan=["parser", "log_analysis", "critic", "gate"])
                    if name == "TemplateNamesProposal":
                        return schema(templates=[])
                    if name == "DraftFindingsOutput":
                        # Valid numbers present in facts -> passes Critic and Gate!
                        return schema(
                            top_anomalies=[{
                                "anomaly_id": t["anomaly_id"],
                                "text": f"{t['severity']} anomaly in {t['unit_id']} with {t['baseline']['n_lines']} lines.",
                                "evidence_ids": [ev_id],
                            }],
                            early_signals=[],
                        )
                    raise AssertionError(f"Unexpected schema {name}")

            return _Runner()

    fake = FakeStructuredModel()
    monkeypatch.setenv("LLM_MODEL", "ollama:fake-structured")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "")
    monkeypatch.setattr(llm, "_init_chat_model", lambda name: fake)

    try:
        findings = run_agents("openssh", no_llm=False)
        assert fake.calls >= 3
        assert findings["generated_by"] == "llm"
        assert findings["model_used"] == "ollama:fake-structured"
        assert findings["gate"]["passed"] is True
        assert findings["rejections"]["total_gate_rejections"] == 0
    finally:
        run_agents("openssh", no_llm=True)
