"""Hard rule 1: the LLM never produces a number.

Every number in a finding must exist in one of the registered facts sections (at the precision
it is written), and every evidence / anomaly ID must exist. Used by the Critic and by the code gate.
Supports a list of facts sections (today's facts, later Day 2 facts_day2) and section/agent registration.
"""
from __future__ import annotations

import re

NUM = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?![\w])")
EV_ID = re.compile(r"\bEV-[0-9a-f]{10}\b")
AN_ID = re.compile(r"\bA-[0-9a-f]{12}\b")

# Extension point: section_name -> owning agent name
SECTION_AGENTS: dict[str, str] = {
    "top_anomalies": "log_analysis",
    "early_signals": "log_analysis",
}


def register_section(section_name: str, agent_name: str) -> None:
    """Register a draft/findings section and its owning agent (extension point for Day 2)."""
    if not section_name or not agent_name:
        raise ValueError("section_name and agent_name must be non-empty")
    SECTION_AGENTS[section_name] = agent_name


def section_agent(section_name: str) -> str:
    return SECTION_AGENTS.get(section_name, section_name)


def registered_sections(drafts: dict | None = None) -> list[str]:
    """Return registered sections present in `drafts` (or all registered sections if drafts is None)."""
    if drafts is None:
        return list(SECTION_AGENTS.keys())
    return [s for s in SECTION_AGENTS if s in drafts]


def _walk(obj, out: list):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(float(x.replace(",", "")) for x in NUM.findall(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _walk(k, out)
            _walk(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _walk(v, out)


class FactIndex:
    def __init__(self, facts_or_sections: dict | list[dict], evidence_ids: set[str], anomaly_ids: set[str]):
        sections = [facts_or_sections] if isinstance(facts_or_sections, dict) else list(facts_or_sections or [])
        nums: list[float] = []
        for sec in sections:
            _walk(sec, nums)
        self.by_precision = {d: {round(x, d) for x in nums} for d in range(5)}
        self.evidence_ids, self.anomaly_ids = evidence_ids, anomaly_ids

    @classmethod
    def from_sections(cls, sections: list[dict], evidence_ids: set[str], anomaly_ids: set[str]) -> "FactIndex":
        return cls(sections, evidence_ids, anomaly_ids)

    def number_ok(self, token: str) -> bool:
        t = token.replace(",", "")
        d = len(t.split(".")[1]) if "." in t else 0
        return round(float(t), min(d, 4)) in self.by_precision[min(d, 4)]

    def check(self, text: str, evidence_ids: list[str]) -> list[str]:
        """Problems with one finding ([] = valid)."""
        problems = [f"number {n} not in facts" for n in NUM.findall(text) if not self.number_ok(n)]
        problems += [f"unknown evidence id {e}" for e in set(EV_ID.findall(text)) | set(evidence_ids)
                     if e not in self.evidence_ids]
        problems += [f"unknown anomaly id {a}" for a in AN_ID.findall(text) if a not in self.anomaly_ids]
        if not evidence_ids:
            problems.append("no evidence id")
        return problems
