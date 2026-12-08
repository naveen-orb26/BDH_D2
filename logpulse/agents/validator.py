"""Hard rule 1: the LLM never produces a number.
Every number in a finding must exist in the facts JSON (at the precision it is written), and every
evidence / anomaly ID must exist. Used by the Critic and by the code gate."""
import re

NUM = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?![\w])")
EV_ID = re.compile(r"\bEV-[0-9a-f]{10}\b")
AN_ID = re.compile(r"\bA-[0-9a-f]{12}\b")
INC_ID = re.compile(r"\bI-[0-9a-f]{10}\b")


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
    def __init__(self, facts: dict, evidence_ids: set[str], anomaly_ids: set[str],
                 incident_ids: frozenset[str] | set[str] = frozenset()):
        nums: list[float] = []
        _walk(facts, nums)
        self.by_precision = {d: {round(x, d) for x in nums} for d in range(5)}
        self.evidence_ids, self.anomaly_ids, self.incident_ids = evidence_ids, anomaly_ids, incident_ids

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
        problems += [f"unknown incident id {i}" for i in INC_ID.findall(text) if i not in self.incident_ids]
        if not evidence_ids:
            problems.append("no evidence id")
        return problems
