"""Stable IDs: the same inputs always give the same ID, so a rerun diffs to zero."""
import hashlib


def stable_hash(*parts, n: int = 12) -> str:
    text = "|".join(str(p) for p in parts)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def anomaly_id(dataset, unit_id, start, end, detectors) -> str:
    return "A-" + stable_hash(dataset, unit_id, start, end, ",".join(sorted(detectors)))


def evidence_id(dataset, anomaly_id_, kind, ref) -> str:
    return "EV-" + stable_hash(dataset, anomaly_id_, kind, ref, n=10)
 