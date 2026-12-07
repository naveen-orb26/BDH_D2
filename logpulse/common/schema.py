"""Data contracts (frozen in Phase 0). Table column lists + Pydantic models for tool outputs.

Ask the team before changing anything here.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

# ---- Parquet tables in data/processed/<dataset>/ ----
EVENTS_COLUMNS = ["line_no", "ts", "component", "level", "template_id", "session_id", "label", "file"]
TEMPLATES_COLUMNS = ["template_id", "text", "count", "first_seen", "name", "category", "named_by"]
UNITS_COLUMNS = ["unit_id", "unit_type", "start", "end", "n_lines", "n_error", "n_warn",
                 "n_new_templates", "label", "split"]
# counts.parquet: unit_id + one column per template_id (wide)
ANOMALIES_COLUMNS = ["anomaly_id", "unit_id", "start", "end", "detectors", "score", "severity",
                     "reason", "evidence_ids"]
EVIDENCE_COLUMNS = ["evidence_id", "kind", "ref", "summary"]

Severity = Literal["High", "Medium", "Low"]
EvidenceKind = Literal["log_lines", "template", "window_stats", "shap", "counterfactual"]
Split = Literal["train", "val", "test"]


class Evidence(BaseModel):
    evidence_id: str
    kind: EvidenceKind
    ref: str
    summary: str


class Anomaly(BaseModel):
    anomaly_id: str
    unit_id: str
    start: str
    end: str
    detectors: list[str]
    score: float
    severity: Severity
    reason: str
    evidence_ids: list[str]


class ShapItem(BaseModel):
    template_id: str
    template_text: str
    value: float          # SHAP contribution towards "anomalous"
    count: float          # count of this event type in the unit


class CounterfactualStep(BaseModel):
    template_id: str
    from_count: float
    to_count: float


class Counterfactual(BaseModel):
    steps: list[CounterfactualStep]
    score_before: float
    score_after: float
    threshold: float
    reached_normal: bool


class AnomalyReport(BaseModel):
    """What every detection tool returns for one anomaly."""
    dataset: str
    anomaly: Anomaly
    evidence: list[Evidence]
    shap_top_k: list[ShapItem] = Field(default_factory=list)
    counterfactual: Optional[Counterfactual] = None
    split: Optional[Split] = None
    label: Optional[int] = None


class Finding(BaseModel):
    """One sentence in findings.json. Every number must exist in the facts JSON; evidence_ids must exist."""
    text: str
    evidence_ids: list[str]
    anomaly_id: Optional[str] = None


class Findings(BaseModel):
    dataset_profile: dict
    top_anomalies: list[Finding]
    early_signals: list[Finding]
    affected_components: list[dict]
    evaluation: dict
    generated_by: str          # "llm:<model>" or "rules"
