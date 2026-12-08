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
EvidenceKind = Literal["log_lines", "template", "window_stats", "shap", "counterfactual",
                       # Day 2 (design v2, additive): written to evidence_d2.parquet by xai/graph.py
                       "incident", "causal_edge", "excitation", "incident_link", "root_cause",
                       "prediction", "risk_step", "drift", "precursor"]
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
    incident_id: Optional[str] = None                                # Day 2
    claims: list[dict] = Field(default_factory=list)                 # Day 2: [{"cause","effect"}] for the Skeptic


class Findings(BaseModel):
    dataset_profile: dict
    top_anomalies: list[Finding]
    early_signals: list[Finding]
    affected_components: list[dict]
    evaluation: dict
    generated_by: str          # "llm:<model>" or "rules"
    event_chains: list[Finding] = Field(default_factory=list)       # Day 2: Correlation agent
    risk: list[Finding] = Field(default_factory=list)               # Day 2: Prediction agent


# ---- Day 2 tables (design v2, additive) in data/processed/<dataset>/ ----
INCIDENTS_COLUMNS = ["incident_id", "kind", "start", "end", "first_step", "last_step", "n_steps", "n_anomalies",
                     "n_high", "max_severity", "top_event_types", "anomaly_ids", "evidence_ids", "split", "duration_min"]
CAUSAL_EDGE_COLUMNS = ["cause", "effect", "lag_steps", "lag_s", "F", "p", "q", "strength", "selection",
                       "pcmci_agrees", "test_gain", "kept", "confirmed_on_test", "method"]
RISK_COLUMNS = ["step", "start", "split", "fail", "risk", "level", "risk_kind", "precursor_score", "cusum",
                "unsup_risk", "unsup_level"]


class Incident(BaseModel):
    incident_id: str
    kind: Literal["burst", "failure_mode"]
    start: str
    end: str
    n_anomalies: int
    n_high: int
    max_severity: Severity
    top_event_types: list[str]
    evidence_ids: list[str]
    split: Split


class CausalEdge(BaseModel):
    """'cause precedes and predicts effect' - never 'causes'."""
    cause: str
    effect: str
    lag_s: float
    strength: float
    method: Literal["granger", "hawkes"]
    selection: Optional[float] = None
    pcmci_agrees: Optional[bool] = None
    test_gain: Optional[float] = None
    evidence_id: Optional[str] = None


class EventChain(BaseModel):
    incident_id: str
    links: list[dict]              # {src_incident, dst_incident, via_cause, via_effect, gap_min, weight, shared_component}
    root_causes: list[dict]        # {template_id, name, score, in_incident}
    evidence_ids: list[str]


class RiskScore(BaseModel):
    dataset: str
    horizon_min: int
    risk: float
    level: Severity
    risk_kind: str                 # "probability (...)" or "UNSUPERVISED risk (...)"
    as_of: str
    evidence_ids: list[str]
