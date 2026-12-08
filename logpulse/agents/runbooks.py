"""Runbook search (3b, phase A): BM25 over the runbook text + a code check that the runbook's trigger
event types really appear in the incident. Withholds the answer when the match is weak."""
import math
import re
from collections import Counter

from logpulse.common.config import ROOT

RUNBOOK_DIR = ROOT / "knowledge" / "runbooks"
K1, B = 1.5, 0.75          # standard BM25 constants
MIN_BM25 = 1.0             # below this the text match is too weak
MIN_TRIGGERS = 1           # the incident must share at least this many trigger event types
WORD = re.compile(r"[a-z][a-z0-9_]+")


def _tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def load_runbooks() -> list[dict]:
    """Each file: '---' front-matter (id, dataset, triggers, severity, title) then markdown sections."""
    books = []
    for p in sorted(RUNBOOK_DIR.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        _, head, body = text.split("---", 2)
        meta = dict(line.split(":", 1) for line in head.strip().splitlines())
        meta = {k.strip(): v.strip() for k, v in meta.items()}
        sections = {m.group(1).strip(): m.group(2).strip()
                    for m in re.finditer(r"^## (.+?)\n(.*?)(?=^## |\Z)", body, re.S | re.M)}
        actions = [re.sub(r"^\d+\.\s*", "", l).strip() for l in sections.get("Actions", "").splitlines() if l.strip()]
        books.append({"id": meta["id"], "dataset": meta["dataset"], "title": meta["title"],
                      "severity": meta["severity"], "triggers": [t.strip() for t in meta["triggers"].split(",")],
                      "sections": sections, "actions": actions, "file": p.name,
                      "tokens": _tokens(meta["title"] + " " + body)})
    return books


def bm25_scores(query: str, books: list[dict]) -> list[float]:
    q = _tokens(query)
    n = len(books)
    avg = sum(len(b["tokens"]) for b in books) / n
    df = Counter(t for b in books for t in set(b["tokens"]))
    out = []
    for b in books:
        tf = Counter(b["tokens"])
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (K1 + 1) / (tf[t] + K1 * (1 - B + B * len(b["tokens"]) / avg))
        out.append(round(s, 2))
    return out


def search_runbooks(dataset: str, query: str, event_types: list[str]) -> dict:
    """Best runbook for this dataset, or withheld. `event_types` = the incident's event types + origin candidates."""
    books = load_runbooks()
    scores = bm25_scores(query, books)
    cands = []
    for b, s in zip(books, scores):
        if b["dataset"] != dataset:
            continue
        shared = [t for t in b["triggers"] if t in event_types]
        cands.append({"id": b["id"], "title": b["title"], "bm25": s, "shared_triggers": shared, "book": b})
    cands.sort(key=lambda c: (len(c["shared_triggers"]), c["bm25"]), reverse=True)
    if not cands:
        return {"withheld": True, "reason": f"no runbook written for {dataset} yet", "candidates": []}
    best = cands[0]
    weak = []
    if len(best["shared_triggers"]) < MIN_TRIGGERS:
        weak.append("none of its trigger event types appear in this incident")
    if best["bm25"] < MIN_BM25:
        weak.append(f"text match too weak (BM25 {best['bm25']} < {MIN_BM25})")
    return {"withheld": bool(weak), "reason": "; ".join(weak), "best": best,
            "candidates": [{k: v for k, v in c.items() if k != "book"} for c in cands]}
