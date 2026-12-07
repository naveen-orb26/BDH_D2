"""Parser accuracy on the LogHub 2k samples (the only place their true templates are used).

Grouping accuracy (GA): a line counts as correct if the set of lines in its predicted group is exactly
the set of lines in its true group.
Parsing accuracy (PA): a line counts as correct if its predicted template text equals the true template
(after normalise(): every token holding a variable becomes <*>; runs of <*> count as one).
Benchmark mode: Drain3 learns on all 2,000 lines (the sample is too small for a train/test split).
"""
import json
import re

import pandas as pd

from logpulse.common.config import SAMPLES_DIR, artifacts
from logpulse.ingest.adapters import get_adapter
from logpulse.ingest.parser import parse_dataset
from logpulse.ingest.store import read_table


def normalise(t: str) -> str:
    """Same rule for both sides: a token that contains a variable (<*>, <NUM>, blk_<*>, <*>:<*>) becomes <*>,
    and several variable tokens in a row count as one. Spacing differences around ':' are ignored."""
    t = re.sub(r"<[A-Z*]+>", "<*>", str(t))
    t = re.sub(r"\s*:\s*<\*>", ":<*>", t)
    tokens = ["<*>" if "<*>" in tok else tok for tok in t.split()]
    out = []
    for tok in tokens:
        if not (tok == "<*>" and out and out[-1] == "<*>"):
            out.append(tok)
    return " ".join(out)


def grouping_accuracy(pred: pd.Series, truth: pd.Series) -> float:
    df = pd.DataFrame({"p": pred.values, "t": truth.values})
    correct = 0
    for _, g in df.groupby("p"):
        true_ids = g["t"].unique()
        if len(true_ids) == 1 and (df["t"] == true_ids[0]).sum() == len(g):
            correct += len(g)
    return correct / len(df)


def evaluate_parser(dataset: str) -> dict:
    adapter = get_adapter(dataset)
    name = adapter.SAMPLE_FILE.replace(".log", "")
    truth = pd.read_csv(SAMPLES_DIR / dataset / f"{name}.log_structured.csv")
    parse_dataset(dataset, sample=True)
    ev = read_table(dataset, "events", ["line_no", "template_id"], sample=True)
    tpl = read_table(dataset, "templates", ["template_id", "text"], sample=True)
    ev = ev.merge(tpl, on="template_id")
    df = truth.merge(ev, left_on="LineId", right_on="line_no", how="left")
    parsed = df["template_id"].notna()
    ga = grouping_accuracy(df["template_id"].fillna("UNPARSED"), df["EventId"])
    pa = float((df["text"].map(normalise) == df["EventTemplate"].map(normalise)).mean())
    res = {"dataset": dataset, "lines": len(df), "parsed_rate": round(float(parsed.mean()), 4),
           "grouping_accuracy": round(ga, 4), "parsing_accuracy": round(pa, 4),
           "true_templates": int(truth["EventId"].nunique()), "found_templates": int(df["template_id"].nunique()),
           "method": "LogHub 2k sample, Drain3 learns on all 2000 lines, our masks + adapter.DRAIN params"}
    out = artifacts(dataset) / "parser_accuracy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"[{dataset}] GA={res['grouping_accuracy']:.3f} PA={res['parsing_accuracy']:.3f} "
          f"templates found {res['found_templates']} vs true {res['true_templates']}")
    return res
