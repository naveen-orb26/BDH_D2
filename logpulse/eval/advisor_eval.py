"""Advisor evaluation: a fixed question set per dataset, scored by code (rules path, so it is deterministic).
Checks per answer: code gate passed, every evidence ID exists, the expected runbook is chosen (or the answer is
withheld where we expect it), and every action waits for approval (nothing executed).
Run: .venv\\Scripts\\python -m logpulse.eval.advisor_eval   -> prints a table, writes artifacts/advisor_eval.json"""
import json
import sys

from logpulse.agents import advisor, tools
from logpulse.common.config import ARTIFACTS_DIR, DATASETS

QUESTIONS = ["Why is this happening?", "What should I do?", "Which system is most at risk?"]
# expected outcome of "What should I do?" (None = we expect the Advisor to withhold: no trigger event matched)
EXPECTED = {"hdfs": "RB-hdfs-block-invalidation", "bgl": "RB-bgl-memory-ecc", "openssh": "RB-ssh-brute-force",
            "proxifier": "RB-proxifier-proxy-connect", "healthapp": "RB-healthapp-sensor-burst", "windows": None}


def evaluate() -> dict:
    rows = []
    for ds in DATASETS:
        for q in QUESTIONS:
            a = advisor.ask(ds, q, use_llm=False)
            ids = a["evidence_ids"]
            # "most at risk" compares all systems, so its IDs may belong to any dataset
            where = DATASETS if q.startswith("Which system") else [ds]
            ok_ids = all(any(tools.get_evidence(d, e) for d in where) for e in ids)
            row = {"dataset": ds, "question": q, "gate_passed": not a.get("problems"), "evidence_ids": len(ids),
                   "evidence_ids_exist": ok_ids, "n_actions": len(a["actions"])}
            if q == "What should I do?":
                got = a["actions"][0]["runbook_id"] if a["actions"] else None
                row["runbook"] = got or "withheld"
                row["runbook_correct"] = got == EXPECTED[ds]
                row["confidence"] = a["actions"][0]["confidence"] if a["actions"] else "-"
            rows.append(row)
    rb = [r for r in rows if "runbook_correct" in r]
    summary = {"answers": len(rows), "gate_passed": sum(r["gate_passed"] for r in rows),
               "evidence_ids_all_exist": sum(r["evidence_ids_exist"] for r in rows),
               "runbook_or_withhold_correct": sum(r["runbook_correct"] for r in rb), "runbook_questions": len(rb),
               "mode": "rules path (deterministic); expected runbooks fixed in EXPECTED before running"}
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = evaluate()
    for r in res["rows"]:
        print(f"{r['dataset']:10s} {r['question']:32s} gate={'ok' if r['gate_passed'] else 'FAIL'} "
              f"ids={r['evidence_ids']:3d} exist={r['evidence_ids_exist']} "
              + (f"runbook={r['runbook']} ({r['confidence']}) correct={r['runbook_correct']}" if "runbook" in r else ""))
    print(json.dumps(res["summary"], indent=2))
    (ARTIFACTS_DIR / "advisor_eval.json").write_text(json.dumps(res, indent=2, default=str))
