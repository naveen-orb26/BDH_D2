"""Collect every measured number into one Markdown table (for PROJECT-CONTEXT section 9).

    python -m logpulse.eval.report > runs/results.md
"""
import json

from logpulse.common.config import DATASETS, artifacts, processed


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def rows():
    out = []
    for ds in DATASETS:
        prof = load(processed(ds) / "profile.json")
        if not prof:
            continue
        pa = load(artifacts(ds) / "parser_accuracy.json")
        ch = load(artifacts(ds) / "chunking.json")
        ev = load(processed(ds) / "evaluation.json")
        fnd = load(processed(ds) / "findings.json")
        unit = "sessions" if ch["unit_type"] == "session" else f"{ch['window_s']} s windows"
        out.append((ds, "Lines parsed / unparsed rate", f"{prof['lines_parsed']:,} / {prof['unparsed_rate']:.4%}",
                    f"profile.json; parse time {prof['parse_seconds']} s"))
        out.append((ds, "Time span; event types (new after freeze)",
                    f"{prof['span_days']} days; {prof['templates']} ({prof['templates_new_after_freeze']})",
                    "Drain3 learns on train period, frozen, matches the rest"))
        if pa:
            out.append((ds, "Parser GA / PA (2k sample)",
                        f"{pa['grouping_accuracy']:.3f} / {pa['parsing_accuracy']:.3f}",
                        "LogHub 2k ground truth; Drain3 learns on all 2k lines"))
        out.append((ds, "Units (train/val/test)",
                     f"{ch['n_units']:,} {unit} ({'/'.join(str(ch['per_split'][s]['units']) for s in ['train', 'val', 'test'])})",
                     "chronological 60/20/20 by line time"))
        if ev and "labelled" in ev:
            lab = ev["labelled"]
            for d in ["D1", "D2", "D3", "D5", "SUP", "vote_any_unsupervised", "vote_2plus_unsupervised"]:
                if d in lab["detectors"]:
                    m = lab["detectors"][d]
                    out.append((ds, f"{d} test P/R/F1/MCC",
                                f"{m['precision']:.3f} / {m['recall']:.3f} / {m['f1']:.3f} / {m['mcc']:.3f}",
                                f"REAL labels, test split ({lab['test_units']:,} units, {lab['test_anomalous']:,} anomalous); "
                                f"PR-AUC {m.get('pr_auc', '-')}; false alarms/day {m['false_alarms_per_day']}"))
        if ev and "pseudo" in ev:
            m = ev["pseudo"]["detectors"]["vote_any_unsupervised"]
            out.append((ds, "Vote-any vs PSEUDO-labels P/R/F1",
                        f"{m['precision']:.3f} / {m['recall']:.3f} / {m['f1']:.3f}", "PSEUDO: " + ev["pseudo"]["rule"]))
        if ev:
            s = ev["synthetic"]
            out.append((ds, "SYNTHETIC detection rate (error burst 3x p95 / unseen event / volume x5)",
                        " / ".join(f"{s['detection_rate'][k]['vote_any_unsupervised']:.2f}"
                                   for k in ["error_burst", "unseen_event", "volume_spike"]),
                        f"SYNTHETIC, {s['per_kind_n']} test units per kind; clean units flagged {s['clean_flag_rate']:.3f}; "
                        "burst by size: " + ", ".join(f"{k} {v:.2f}" for k, v in s["error_burst_by_size"].items())))
        if fnd:
            es = fnd["early_signals_summary"]
            if "chance_rate" in es:
                out.append((ds, "Early flag before burst / chance rate",
                            f"{es['early_flag_rate']:.3f} / {es['chance_rate']} (median lead {es['median_lead_minutes']} min)",
                            es["mode"]))
            rej = fnd.get("rejections", {})
            c_rev = rej.get("total_critic_revisions", 0)
            g_rej = rej.get("total_gate_rejections", 0)
            m_used = fnd.get("model_used") or "none"
            fb_n = len(fnd.get("fallbacks_tried", []))
            out.append((ds, "Agents",
                        f"{len(fnd['top_anomalies'])} findings + {len(fnd['early_signals'])} signals; "
                        f"critic {fnd['critic']['verdict']} (rev {c_rev}); gate passed {fnd['gate']['passed']} (rej {g_rej})",
                        f"generated_by={fnd['generated_by']}; model={m_used}; fallbacks_tried={fb_n}"))
    return out


if __name__ == "__main__":
    print("| Dataset | Metric | Value | How measured |\n|---|---|---|---|")
    for r in rows():
        print("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
