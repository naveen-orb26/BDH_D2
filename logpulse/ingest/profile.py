"""profile.json per dataset: what is in the logs, measured from events.parquet + the parse stats."""
import json

from logpulse.common.config import ASSUMED_YEAR, LABELLED, WINDOWS_MAX_LINES, artifacts, processed
from logpulse.ingest.store import connect


def build_profile(dataset: str) -> dict:
    ev = (processed(dataset) / "events.parquet").as_posix()
    tp = (processed(dataset) / "templates.parquet").as_posix()
    stats = json.loads((artifacts(dataset) / "parse_stats.json").read_text())
    con = connect()
    con.execute(f"CREATE VIEW e AS SELECT * FROM read_parquet('{ev}')")
    con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet('{tp}')")
    n, t0, t1, n_comp = con.execute("SELECT count(*), min(ts), max(ts), count(DISTINCT component) FROM e").fetchone()
    levels = dict(con.execute("SELECT coalesce(level, 'none'), count(*) FROM e GROUP BY 1 ORDER BY 2 DESC").fetchall())
    comps = con.execute("SELECT component, count(*) AS n FROM e GROUP BY 1 ORDER BY 2 DESC LIMIT 10").df()
    cats = dict(con.execute("SELECT t.category, sum(t.count) FROM t GROUP BY 1 ORDER BY 2 DESC").fetchall())
    top_t = con.execute("SELECT template_id, name, category, count FROM t ORDER BY count DESC LIMIT 10").df()
    n_tpl, n_new = con.execute("SELECT count(*), count(*) FILTER (WHERE template_id LIKE 'N%') FROM t").fetchone()
    out_of_order = con.execute("SELECT count(*) FROM (SELECT ts < lag(ts) OVER (ORDER BY line_no) AS back FROM e) "
                               "WHERE back").fetchone()[0]
    dup = con.execute("SELECT coalesce(sum(c - 1), 0) FROM (SELECT count(*) c FROM e GROUP BY ts, component, "
                      "template_id, session_id HAVING count(*) > 1)").fetchone()[0]
    label = None
    if dataset in LABELLED:
        pos, lab = con.execute("SELECT sum(label), count(label) FROM e").fetchone()
        label = {"line_level_anomaly_ratio": round(pos / lab, 4) if lab else None, "lines_labelled": int(lab or 0),
                 "lines_anomalous": int(pos or 0)}
        if dataset == "hdfs":
            from logpulse.ingest.adapters.hdfs import load_block_labels
            labs = load_block_labels()
            label.update({"blocks": len(labs), "blocks_anomalous": int(sum(labs.values())),
                          "block_anomaly_ratio": round(sum(labs.values()) / len(labs), 4)})
    con.close()

    notes = []
    if dataset in ASSUMED_YEAR:
        notes.append(f"timestamps have no year: assumed {ASSUMED_YEAR[dataset]} (+1 when the month wraps Dec->Jan)")
    if dataset == "windows":
        notes.append(f"slice: only the first {WINDOWS_MAX_LINES:,} lines of Windows.log (26 GiB total) are used")
    if stats.get("slice_note"):
        notes.append(stats["slice_note"])
    if dataset in {"healthapp", "openssh", "proxifier"}:
        notes.append("no level field: error/warn counts come from event-type categories (rules)")

    prof = {
        "dataset": dataset, "file": stats["file"],
        "lines_read": stats["lines_read"], "lines_parsed": int(n), "unparsed": stats["unparsed"],
        "unparsed_rate": round(stats["unparsed"] / max(stats["lines_read"], 1), 6),
        "unparsed_examples": stats["unparsed_examples"],
        "time_start": str(t0), "time_end": str(t1), "span_days": round((t1 - t0).total_seconds() / 86400, 2),
        "components": int(n_comp), "top_components": comps.to_dict("records"),
        "levels": levels, "event_categories": cats,
        "templates": int(n_tpl), "templates_learned_on_train": int(n_tpl - n_new), "templates_new_after_freeze": int(n_new),
        "top_templates": top_t.to_dict("records"),
        "labels": label, "out_of_order_lines": int(out_of_order), "duplicate_events": int(dup),
        "parse_seconds": round(stats["pass1_seconds"] + stats["pass2_seconds"], 1),
        "split": {"train_end": stats["train_end"], "val_end": stats["val_end"]},
        "drain": stats["drain"], "notes": notes,
    }
    path = processed(dataset) / "profile.json"
    path.write_text(json.dumps(prof, indent=2, default=str))
    print(f"[{dataset}] profile: {n:,} lines, {prof['span_days']} days, {n_comp} components, {n_tpl} templates "
          f"({n_new} new after freeze), unparsed {prof['unparsed_rate']:.4%}, parse {prof['parse_seconds']}s")
    return prof
