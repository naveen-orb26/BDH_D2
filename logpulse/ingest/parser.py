"""Raw file -> events.parquet + templates.parquet for one dataset.

Pass 1 (stream): adapter splits header/message, the message is masked, rows go to a staging Parquet.
Pass 2 (templates): Drain3 LEARNS on the train period only (first 60% of lines by time), is FROZEN and saved,
then MATCHES the rest. Messages the frozen tree cannot match get a separate "new template" ID (N...),
which is what detector D1 (new event type) looks for. Work is done once per unique masked message (cache).
"""
import json
import re
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig

from logpulse.common.config import (BUDGET_MINUTES, CHUNK_LINES, SAMPLES_DIR, SPLIT, TIMING_LINES,
                                    artifacts, processed, raw)
from logpulse.ingest.adapters import get_adapter
from logpulse.ingest.store import connect

# ---- masking: replace values that change between lines (order matters) ----
MASKS = [
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"(?<!\S)[\w.-]+\.[A-Za-z]{2,}:\d+\b"), "<HOST>"),            # host.domain:port
    (re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?![\d.])"), "<IP>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]*\d[0-9a-fA-F]*[a-fA-F][0-9a-fA-F]*\b|\b[0-9a-fA-F]*[a-fA-F][0-9a-fA-F]*\d[0-9a-fA-F]*\b"),
     "<HEX>"),
    (re.compile(r"\b\d{1,3}(?:,\d{3})+\b"), "<NUM>"),                           # 1,234,567
    (re.compile(r"\b\d+(?:\.\d+)*\b"), "<NUM>"),
]
LEVEL_MAP = {"WARNING": "WARN", "INFORMATION": "INFO", "ERR": "ERROR"}

# ---- rules naming: category from keywords (first match wins) ----
CATEGORIES = [
    ("error", r"\b(error|errors|fail|failed|failure|fatal|exception|panic|corrupt\w*|invalid|refused|denied|"
              r"unable|cannot|can't|break-in|severe|critical|illegal|unexpected|lost|bad)\b"),
    ("timeout", r"(timeout|timed out|time out)"),
    ("warning", r"\b(warn\w*|retry\w*|slow|deprecated)\b"),
    ("restart", r"\b(start\w*|stop\w*|shutdown|shut down|restart\w*|reboot\w*|terminat\w*|boot\w*|initiali[sz]\w*)\b"),
    ("auth", r"\b(password|auth\w*|login|logged|user|session|pam_unix|ssh\w*)\b"),
    ("network", r"\b(connect\w*|socket|proxy|port|disconnect\w*|packet\w*|network|close|open)\b"),
    ("storage", r"\b(block|blocks|disk|file|write|read|replica\w*|cache|storage|memory)\b"),
]
CATEGORY_RES = [(c, re.compile(p, re.I)) for c, p in CATEGORIES]


def mask(s: pd.Series, extra: list | None = None) -> pd.Series:
    """Adapter-specific masks (adapter.EXTRA_MASKS) run first, then the shared MASKS."""
    out = s.fillna("")
    for rx, token in [(re.compile(p), t) for p, t in (extra or [])] + MASKS:
        out = out.str.replace(rx, token, regex=True)
    return out.str.replace(r"\s+", " ", regex=True).str.strip()


def drain_config(params: dict) -> TemplateMinerConfig:
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = params["sim_th"]
    cfg.drain_depth = params["depth"]
    cfg.drain_max_children = 100
    cfg.masking_instructions = []      # we mask ourselves (MASKS) so the cache key == Drain input
    cfg.profiling_enabled = False
    cfg.parametrize_numeric_tokens = True
    return cfg


def categorise(text: str) -> str:
    for cat, rx in CATEGORY_RES:
        if rx.search(text):
            return cat
    return "info"


def rule_name(text: str) -> str:
    words = [w for w in text.split() if "<" not in w and ">" not in w]
    return " ".join(words[:6])[:60] or text[:60]


def iter_lines(path: Path, chunk: int, max_lines: int | None):
    """Yield (first_line_no, [lines]) in chunks; line numbers are 1-based. Binary read = same numbering as the index."""
    buf, first, n = [], 1, 0
    with open(path, "rb") as f:
        for line in f:
            n += 1
            buf.append(line.decode("utf-8", "replace").rstrip("\r\n").lstrip("﻿"))   # drop a BOM
            if len(buf) >= chunk:
                yield first, buf
                first, buf = n + 1, []
            if max_lines and n >= max_lines:
                break
    if buf:
        yield first, buf


def pass1_stage(dataset: str, path: Path, staging: Path, max_lines: int | None) -> dict:
    """Adapter + mask, streamed in chunks to a staging parquet. Times the first TIMING_LINES lines."""
    adapter = get_adapter(dataset)
    total_bytes = path.stat().st_size
    state, writer = {}, None
    n_lines = n_unparsed = 0
    unparsed_examples, slice_note = [], None
    t0 = time.time()
    done_bytes = 0
    for first, lines in iter_lines(path, CHUNK_LINES, max_lines):
        done_bytes += sum(len(x) + 1 for x in lines)
        df = adapter.to_frame(lines, first, state)
        ok = df["ts"].notna() & df["message"].notna()
        n_lines += len(df)
        n_unparsed += int((~ok).sum())
        if len(unparsed_examples) < 5:
            unparsed_examples += [lines[i][:200] for i in (~ok).to_numpy().nonzero()[0][:5 - len(unparsed_examples)]]
        df = df[ok].copy()
        df["level"] = df["level"].str.upper().replace(LEVEL_MAP) if df["level"].notna().any() else df["level"]
        df["masked"] = mask(df["message"], getattr(adapter, "EXTRA_MASKS", None))
        df = df.drop(columns=["message"])
        df["component"] = df["component"].astype("string")
        df["level"] = df["level"].astype("string")
        df["session_id"] = df["session_id"].astype("string")
        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(staging, table.schema)
        writer.write_table(table.cast(writer.schema))
        if n_lines >= TIMING_LINES and slice_note is None and max_lines is None:
            elapsed = time.time() - t0
            projected = elapsed / done_bytes * total_bytes / 60
            print(f"  timing: first {n_lines:,} lines in {elapsed:.1f}s -> projected pass-1 time {projected:.1f} min")
            slice_note = f"pass-1 projection {projected:.1f} min (no slice needed)"
            if projected > BUDGET_MINUTES:
                max_lines = int(n_lines * BUDGET_MINUTES * 60 / elapsed)
                slice_note = f"pass-1 projection {projected:.1f} min > {BUDGET_MINUTES}: sliced to first {max_lines:,} lines"
                print("  " + slice_note)
    if writer:
        writer.close()
    return {"lines_read": n_lines, "unparsed": n_unparsed, "unparsed_examples": unparsed_examples,
            "pass1_seconds": round(time.time() - t0, 1), "slice_note": slice_note}


def pass2_templates(dataset: str, staging: Path, out_dir: Path, art_dir: Path, file_name: str,
                    sample: bool) -> dict:
    adapter = get_adapter(dataset)
    t0 = time.time()
    con = connect()
    con.execute(f"CREATE VIEW s AS SELECT * FROM read_parquet('{staging.as_posix()}')")
    if sample:      # benchmark mode: learn on all 2k lines
        t60 = t80 = con.execute("SELECT max(ts) + INTERVAL 1 SECOND FROM s").fetchone()[0]
    else:
        t60, t80 = con.execute(f"SELECT quantile_disc(ts, {SPLIT[0]}), quantile_disc(ts, {SPLIT[0] + SPLIT[1]}) "
                               f"FROM s").fetchone()
    train_msgs = con.execute("SELECT masked, min(line_no) AS first FROM s WHERE ts < ? GROUP BY masked "
                             "ORDER BY first", [t60]).df()
    other_msgs = con.execute("SELECT masked, min(line_no) AS first FROM s WHERE masked NOT IN "
                             "(SELECT masked FROM s WHERE ts < ?) GROUP BY masked ORDER BY first", [t60]).df()

    # learn on train messages (in order of first appearance) -> freeze
    cfg = drain_config(adapter.DRAIN)
    miner = TemplateMiner(persistence_handler=None, config=cfg)
    mapping = {}
    for m in train_msgs["masked"]:
        mapping[m] = "E" + str(miner.add_log_message(m)["cluster_id"])
    art_dir.mkdir(parents=True, exist_ok=True)
    miner.persistence_handler = FilePersistence(str(art_dir / "drain3_frozen.bin"))
    miner.save_state("frozen after train period")

    # match the rest against the frozen tree; unmatched -> a separate miner for NEW event types
    novel = TemplateMiner(persistence_handler=None, config=drain_config(adapter.DRAIN))
    n_matched = n_new = 0
    for m in other_msgs["masked"]:
        # same similarity rule Drain uses while learning (sim >= sim_th), but the frozen tree is not changed.
        # (drain3's match() demands an exact match, which turns every slight variant into a "new" event type)
        tokens = miner.drain.get_content_as_tokens(m)
        c = miner.drain.tree_search(miner.drain.root_node, tokens, miner.drain.sim_th, True)
        if c is not None:
            mapping[m] = "E" + str(c.cluster_id)
            n_matched += 1
        else:
            mapping[m] = "N" + str(novel.add_log_message(m)["cluster_id"])
            n_new += 1
    texts = {"E" + str(c.cluster_id): c.get_template() for c in miner.drain.clusters}
    texts.update({"N" + str(c.cluster_id): c.get_template() for c in novel.drain.clusters})

    map_df = pd.DataFrame({"masked": list(mapping.keys()), "template_id": list(mapping.values())})
    map_df.to_parquet(art_dir / "template_cache.parquet", index=False)   # masked message -> template_id
    con.register("map_df", map_df)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = out_dir / "events.parquet"
    con.execute(f"""COPY (SELECT s.line_no, s.ts, s.component, s.level, m.template_id, s.session_id,
                         CAST(s.label AS TINYINT) AS label, '{file_name}' AS file
                  FROM s JOIN map_df m USING (masked) ORDER BY s.line_no)
                  TO '{events.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    tpl = con.execute(f"SELECT template_id, count(*) AS count, min(ts) AS first_seen "
                      f"FROM read_parquet('{events.as_posix()}') GROUP BY template_id").df()
    tpl["text"] = tpl["template_id"].map(texts)
    tpl["name"] = tpl["text"].map(rule_name)
    tpl["category"] = tpl["text"].map(categorise)
    tpl["named_by"] = "rules"
    tpl["_kind"], tpl["_n"] = tpl["template_id"].str[0], tpl["template_id"].str[1:].astype(int)
    tpl = tpl.sort_values(["_kind", "_n"])[["template_id", "text", "count", "first_seen", "name", "category", "named_by"]]
    tpl.to_parquet(out_dir / "templates.parquet", index=False)
    con.close()

    split = {"train_end": str(t60), "val_end": str(t80), "rule": "train: ts < train_end; val: ts < val_end; else test"}
    (art_dir / "split.json").write_text(json.dumps(split, indent=2))
    return {"unique_messages_train": len(train_msgs), "unique_messages_other": len(other_msgs),
            "matched_after_freeze": n_matched, "new_after_freeze": n_new,
            "templates_learned": len(miner.drain.clusters), "templates_new": len(novel.drain.clusters),
            "pass2_seconds": round(time.time() - t0, 1), **split}


def parse_dataset(dataset: str, sample: bool = False, max_lines: int | None = None) -> dict:
    adapter = get_adapter(dataset)
    if sample:
        path = SAMPLES_DIR / dataset / adapter.SAMPLE_FILE
        out_dir, art_dir = processed(dataset) / "sample", artifacts(dataset) / "sample"
    else:
        path = raw(dataset) / adapter.RAW_FILE
        out_dir, art_dir = processed(dataset), artifacts(dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m logpulse.ingest.download --dataset {dataset}`")
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = out_dir / "_staging.parquet"
    print(f"[{dataset}] parsing {path}")
    s1 = pass1_stage(dataset, path, staging, max_lines)
    print(f"  pass 1: {s1['lines_read']:,} lines, {s1['unparsed']:,} unparsed, {s1['pass1_seconds']}s")
    s2 = pass2_templates(dataset, staging, out_dir, art_dir, path.name, sample)
    print(f"  pass 2: {s2['templates_learned']} templates learned on train, {s2['templates_new']} new after freeze, "
          f"{s2['pass2_seconds']}s")
    staging.unlink()
    stats = {"dataset": dataset, "file": path.name, "sample": sample, "drain": adapter.DRAIN, "masks":
             [t for _, t in MASKS], **s1, **s2}
    (art_dir / "parse_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    (art_dir / "adapter.json").write_text(json.dumps({"pattern": adapter.PATTERN, "drain": adapter.DRAIN,
                                                       "raw_file": adapter.RAW_FILE}, indent=2))
    return stats
