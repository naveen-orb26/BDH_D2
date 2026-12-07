"""HDFS_v1: `081109 203615 148 INFO dfs.DataNode$PacketResponder: message`.
Session = block ID(s) in the message (comma-joined if several). Label = block label from anomaly_label.csv."""
import re

import pandas as pd

from logpulse.common.config import raw
from logpulse.ingest.adapters import finish, regex_frame

RAW_FILE = "HDFS.log"
SAMPLE_FILE = "HDFS_2k.log"
LABEL_FILE = "anomaly_label.csv"
PATTERN = r"^(?P<date>\d{6}) (?P<time>\d{6}) (?P<pid>\d+) (?P<level>[A-Z]+) (?P<component>[^:]+): (?P<message>.*)$"
DRAIN = {"sim_th": 0.5, "depth": 4}
BLOCK_RE = re.compile(r"blk_-?\d+")


def load_block_labels() -> dict:
    df = pd.read_csv(raw("hdfs") / LABEL_FILE)
    return dict(zip(df["BlockId"], (df["Label"] == "Anomaly").astype(int)))


def to_frame(lines, first_line_no, state):
    df = regex_frame(lines, PATTERN, first_line_no)
    ts = pd.to_datetime(df["date"] + df["time"], format="%y%m%d%H%M%S", errors="coerce")
    blocks = df["message"].map(lambda m: list(dict.fromkeys(BLOCK_RE.findall(m))) if isinstance(m, str) else [])
    session = blocks.map(lambda b: ",".join(b) if b else None)
    if "labels" not in state:
        path = raw("hdfs") / LABEL_FILE
        state["labels"] = load_block_labels() if path.exists() else {}
    lab = state["labels"]
    label = blocks.map(lambda b: max((lab[x] for x in b if x in lab), default=None) if lab else None)
    return finish(df, ts, df["component"], df["level"], df["message"], session, pd.array(label, dtype="Int8"))
