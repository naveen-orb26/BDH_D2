"""BGL: `- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO msg`.
First field is the label: `-` = normal, anything else = alert category (anomalous)."""
import pandas as pd

from logpulse.ingest.adapters import finish, regex_frame

RAW_FILE = "BGL.log"
SAMPLE_FILE = "BGL_2k.log"
PATTERN = (r"^(?P<label>\S+) (?P<epoch>\d+) (?P<date>\S+) (?P<node>\S+) (?P<time>\S+) (?P<node2>\S+) "
           r"(?P<type>\S+) (?P<component>\S+) (?P<level>\S+)(?: (?P<message>.*))?$")
DRAIN = {"sim_th": 0.5, "depth": 4}


def to_frame(lines, first_line_no, state):
    df = regex_frame(lines, PATTERN, first_line_no)
    ts = pd.to_datetime(df["time"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce")
    # a few lines have a broken full time: fall back to the epoch seconds
    epoch = pd.to_datetime(pd.to_numeric(df["epoch"], errors="coerce"), unit="s", errors="coerce")
    ts = ts.fillna(epoch)
    label = df["label"].map(lambda x: None if pd.isna(x) else int(x != "-"))
    msg = df["message"].fillna("").where(df["label"].notna())
    return finish(df, ts, df["component"], df["level"], msg, None, pd.array(label, dtype="Int8"))
