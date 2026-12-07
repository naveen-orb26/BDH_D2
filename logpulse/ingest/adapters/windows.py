"""Windows CBS: `2016-09-28 04:30:30, Info                  CBS    message`. Only the first ~2M lines are used."""
import pandas as pd

from logpulse.ingest.adapters import finish, regex_frame

RAW_FILE = "Windows_first2M.log"
SAMPLE_FILE = "Windows_2k.log"
PATTERN = r"^(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}), (?P<level>\w+)\s+(?P<component>\S+)\s+(?P<message>.*)$"
DRAIN = {"sim_th": 0.7, "depth": 5}


def to_frame(lines, first_line_no, state):
    df = regex_frame(lines, PATTERN, first_line_no)
    ts = pd.to_datetime(df["time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    return finish(df, ts, df["component"], df["level"], df["message"])
