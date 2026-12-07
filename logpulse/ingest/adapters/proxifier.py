"""Proxifier: `[10.30 16:49:06] chrome.exe - message`. No year and no level: year assumed (config.ASSUMED_YEAR)."""
import pandas as pd

from logpulse.common.config import ASSUMED_YEAR
from logpulse.ingest.adapters import finish, regex_frame, roll_years

RAW_FILE = "Proxifier.log"
SAMPLE_FILE = "Proxifier_2k.log"
# system lines ("[07.26 16:40:55] Warning : ...") have no "<app> - " part: component = "proxifier"
PATTERN = r"^\[(?P<month>\d{2})\.(?P<day>\d{2}) (?P<time>\d{2}:\d{2}:\d{2})\] (?:(?P<component>[^\s].*?) - )?(?P<message>.*)$"
DRAIN = {"sim_th": 0.7, "depth": 3}   # picked from {0.6,0.7,0.8,0.9} on the 2k sample (GA is optimistic)
# "1,234 bytes (1.20 KB) sent": the size in brackets repeats the byte count, so drop it before templating.
# "lifetime 00:01" and "lifetime <1 sec" are the same field written two ways.
EXTRA_MASKS = [(r" \([\d.]+ [KMG]?B\)", ""), (r"lifetime .*$", "lifetime <DUR>")]


def to_frame(lines, first_line_no, state):
    df = regex_frame(lines, PATTERN, first_line_no)
    month = pd.to_numeric(df["month"], errors="coerce")
    year = roll_years(month, state, ASSUMED_YEAR["proxifier"])
    text = year.astype(str) + "-" + df["month"] + "-" + df["day"] + " " + df["time"]
    ts = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    return finish(df, ts, df["component"].fillna("proxifier"), None, df["message"])
