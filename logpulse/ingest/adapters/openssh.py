"""OpenSSH: `Dec 10 06:55:46 LabSZ sshd[24200]: message`. No year and no level: year assumed (config.ASSUMED_YEAR)."""
import pandas as pd

from logpulse.common.config import ASSUMED_YEAR
from logpulse.ingest.adapters import finish, regex_frame, roll_years

RAW_FILE = "SSH.log"
SAMPLE_FILE = "OpenSSH_2k.log"
PATTERN = (r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2}) (?P<time>\d{2}:\d{2}:\d{2}) (?P<host>\S+) "
           r"(?P<component>[\w\-]+)(?:\[(?P<pid>\d+)\])?: (?P<message>.*)$")
DRAIN = {"sim_th": 0.6, "depth": 5}
MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}


def to_frame(lines, first_line_no, state):
    df = regex_frame(lines, PATTERN, first_line_no)
    month = df["month"].map(MONTHS)
    year = roll_years(month, state, ASSUMED_YEAR["openssh"])
    text = year.astype(str) + "-" + month.astype("Int64").astype(str) + "-" + df["day"] + " " + df["time"]
    ts = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    return finish(df, ts, df["component"], None, df["message"])
