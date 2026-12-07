"""HealthApp: `20171223-22:15:29:606|Step_LSC|30002312|message`. No level field.
From 2018 the date is NOT zero-padded: `201811-0:0:0:190` = 2018-1-1 00:00:00.190. Rule: an 8-digit date is
YYYYMMDD; a shorter one is YYYY + 1-digit month + day (the data covers Dec 2017 - Jan 2018, so months are 1 digit)."""
import pandas as pd

from logpulse.ingest.adapters import finish, regex_frame

RAW_FILE = "HealthApp.log"
SAMPLE_FILE = "HealthApp_2k.log"
PATTERN = (r"^(?P<date>\d{6,8})-(?P<h>\d{1,2}):(?P<m>\d{1,2}):(?P<s>\d{1,2}):(?P<ms>\d{1,3})\|(?P<component>[^|]*)\|"
           r"(?P<pid>\d+)\|(?P<message>.*)$")
DRAIN = {"sim_th": 0.2, "depth": 4}


def to_frame(lines, first_line_no, state):
    df = regex_frame(lines, PATTERN, first_line_no)
    d = df["date"].fillna("")
    padded = d.str.len() == 8
    year = d.str[:4]
    month = d.str[4:6].where(padded, d.str[4:5])
    day = d.str[6:8].where(padded, d.str[5:])
    text = (year + "-" + month.str.zfill(2) + "-" + day.str.zfill(2) + " " + df["h"].str.zfill(2) + ":"
            + df["m"].str.zfill(2) + ":" + df["s"].str.zfill(2) + "." + df["ms"].str.zfill(3))
    ts = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    return finish(df, ts, df["component"], None, df["message"])
