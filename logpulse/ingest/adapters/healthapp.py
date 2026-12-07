"""HealthApp: `20171223-22:15:29:606|Step_LSC|30002312|message`. No level field."""
import pandas as pd

from logpulse.ingest.adapters import finish, regex_frame

RAW_FILE = "HealthApp.log"
SAMPLE_FILE = "HealthApp_2k.log"
PATTERN = r"^(?P<time>\d{8}-\d{1,2}:\d{1,2}:\d{1,2}:\d{1,3})\|(?P<component>[^|]*)\|(?P<pid>\d+)\|(?P<message>.*)$"
DRAIN = {"sim_th": 0.2, "depth": 4}


def to_frame(lines, first_line_no, state):
    df = regex_frame(lines, PATTERN, first_line_no)
    # the millisecond part is not zero-padded (e.g. ":5" = 5 ms), so pad it before parsing
    t = df["time"].str.replace(r":(\d{1,3})$", lambda m: "." + m.group(1).zfill(3), regex=True)
    ts = pd.to_datetime(t, format="%Y%m%d-%H:%M:%S.%f", errors="coerce")
    return finish(df, ts, df["component"], None, df["message"])
