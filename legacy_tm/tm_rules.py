"""transaction monitoring rules v2 (do not change thresholds without FIU sign-off)"""
import pandas as pd
from config import *


def load(path):
    df = pd.read_csv(path)
    df.columns = ["ts", "from_bank", "from_acct", "to_bank", "to_acct",
                  "amt_recv", "cur_recv", "amt_paid", "cur_paid", "fmt", "label"]
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def structuring(df):
    # cash deposits just under the threshold that add up over the day
    cash = df[(df.fmt == "Cash") & (df.amt_paid >= 9000) & (df.amt_paid < REPORTING_THRESHOLD)]
    cash = cash.assign(day=cash.ts.dt.date)
    g = cash.groupby(["to_acct", "day"]).agg(n=("amt_paid", "size"), total=("amt_paid", "sum"))
    hits = g[(g.n >= STRUCTURING_MIN_TXNS) & (g.total >= REPORTING_THRESHOLD)].reset_index()
    return pd.DataFrame({"account": hits.to_acct, "rule": "STRUCTURING",
                         "detail": hits.total.round(2).astype(str)})


def fan_in(df):
    out = []
    for acct, grp in df.groupby("to_acct"):
        grp = grp.set_index("ts").sort_index()
        cnt = grp["from_acct"].rolling("24h").count()
        if cnt.max() >= FANIN_MIN:
            out.append({"account": acct, "rule": "FAN_IN", "detail": int(cnt.max())})
    return pd.DataFrame(out)


def fan_out(df):
    out = []
    for acct, grp in df.groupby("from_acct"):
        grp = grp.set_index("ts").sort_index()
        cnt = grp["to_acct"].rolling("24h").count()
        if cnt.max() >= FANOUT_MIN:
            out.append({"account": acct, "rule": "FAN_OUT", "detail": int(cnt.max())})
    return pd.DataFrame(out)


def pass_through(df):
    # money comes in and most of it leaves again quickly
    out = []
    ins = df[["to_acct", "ts", "amt_recv"]].rename(columns={"to_acct": "acct"})
    outs = df[["from_acct", "ts", "amt_paid"]].rename(columns={"from_acct": "acct"})
    m = ins.merge(outs, on="acct", suffixes=("_in", "_out"))
    m = m[m.acct.notna()]
    dt = (m.ts_out - m.ts_in).abs().dt.total_seconds() / 3600
    m = m[(dt <= PASSTHRU_HOURS) & (m.amt_paid >= PASSTHRU_RATIO * m.amt_recv) & (m.amt_recv > 5000)]
    for acct in m.acct.unique():
        out.append({"account": acct, "rule": "PASS_THROUGH", "detail": ""})
    return pd.DataFrame(out)


def run_all(df):
    alerts = pd.concat([structuring(df), fan_in(df), fan_out(df), pass_through(df)])
    alerts = alerts.drop_duplicates(subset=["account"])
    return alerts
