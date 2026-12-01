"""
INSTRUCTOR REFERENCE - corrected transaction monitoring rules.

Do not hand this file to trainees. It is the answer key for the Week 1
"inherited codebase" task and it produces the alert queue (alerts.json)
that the instructor demos use.

Usage:
    python instructor/reference_rules.py data/mini_trans.csv data/alerts.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd

# Static teaching FX rates to CAD. In production this comes from a daily rate feed.
FX_TO_CAD = {
    "Canadian Dollar": 1.0, "US Dollar": 1.37, "Euro": 1.50, "UK Pound": 1.75,
    "Swiss Franc": 1.55, "Australian Dollar": 0.90, "Yen": 0.0093, "Yuan": 0.19,
    "Rupee": 0.016, "Mexican Peso": 0.075, "Brazil Real": 0.25, "Ruble": 0.015,
    "Shekel": 0.37, "Saudi Riyal": 0.37, "Bitcoin": 85000.0,
}

THRESHOLD_CAD = 10_000
STRUCT_FLOOR_CAD = 8_000
STRUCT_MIN_TXNS = 2
FAN_MIN_COUNTERPARTIES = 8
PASS_RATIO = 0.9
PASS_HOURS = 48
PASS_MIN_CAD = 10_000


@dataclass
class Alert:
    alert_id: str
    rule: str
    account_key: str
    window_start: str
    window_end: str
    total_cad: float
    txn_count: int
    txn_ids: list[int]
    counterparties: list[str]


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"From Bank": str, "To Bank": str, "Account": str, "Account.1": str})
    df = df.rename(columns={
        "Timestamp": "ts", "From Bank": "from_bank", "Account": "from_acct",
        "To Bank": "to_bank", "Account.1": "to_acct", "Amount Received": "amt_recv",
        "Receiving Currency": "cur_recv", "Amount Paid": "amt_paid",
        "Payment Currency": "cur_paid", "Payment Format": "fmt", "Is Laundering": "label"})
    df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    df["txn_id"] = range(len(df))
    # FIX: an account is only unique within its bank
    df["src"] = df.from_bank + "|" + df.from_acct
    df["dst"] = df.to_bank + "|" + df.to_acct
    # FIX: convert both legs to CAD before comparing with a CAD threshold
    df["paid_cad"] = df.amt_paid * df.cur_paid.map(FX_TO_CAD)
    df["recv_cad"] = df.amt_recv * df.cur_recv.map(FX_TO_CAD)
    if df[["paid_cad", "recv_cad"]].isna().any().any():
        missing = set(df.cur_paid[df.paid_cad.isna()]) | set(df.cur_recv[df.recv_cad.isna()])
        raise ValueError(f"No FX rate for: {missing}")
    # FIX: self-transfers (Reinvestment) are not counterparties
    df["self_loop"] = df.src == df.dst
    return df


def _alert_id(rule: str, key: str, start) -> str:
    return "AL-" + hashlib.sha1(f"{rule}|{key}|{start}".encode()).hexdigest()[:10].upper()


def _mk(rule, key, grp, counterparty_col) -> Alert:
    start, end = grp.ts.min(), grp.ts.max()
    return Alert(_alert_id(rule, key, start), rule, key, str(start), str(end),
                 round(float(grp.paid_cad.sum()), 2), len(grp), grp.txn_id.tolist(),
                 sorted(grp[counterparty_col].unique().tolist()))


def structuring(df: pd.DataFrame) -> list[Alert]:
    """Cash just below the threshold that totals >= threshold in a ROLLING 24h window."""
    cash = df[(df.fmt == "Cash") & (df.paid_cad >= STRUCT_FLOOR_CAD) & (df.paid_cad < THRESHOLD_CAD)]
    alerts = []
    for key, grp in cash.groupby("dst"):
        grp = grp.sort_values("ts")
        for i in range(len(grp)):
            win = grp[(grp.ts >= grp.ts.iloc[i]) & (grp.ts < grp.ts.iloc[i] + pd.Timedelta(hours=24))]
            if len(win) >= STRUCT_MIN_TXNS and win.paid_cad.sum() >= THRESHOLD_CAD:
                alerts.append(_mk("STRUCTURING", key, win, "src"))
                break
    return alerts


def _fan(df: pd.DataFrame, hub_col: str, other_col: str, rule: str) -> list[Alert]:
    """Distinct counterparties (not transaction count) within a rolling 24h window."""
    d = df[~df.self_loop]
    counts = d.groupby(hub_col)[other_col].nunique()
    alerts = []
    for key in counts[counts >= FAN_MIN_COUNTERPARTIES].index:
        grp = d[d[hub_col] == key].sort_values("ts")
        for i in range(len(grp)):
            win = grp[(grp.ts >= grp.ts.iloc[i]) & (grp.ts < grp.ts.iloc[i] + pd.Timedelta(hours=24))]
            if win[other_col].nunique() >= FAN_MIN_COUNTERPARTIES:
                alerts.append(_mk(rule, key, win, other_col))
                break
    return alerts


def pass_through(df: pd.DataFrame) -> list[Alert]:
    """Inflow followed (not preceded) by an outflow of 90-100% of it within 48h."""
    d = df[~df.self_loop]
    ins = d[d.recv_cad >= PASS_MIN_CAD][["dst", "ts", "recv_cad", "txn_id"]].rename(
        columns={"dst": "acct", "txn_id": "in_id"}).sort_values("ts")
    outs = d[["src", "ts", "paid_cad", "txn_id"]].rename(
        columns={"src": "acct", "ts": "ts_out", "txn_id": "out_id"}).sort_values("ts_out")
    # FIX: merge_asof forward in time instead of a cartesian merge with abs()
    m = pd.merge_asof(ins, outs, left_on="ts", right_on="ts_out", by="acct",
                      direction="forward", tolerance=pd.Timedelta(hours=PASS_HOURS),
                      allow_exact_matches=False)
    m = m[(m.paid_cad >= PASS_RATIO * m.recv_cad) & (m.paid_cad <= m.recv_cad)]
    alerts = []
    for key, grp in m.groupby("acct"):
        ids = grp.in_id.tolist() + grp.out_id.astype(int).tolist()
        sub = df[df.txn_id.isin(ids)]
        alerts.append(_mk("PASS_THROUGH", key, sub, "dst"))
    return alerts


def run_all(df: pd.DataFrame) -> list[Alert]:
    # FIX: keep one alert per (rule, account) instead of one per account
    return (structuring(df) + _fan(df, "dst", "src", "FAN_IN")
            + _fan(df, "src", "dst", "FAN_OUT") + pass_through(df))


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    df = load(src)
    alerts = run_all(df)
    Path(out).write_text(json.dumps([asdict(a) for a in alerts], indent=2, default=str))
    by_rule = pd.Series([a.rule for a in alerts]).value_counts().to_dict()
    print(f"{len(alerts)} alerts -> {out}  {by_rule}")
