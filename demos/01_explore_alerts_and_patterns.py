"""
Demo 01 - Explore the transaction data, the laundering patterns file and the alert queue.

Shows trainees three things before any AI is involved:
  1. What the IBM data looks like (formats, currencies, self-loops, label rate)
  2. How to parse the patterns file into typology-labelled attempts
  3. How an alert queue compares with ground truth (precision of the rules)

Usage:
    python demos/01_explore_alerts_and_patterns.py [path/to/Trans.csv] [path/to/Patterns.txt]
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
trans = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/mini_trans.csv"
pats = sys.argv[2] if len(sys.argv) > 2 else ROOT / "data/mini_patterns.txt"

df = pd.read_csv(trans, dtype={"From Bank": str, "To Bank": str, "Account": str, "Account.1": str})
df["txn_id"] = range(len(df))
print(f"Rows: {len(df):,}   Columns: {list(df.columns)}")
print(f"Date range: {df.Timestamp.min()} -> {df.Timestamp.max()}")
print(f"Laundering rate: 1 in {round(1 / df['Is Laundering'].mean()):,} transactions")
print("\nPayment formats:\n", df["Payment Format"].value_counts().to_string())
print("\nPayment currencies (top 6):\n", df["Payment Currency"].value_counts().head(6).to_string())
self_loops = (df["From Bank"] + df.Account == df["To Bank"] + df["Account.1"]).mean()
print(f"\nSelf-loop share (same bank+account on both sides): {self_loops:.1%}")

# --- Patterns file: BEGIN LAUNDERING ATTEMPT - <TYPE>: <detail> ... END LAUNDERING ATTEMPT
attempts, current = [], None
for line in Path(pats).read_text().splitlines():
    if line.startswith("BEGIN LAUNDERING ATTEMPT"):
        typ = re.search(r"- ([A-Z\-]+)", line).group(1)
        current = {"typology": typ, "rows": []}
    elif line.startswith("END LAUNDERING ATTEMPT") and current:
        attempts.append(current)
        current = None
    elif current is not None and line.strip():
        current["rows"].append(line.split(","))
print("\nLaundering attempts by typology:", dict(Counter(a["typology"] for a in attempts)))
print("Mean transactions per attempt:", round(sum(len(a["rows"]) for a in attempts) / len(attempts), 1))

# --- Alert queue vs ground truth
alerts_path = ROOT / "data/alerts.json"
if alerts_path.exists():
    alerts = json.loads(alerts_path.read_text())
    laundering = set(df.txn_id[df["Is Laundering"] == 1])
    rows = [{"rule": a["rule"], "true_positive": bool(set(a["txn_ids"]) & laundering)} for a in alerts]
    q = pd.DataFrame(rows)
    summary = q.groupby("rule").true_positive.agg(alerts="size", true_pos="sum")
    summary["precision"] = (summary.true_pos / summary.alerts).round(2)
    print("\nAlert queue quality by rule:\n", summary.to_string())
    flagged = set(i for a in alerts for i in a["txn_ids"])
    print(f"Transaction-level recall: {len(flagged & laundering) / len(laundering):.0%} "
          f"of laundering transactions appear in at least one alert")
    print("\nTake-away: rules are tuned for recall, so many alerts are false positives. "
          "The agent's job is to investigate each one and recommend ESCALATE or CLOSE with evidence.")
