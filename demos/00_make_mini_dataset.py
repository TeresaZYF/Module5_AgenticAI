"""
Demo 00 - Build a small IBM-format AML dataset for offline smoke tests.

The real project uses the IBM "Transactions for Anti Money Laundering" data
from Kaggle (HI-Small_Trans.csv + HI-Small_Patterns.txt). That file is about
5M rows. This script writes a ~20K row file with the SAME column layout and
the SAME patterns-file format, with a handful of planted laundering schemes,
so instructors can run every demo in seconds and without a Kaggle account.

Output:
    data/mini_trans.csv
    data/mini_patterns.txt

Usage:
    python demos/00_make_mini_dataset.py
"""
from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

HEADER = ["Timestamp", "From Bank", "Account", "To Bank", "Account",
          "Amount Received", "Receiving Currency", "Amount Paid",
          "Payment Currency", "Payment Format", "Is Laundering"]
FORMATS = ["ACH", "Cheque", "Credit Card", "Wire", "Cash", "Reinvestment"]
START = datetime(2022, 9, 1)

banks = [f"{random.randint(10, 99999):05d}" for _ in range(40)]
accounts = [(random.choice(banks), f"{random.getrandbits(36):09X}") for _ in range(1500)]


def ts(t: datetime) -> str:
    return t.strftime("%Y/%m/%d %H:%M")


def row(t, src, dst, amt, fmt, cur="US Dollar", label=0):
    return [ts(t), src[0], src[1], dst[0], dst[1], f"{amt:.2f}", cur,
            f"{amt:.2f}", cur, fmt, label]


rows: list[list] = []
# 1) Background legitimate activity over 10 days
for _ in range(20000):
    t = START + timedelta(minutes=random.randint(0, 10 * 24 * 60))
    src = random.choice(accounts)
    fmt = random.choices(FORMATS, weights=[30, 15, 25, 8, 7, 15])[0]
    dst = src if fmt == "Reinvestment" else random.choice(accounts)
    amt = round(random.lognormvariate(6.5, 1.4), 2)
    cur = random.choices(["US Dollar", "Euro", "Canadian Dollar"], [80, 10, 10])[0]
    rows.append(row(t, src, dst, amt, fmt, cur))

patterns: list[str] = []


def add_pattern(name: str, txns: list[list]):
    patterns.append(f"BEGIN LAUNDERING ATTEMPT - {name}")
    for r in txns:
        r[-1] = 1
        rows.append(r)
        patterns.append(",".join(str(x) for x in r))
    patterns.append(f"END LAUNDERING ATTEMPT - {name.split(':')[0]}")
    patterns.append("")


# 2) Planted schemes
for k in range(3):  # FAN-IN: many senders into one account within hours
    hub = random.choice(accounts)
    t0 = START + timedelta(days=random.randint(1, 8), hours=random.randint(0, 12))
    senders = random.sample(accounts, 9)
    add_pattern("FAN-IN:  Max 16-degree Fan-In",
                [row(t0 + timedelta(minutes=37 * i), s, hub,
                     random.uniform(2500, 9000), "ACH") for i, s in enumerate(senders)])
for k in range(3):  # FAN-OUT
    hub = random.choice(accounts)
    t0 = START + timedelta(days=random.randint(1, 8), hours=random.randint(0, 12))
    add_pattern("FAN-OUT:  Max 16-degree Fan-Out",
                [row(t0 + timedelta(minutes=41 * i), hub, d,
                     random.uniform(3000, 8000), "Wire") for i, d in enumerate(random.sample(accounts, 8))])
for k in range(3):  # STRUCTURING-like CAD cash just under 10K, spread over < 24h
    acct, mule = random.sample(accounts, 2)
    t0 = START + timedelta(days=random.randint(1, 8), hours=20)
    add_pattern("STRUCTURING:  Cash below threshold (teaching addition, not an IBM typology)",
                [row(t0 + timedelta(hours=5 * i), acct, mule,
                     random.uniform(8600, 9950), "Cash", "Canadian Dollar") for i in range(3)])
for k in range(2):  # CYCLE
    ring = random.sample(accounts, 5)
    t0 = START + timedelta(days=random.randint(1, 7))
    amt = random.uniform(15000, 40000)
    add_pattern("CYCLE:  Max 5 hops",
                [row(t0 + timedelta(hours=6 * i), ring[i], ring[(i + 1) % 5],
                     amt * (0.98 ** i), "Wire") for i in range(5)])

rows.sort(key=lambda r: r[0])
with open(DATA / "mini_trans.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    w.writerows(rows)
(DATA / "mini_patterns.txt").write_text("\n".join(patterns))
print(f"Wrote {len(rows):,} transactions and {sum(1 for p in patterns if p.startswith('BEGIN'))} "
      f"laundering attempts to {DATA}")
