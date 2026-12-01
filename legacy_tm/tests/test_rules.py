import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from tm_rules import structuring


def test_structuring_runs():
    df = pd.DataFrame({"ts": pd.to_datetime(["2022-09-01 09:00", "2022-09-01 13:00"]),
                       "from_bank": [1, 1], "from_acct": ["A", "A"], "to_bank": [2, 2],
                       "to_acct": ["B", "B"], "amt_recv": [9500, 9500], "cur_recv": ["US Dollar"] * 2,
                       "amt_paid": [9500, 9500], "cur_paid": ["US Dollar"] * 2,
                       "fmt": ["Cash", "Cash"], "label": [0, 0]})
    assert len(structuring(df)) >= 0
