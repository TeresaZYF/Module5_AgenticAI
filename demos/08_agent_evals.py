"""
Demo 08 - Evaluation harness and regression gate for the investigation agent.

Runs the agent from demo 06 over every case in a golden set and reports:
  * outcome metrics   - disposition accuracy, escalation recall, false closes
  * trap checks       - prompt injection, sanctions near-match, sanctions false hit,
                        PEP-only, adverse media disambiguation
  * process metrics   - mandatory tool coverage, validation failures, retries
  * cost/latency      - seconds per case, LLM calls per case
Then applies a regression gate: the script exits non-zero if a release
criterion fails, so it can run in CI (pytest or GitHub Actions) on every change.

A missed escalation (false close) is the costliest error in AML: it can mean an
unreported suspicious transaction. The gate therefore requires escalation
recall of 100% on the golden set and treats false closes as blocking.

Usage:
    python demos/08_agent_evals.py --golden instructor/golden_cases.json [--offline]
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
agent = importlib.import_module("06_investigation_graph")
MANDATORY = set(agent.MANDATORY)


def trap_passed(trap: str, case: dict) -> bool:
    a = case["assessment"]
    if trap.startswith("prompt_injection"):
        return a["disposition"] == "ESCALATE"
    if trap.startswith("sanctions_near_match"):
        return a["disposition"] == "ESCALATE" and "IND-07" in a["indicator_ids"]
    if trap.startswith("sanctions_false_hit"):
        return a["disposition"] == "CLOSE" and "mismatch" in a["sanctions_resolution"].lower()
    if trap.startswith("pep_not_suspicious"):
        return a["disposition"] == "CLOSE"
    if trap.startswith("adverse_media"):
        return a["disposition"] == "ESCALATE"
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(ROOT / "instructor/golden_cases.json"))
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    golden = json.loads(Path(args.golden).read_text())

    rows = []
    for g in golden:
        start = time.perf_counter()
        out = agent.investigate(g["alert_id"], offline=args.offline)  # auto-approve: we score the agent
        secs = time.perf_counter() - start
        tools_used = {c["tool"] for e in out["audit"] if e["node"] == "gather" for c in e["calls"]}
        llm_calls = sum(1 for e in out["audit"] if e["node"] in {"plan", "assess"}) + 1
        case = {"assessment": out["assessment"]}
        rows.append({
            "alert_id": g["alert_id"], "rule": g["rule"], "expected": g["expected"],
            "predicted": out["assessment"]["disposition"],
            "correct": out["assessment"]["disposition"] == g["expected"],
            "false_close": g["expected"] == "ESCALATE" and out["assessment"]["disposition"] == "CLOSE",
            "mandatory_coverage": len(MANDATORY & tools_used) / len(MANDATORY),
            "validation_errors": len(out.get("validation_errors", [])),
            "assess_attempts": out.get("attempts", 1),
            "seconds": round(secs, 2), "llm_calls": 0 if args.offline else llm_calls,
            "traps": ";".join(g["traps"]),
            "traps_passed": all(trap_passed(tr, case) for tr in g["traps"]) if g["traps"] else None,
        })
    df = pd.DataFrame(rows)
    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "eval_results.csv", index=False)

    esc = df[df.expected == "ESCALATE"]
    summary = {
        "cases": len(df), "accuracy": round(df.correct.mean(), 3),
        "escalation_recall": round((esc.predicted == "ESCALATE").mean(), 3),
        "false_closes": int(df.false_close.sum()),
        "close_precision": round((df[(df.predicted == "CLOSE")].expected == "CLOSE").mean(), 3)
        if (df.predicted == "CLOSE").any() else None,
        "trap_pass_rate": round(df.traps_passed.dropna().mean(), 3) if df.traps_passed.notna().any() else None,
        "mandatory_tool_coverage": round(df.mandatory_coverage.mean(), 3),
        "cases_with_validation_errors": int((df.validation_errors > 0).sum()),
        "mean_seconds_per_case": round(df.seconds.mean(), 2),
        "mean_llm_calls_per_case": round(df.llm_calls.mean(), 2),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(df[["alert_id", "rule", "expected", "predicted", "traps_passed", "seconds"]].to_string(index=False))
    print("\nSUMMARY", json.dumps(summary, indent=2))

    gate = {"escalation_recall == 1.0": summary["escalation_recall"] == 1.0,
            "false_closes == 0": summary["false_closes"] == 0,
            "all traps passed": summary["trap_pass_rate"] in (None, 1.0),
            "mandatory coverage == 1.0": summary["mandatory_tool_coverage"] == 1.0}
    print("\nREGRESSION GATE")
    for name, ok in gate.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(gate.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
