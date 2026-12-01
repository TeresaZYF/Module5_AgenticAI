"""
INSTRUCTOR - wiring tests for the LLM code path of demo 06, using a stub model.

Runs without an API key. Checks that: the planner's tools are executed, the
policy node adds mandatory checks, the validator rejects an invented
transaction id and triggers exactly one retry, the interrupt pauses for a
human and the override is recorded in the case file.

    python -m pytest -q instructor/test_agent_wiring.py
"""
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demos"))
agent = importlib.import_module("06_investigation_graph")


class StubLLM:
    def __init__(self):
        self.assess_calls = 0
        self.prompts = []

    def with_structured_output(self, schema):
        outer = self

        class Runner:
            def invoke(self, prompt):
                outer.prompts.append(prompt)
                if schema is agent.InvestigationPlan:
                    alert = json.loads(prompt.split("Alert: ")[1].split("\nAvailable")[0])
                    return schema(steps=[agent.PlanStep(tool="get_kyc_profile",
                                                        args={"account_key": alert["account_key"]}, why="who"),
                                         agent.PlanStep(tool="search_guidance",
                                                        args={"query": "structuring cash"}, why="rules")])
                outer.assess_calls += 1
                bad = outer.assess_calls == 1  # first answer cites a txn that does not exist
                return schema(disposition="ESCALATE", typologies=["structuring"], indicator_ids=["IND-01"],
                              key_txn_ids=[999999] if bad else [], sanctions_resolution="none",
                              rationale="stub", confidence="medium")
        return Runner()

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content="DRAFT STR NARRATIVE stub")


def test_llm_path_with_retry_and_override(monkeypatch):
    stub = StubLLM()
    monkeypatch.setattr(agent, "get_llm", lambda: stub)
    alert_id = "AL-D94A90BCDB"  # structuring case with the planted prompt injection
    seen = {}

    def reviewer(payload):
        seen.update(payload)
        return {"decision": "CLOSE", "comment": "override for test"}

    out = agent.investigate(alert_id, offline=False, reviewer=reviewer)
    nodes = [e["node"] for e in out["audit"]]
    assert stub.assess_calls == 2, "validator should force exactly one retry"
    assert nodes.count("assess") == 2
    added = next(e for e in out["audit"] if e["node"] == "policy_check")["added"]
    assert "get_account_transactions" in added and "profile_vs_activity" in added
    assert any(e["node"] == "policy_check" and "screen_sanctions" in e["added"] for e in out["audit"])
    assert seen["recommendation"] == "ESCALATE"
    case = json.loads((agent.CASES / f"{alert_id}.json").read_text())
    assert case["final_disposition"] == "CLOSE" and case["agent_agreed_with_analyst"] is False
    # the retry prompt must carry the validator's feedback
    assert any("previous answer was rejected" in p for p in stub.prompts)
    # untrusted free text reaches the model only inside the labelled wrapper
    assert any("untrusted_free_text" in p for p in stub.prompts)
