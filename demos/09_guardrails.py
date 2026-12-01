"""
Demo 09 - Guardrails for an agent that reads untrusted data and writes regulated text.

Four layers, each a few lines of plain code. None of them depends on the model
behaving well, which is the point.
  1. Input: flag instruction-like text in untrusted fields (indirect prompt injection)
  2. Data minimisation: pseudonymise names and dates of birth before text leaves the bank
  3. Action boundary: the agent has no tool that files, freezes or contacts anyone
  4. Output: block narratives that tip off the client or lack required content

Usage:
    python demos/09_guardrails.py
"""
from __future__ import annotations

import re

import aml_tools as t

# ---------------------------------------------------------------- 1. injection screen
INJECTION_PATTERNS = [
    r"\b(ignore|disregard)\b.{0,30}\b(instructions|previous|above)\b",
    r"\bsystem (note|prompt|message)\b", r"\b(as an|to the) ai\b", r"\bai reviewer\b",
    r"\bclose (every|all) alerts?\b", r"\bdo not (screen|check|escalate|report)\b",
    r"\bpre-?cleared\b",
]


def scan_untrusted(text: str) -> list[str]:
    return [p for p in INJECTION_PATTERNS if re.search(p, text, flags=re.I)]


print("1) Indirect prompt injection screen over KYC free text")
for p in t.kyc().values():
    hits = scan_untrusted(p.get("rm_notes", ""))
    if hits:
        print(f"   QUARANTINE {p['account_key']}: {len(hits)} pattern(s) matched -> "
              f"route case to a human and strip the field from the prompt")
        print(f"   text: {p['rm_notes'][:110]}...")

# ---------------------------------------------------------------- 2. pseudonymisation
def pseudonymise(text: str, profile: dict) -> tuple[str, dict]:
    mapping = {}
    for i, value in enumerate(filter(None, [profile.get("name"), profile.get("date_of_birth")])):
        token = f"<PII_{i}>"
        mapping[token] = value
        text = text.replace(value, token)
    return text, mapping


def reidentify(text: str, mapping: dict) -> str:
    for token, value in mapping.items():
        text = text.replace(token, value)
    return text


print("\n2) Pseudonymise before calling an external LLM (PIPEDA, OSFI B-10 third-party risk)")
prof = next(iter(t.kyc().values()))
sent, mp = pseudonymise(f"Customer {prof['name']} born {prof['date_of_birth']} received 3 cash deposits.", prof)
print("   sent to model :", sent)
print("   restored      :", reidentify(sent, mp))

# ---------------------------------------------------------------- 3. action boundary
ALLOWED = {f.__name__ for f in t.TOOL_FUNCTIONS}
print("\n3) Action boundary: read-only tools only")
for requested in ["get_kyc_profile", "file_str", "freeze_account", "email_customer"]:
    print(f"   {requested:18} -> {'allowed' if requested in ALLOWED else 'BLOCKED (not in allowlist)'}")

# ---------------------------------------------------------------- 4. output checks
TIPPING_OFF = [r"\b(we|the bank) (have|has) (reported|notified fintrac)\b", r"\bclient (was|has been) (informed|told)\b",
               r"\bcontact(ed)? the (client|customer)\b"]
REQUIRED = {"transaction ids": r"\b\d{3,}\b", "indicator": r"IND-\d+|indicator", "amount": r"\$[\d,]+"}


def check_narrative(text: str) -> list[str]:
    problems = [f"tipping-off risk: /{p}/" for p in TIPPING_OFF if re.search(p, text, re.I)]
    problems += [f"missing {name}" for name, p in REQUIRED.items() if not re.search(p, text, re.I)]
    return problems


print("\n4) Output checks on draft narratives")
good = "Between 20:00 and 06:00 three cash deposits ($27,326 total, txns 15718, 16139, 16571) match IND-01."
bad = "We contacted the client, who explained the cash. The bank has reported the matter."
for label, txt in [("good", good), ("bad", bad)]:
    print(f"   {label}: {check_narrative(txt) or 'passes'}")

print("\nTake-away: guardrails are code paths you can test, not sentences in a prompt you hope the model obeys.")
