"""
Demo 02 - Sanctions screening with fuzzy matching, and why thresholds are a trade-off.

Point AML_SANCTIONS_FILE at any of:
  - the Consolidated Canadian Autonomous Sanctions List XML (Global Affairs Canada)
  - OFAC sdn.csv
  - data/sample_sanctions.csv (fictional, default, works offline)

Usage:
    python demos/02_sanctions_screening.py
    AML_SANCTIONS_FILE=data/sema-lmes.xml python demos/02_sanctions_screening.py
"""
from __future__ import annotations

import aml_tools as t

lst = t.sanctions_list()
print(f"Loaded {len(lst):,} listed names from {t.SANCTIONS_FILE}")

print("\n1) Why normalisation matters")
from rapidfuzz import fuzz

for a, b in [("NORTHSHORE MARITIME TRADING LLC", "North Shore Maritime Trading Ltd."),
             ("AL-RASHIDI, Karim", "Karim Al Rashidi"), ("CHEN, Wei", "Wei Chen")]:
    raw = fuzz.ratio(a, b)
    norm = fuzz.token_sort_ratio(t._norm(a), t._norm(b))
    print(f"   {a!r:38} vs {b!r:36} raw={raw:5.1f}  normalised={norm:5.1f}")

print("\n2) Screen every customer in the KYC extract")
for p in t.kyc().values():
    res = t.screen_sanctions(p["name"], p.get("date_of_birth") or None)
    for h in res["possible_matches"]:
        print(f"   {p['name']:38} -> {h['listed_name']:34} score={h['score']:5.1f} dob={h['dob_check']}")

print("\n3) Threshold sweep: lower thresholds catch more variants and create more work")
for th in (70, 80, 85, 90, 95):
    n = sum(len(t.screen_sanctions(p["name"], threshold=th)["possible_matches"]) for p in t.kyc().values())
    print(f"   threshold {th}: {n} possible matches to resolve")
if len(lst) < 50:
    print("   (the 5-name sample list barely moves; run against the real Canadian list to see the effect)")

print("\nTake-away: a possible match is resolved with identifiers (DOB, address, nationality). "
      "'CHEN, Wei' with a different DOB is a false hit; a near-identical company name with no DOB "
      "to compare must be escalated for human resolution.")
