"""
Demo 07 - Evaluate the guidance retrieval tool before trusting it inside an agent.

An agent is only as good as its worst tool. Here we measure the FINTRAC
guidance retriever on its own: for each analyst-style question we know
which note should come back, and we compute hit@1 and hit@3.

Swap the TF-IDF retriever in aml_tools.search_guidance for embeddings
(ChromaDB, from the GenAI module) and re-run to compare.

Usage:
    python demos/07_guidance_retrieval_eval.py
"""
from __future__ import annotations

import aml_tools as t

QUESTIONS = [
    ("Three cash deposits of about $9,500 across one night", "IND-01"),
    ("A cashier earning $38K receives $160K a month", "IND-02"),
    ("Dozens of different people sending e-transfers into one personal account", "IND-03"),
    ("Funds arrive and are wired out again the next day in almost the same amount", "IND-04"),
    ("One account pays twelve new recipients in an afternoon", "IND-05"),
    ("Money moves through five accounts and comes back to the first", "IND-06"),
    ("Customer name is 98 percent similar to a listed entity", "IND-07"),
    ("The client is a politically exposed person", "IND-08"),
    ("News article says someone with the same name was charged with fraud", "IND-09"),
    ("What is the legal threshold for filing an STR and how fast must it be filed", "IND-10"),
    ("Can I tell the customer we are looking at their account", "IND-11"),
]

hit1 = hit3 = 0
for q, expected in QUESTIONS:
    res = [r["id"] for r in t.search_guidance(q, k=3)["results"]]
    hit1 += res[0] == expected
    hit3 += expected in res
    flag = "ok " if res[0] == expected else ("~  " if expected in res else "MISS")
    print(f"{flag} {expected} <- {q[:62]:62} got {res}")
n = len(QUESTIONS)
print(f"\nhit@1 = {hit1 / n:.0%}   hit@3 = {hit3 / n:.0%}   (n={n})")
print("Take-away: keyword retrieval fails when the analyst's words differ from the guidance's words. "
      "Log the misses, then try embeddings or query rewriting and compare on the same questions.")
