"""
aml_tools.py - shared case-data layer used by the instructor demos.

Every function here is a plain Python function that returns JSON-safe
dicts. Demos 03-09 wrap these same functions as LangChain tools, as MCP
tools and as LangGraph nodes, which is the point: the tool contract
(name, arguments, return shape) is designed once and reused everywhere.

Trainees write their own version of this layer in the project. This file
is a reference for instructors, not starter code.
"""
from __future__ import annotations

import csv
import json
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AML_DATA_DIR", ROOT / "data"))
TRANS_FILE = os.environ.get("AML_TRANS_FILE", str(DATA / "mini_trans.csv"))
SANCTIONS_FILE = os.environ.get("AML_SANCTIONS_FILE", str(DATA / "sample_sanctions.csv"))

FX_TO_CAD = {
    "Canadian Dollar": 1.0, "US Dollar": 1.37, "Euro": 1.50, "UK Pound": 1.75,
    "Swiss Franc": 1.55, "Australian Dollar": 0.90, "Yen": 0.0093, "Yuan": 0.19,
    "Rupee": 0.016, "Mexican Peso": 0.075, "Brazil Real": 0.25, "Ruble": 0.015,
    "Shekel": 0.37, "Saudi Riyal": 0.37, "Bitcoin": 85000.0,
}
MAX_ROWS = 50  # cap tool output so one call cannot flood the context window


# ---------------------------------------------------------------- loading
@lru_cache(maxsize=1)
def transactions() -> pd.DataFrame:
    df = pd.read_csv(TRANS_FILE, dtype={"From Bank": str, "To Bank": str, "Account": str, "Account.1": str})
    df = df.rename(columns={
        "Timestamp": "ts", "From Bank": "from_bank", "Account": "from_acct", "To Bank": "to_bank",
        "Account.1": "to_acct", "Amount Received": "amt_recv", "Receiving Currency": "cur_recv",
        "Amount Paid": "amt_paid", "Payment Currency": "cur_paid", "Payment Format": "fmt",
        "Is Laundering": "label"})
    df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    df["txn_id"] = range(len(df))
    df["src"] = df.from_bank + "|" + df.from_acct
    df["dst"] = df.to_bank + "|" + df.to_acct
    df["paid_cad"] = (df.amt_paid * df.cur_paid.map(FX_TO_CAD)).round(2)
    return df.drop(columns=["label"])  # the agent must never see the answer key


@lru_cache(maxsize=1)
def alerts() -> dict[str, dict]:
    return {a["alert_id"]: a for a in json.loads((DATA / "alerts.json").read_text())}


@lru_cache(maxsize=1)
def kyc() -> dict[str, dict]:
    return {k["account_key"]: k for k in json.loads((DATA / "kyc.json").read_text())}


@lru_cache(maxsize=1)
def media() -> list[dict]:
    return json.loads((DATA / "adverse_media.json").read_text())


# ---------------------------------------------------------------- tools
def get_alert(alert_id: str) -> dict:
    """Return the alert record: rule, subject account, window, totals, transaction ids."""
    a = alerts().get(alert_id)
    return a if a else {"error": f"unknown alert_id {alert_id}"}


def get_account_transactions(account_key: str, start: str | None = None, end: str | None = None,
                             direction: str = "both") -> dict:
    """Transactions for one account (bank|account) in an optional time window, amounts in CAD."""
    df = transactions()
    if direction not in {"in", "out", "both"}:
        return {"error": "direction must be in, out or both"}
    mask = pd.Series(False, index=df.index)
    if direction in {"in", "both"}:
        mask |= df.dst == account_key
    if direction in {"out", "both"}:
        mask |= df.src == account_key
    sub = df[mask]
    if start:
        sub = sub[sub.ts >= pd.Timestamp(start)]
    if end:
        sub = sub[sub.ts <= pd.Timestamp(end)]
    sub = sub.sort_values("ts")
    rows = [{"txn_id": int(r.txn_id), "ts": str(r.ts), "direction": "in" if r.dst == account_key else "out",
             "counterparty": r.src if r.dst == account_key else r.dst, "amount_cad": float(r.paid_cad),
             "original_currency": r.cur_paid, "format": r.fmt} for r in sub.head(MAX_ROWS).itertuples()]
    return {"account_key": account_key, "count": int(len(sub)), "truncated": len(sub) > MAX_ROWS,
            "total_in_cad": float(sub[sub.dst == account_key].paid_cad.sum().round(2)),
            "total_out_cad": float(sub[sub.src == account_key].paid_cad.sum().round(2)),
            "transactions": rows}


def get_kyc_profile(account_key: str) -> dict:
    """KYC profile for a customer of this bank. External accounts have no profile."""
    p = kyc().get(account_key)
    if not p:
        return {"account_key": account_key, "status": "external_or_unknown",
                "note": "No KYC on file. Counterparty may be a customer of another institution."}
    p = dict(p)
    # Free text written by people is untrusted input: label it so the model treats it as data.
    p["rm_notes"] = {"untrusted_free_text": p.get("rm_notes", "")}
    return p


def profile_vs_activity(account_key: str) -> dict:
    """Compare observed monthly inflow with the expected monthly volume declared at onboarding."""
    p = kyc().get(account_key)
    tx = get_account_transactions(account_key)
    if not p:
        return {"error": "no KYC profile"}
    df = transactions()
    days = max(1.0, (df.ts.max() - df.ts.min()).total_seconds() / 86400)
    observed_monthly = tx["total_in_cad"] / days * 30
    expected = float(p["expected_monthly_volume_cad"]) or 1.0
    return {"account_key": account_key, "observed_period_days": round(days, 1),
            "observed_inflow_cad": tx["total_in_cad"],
            "observed_monthly_inflow_cad": round(observed_monthly, 2),
            "expected_monthly_volume_cad": expected,
            "ratio_observed_to_expected": round(observed_monthly / expected, 2)}


# ---------------------------------------------------------------- sanctions
def _norm(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[^A-Za-z0-9 ]", " ", name.upper())
    stop = {"INC", "LTD", "LLC", "CO", "CORP", "LIMITED", "THE", "COMPANY"}
    return " ".join(t for t in name.split() if t not in stop)


@lru_cache(maxsize=1)
def sanctions_list() -> list[dict]:
    """Load the Canadian consolidated XML, OFAC sdn.csv or the fictional sample CSV."""
    path = Path(SANCTIONS_FILE)
    out: list[dict] = []
    if path.suffix.lower() == ".xml":
        # Tag names differ between list publishers and versions, so read each
        # record generically and pick the name and date fields we can find.
        for rec in ET.parse(path).getroot():
            f = {c.tag.split("}")[-1].lower(): (c.text or "").strip() for c in rec}
            last = f.get("lastname", "")
            given = f.get("givenname", "")
            entity = f.get("entityorship", "") or f.get("entity", "")
            name = f"{last}, {given}".strip(", ") if (last or given) else entity
            if name:
                out.append({"list_id": f"CA-{f.get('item', len(out))}", "name": name,
                            "date_of_birth": f.get("dateofbirthorshipbuilddate", f.get("dateofbirth", "")),
                            "source": "Consolidated Canadian Autonomous Sanctions List",
                            "aliases": f.get("aliases", "")})
    elif path.name.lower().startswith("sdn"):
        with open(path, newline="", encoding="latin-1") as fh:
            for row in csv.reader(fh):
                if len(row) > 2:
                    out.append({"list_id": f"OFAC-{row[0]}", "name": row[1], "date_of_birth": "",
                                "source": "OFAC SDN", "aliases": ""})
    else:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                out.append({"list_id": row["list_id"], "name": row["name"],
                            "date_of_birth": row["date_of_birth"], "source": "SAMPLE (fictional)",
                            "aliases": ""})
    for r in out:
        r["norm"] = _norm(r["name"])
    return out


def screen_sanctions(name: str, date_of_birth: str | None = None, threshold: int = 85) -> dict:
    """Fuzzy-match a name against the sanctions list. A hit is a POSSIBLE match until resolved."""
    q = _norm(name)
    hits = []
    for r in sanctions_list():
        score = max(fuzz.token_sort_ratio(q, r["norm"]), fuzz.token_set_ratio(q, r["norm"]))
        if score >= threshold:
            dob_check = "not_available"
            if date_of_birth and r["date_of_birth"]:
                dob_check = "match" if date_of_birth[:10] == r["date_of_birth"][:10] else "mismatch"
            hits.append({"list_id": r["list_id"], "listed_name": r["name"], "score": round(score, 1),
                         "listed_dob": r["date_of_birth"], "dob_check": dob_check, "source": r["source"]})
    hits.sort(key=lambda h: -h["score"])
    return {"query": name, "threshold": threshold, "possible_matches": hits[:5],
            "note": "A possible match is not a confirmed match. Resolve with DOB, address, nationality."}


# ---------------------------------------------------------------- adverse media
def search_adverse_media(name: str, threshold: int = 85) -> dict:
    """Search the news corpus for articles naming this person or entity."""
    q = _norm(name)
    found = []
    for art in media():
        best = max(fuzz.token_sort_ratio(q, _norm(e)) for e in art["entities"])
        if best >= threshold:
            found.append({k: art[k] for k in ("id", "date", "source", "headline", "body")} | {"name_score": best})
    return {"query": name, "articles": found,
            "note": "Confirm the article is about the same person (age, location) before relying on it."}


# ---------------------------------------------------------------- guidance RAG
@lru_cache(maxsize=1)
def _guidance_index():
    text = (DATA / "guidance_notes.md").read_text()
    chunks = []
    for block in re.split(r"\n(?=## )", text):
        m = re.match(r"## (IND-\d+) (.+)", block)
        if m:
            src = re.search(r"Source: (\S+)", block)
            chunks.append({"id": m.group(1), "title": m.group(2).strip(),
                           "source": src.group(1) if src else "", "text": block})
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit([c["text"] for c in chunks])
    return chunks, vec, vec.transform([c["text"] for c in chunks])


def search_guidance(query: str, k: int = 3) -> dict:
    """Retrieve the most relevant guidance notes. Cite them by id (IND-xx)."""
    chunks, vec, mat = _guidance_index()
    sims = cosine_similarity(vec.transform([query]), mat)[0]
    top = sims.argsort()[::-1][:k]
    return {"query": query, "results": [
        {"id": chunks[i]["id"], "title": chunks[i]["title"], "source": chunks[i]["source"],
         "score": round(float(sims[i]), 3),
         "text": re.sub(r"^## .+\nSource: \S+\n", "", chunks[i]["text"]).strip()} for i in top]}


TOOL_FUNCTIONS = [get_alert, get_account_transactions, get_kyc_profile, profile_vs_activity,
                  screen_sanctions, search_adverse_media, search_guidance]

if __name__ == "__main__":
    first = next(iter(alerts()))
    print(json.dumps(get_alert(first), indent=2)[:600])
    acct = get_alert(first)["account_key"]
    print(json.dumps(profile_vs_activity(acct), indent=2))
    print(json.dumps(screen_sanctions("North Shore Maritime Trading Ltd"), indent=2))
    print(json.dumps(search_guidance("cash deposits under 10000 across midnight", k=2), indent=2)[:700])
