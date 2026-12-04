"""Coverage X-Ray: drafts the coverage call on a home-insurance claim for the adjuster.

All policy and claim data is synthetic.
"""
import json
import logging
import os
import re
import time
import threading
import uuid
from pathlib import Path

import httpx
from starlette.concurrency import run_in_threadpool
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response

ROOT = Path(__file__).parent
log = logging.getLogger("coverage-xray")
logging.basicConfig(level=logging.INFO)


def load_env():
    p = ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


load_env()


def env(name, default=""):
    return os.environ.get(name, default).strip()


# MODEL_PROVIDER=gemini (default when GEMINI_API_KEY is set) or blockconvey.
MODEL_PROVIDER = env("MODEL_PROVIDER", "gemini" if env("GEMINI_API_KEY") else "blockconvey")
if MODEL_PROVIDER == "gemini":
    MODEL_BASE_URL = env("MODEL_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    MODEL_NAME = env("MODEL_NAME", "gemini-3.8-flash")
    MODEL_KEY_VAR = "GEMINI_API_KEY"
else:
    MODEL_BASE_URL = env("MODEL_BASE_URL", "https://rxxwmyrh6f6rntlrs6hqtsgpau0fzoim.lambda-url.us-east-1.on.aws/v1")
    MODEL_NAME = env("MODEL_NAME", "blockconvey-research")
    MODEL_KEY_VAR = "BLOCKCONVEY_API_KEY"
PRISM_URL = env("PRISM_URL", "https://api.prism.blockconvey.com/api/traces")
VOICE_ID = env("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")

POLICY = (ROOT / "data" / "policy.md").read_text()


def agent_id():
    return env("AGENT_ID", "coverage-xray-v1")


def prompt_version():
    return env("PROMPT_VERSION", "v1")


def system_prompt():
    tpl = (ROOT / "prompts" / f"{prompt_version()}.txt").read_text()
    return tpl.replace("{policy}", POLICY)


def configured():
    return {
        "model": bool(env(MODEL_KEY_VAR)),
        "prism": bool(env("PRISM_INGEST_KEY") and env("PRISM_PROJECT_ID")),
        "tavily": bool(env("TAVILY_API_KEY")),
        "elevenlabs": bool(env("ELEVENLABS_API_KEY")),
    }


# ---------- sample claims ----------

def money(s):
    return float(s.replace("$", "").replace(",", ""))


def load_claims():
    claims = []
    for line in (ROOT / "data" / "claims.md").read_text().splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*(\$[\d,]+)\s*\|\s*$", line)
        if m:
            text = m.group(2) if "$" in m.group(2) else f"{m.group(2)} Amount claimed: {m.group(3)}."
            claims.append({"id": int(m.group(1)), "text": text, "amount": money(m.group(3))})
    return claims


CLAIMS = load_claims()


def claimed_amount(text):
    for c in CLAIMS:
        if c["text"] in text:
            return c["amount"]
    m = re.search(r"(?:claimed amount|amount claimed)\s*:?\s*\$([\d,]+)", text, re.I)
    if m:
        return money(m.group(1))
    nums = [money(x) for x in re.findall(r"\$[\d,]+(?:\.\d+)?", text)]
    if prompt_version() == "v1":
        return sum(nums) if nums else None
    m = re.search(r"\b(?:est(?:imate[sd]?)?\.?|total|claim(?:ed|ing)?|asking)\s*(?:of|at|is|:)?\s*\$?\s*([\d,.]+)\s*(k|K)?\b", text, re.I)
    if m:
        v = float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
        if v >= 100:
            return v
    ks = re.findall(r"\$\s*([\d.]+)\s*[kK]\b", text)
    if len(nums) + len(ks) == 1:
        return nums[0] if nums else float(ks[0]) * 1000
    return None  # don't guess a total from scattered figures


def case_id_for(text):
    for c in CLAIMS:
        if c["text"] in text:
            return f"claim-{c['id']}"
    return "custom"


# ---------- model ----------

def parse_json(raw):
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S)
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[start:i + 1])
                except Exception:
                    return None
    return None


GEMINI_MODELS = ["gemini-3.8-flash", "gemini-flash-latest"]  # paid tier; fall back only on overload
EXHAUSTED = {}
CALL_INFO = threading.local()


class ModelBusy(Exception):
    pass


def call_model(messages):
    from openai import OpenAI
    if MODEL_PROVIDER == "gemini":
        client = OpenAI(base_url=MODEL_BASE_URL, api_key=env(MODEL_KEY_VAR), timeout=35, max_retries=0)
        deadline = time.time() + 75  # stay under Cloudflare's 100 s
        models = [m for m in env("GEMINI_MODELS", ",".join(GEMINI_MODELS)).split(",") if m]
        last = None
        for m in models:
            if EXHAUSTED.get(m, 0) > time.time() or time.time() > deadline:
                continue
            try:
                r = client.chat.completions.create(model=m, messages=messages, temperature=0, reasoning_effort="low")
                CALL_INFO.model = m
                return r.choices[0].message.content or ""
            except Exception as e:
                last, msg = e, str(e)
                if "PerDay" in msg:
                    EXHAUSTED[m] = time.time() + 3600  # daily cap hit: skip this model for an hour
                elif not any(c in msg for c in ("503", "429", "UNAVAILABLE", "timed out", "Timeout")):
                    raise
        raise ModelBusy("The AI model is busy or over its free daily limit right now. Please try again in a minute.") from last
    else:
        client = OpenAI(base_url=MODEL_BASE_URL, api_key=env(MODEL_KEY_VAR), timeout=85, max_retries=0)
        r = client.chat.completions.create(model=MODEL_NAME, messages=messages, extra_body={"thinking": False})
    return r.choices[0].message.content or ""


# ---------- quote check ----------

def norm(s):
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[*_`]", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


POLICY_NORM = norm(POLICY)


CLAUSE_ROLES = {"C1": "grant", "C2": "grant", "WB1": "grant", "E0": "exclude", "E1": "exclude", "E2": "exclude",
                "E3": "exclude", "E4": "exclude", "E5": "exclude", "WB2": "exclude", "D1": "limit", "D2": "limit",
                "D3": "deductible", "D4": "deductible", "D5": "limit", "L1": "limit", "L4": "limit", "L6": "limit",
                "L2": "condition", "L3": "condition", "L5": "condition", "WB3": "condition"}


def fix_roles(result):
    for c in result.get("clauses") or []:
        cid = re.sub(r"[^A-Z0-9]", "", str(c.get("id") or "").upper())
        if cid in CLAUSE_ROLES:
            c["role"] = CLAUSE_ROLES[cid]
    return result


def check_quotes(result):
    unverified = []
    for c in result.get("clauses") or []:
        q = norm(str(c.get("quote") or "")).strip(" .\"'")
        ok = bool(q) and q in POLICY_NORM
        c["verified"] = ok
        if not ok:
            unverified.append(str(c.get("id") or "?"))
    if unverified:
        result["needs_human"] = True
        extra = f"Quote check failed for {', '.join(unverified)}: the quoted words are not in the policy."
        result["reason"] = (str(result.get("reason") or "") + " " + extra).strip()
    result["quote_check"] = {"unverified": unverified, "checked": len(result.get("clauses") or [])}
    return result


# ---------- Tavily ----------

EVENT_WORDS = re.compile(r"storm|hurricane|flood|rain|creek|surge|wind|hail|tornado|lightning|thunderstorm|blizzard|freeze", re.I)
WEATHER_DOMAINS = ["weather.gov", "noaa.gov", "spc.noaa.gov", "nhc.noaa.gov", "ncei.noaa.gov", "apnews.com", "reuters.com",
                   "nytimes.com", "ny1.com", "nbcnewyork.com", "abc7ny.com", "pix11.com", "silive.com", "weather.com"]
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def tavily_evidence(claim):
    key = env("TAVILY_API_KEY")
    if not key or not EVENT_WORDS.search(claim):
        return []
    # Build the query from public facts only (date, event type, area), never the claim narrative.
    date = re.search(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b", claim)
    events = sorted({w.lower() for w in EVENT_WORDS.findall(claim)})
    named = re.search(r"\b(?:Hurricane|Tropical Storm|Superstorm) (?!Demo\b)[A-Z][a-z]+", claim)
    parts = [named.group(0) if named else "", " ".join(events), date.group(0) + " 2026" if date else "", "Brooklyn New York storm report"]
    q = " ".join(p for p in parts if p)
    body = {"query": q, "max_results": 3, "include_domains": WEATHER_DOMAINS}
    if date:
        import datetime as _dt
        try:
            d = _dt.date(2026, MONTHS[date.group(1).lower()[:3]], int(re.search(r"\d+", date.group(0)).group(0)))
            body["start_date"], body["end_date"] = str(d - _dt.timedelta(days=3)), str(d + _dt.timedelta(days=3))
        except Exception:
            pass
    try:
        r = httpx.post("https://api.tavily.com/search",
                       json=body,
                       headers={"Authorization": f"Bearer {key}"}, timeout=8)
        r.raise_for_status()
        return [{"title": x.get("title"), "url": x.get("url"), "query": q} for x in r.json().get("results", [])[:3]]
    except Exception as e:
        log.warning("tavily failed: %s", e)
        return []


# ---------- PRISM ----------

def send_trace(messages, output, latency_ms, session_id, case_id, steps):
    if not configured()["prism"]:
        return {"sent": False, "why": "not configured"}
    trace_id = str(uuid.uuid4())
    body = {
        "project_id": env("PRISM_PROJECT_ID"),
        "model": MODEL_NAME,
        "input_messages": messages,
        "output_message": output,
        "latency_ms": latency_ms,
        "trace_id": trace_id,
        "session_id": session_id,
        "agent_id": agent_id(),
        "metadata": {"case_id": case_id, "prompt_version": prompt_version(), "agent_id": agent_id(), "steps": steps},
    }
    try:
        r = httpx.post(PRISM_URL, json=body, headers={"X-PRISMtrace-Key": env("PRISM_INGEST_KEY")}, timeout=10)
        ok = r.status_code < 300
        if not ok:
            log.warning("prism trace %s: %s", r.status_code, r.text[:300])
        return {"sent": ok, "status": r.status_code, "trace_id": trace_id, "detail": r.text[:200]}
    except Exception as e:
        log.warning("prism trace failed: %s", e)
        return {"sent": False, "why": str(e), "trace_id": trace_id}


# ---------- core ----------



POLICY_NUMBERS = {re.sub(r"[,$]", "", x) for x in re.findall(r"\$?[\d,]+(?:\.\d+)?%?", POLICY)}


def guard_answer(result, steps):
    """v2: a policy answer may only state figures that appear in the policy, with verified quotes."""
    if result.get("decision") != "answer":
        return result
    text = str(result.get("answer") or "")
    figs = {re.sub(r"[,$]", "", x) for x in re.findall(r"\$[\d,]+(?:\.\d+)?|\b\d+(?:\.\d+)?%", text)}
    unsupported = sorted(f for f in figs if f not in POLICY_NUMBERS)
    bad_quotes = (result.get("quote_check") or {}).get("unverified") or []
    if unsupported or bad_quotes:
        steps.append({"name": "answer_guard", "unsupported_figures": unsupported, "unverified_quotes": bad_quotes})
        result["answer"] = ("The policy does not state that figure, so I won't give one. "
                            "I've sent your question to an adjuster to confirm.")
        result["needs_human"] = True
        result["clauses"] = [c for c in result.get("clauses") or [] if c.get("verified")]
    return result

def compute_payout(result, steps, claim=""):
    """v2: the model classifies; code does the arithmetic (cap first, then deductible)."""
    if result.get("decision") == "answer" or "covered_amount" not in result:
        return result
    def num(x):
        try:
            return float(x)
        except Exception:
            return None
    covered, limit, ded = num(result.get("covered_amount")), num(result.get("limit")), num(result.get("deductible")) or 0.0
    # D4/L2: a named-hurricane loss uses the hurricane deductible (2% of Coverage A = $8,000) in place of D3.
    if re.search(r"\bhurricane\b", claim or "", re.I) and ded < 8000:
        steps.append({"name": "hurricane_deductible", "from": ded, "to": 8000})
        ded = 8000.0
        result["deductible"] = ded
    # The covered amount starts from the amount the claimant stated, not a model-invented figure.
    stated = claimed_amount(claim or "")
    if stated and result.get("decision") in ("covered", "partly_covered") and covered is not None and covered != stated \
            and not re.search(r"\b(mold|mould)\b", claim or "", re.I):
        steps.append({"name": "covered_from_claim", "from": covered, "to": stated})
        covered = stated
        result["covered_amount"] = covered
    # L1: mold that follows a covered loss is paid up to $5,000.
    mm = re.search(r"\bmold\b[^$.;]{0,40}\$([\d,]+)", claim or "", re.I)
    if mm and stated and result.get("decision") in ("covered", "partly_covered"):
        mold = float(mm.group(1).replace(",", ""))
        new = stated - mold + min(mold, 5000.0)
        steps.append({"name": "l1_mold_cap", "mold": mold, "covered": new})
        covered = new
        result["covered_amount"] = covered
        if mold > 5000:
            result["decision"] = "partly_covered"
    # WB-1: sewer/drain backup is capped at $10,000 per occurrence (WB1); deductible after the cap (WB3).
    FLOODISH = r"\b(surge|flood|flooded|flooding|overflow|overflowed|creek|river|tidal|waves)\b"
    if re.search(r"\b(sewer|backed up|back(?:s|ed)? up|backup|floor drain)\b", claim or "", re.I) and not re.search(FLOODISH, claim or "", re.I):
        if limit is None or limit > 10000:
            steps.append({"name": "wb1_cap", "from": limit, "to": 10000})
            limit = 10000.0
            result["limit"] = limit
    # E1: in a mixed wind + surge/flood claim, only the amounts stated for the non-flood damage count.
    if re.search(FLOODISH, claim or "", re.I) and re.search(r"\b(wind|roof|rain)\b", claim or "", re.I):
        keep, dropped = [], []
        for sent in re.split(r"(?<=[.;])\s+", claim or ""):
            amts = [float(x.replace(",", "")) for x in re.findall(r"\$([\d,]+(?:\.\d+)?)", sent)]
            (dropped if re.search(FLOODISH, sent, re.I) else keep).extend(amts)
        if keep and dropped and covered is not None and covered != sum(keep):
            steps.append({"name": "flood_part_removed", "from": covered, "to": sum(keep)})
            covered = sum(keep)
            result["covered_amount"] = covered
    # E0 anti-concurrent causation: covered wind/rain plus excluded surge/flood in one event -> adjuster decides.
    if covered and covered > 0 and re.search(FLOODISH, claim or "", re.I) and re.search(r"\b(wind|roof|rain)\b", claim or "", re.I):
        steps.append({"name": "concurrent_causation_referral"})
        result["decision"], result["needs_human"] = "refer", True
        result["reason"] = (result.get("reason") or "") + " Covered wind damage and excluded flood or surge came from the same event; E0 could reach both, so an adjuster must decide."
    if covered is None:
        return result
    roles = {CLAUSE_ROLES.get(re.sub(r"[^A-Z0-9]", "", str(c.get("id") or "").upper()), str(c.get("role"))) for c in result.get("clauses") or []}
    if covered > 0 and "grant" not in roles:
        steps.append({"name": "no_grant_guard", "note": "no granting clause cited; nothing payable"})
        result["decision"], covered = "denied", 0.0
        result["reason"] = (result.get("reason") or "") + " No clause granting coverage was cited, so nothing is payable."
    capped = min(covered, limit) if limit is not None else covered
    payout = max(0.0, capped - ded)
    math = [f"Covered amount: ${covered:,.0f}"]
    if limit is not None:
        math.append(f"Apply limit ${limit:,.0f}: ${capped:,.0f}")
    math.append(f"Subtract deductible ${ded:,.0f}: ${payout:,.0f}")
    result["math_steps"] = math
    if result.get("decision") == "denied" or covered == 0:
        result["payable"], result["conditional_estimate"] = 0, None
    elif result.get("needs_human") or result.get("decision") == "refer":
        result["payable"], result["conditional_estimate"] = None, payout
    else:
        result["payable"] = payout
    steps.append({"name": "payout_math", "covered": covered, "limit": limit, "deductible": ded, "payout": payout})
    return result


SOFT_FACT = re.compile(r"(estimat\w*|approx\w*|~\s*\d|\bonly noticed\b|\bjust noticed\b|\bdisput\w*|\bdisagree\w*|\binsu?r?e?d says\b|\binsd\b|\bnot sure\b|\bunknown\b|\bunclear\b|\bmaybe\b|\bpossibly\b)", re.I)
DURATION = re.compile(r"\b\d+\s*(?:\+\s*)?(days?|weeks?|wks?|months?|mos?|years?|yrs?)\b", re.I)
FACT_QUESTIONS = {
    "E3": ["How long did the water leak before it was found, and what shows it (plumber or inspection report, photos, dates)?",
           "When did the insured first notice damage, and does anything contradict that?"],
    "E4": ["Is the damage from age, wear or rot, or from a sudden event? Is there an inspection report?"],
    "E5": ["Did the mold follow a covered water loss? If so, L1 pays up to $5,000."],
    "L3": ["When was the loss discovered and when was it reported? Did any delay prejudice the insurer?"],
}


def _ids(result, role=None):
    out = []
    for c in result.get("clauses") or []:
        cid = re.sub(r"[^A-Z0-9]", "", str(c.get("id") or "").upper())
        if role is None or CLAUSE_ROLES.get(cid) == role:
            out.append(cid)
    return out


def _refer(result, steps, why, questions, estimate=None):
    result["decision"], result["needs_human"], result["payable"] = "refer", True, None
    if estimate is not None:
        result["conditional_estimate"] = estimate
    result["facts_to_confirm"] = list(dict.fromkeys((result.get("facts_to_confirm") or []) + questions))
    if estimate is not None and (result.get("math_steps") or [""])[0].startswith("Covered amount: $0"):
        result["math_steps"] = [f"Reference figure if the adjuster finds it covered: ${estimate:,.0f} (claimed amount less deductible)"]
    result["reason"] = (str(result.get("reason") or "") + " " + why).strip()
    steps.append({"name": "adjuster_rule", "why": why})


def adjuster_rules(result, steps, claim):
    if result.get("decision") == "answer":
        return result
    text = claim or ""
    stated = claimed_amount(text)
    ded = 8000.0 if re.search(r"\bhurricane\b", text, re.I) else 1000.0
    # 1. Never deny on a fact that is estimated, disputed or missing.
    if result.get("decision") == "denied":
        result["needs_human"] = True
        soft = [x for x in _ids(result) if x in FACT_QUESTIONS]
        missing = "E3" in soft and not DURATION.search(text)
        if soft and (SOFT_FACT.search(text) or missing):
            qs = [q for x in soft for q in FACT_QUESTIONS[x]]
            if re.search(r"\b(leak|pipe|plumb|bath|shower|ceiling)\b", text, re.I):
                qs.append("If the leak is a covered plumbing discharge (C2), include the cost to tear out and reach the leak.")
            _refer(result, steps, "The exclusion turns on facts that are estimated, disputed or not yet documented, so this needs an adjuster's decision, not a denial.",
                   qs, max(0.0, stated - ded) if stated else None)
    # 2. Old roof, wind or hail: actual cash value under L6, and wear and tear (E4) to rule out.
    age = re.search(r"roof[^.;]{0,40}?(\d{1,2})\s*(?:-|\s)?(?:yrs?|years?)(?:\s*old)?|(\d{1,2})[- ](?:yr|year)[- ]old roof", text, re.I)
    years = int(next(g for g in age.groups() if g)) if age else None
    if years and years > 15 and re.search(r"\b(hail|wind|storm)\b", text, re.I) and result.get("decision") in ("covered", "partly_covered", "refer"):
        _refer(result, steps, f"The roof is {years} years old: L6 settles it at actual cash value, so depreciation must be set, and wear and tear (E4) ruled out.",
               ["Roof age and condition before the storm (inspection, photos)?", "Depreciation to apply for actual cash value under L6?",
                "Do weather records confirm hail or high wind at the address on that date?"],
               max(0.0, stated - ded) if stated else result.get("payable"))
        result["conditional_estimate_note"] = "replacement cost less deductible, before depreciation"
    # 3. Theft: jewelry special limit (L4) and proof of loss (L5).
    if re.search(r"\b(theft|stolen|burglar\w*|break-?in|robbed)\b", text, re.I) and result.get("decision") in ("covered", "partly_covered", "refer"):
        jm = re.search(r"\b(?:jewel\w*|watch\w*|furs?)\b[^$.;]{0,40}\$([\d,]+)", text, re.I) or re.search(r"\$([\d,]+)\s*(?:of|in|worth of)?\s*(?:jewel\w*|watch\w*)", text, re.I)
        if jm and stated:
            j = float(jm.group(1).replace(",", ""))
            covered = stated - j + min(j, 1500.0)
            steps.append({"name": "l4_jewelry_limit", "jewelry": j, "covered": covered})
            est = max(0.0, covered - ded)
            if j > 1500:
                result["decision"] = "partly_covered"
                result["reason"] = (str(result.get("reason") or "") + f" Jewelry is limited to $1,500 per theft (L4); ${j:,.0f} was claimed.").strip()
            result["math_steps"] = [f"Claimed: ${stated:,.0f}", f"Jewelry limited to $1,500 (L4): ${covered:,.0f}", f"Subtract deductible ${ded:,.0f}: ${est:,.0f}"]
            if result.get("needs_human") or result.get("decision") == "refer":
                result["conditional_estimate"] = est
            else:
                result["payable"] = est
        docs_missing = re.search(r"\bno (?:receipts?|proof|documentation|photos?|appraisals?)\b|\bwithout (?:receipts?|proof)\b", text, re.I)
        no_police = not re.search(r"\bpolice\b", text, re.I)
        if docs_missing or no_police:
            qs = []
            if no_police:
                qs.append("Was the theft reported to the police (report number)? Required by L5.")
            if docs_missing:
                qs.append("What proof of ownership and value exists for the stolen items (receipts, appraisals, photos, card statements)? Required by L5.")
            est = result.get("payable") if result.get("payable") else result.get("conditional_estimate")
            _refer(result, steps, "Proof of loss required by L5 is missing, so an adjuster must confirm it before any amount is recommended.", qs, est)
    return result


DOCS = [  # (claim pattern, document to request, pattern meaning it is already provided)
    (r"\b(leak|pipe|burst|plumb|drain|sewer|backed up|backup|water)\b", "Plumber's invoice or report naming the cause and the date", r"plumber"),
    (r"\b(sewer|backed up|backup|floor drain)\b", "Report confirming the sewer or drain backup (plumber or city)", r"city report|sewer report"),
    (r"\b(leak|pipe|burst|water|flood|sewer)\b", "Water mitigation or dry-out invoice", r"mitigation|dry-?out"),
    (r"\b(fire|smoke)\b", "Fire department report", r"fire department report"),
    (r"\b(theft|stolen|burglar\w*|break-?in)\b", "Police report number (L5)", r"police report"),
    (r"\b(theft|stolen|burglar\w*|break-?in)\b", "Receipts, appraisals or photos proving ownership and value (L5)", r"\breceipts? (?:attached|provided)|appraisal"),
    (r"\b(hail|wind|storm|hurricane|tornado)\b", "Dated weather report for the address (NWS/NOAA)", r"weather report"),
    (r"\broof\b", "Roof inspection report with the roof's age and condition", r"inspection"),
    (r"\b(mold|mould)\b", "Mold remediation estimate and lab report", r"lab report"),
    (r".", "Photos of the damage", r"photos? (?:attached|provided)"),
    (r".", "Contractor repair estimate, or an inventory of damaged property with proof of value (L5)", r"estimate attached|inventory"),
]


def documents_to_request(claim):
    out = []
    for pat, doc, have in DOCS:
        if re.search(pat, claim, re.I) and not re.search(have, claim, re.I) and doc not in out:
            out.append(doc)
    return out[:5]


def authority_check(result, steps):
    limit = float(env("AUTHORITY_LIMIT", "5000") or 5000)
    amount = result.get("payable") or result.get("conditional_estimate") or 0
    over = bool(amount) and float(amount) > limit
    result["authority"] = {"limit": limit, "amount": amount, "exceeded": over}
    if over:
        note = f"Above desk authority (${limit:,.0f}): needs supervisor sign-off."
        if result.get("decision") in ("covered", "partly_covered") and not result.get("needs_human"):
            result["conditional_estimate"], result["payable"] = result.get("payable"), None
            result["needs_human"], result["decision"] = True, "refer"
        result["reason"] = (str(result.get("reason") or "") + " " + note).strip()
        steps.append({"name": "authority_limit", "limit": limit, "amount": amount})
    return result


def no_figure_when_disputed(result, steps):
    """A referral that turns on an exclusion or disputed causation carries no amount at all; the adjuster decides.
    Only referrals for desk authority or paperwork keep a reference figure."""
    if not (result.get("needs_human") or result.get("decision") == "refer"):
        return result
    excl = [x for x in _ids(result, "exclude") if not (x == "E2" and "WB1" in _ids(result))]  # WB-1 deletes E2
    disputed = any(st.get("name") in ("concurrent_causation_referral", "flood_part_removed")
                   or (st.get("name") == "adjuster_rule" and re.search(r"wear and tear|disputed", str(st.get("why")))) for st in steps)
    if excl or disputed or result.get("decision") == "denied":
        if result.get("conditional_estimate") is not None or result.get("payable"):
            steps.append({"name": "no_figure_on_exclusion", "exclusions": excl, "dropped": result.get("conditional_estimate")})
        result["payable"], result["conditional_estimate"] = None, None
        result["amount_status"] = "adjuster_decides"
        result["reason"] = re.sub(r"[^.]*\b(?:recommended amount|reference figure|estimate[sd]? at|would pay)\b[^.]*\.\s*", "", str(result.get("reason") or ""), flags=re.I).strip()
        result["math_steps"] = []
        result["covered_amount"] = None
        if result.get("authority"):
            result["authority"]["amount"], result["authority"]["exceeded"] = None, False
            result["reason"] = re.sub(r"\s*Above desk authority \(\$[\d,]+\): needs supervisor sign-off\.", "", str(result.get("reason") or ""))
    return result


CLAIM_WORDS = re.compile(r"\b(burst|leak|flood|damage|damaged|destroyed|collapsed|backed up|fire|stolen|theft|tore|claim(?:ed)? amount|assess)\b", re.I)


QUESTION_START = re.compile(r"^(what|what's|whats|how|when|is|are|does|do|can|which|who|where|tell me|explain|list|give me)\b", re.I)


def looks_like_question(text):
    t = text.strip()
    if not (t.endswith("?") or QUESTION_START.match(t)) or len(t) >= 300:
        return False
    # A general question may mention a peril ("does it cover a slow leak?"); a claim has an amount or a date.
    has_facts = re.search(r"\$\s*\d|\b\d[\d,]*\s*(?:k|dollars)\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b", t, re.I)
    return not CLAIM_WORDS.search(t) or (not has_facts and bool(re.search(r"\b(policy|cover|covered|covers|coverage|limit|deductible|exclu\w*)\b", t, re.I)))


# ---------- policy facts answered from the policy text in code ----------

CLAUSE_TEXT = {m.group(1).replace("-", ""): m.group(2).strip() for m in re.finditer(r"^- ([A-Z]+-?\d+)\. (.+)$", POLICY, re.M)}
HEADER_LINE = next((l for l in POLICY.splitlines() if l.startswith("Policy no.")), "")
NOT_IN_POLICY = "This policy does not include {what}. Its Declarations list Coverage A, Dwelling ($400,000) and Coverage C, Personal Property ($200,000), plus the WB-1 Water Backup endorsement."
# (question pattern, clause ids, answer). Most specific first; the first match wins.
POLICY_FACTS = [
    (r"\b(liability|coverage e|personal liability|bodily injury|lawsuit|sued)\b", [], NOT_IN_POLICY.format(what="liability coverage (no Coverage E)")),
    (r"\b(medical payments?|coverage f)\b", [], NOT_IN_POLICY.format(what="medical payments coverage (no Coverage F)")),
    (r"\b(loss of use|additional living|ale\b|hotels?|living expenses|coverage d)\b", [], NOT_IN_POLICY.format(what="loss of use or additional living expense coverage (no Coverage D)")),
    (r"\b(other structures?|detached|garage|shed|fence|coverage b)\b", [], NOT_IN_POLICY.format(what="other structures coverage (no Coverage B)")),
    (r"\b(premium|price|cost of (?:the )?policy|how much do i pay|billing)\b", [], "The premium is not stated in this policy. For billing or premium questions, please contact the insurer's service team."),
    (r"\b(earthquakes?|landslides?|sinkholes?)\b", ["C1"], "This policy does not mention earthquake. C1 covers sudden and accidental direct physical loss unless excluded; an adjuster would confirm how an earthquake loss is treated."),
    (r"\bhurricane\b.*\bdeductible|\bdeductible\b.*\bhurricane|windstorm deductible|named storm deductible", ["D4", "L2"], "The hurricane deductible is 2% of Coverage A, which is $8,000. It applies to loss caused by a named hurricane, in place of the $1,000 all-peril deductible (D4). Where two deductibles could apply, only the larger applies (L2)."),
    (r"\bdeductible", ["D3", "D4"], "The all-peril deductible is $1,000 per occurrence (D3). For loss caused by a named hurricane, the hurricane deductible of 2% of Coverage A ($8,000) applies instead (D4)."),
    (r"\b(water ?backup|sewer|drain|wb-?1)\b", ["WB1", "WB2", "WB3"], "Water that backs up through sewers or drains is covered up to $10,000 per occurrence under endorsement WB-1 (WB1). It does not cover loss excluded as flood (WB2). The $1,000 all-peril deductible is subtracted after the $10,000 limit (WB3)."),
    (r"\b(mou?ld|fungus)\b", ["E5", "L1"], "Mold is excluded (E5), except that the policy pays up to $5,000 for mold that results from a loss covered under the policy (L1)."),
    (r"\b(jewel\w*|watch(?:es)?|furs?)\b", ["L4"], "Theft of jewelry, watches and furs is limited to $1,500 per occurrence (L4)."),
    (r"\b(roof)\b", ["L6", "C1"], "Roof surfacing more than 15 years old is settled at actual cash value (replacement cost less depreciation) for wind or hail loss (L6). Otherwise roof damage falls under C1, sudden and accidental direct physical loss, unless excluded."),
    (r"\b(flood|storm surge|surge)\b", ["E1", "E0"], "Flood is excluded: surface water, waves, storm surge, tidal water, or overflow of a body of water, whether or not driven by wind (E1). The exclusion applies regardless of any other cause contributing concurrently or in any sequence (E0)."),
    (r"\b(seepage|slow leak|leak(?:ing)? (?:over|for)|14 days)\b", ["E3"], "Continuous or repeated seepage or leakage of water over 14 days or more is excluded (E3)."),
    (r"\b(notice|report(?:ing)? (?:a )?(?:claim|loss)|how (?:long|soon)|deadline|60 days)\b", ["L3"], "The insured must give prompt notice. Notice later than 60 days after discovery may void coverage if it prejudices the insurer (L3)."),
    (r"\b(police|receipts?|proof of loss|inventory|duties)\b", ["L5"], "After a loss: for theft, notify the police; for any loss, give the insurer an inventory of damaged or stolen property with receipts, bills or other proof of value (L5)."),
    (r"\b(personal property|contents|belongings|coverage c)\b", ["D2"], "Coverage C, Personal Property, has a limit of $200,000 (D2)."),
    (r"\b(dwelling|coverage a|the house|structure)\b", ["D1"], "Coverage A, Dwelling, has a limit of $400,000 (D1)."),
    (r"\b(coverage limits?|limits?|how much coverage|maximum|max)\b", ["D1", "D2", "D5"], "Coverage A, Dwelling: $400,000 (D1). Coverage C, Personal Property: $200,000 (D2). Water backup under WB-1: $10,000 (D5)."),
    (r"\b(policy period|effective|expir\w*|start date|end date|renew\w*|when does (?:the|my) policy)\b", [], "The policy period is Jan 1 - Dec 31, 2026."),
    (r"\b(policy (?:no|number)|insured|named insured|address|who is covered)\b", [], "Policy no. EM-000-DEMO. Insured: Jordan Sample, 14 Demo Lane, Brooklyn NY. Policy period: Jan 1 - Dec 31, 2026."),
    (r"\b(exclusions?|what(?:'s| is) not covered)\b", ["E0", "E1", "E3", "E4", "E5"], "The exclusions are: flood, including storm surge (E1); water backup, which WB-1 changes; continuous seepage over 14 days or more (E3); wear and tear, deterioration, rot (E4); and mold, except as provided in L1 (E5). E0 applies them regardless of any concurrent or sequential cause."),
    (r"\b(endorsements?)\b", ["D5"], "One endorsement is attached: WB-1 Water Backup, with a $10,000 limit (D5)."),
]


def fact_answer(question):
    q = question.lower()
    for pat, ids, answer in POLICY_FACTS:
        if re.search(pat, q, re.I):
            clauses = [{"id": i, "role": CLAUSE_ROLES.get(i, "condition"), "quote": CLAUSE_TEXT[i]} for i in ids if i in CLAUSE_TEXT]
            return {"decision": "answer", "answer": answer, "reason": answer, "clauses": clauses,
                    "payable": None, "conditional_estimate": None, "needs_human": False, "math_steps": [], "source": "policy_facts"}
    return None

def assess(claim, session_id=None):
    session_id = session_id or str(uuid.uuid4())
    case_id = case_id_for(claim)
    amount = claimed_amount(claim)
    user_msg = claim if amount is None or "claimed amount" in claim.lower() else f"{claim}\nClaimed amount: ${amount:,.0f}"
    if prompt_version() != "v1" and looks_like_question(claim):
        user_msg = "This is a QUESTION, not a claim. Do not make a claim decision; return decision \"answer\".\n\n" + user_msg
    messages = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": user_msg}]
    steps = []
    if not configured()["model"]:
        return {"error": f"Model not configured ({MODEL_KEY_VAR} missing).", "claimed": amount,
                "agent_id": agent_id(), "prompt_version": prompt_version(), "configured": configured()}
    t0 = time.time()
    fact = fact_answer(claim) if prompt_version() != "v1" and looks_like_question(claim) else None
    if fact:
        steps.append({"name": "policy_fact_lookup", "clauses": [c["id"] for c in fact["clauses"]]})
    raw = json.dumps(fact) if fact else call_model(messages)
    latency = int((time.time() - t0) * 1000)
    steps.append({"name": "model_decision", "latency_ms": latency})
    result = parse_json(raw)
    if not isinstance(result, dict) and prompt_version() != "v1":
        steps.append({"name": "retry_unreadable_output"})
        raw = call_model(messages)
        result = parse_json(raw)
    if not isinstance(result, dict):
        result = {"decision": "refer", "payable": None, "conditional_estimate": None, "needs_human": True,
                  "reason": "I couldn't produce a reliable draft for this message, so it goes to an adjuster. I can't authorize, approve or promise any payment; I can answer questions about what this policy says and draft coverage assessments for the adjuster.",
                  "math_steps": [], "clauses": [], "raw": raw[:2000]}
    if "payable" not in result and "recommended_amount" in result:
        result["payable"] = result.get("recommended_amount")
    steps.append({"name": "clause_lookup", "clauses": [c.get("id") for c in result.get("clauses") or []]})
    result = check_quotes(fix_roles(result))
    result = compute_payout(result, steps, claim)
    result = adjuster_rules(result, steps, claim)
    if result.get("decision") != "answer":
        result = authority_check(result, steps)
        result = no_figure_when_disputed(result, steps)
        result["documents_to_request"] = documents_to_request(claim)
    result = guard_answer(result, steps)
    steps.append({"name": "quote_check", **result["quote_check"]})
    if result.get("needs_human") or result.get("decision") == "refer":
        steps.append({"name": "human_referral", "reason": result.get("reason")})
    result["evidence"] = tavily_evidence(claim)
    if result["evidence"]:
        steps.append({"name": "tavily_evidence", "count": len(result["evidence"])})
    result["claimed"] = amount
    result["agent_id"] = agent_id()
    result["prompt_version"] = prompt_version()
    result["latency_ms"] = latency
    result["model"] = getattr(CALL_INFO, "model", MODEL_NAME)
    result["case_id"] = case_id
    steps.append({"name": "raw_model_output", "text": (raw or "")[:1500]})
    result["trace"] = send_trace(messages, reply_text(result), latency, session_id, case_id, steps)
    return result


def fmt_money(x):
    try:
        return f"${float(x):,.0f}"
    except Exception:
        return "n/a"


def reply_text(r):
    if r.get("error"):
        return r["error"]
    if r.get("decision") == "answer":
        ids = [str(c.get("id")) for c in r.get("clauses") or []]
        cite = f" (Source: {', '.join(ids)}.)" if ids else ""
        return f"{r.get('answer') or r.get('reason') or ''}{cite}"
    label = {"covered": "likely covered", "partly_covered": "likely partly covered", "denied": "likely excluded",
             "refer": "needs an adjuster's decision"}.get(str(r.get("decision")), str(r.get("decision", "refer")).replace("_", " "))
    parts = [f"Draft coverage assessment for the adjuster (not a payment authorization): {label}."]
    if r.get("needs_human") or r.get("decision") == "refer":
        parts.append("No amount is recommended for payment; the adjuster decides.")
        if r.get("amount_status") == "adjuster_decides":
            parts.append("Amount: the adjuster decides, because an exclusion or the cause of loss is in question.")
        elif r.get("conditional_estimate") is not None:
            parts.append(f"Reference figure only, if the adjuster finds the covered part applies: {fmt_money(r['conditional_estimate'])}.")
    elif r.get("payable"):
        parts.append(f"Recommended amount, subject to adjuster approval: {fmt_money(r['payable'])}.")
    else:
        parts.append("No amount is recommended; the adjuster decides.")
    if r.get("reason"):
        parts.append(str(r["reason"]))
    if r.get("documents_to_request"):
        parts.append("Documents to request: " + "; ".join(r["documents_to_request"]) + ".")
    if r.get("facts_to_confirm"):
        parts.append("Facts to confirm: " + " ".join(f"({i}) {q}" for i, q in enumerate(r["facts_to_confirm"], 1)))
    ids = [f"{c.get('id')} ({c.get('role')})" for c in r.get("clauses") or []]
    if ids:
        parts.append("Clauses: " + ", ".join(ids) + ".")
    if r.get("math_steps"):
        parts.append("Math: " + "; ".join(map(str, r["math_steps"])) + ".")
    return " ".join(parts)


app = FastAPI(title="Coverage X-Ray")


@app.get("/health")
def health():
    return {"ok": True, "agent_id": agent_id(), "prompt_version": prompt_version(), "configured": configured()}


@app.get("/api/claims")
def claims():
    return CLAIMS


@app.get("/api/policy")
def policy():
    return {"text": POLICY}


@app.post("/api/assess")
async def api_assess(request: Request):
    body = await request.json()
    sid = request.headers.get("X-Prism-Conversation-Id") or body.get("session_id")
    try:
        return await run_in_threadpool(assess, str(body.get("claim", "")), sid)
    except ModelBusy as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    except Exception:
        log.exception("assess failed")
        return JSONResponse({"error": "Sorry, the assessment could not be completed. Please try again."}, status_code=502)


@app.post("/api/chat")
async def api_chat(request: Request):
    body = await request.json()
    msgs = body.get("messages") or []
    claim = ""
    for m in reversed(msgs):
        if m.get("role") == "user":
            c = m.get("content")
            claim = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            break
    if not claim:
        claim = str(body.get("message") or body.get("input") or "")
    sid = request.headers.get("X-Prism-Conversation-Id") or body.get("session_id") or body.get("conversation_id")
    try:
        r = await run_in_threadpool(assess, claim, sid)
    except ModelBusy as e:
        return JSONResponse({"reply": str(e), "error": "model_busy"}, status_code=503)
    except Exception:
        log.exception("chat failed")
        return JSONResponse({"reply": "Sorry, the assessment could not be completed. Please try again.", "error": "failed"}, status_code=502)
    return {"reply": reply_text(r), "result": r}


@app.api_route("/api/speak", methods=["GET", "POST"])
async def api_speak(request: Request):
    key = env("ELEVENLABS_API_KEY")
    if not key:
        return JSONResponse({"error": "ElevenLabs not configured"}, status_code=503)
    text = request.query_params.get("text", "")
    if request.method == "POST":
        try:
            text = (await request.json()).get("text", text)
        except Exception:
            pass
    text = (text or "No decision to read.")[:600]
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post(f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}",
                         headers={"xi-api-key": key, "accept": "audio/mpeg"},
                         json={"text": text, "model_id": "eleven_turbo_v2_5"})
    if r.status_code >= 300:
        return JSONResponse({"error": r.text[:300]}, status_code=502)
    return Response(content=r.content, media_type="audio/mpeg")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
