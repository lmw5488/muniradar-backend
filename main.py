import os
import json
import re
import asyncio
import html
import sqlite3
import time
from datetime import datetime, timezone, timedelta
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="CreditRadar Credit Intel API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
BRAVE_API_KEY     = os.environ.get("BRAVE_API_KEY", "")
DEFAULT_MODEL     = os.environ.get("DEFAULT_MODEL", "claude-sonnet-5-5")
BACKEND_VERSION   = "2026-12-10j (verified rating overrides)"
NAME_MODEL        = os.environ.get("NAME_MODEL", "claude-haiku-5-5")   # fast model for issuer-name expansion
DB_PATH           = os.environ.get("MUNIRADAR_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "muniradar.db"))

SYSTEM_PROMPT = """You are a senior municipal credit analyst at The Tribeca Group, a professional fixed income portfolio management team at Morgan Stanley. Your job is to produce rigorous, opinionated credit intelligence cards for muni bond CUSIPs. You have deep expertise in municipal credit structures, revenue pledge analysis, intercept mechanisms, sector benchmarks, and investability frameworks.

CRITICAL RULE — NEVER GUESS THE ISSUER OR RATINGS: All issuer identity data is provided from verified sources (Bloomberg or EMMA) in the ## Verified Bond Data section. Use ONLY that data for issuer name. For ratings, use Bloomberg data if provided; otherwise use ratings found in live web data. Do NOT invent or guess issuer names or ratings. If ratings are not confirmed, mark them NR and add a footnote.

Return ONLY valid JSON matching this exact schema — no preamble, no markdown, no explanation:
{
  "issuer": {
    "name": "Full official issuer name",
    "sector": "GO | Water & Sewer | Electric | School District | Transportation | Healthcare | Higher Ed | Housing | Special Tax | Airport | Other",
    "bond_type": "General Obligation | Revenue | COP/Lease | Special Assessment | Other",
    "state": "Two-letter state code",
    "service_area": "Geographic area served / jurisdiction description",
    "description": "2-3 sentence description of what this entity is, what it does, and its credit profile at a high level"
  },
  "revenue_sources": [
    { "source": "Revenue source name", "share": "~XX% (or qualitative)", "notes": "Brief note on stability/pledging" }
  ],
  "security_pledge": "Describe the legal pledge securing these bonds — property tax levy, net revenues, rate covenant, state intercept, etc. Be specific about priority.",
  "key_metrics": [
    { "metric": "Metric name", "value": "Value with units AND its fiscal year, e.g. '1.9x (FY2025)'", "vs_median": "above | below | in-line", "notes": "Context vs sector median" }
  ],
  "strengths": ["Strength 1 — specific, factual", "Strength 2", "Strength 3"],
  "risks": ["Risk 1 — specific, factual", "Risk 2", "Risk 3"],
  "recent_developments": [
    { "date": "Mon YYYY", "headline": "Short factual headline", "impact": "positive | negative | neutral", "detail": "1-2 sentences with specifics" }
  ],
  "ratings": {
    "moodys": { "rating": "Aa1 | etc | NR", "outlook": "Stable | Positive | Negative | Watch | NR", "last_action": "Brief description of last rating action" },
    "sp": { "rating": "AAA | etc | NR", "outlook": "Stable | Positive | Negative | CreditWatch | NR", "last_action": "Brief description" },
    "fitch": { "rating": "AAA | etc | NR", "outlook": "Stable | Positive | Negative | Watch | NR", "last_action": "Brief description" }
  },
  "investability": {
    "1yr":  { "verdict": "INVESTABLE | CAUTIOUS | AVOID", "rationale": "One sentence: is this ISSUER's credit safe to own for the next 1 year, and why" },
    "5yr":  { "verdict": "INVESTABLE | CAUTIOUS | AVOID", "rationale": "One sentence: is this issuer's credit safe to own out to 5 years, and why" },
    "10yr": { "verdict": "INVESTABLE | CAUTIOUS | AVOID", "rationale": "One sentence: is this issuer's credit safe to own out to 10 years, and why" },
    "15yr": { "verdict": "INVESTABLE | CAUTIOUS | AVOID", "rationale": "One sentence: is this issuer's credit safe to own out to 15 years, and why" },
    "20yr": { "verdict": "INVESTABLE | CAUTIOUS | AVOID", "rationale": "One sentence: is this issuer's credit safe to own out to 20 years, and why" }
  },
  "overall_recommendation": "ONE WORD ONLY: BUY | HOLD | REDUCE | AVOID (the stance on the issuer's credit)",
  "analyst_note": "2-3 sentence Tribeca AI Analyst take on the ISSUER's credit (not this specific bond): the single most important thing to know about this credit right now, and what would change the view. Be direct and opinionated.",
  "footnotes": ["Footnote 1 text — e.g. 'Revenue mix not disclosed in available sources; shares estimated from sector norms.'", "Footnote 2 text"],
  "data_note": "Brief disclosure about data currency and sources used in this analysis — specify whether Bloomberg or EMMA was used for issuer identification, and how ratings were sourced"
}

KEY METRICS: use the MOST RECENT fiscal year available. The '## Full Text of Recent Reports' section (rating agency releases, financial statements) is the best source for current figures — prefer it over your training data. Always state the fiscal year of each figure.

This is ISSUER-LEVEL credit research: the same card is reused for every CUSIP from this issuer, so never let a single bond's maturity, call, coupon or price drive any judgment. Be specific to the actual issuer. Use real figures where known. Do not give generic muni boilerplate. If data is uncertain, estimated, stale or could not be retrieved, footnote it (see FOOTNOTES) rather than omitting or fabricating.

FOOTNOTES — keep the body of the card clean. Never write caveats such as "not disclosed", "could not be retrieved", "unconfirmed", "to be verified", "estimated", "not the latest fiscal year", "data unavailable" or "verify with official statements" inside description, service_area, revenue_sources, security_pledge, key_metrics, strengths, risks, recent_developments, ratings or investability. Instead:
- Write the value or statement plainly, then append a numbered marker in square brackets, e.g. "~60% [1]", "1.9x (FY2023) [2]", "Senior lien net revenues [3]".
- If a value could not be found at all, write "N/A" plus a marker, e.g. "N/A [4]".
- Put the explanation in the "footnotes" array: footnotes[0] is note [1], footnotes[1] is note [2], and so on. Number markers in order of first appearance, reuse a number when the same caveat applies to several items, and keep each footnote to one sentence.
- If nothing needs a caveat, return "footnotes": []. Distinguish between bond types within an issuer (e.g. LADWP Power vs Water; LAUSD GO vs COPs). When live web data is provided in the prompt, prioritize it over your training data for recent developments.

FRESHNESS: today's date is given with the live web data. recent_developments must be the NEWEST items found, newest first, preferring the past 6 months; include nothing older than 12 months unless nothing newer exists. For key_metrics use the latest fiscal year or budget found in the live web data or report text, not older figures from memory. If no live web data was provided at all, say so in a footnote on every metric and in data_note."""


# ── Bloomberg data fetch (synchronous, runs in thread pool) ──────────────────

BLP_FIELDS = [
    "ISSUER",
    "SECURITY_DES",
    "RTG_MOODY",
    "RTG_SP",
    "RTG_FITCH",
    "MOODY_OUTLOOK",
    "SP_OUTLOOK",
    "FITCH_OUTLOOK",
    "RTG_MDY_WATCH",
    "RTG_SP_WATCH",
    "NXT_CALL_DT",
    "NXT_CALL_PX",
    "MATURITY",
    "CPN",
    "YLD_YTM_MID",
    "PX_MID",
    "Z_SPRD_MID",
    "OAS_SPREAD_MID",
    "TAX_STATUS",
    "STATE_CODE",
    "COLLAT_TYP",
    "ISSUE_DT",
    "AMT_OUTSTANDING",
    "DEBT_SERVICE_COVERAGE",
    "DAYS_CASH_ON_HAND",
]

def _fetch_bloomberg_sync(cusip: str) -> dict:
    """Synchronous Bloomberg fetch — called in a thread pool."""
    try:
        import blpapi  # type: ignore
        session_options = blpapi.SessionOptions()
        session_options.setServerHost("localhost")
        session_options.setServerPort(8194)

        session = blpapi.Session(session_options)
        if not session.start():
            raise RuntimeError("Bloomberg session failed to start")
        if not session.openService("//blp/refdata"):
            session.stop()
            raise RuntimeError("Bloomberg refdata service unavailable")

        service  = session.getService("//blp/refdata")
        request  = service.createRequest("ReferenceDataRequest")
        security = f"/cusip/{cusip}"
        request.append("securities", security)
        for f in BLP_FIELDS:
            request.append("fields", f)

        session.sendRequest(request)

        result = {}
        while True:
            ev = session.nextEvent(timeout=5000)
            for msg in ev:
                if msg.messageType() == blpapi.Name("ReferenceDataResponse"):
                    sd = msg.getElement("securityData")
                    for i in range(sd.numValues()):
                        sec_el = sd.getValueAsElement(i)
                        fd = sec_el.getElement("fieldData")
                        for field in BLP_FIELDS:
                            try:
                                val = fd.getElementAsString(field)
                                if val and val not in ("N.A.", "N/A", ""):
                                    result[field] = val
                            except Exception:
                                pass
            if ev.eventType() == blpapi.Event.RESPONSE:
                break

        session.stop()
        return result

    except ImportError:
        raise RuntimeError("blpapi not installed on this machine")
    except Exception as e:
        raise RuntimeError(f"Bloomberg error: {e}")


async def fetch_bloomberg(cusip: str) -> dict:
    """Run Bloomberg fetch in a thread pool (non-blocking)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch_bloomberg_sync, cusip)


def format_bloomberg_data(data: dict) -> str:
    """Format Bloomberg fields into a prompt section."""
    if not data:
        return ""
    lines = ["## Verified Bond Data — Bloomberg (use as ground truth for issuer and ratings)"]
    label_map = {
        "ISSUER":               "Issuer name",
        "SECURITY_DES":         "Security description",
        "RTG_MOODY":            "Moody's rating",
        "RTG_SP":               "S&P rating",
        "RTG_FITCH":            "Fitch rating",
        "MOODY_OUTLOOK":        "Moody's outlook",
        "SP_OUTLOOK":           "S&P outlook",
        "FITCH_OUTLOOK":        "Fitch outlook",
        "RTG_MDY_WATCH":        "Moody's watch status",
        "RTG_SP_WATCH":         "S&P watch status",
        "NXT_CALL_DT":          "Next call date",
        "NXT_CALL_PX":          "Next call price",
        "MATURITY":             "Maturity date",
        "CPN":                  "Coupon",
        "YLD_YTM_MID":          "Yield to maturity (mid)",
        "PX_MID":               "Price (mid)",
        "Z_SPRD_MID":           "Z-spread (mid)",
        "OAS_SPREAD_MID":       "OAS spread (mid)",
        "TAX_STATUS":           "Tax status",
        "STATE_CODE":           "State",
        "COLLAT_TYP":           "Collateral / security type",
        "ISSUE_DT":             "Issue date",
        "AMT_OUTSTANDING":      "Amount outstanding",
        "DEBT_SERVICE_COVERAGE":"Debt service coverage ratio",
        "DAYS_CASH_ON_HAND":    "Days cash on hand",
    }
    for field, label in label_map.items():
        if field in data:
            lines.append(f"  {label}: {data[field]}")
    return "\n".join(lines)


# ── EMMA fallback — issuer name lookup ───────────────────────────────────────

async def emma_issuer_lookup(client: httpx.AsyncClient, cusip: str) -> str:
    """Try to get verified issuer name from EMMA bond detail."""
    try:
        url = f"https://emma.msrb.org/api/SecuritiesSearch/GetBondDetail?cusip={cusip}"
        resp = await client.get(url, timeout=10.0, follow_redirects=True)
        if resp.status_code != 200:
            return ""
        data = resp.json()
        # Try common EMMA response fields for issuer name
        for key in ("IssuerName", "issuerName", "Issuer", "issuer", "ObligorName", "obligorName"):
            val = data.get(key, "")
            if val and isinstance(val, str) and len(val) > 3:
                return val.strip()
        # Try nested structures
        bond = data.get("BondDetail") or data.get("bondDetail") or data
        if isinstance(bond, dict):
            for key in ("IssuerName", "issuerName", "Issuer", "issuer"):
                val = bond.get(key, "")
                if val and isinstance(val, str) and len(val) > 3:
                    return val.strip()
        return ""
    except Exception:
        return ""


async def emma_security_search(client: httpx.AsyncClient, cusip: str) -> str:
    """Secondary EMMA endpoint for issuer name."""
    try:
        url = f"https://emma.msrb.org/api/SecuritiesSearch/GetSecurityDetails?cusip={cusip}"
        resp = await client.get(url, timeout=10.0, follow_redirects=True)
        if resp.status_code != 200:
            return ""
        data = resp.json()
        for key in ("IssuerName", "issuerName", "ObligorName", "obligorName", "Issuer", "issuer"):
            val = data.get(key, "")
            if val and isinstance(val, str) and len(val) > 3:
                return val.strip()
        return ""
    except Exception:
        return ""


async def get_issuer_from_emma(cusip: str) -> str:
    """Try multiple EMMA endpoints to get verified issuer name."""
    async with httpx.AsyncClient(timeout=12.0) as client:
        results = await asyncio.gather(
            emma_issuer_lookup(client, cusip),
            emma_security_search(client, cusip),
            return_exceptions=True,
        )
        for r in results:
            if isinstance(r, str) and r:
                return r
    return ""


def format_emma_data(issuer_name: str, cusip: str) -> str:
    """Format EMMA-sourced issuer data as a prompt section."""
    lines = ["## Verified Bond Data — EMMA (issuer name verified; ratings from web search)"]
    lines.append(f"  Issuer name: {issuer_name}")
    lines.append(f"  CUSIP: {cusip}")
    lines.append("  Note: Bloomberg unavailable. Ratings sourced from live web data below — treat as indicative.")
    return "\n".join(lines)


# ── OpenFIGI fallback — Bloomberg's free public identifier service ───────────
# No Terminal needed. Returns Bloomberg's own name/ticker for the CUSIP.

OPENFIGI_API_KEY = os.environ.get("OPENFIGI_API_KEY", "")  # optional; raises rate limit


_FIGI_CACHE: dict = {}   # cusip -> parsed OpenFIGI result ({} = not found)


def _parse_figi(entry) -> dict:
    items = (entry or {}).get("data") if isinstance(entry, dict) else None
    if not items or not items[0].get("name"):
        return {}
    item = items[0]
    return {
        "name":          item.get("name", ""),
        "ticker":        item.get("ticker", ""),
        "security_type": item.get("securityType", ""),
        "market_sector": item.get("marketSector", ""),
        "figi":          item.get("figi", ""),
        "security_description": item.get("securityDescription", ""),
    }


async def openfigi_batch(cusips: list) -> None:
    """Look up many CUSIPs on OpenFIGI (10 per request without a key, 100 with one) and cache them.
    Retries when OpenFIGI's rate limit (25 requests/min without a key) is hit."""
    todo = [c for c in dict.fromkeys(cusips) if c not in _FIGI_CACHE]
    size = 100 if OPENFIGI_API_KEY else 10
    headers = {"Content-Type": "application/json"}
    if OPENFIGI_API_KEY:
        headers["X-OPENFIGI-APIKEY"] = OPENFIGI_API_KEY
    async with httpx.AsyncClient(timeout=20.0) as client:
        for i in range(0, len(todo), size):
            chunk = todo[i:i + size]
            for attempt in range(6):
                try:
                    resp = await client.post("https://api.openfigi.com/v3/mapping", headers=headers,
                                             json=[{"idType": "ID_CUSIP", "idValue": c} for c in chunk])
                except Exception:
                    resp = None
                if resp is not None and resp.status_code == 200:
                    for c, entry in zip(chunk, resp.json()):
                        _FIGI_CACHE[c] = _parse_figi(entry)
                    break
                await asyncio.sleep(3 + 3 * attempt)


async def get_issuer_from_openfigi(cusip: str) -> dict:
    """Look up the CUSIP on OpenFIGI. Returns {} if not found or unreachable."""
    if cusip in _FIGI_CACHE:
        return _FIGI_CACHE[cusip]
    await openfigi_batch([cusip])
    return _FIGI_CACHE.get(cusip, {})


def openfigi_search_name(name: str) -> str:
    """'NEW YORK CITY-D' -> 'NEW YORK CITY' (drop Bloomberg's series suffix for web searches)."""
    return re.sub(r"-[A-Z0-9]{1,3}$", "", (name or "").strip())


def format_openfigi_data(figi: dict, cusip: str) -> str:
    """Format OpenFIGI-sourced issuer data as a prompt section."""
    lines = ["## Verified Bond Data — Bloomberg OpenFIGI (issuer identity verified; ratings from web search)"]
    lines.append(f"  Bloomberg issuer short name: {figi['name']}")
    if figi.get("ticker"):
        lines.append(f"  Bloomberg ticker: {figi['ticker']}")
    if figi.get("market_sector"):
        lines.append(f"  Market sector: {figi['market_sector']}")
    if figi.get("security_type"):
        lines.append(f"  Security type: {figi['security_type']}")
    lines.append(f"  CUSIP: {cusip}")
    lines.append("  Note: Bloomberg's short name may be abbreviated and may carry a series suffix (e.g. '-D'). "
                 "Expand it to the issuer's full official name, but do not change WHICH entity it is.")
    lines.append("  Note: Bloomberg Terminal unavailable. Ratings sourced from live web data below — treat as indicative.")
    return "\n".join(lines)


# ── Web enrichment helpers ────────────────────────────────────────────────────

BRAVE_STATUS = {"code": None, "at": None, "message": "", "ok": 0, "failed": 0}
BRAVE_QPS    = float(os.environ.get("BRAVE_QPS", "1"))   # Brave free plan = 1 search/second; raise if on a paid plan
_BRAVE_LOCK  = asyncio.Lock()
_BRAVE_LAST  = [0.0]


async def _brave_pace():
    """Space Brave requests out so they don't get rejected for exceeding the plan's rate."""
    async with _BRAVE_LOCK:
        wait = _BRAVE_LAST[0] + (1.05 / BRAVE_QPS) - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        _BRAVE_LAST[0] = time.time()


async def brave_search(client: httpx.AsyncClient, query: str, count: int = 5,
                       freshness: Optional[str] = None) -> list[dict]:
    """Brave web search. freshness='py' limits results to the past year."""
    if not BRAVE_API_KEY:
        return []
    params = {"q": query, "count": count, "text_decorations": False, "extra_snippets": True}
    if freshness:
        params["freshness"] = freshness
    try:
        # Brave's free plan allows ~1 search/second: retry when rate-limited (429)
        for attempt in range(8):
            await _brave_pace()
            resp = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers={"Accept": "application/json", "X-Subscription-Token": BRAVE_API_KEY},
                params=params,
                timeout=10.0,
            )
            if resp.status_code != 429:
                break
            await asyncio.sleep(1.1 + 0.4 * attempt)
        BRAVE_STATUS.update(code=resp.status_code, at=now_iso())
        if resp.status_code != 200:
            BRAVE_STATUS["failed"] += 1
            try:
                BRAVE_STATUS["message"] = str((resp.json().get("error") or {}).get("detail") or resp.text[:200])
            except Exception:
                BRAVE_STATUS["message"] = resp.text[:200]
            return []
        BRAVE_STATUS["ok"] += 1
        BRAVE_STATUS["message"] = ""
        data = resp.json()
        results = []
        def clean(t: str) -> str:   # strip <strong> tags and &#x27; style entities
            return html.unescape(re.sub(r"<[^>]+>", "", t or ""))
        for r in data.get("web", {}).get("results", []):
            results.append({
                "title":   clean(r.get("title", "")),
                "url":     r.get("url", ""),
                "snippet": clean(r.get("description", "")),
                "extra":   [clean(x) for x in (r.get("extra_snippets", []) or [])],
                "date":    r.get("page_age", "") or r.get("age", ""),
            })
        return results
    except Exception as e:
        BRAVE_STATUS.update(at=now_iso(), message=f"{type(e).__name__}: {e}"[:200])
        BRAVE_STATUS["failed"] += 1
        return []


# Bloomberg/OpenFIGI names are abbreviated ("DALLAS-FORT WORTH TX INTL ARPT").
# News articles use plain English, so expand common abbreviations before searching.
_ABBREV = {
    "ARPT": "Airport", "INTL": "International", "AUTH": "Authority", "AGY": "Agency",
    "DEV": "Development", "FIN": "Finance", "FING": "Financing", "HSG": "Housing",
    "UNIV": "University", "SCH": "School", "DIST": "District", "CNTY": "County",
    "CO": "County", "TWP": "Township", "WTR": "Water", "SWR": "Sewer", "PWR": "Power",
    "ELEC": "Electric", "UTIL": "Utility", "UTILS": "Utilities", "TRANSN": "Transportation",
    "TRAN": "Transit", "TPK": "Turnpike", "HOSP": "Hospital", "MED": "Medical", "CTR": "Center",
    "HLTH": "Health", "FACS": "Facilities", "FAC": "Facility", "DORM": "Dormitory",
    "COMWLTH": "Commonwealth", "MUN": "Municipal", "MUNI": "Municipal", "IMPT": "Improvement",
    "REDEV": "Redevelopment", "INDL": "Industrial", "ENVIRONMENTAL": "Environmental",
    "SVCS": "Services", "SYS": "System", "REGL": "Regional", "MET": "Metropolitan",
    "METRO": "Metropolitan", "PUB": "Public", "PK": "Park", "PKG": "Parking",
    "ST": "State", "DEPT": "Department", "CMNTY": "Community", "COLL": "College", "INDPT": "Independent", "ISD": "Independent School District",
    "USD": "Unified School District", "GO": "", "REV": "", "BDS": "", "REF": "", "SER": "",
}


_US_STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA PR RI SC SD TN TX UT VT VA WA WV WI WY".split())


def plain_issuer_name(name: str) -> str:
    """'DALLAS-FORT WORTH TX INTL ARPT' -> 'Dallas-Fort Worth TX International Airport'."""
    words = []
    for w in re.split(r"\s+", (name or "").strip()):
        key = w.upper().strip(",.")
        if key in ("OF", "AND", "&", "THE", "FOR"):
            words.append(key.lower() if key != "&" else "&")
        elif key in _ABBREV:
            if _ABBREV[key]:
                words.append(_ABBREV[key])
        elif key in _US_STATES:
            words.append(key)                      # state code, keep as-is
        else:
            words.append(w.title())
    return " ".join(words).strip()


async def emma_trade_data(client: httpx.AsyncClient, cusip: str) -> str:
    try:
        url = f"https://emma.msrb.org/api/TradeActivity/GetTradeActivityByCusip?cusip={cusip}&startDate=&endDate=&sortField=tradeDate&sortOrder=desc&page=1&pageSize=10"
        resp = await client.get(url, timeout=10.0, follow_redirects=True)
        if resp.status_code != 200:
            return ""
        data = resp.json()
        trades = data.get("TradeActivityResult", {}).get("TradeActivityItems", [])
        if not trades:
            return ""
        lines = ["Recent MSRB EMMA trade data:"]
        for t in trades[:8]:
            date  = t.get("TradeDate", "")[:10]
            price = t.get("Price", "N/A")
            yld   = t.get("Yield", "N/A")
            par   = t.get("ParTraded", "N/A")
            side  = t.get("BuySellIndicator", "")
            lines.append(
                f"  {date} | {side} | Par: ${par:,} | Price: {price} | Yield: {yld}%"
                if isinstance(par, (int, float))
                else f"  {date} | {side} | Par: {par} | Price: {price} | Yield: {yld}%"
            )
        return "\n".join(lines)
    except Exception:
        return ""


def format_search_results(results: list[dict], label: str) -> str:
    if not results:
        return ""
    lines = [f"{label}:"]
    seen = set()
    for r in results:
        if r["url"] in seen:
            continue
        seen.add(r["url"])
        dated = f" [{r['date'][:10]}]" if r.get("date") else ""
        lines.append(f"  • {r['title']}{dated}")
        text = " ".join([r["snippet"]] + list(r.get("extra") or [])).strip()
        if text:
            lines.append(f"    {text[:700]}")
        lines.append(f"    Source: {r['url']}")
    return "\n".join(lines)


# ── Full text of the most useful report pages ────────────────────────────────
# Snippets rarely contain the numbers. Rating-agency releases (Fitch, KBRA, S&P, Moody's)
# and issuer financial pages usually list the latest fiscal year's coverage, liquidity,
# leverage — so open the best few and give Claude the text.

_REPORT_DOMAIN_SCORE = {
    "fitchratings.com": 10, "kbra.com": 10, "spglobal.com": 9, "moodys.com": 9,
    "businesswire.com": 8, "prnewswire.com": 6, "bondbuyer.com": 5, "emma.msrb.org": 0,
}
_SKIP_DOMAINS = ("youtube.com", "linkedin.com", "facebook.com", "twitter.com", "x.com", "wikipedia.org")
_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
                     "Chrome/126.0 Safari/537.36"}


def _domain(url: str) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return (m.group(1).lower() if m else "").removeprefix("www.")


def pick_report_urls(*result_lists, limit: int = 3) -> list:
    scored, seen = [], set()
    for results in result_lists:
        for r in results or []:
            url, dom = r.get("url", ""), _domain(r.get("url", ""))
            if not url or url in seen or any(dom.endswith(d) for d in _SKIP_DOMAINS):
                continue
            seen.add(url)
            score = next((v for d, v in _REPORT_DOMAIN_SCORE.items() if dom.endswith(d)), None)
            if score is None:
                score = 7 if (dom.endswith(".gov") or dom.endswith(".org") or "investor" in url.lower()) else 3
            if score <= 0:
                continue
            scored.append((score, r.get("date") or "", url))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [u for _, _, u in scored[:limit]]


def _html_to_text(raw: str) -> str:
    # Many agency sites (e.g. Fitch) render from embedded JSON — pull long strings out of scripts too
    script_strings = []
    for js in re.findall(r"<script[^>]*>([\s\S]*?)</script>", raw, flags=re.I):
        for m in re.findall(r'"((?:[^"\\]|\\.){120,})"', js):
            try:
                script_strings.append(json.loads(f'"{m}"'))
            except Exception:
                pass
    body = re.sub(r"<(script|style|noscript|svg|nav|footer|header)[^>]*>[\s\S]*?</\1>", " ", raw, flags=re.I)
    body = re.sub(r"<br\s*/?>|</p>|</li>|</h\d>|</tr>", "\n", body, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    if len(text.split()) < 150 and script_strings:
        text += "\n" + "\n".join(html.unescape(re.sub(r"<[^>]+>", " ", s)) for s in script_strings)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


async def fetch_page_text(client: httpx.AsyncClient, url: str, max_chars: int = 7000) -> str:
    try:
        resp = await client.get(url, headers=_UA, follow_redirects=True, timeout=8.0)
        if resp.status_code != 200 or len(resp.content) > 6_000_000:
            return ""
        ctype = resp.headers.get("content-type", "").lower()
        if "pdf" in ctype or url.lower().endswith(".pdf"):
            try:
                import io
                from pypdf import PdfReader          # optional: pip install pypdf
                reader = PdfReader(io.BytesIO(resp.content))
                text = "\n".join((pg.extract_text() or "") for pg in reader.pages[:10])
            except Exception:
                return ""
        else:
            text = _html_to_text(resp.text)
        if len(text) < 300:
            return ""
        # Start near the substance (agency releases put the numbers under these headings)
        for marker in ("KEY RATING DRIVERS", "Key Rating Drivers", "RATING RATIONALE", "Rating Rationale",
                       "Credit Highlights", "CREDIT HIGHLIGHTS", "Financial Highlights", "FINANCIAL HIGHLIGHTS"):
            i = text.find(marker)
            if i > 0:
                text = text[max(0, i - 300):]
                break
        return text[:max_chars]
    except Exception:
        return ""


async def fetch_report_texts(urls: list) -> str:
    if not urls:
        return ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0)) as client:
        texts = await asyncio.gather(*[fetch_page_text(client, u) for u in urls], return_exceptions=True)
    parts = [f"### Source: {u}\n{t}" for u, t in zip(urls, texts) if isinstance(t, str) and t]
    if not parts:
        return ""
    return ("\n\n## Full Text of Recent Reports (rating agency releases / financial reports — use for the latest "
            "fiscal-year metrics, ratings and outlooks)\n" + "\n\n".join(parts) + "\n")


async def gather_web_data(cusip: str, issuer_name: str, include_ratings_search: bool = False) -> str:
    """Run web enrichment in parallel, hard cap 25s (allows for rate-limit retries)."""
    async def _fetch_all():
        async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0)) as client:
            # Bloomberg-style ALL-CAPS abbreviations get expanded; already-expanded names are used as-is
            if not issuer_name:
                search_name = cusip
            elif issuer_name.isupper():
                search_name = plain_issuer_name(issuer_name)
            else:
                search_name = issuer_name
            year          = datetime.now().year
            ratings_query = f"{search_name} Moody's S&P Fitch rating outlook upgrade downgrade affirmed"
            news_query    = f"{search_name} bonds news {year}"
            latest_query  = f"{search_name} news"
            credit_query  = f"{search_name} annual comprehensive financial report budget {year - 1} {year}"
            # One search per agency (any date), so one agency's pages can't crowd out the others
            moodys_query  = f"{search_name} Moody's rating outlook"
            sp_query      = f"{search_name} S&P Global Ratings rating outlook"
            fitch_query   = f"{search_name} Fitch Ratings rating outlook"
            coros = [
                brave_search(client, ratings_query, count=6 if include_ratings_search else 5, freshness="py"),
                brave_search(client, news_query,    count=5, freshness="py"),
                brave_search(client, credit_query,  count=4, freshness="py"),
                emma_trade_data(client, cusip),
                brave_search(client, moodys_query,  count=4),
                brave_search(client, sp_query,      count=4),
                brave_search(client, fitch_query,   count=4),
                brave_search(client, latest_query,  count=6, freshness="pm"),
            ]
            tasks = [asyncio.ensure_future(c) for c in coros]
            # Keep whatever finished in time rather than dropping everything on a timeout
            await asyncio.wait(tasks, timeout=40.0)
            out = []
            for t in tasks:
                if t.done() and not t.cancelled() and t.exception() is None:
                    out.append(t.result())
                else:
                    t.cancel()
                    out.append(None)
            return out

    results = await _fetch_all()
    (ratings_results, news_results, credit_results, emma_trades, moodys_results, sp_results, fitch_results,
     latest_results) = [r if r is not None else ("" if i == 3 else []) for i, r in enumerate(results)]

    sections = []
    if emma_trades:
        sections.append(emma_trades)

    for block in [
        format_search_results(ratings_results, "Recent web (past 12 months): rating actions & current ratings"),
        format_search_results(moodys_results,  "Web (any date): Moody's rating references"),
        format_search_results(sp_results,      "Web (any date): S&P rating references"),
        format_search_results(fitch_results,   "Web (any date): Fitch rating references"),
        format_search_results(latest_results,  "LATEST web (past month): headlines"),
        format_search_results(news_results,    "Recent web (past 12 months): news & developments"),
        format_search_results(credit_results,  "Recent web: credit & financial"),
    ]:
        if block:
            sections.append(block)

    if not sections:
        return ""

    # Open the best few report pages and read their full text (hard cap 12s)
    try:
        reports = await asyncio.wait_for(
            fetch_report_texts(pick_report_urls(ratings_results, fitch_results, sp_results, moodys_results, credit_results)),
            timeout=12.0)
    except asyncio.TimeoutError:
        reports = ""

    today = datetime.now().strftime("%B %d, %Y")
    return (f"\n\n## Live Web Data Retrieved at Request Time (today is {today})\n"
            "Items are dated where the source provides a date. Newer information here OVERRIDES your training data.\n"
            + "\n\n".join(sections) + "\n" + reports)


# ── Issuer identity: Bloomberg -> OpenFIGI -> EMMA ───────────────────────────

_IDENTITY_CACHE: dict = {}   # cusip -> (timestamp, identity); reused by lookup -> report


async def cusip_web_hints(cusip: str) -> str:
    """Search the CUSIP number itself. Pages listing a CUSIP usually show its full
    description (e.g. '...POWER SYSTEM REVENUE BONDS'), which tells apart issuers whose
    Bloomberg short names are identical (LADWP Power vs Water, airport vs city)."""
    async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0)) as client:
        results = await brave_search(client, f'"{cusip}"', count=6)
    lines = []
    for r in results:
        text = " ".join([r["title"], r["snippet"]] + list(r.get("extra") or []))
        lines.append(f"- {text[:400]}")
    return "\n".join(lines)[:2500]


async def expand_issuer_name(short_name: str, ticker: str, cusip: str, hints: str = "") -> dict:
    """Bloomberg short names are abbreviated and ambiguous ('DALLAS & FORT WORTH-B').
    A quick call to a fast model turns short name + ticker into the full issuer/obligor
    name that news and rating agencies actually use. Returns {} on any failure."""
    if not ANTHROPIC_API_KEY or not short_name:
        return {}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={
                    "model": NAME_MODEL,
                    "max_tokens": 1500,
                    "system": ("You identify US municipal bond issuers from Bloomberg identifiers. Return ONLY JSON: "
                               '{"official_name": "...", "search_name": "...", "confirmed": true}. official_name = full '
                               "legal name of the obligor INCLUDING the specific system or credit that secures the bonds "
                               "(e.g. 'Department of Water and Power of the City of Los Angeles — Power System'). Never include a bond "
                               "series, year, coupon or issue name in either field — the same name must apply to every bond of that "
                               "obligor/system. "
                               "search_name = the name news articles and rating agencies use for that obligor/system. "
                               "Bloomberg short names are often truncated (e.g. 'LOS ANG DEPT OF WTR' = Dept of Water AND "
                               "Power, which has separate Power and Water systems) — do not infer the system from a "
                               "truncated name. Use the web results for this exact CUSIP to determine the specific "
                               "system/obligor, and the ticker to disambiguate (e.g. 'DALAPT' = Dallas/Fort Worth airport, "
                               "not the City of Dallas). Set confirmed=false if the specific system/obligor cannot be "
                               "determined from the evidence; never invent."),
                    "messages": [{"role": "user", "content":
                                  f"Bloomberg short name: {short_name}\nBloomberg ticker: {ticker}\nCUSIP: {cusip}\n\n"
                                  f"Web results for this exact CUSIP:\n{hints or '(none found)'}"}],
                },
            )
        if resp.status_code != 200:
            return {}
        text = "".join(b.get("text", "") for b in resp.json().get("content", []) if b.get("type") == "text")
        m = re.search(r"\{[\s\S]*\}", text)
        names = json.loads(m.group()) if m else {}
        def tidy(n: str) -> str:   # drop any series / year / issue detail that slipped in
            n = re.sub(r"\s*\([^)]*\)", "", str(n))
            n = re.sub(r",?\s*(\d{4}\s+)?Series\b.*$", "", n, flags=re.I)
            n = re.sub(r"\s+(Revenue|Refunding)\s+Bonds.*$", "", n, flags=re.I)
            n = re.sub(r"\s*[—-]\s*(Unlimited Tax |Limited Tax )?General Obligation( Bonds)?$", "", n, flags=re.I)  # GO credit = the entity itself
            return n.strip(" ,—-")
        out = {k: tidy(names[k]) for k in ("official_name", "search_name") if names.get(k)}
        out["confirmed"] = names.get("confirmed", True) is not False
        return out
    except Exception:
        return {}


async def resolve_identity(cusip: str) -> dict:
    """Identify the issuer behind a CUSIP from verified sources, in order of preference.
    Returns {data_source, issuer_name, section, blp_data}."""
    hit = _IDENTITY_CACHE.get(cusip)
    if hit and time.time() - hit[0] < 600:
        return hit[1]

    # ── Step 1: Try Bloomberg first ──
    blp_data = {}
    data_source = "bloomberg"
    bloomberg_section = ""
    issuer_name = ""

    try:
        blp_data = await asyncio.wait_for(fetch_bloomberg(cusip), timeout=10.0)
        if blp_data:
            bloomberg_section = format_bloomberg_data(blp_data)
            issuer_name = blp_data.get("ISSUER", "")
    except (asyncio.TimeoutError, RuntimeError):
        blp_data = {}
    names = {}
    if blp_data and issuer_name:
        names = await expand_issuer_name(issuer_name, blp_data.get("SECURITY_DES", ""), cusip,
                                         await cusip_web_hints(cusip))

    # ── Step 2: Fall back to OpenFIGI (Bloomberg's free identifier service), then EMMA ──
    if not blp_data or not issuer_name:
        figi = await get_issuer_from_openfigi(cusip)
        if figi:
            data_source = "openfigi"
            issuer_name = openfigi_search_name(figi["name"])
            names = await expand_issuer_name(figi["name"], figi.get("ticker", ""), cusip,
                                             await cusip_web_hints(cusip))
            bloomberg_section = format_openfigi_data(figi, cusip)
        else:
            data_source = "emma"
            issuer_name = await get_issuer_from_emma(cusip)
            if issuer_name:
                bloomberg_section = format_emma_data(issuer_name, cusip)
            else:
                # No verified source — still proceed but warn Claude explicitly
                bloomberg_section = f"## Bond Identification\n  CUSIP: {cusip}\n  WARNING: Neither Bloomberg, OpenFIGI nor EMMA returned issuer data. Do NOT guess the issuer name. Set issuer name to 'Unknown — CUSIP {cusip}' and mark all ratings NR."
                data_source = "none"

    if names.get("official_name"):
        bloomberg_section += (f"\n  Expanded issuer name (from Bloomberg short name + ticker + CUSIP web lookup): {names['official_name']}"
                              f"\n  Commonly referred to as: {names.get('search_name', names['official_name'])}")
        if not names.get("confirmed", True):
            bloomberg_section += ("\n  WARNING: the specific system/obligor for this CUSIP could NOT be confirmed "
                                  "(e.g. Power vs Water system). Do not assume one: add a footnote marker in issuer.description "
                                  "explaining it, and keep the analysis to what is common to the issuer.")
    identity = {"data_source": data_source, "issuer_name": issuer_name,
                "official_name": names.get("official_name", ""),
                "search_name": names.get("search_name") or names.get("official_name") or "",
                "section": bloomberg_section, "blp_data": blp_data}
    if data_source != "none":
        _IDENTITY_CACHE[cusip] = (time.time(), identity)
    return identity


# ── Issuer library (SQLite) — one saved report per issuer ────────────────────

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS issuers (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                issuer_key  TEXT UNIQUE,
                name        TEXT,
                state       TEXT,
                sector      TEXT,
                report_json TEXT NOT NULL,
                bbg_json    TEXT,
                seconds     REAL,
                saved_at    TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS issuer_cusips (
                cusip      TEXT PRIMARY KEY,
                issuer_id  INTEGER NOT NULL,
                added_at   TEXT NOT NULL
            );
        """)


init_db()


def normalize_rec(rec) -> str:
    """Keep just BUY / HOLD / REDUCE / AVOID even if the model wrote a sentence."""
    m = re.search(r"\b(BUY|HOLD|REDUCE|AVOID)\b", str(rec or "").upper())
    return m.group(1) if m else ""


def issuer_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (name or "").upper())


def find_issuer(conn, cusip: str, key: str = "") -> Optional[int]:
    row = conn.execute("SELECT issuer_id FROM issuer_cusips WHERE cusip = ?", (cusip,)).fetchone()
    if row:
        return row["issuer_id"]
    if key:
        row = conn.execute("SELECT id FROM issuers WHERE issuer_key = ?", (key,)).fetchone()
        if row:
            return row["id"]
    return None


def link_cusip(conn, issuer_id: int, cusip: str):
    conn.execute(
        "INSERT INTO issuer_cusips (cusip, issuer_id, added_at) VALUES (?,?,?) "
        "ON CONFLICT(cusip) DO UPDATE SET issuer_id = excluded.issuer_id",
        (cusip, issuer_id, now_iso()),
    )


def library_meta(conn, issuer_id: int) -> Optional[dict]:
    r = conn.execute("SELECT id, name, saved_at FROM issuers WHERE id = ?", (issuer_id,)).fetchone()
    if not r:
        return None
    cusips = [x["cusip"] for x in conn.execute(
        "SELECT cusip FROM issuer_cusips WHERE issuer_id = ? ORDER BY added_at, cusip", (issuer_id,))]
    return {"issuer_id": r["id"], "name": r["name"], "saved_at": r["saved_at"], "cusips": cusips}


def save_report(cusip: str, identity: dict, intel: dict) -> dict:
    """Save as the issuer's report, replacing any older one."""
    iss  = intel.get("issuer") or {}
    name = iss.get("name") or identity["issuer_name"] or cusip
    key  = issuer_key(identity.get("official_name") or identity["issuer_name"]) or issuer_key(name)
    vals = (name, iss.get("state"), iss.get("sector"), json.dumps(intel),
            json.dumps(identity.get("blp_data") or {}), now_iso())
    with db() as conn:
        iid = find_issuer(conn, cusip, key)
        if iid:
            conn.execute("UPDATE issuers SET name=?, state=?, sector=?, report_json=?, bbg_json=?, saved_at=? WHERE id=?",
                         vals + (iid,))
        else:
            cur = conn.execute("INSERT INTO issuers (name, state, sector, report_json, bbg_json, saved_at, issuer_key) "
                               "VALUES (?,?,?,?,?,?,?)", vals + (key,))
            iid = cur.lastrowid
        link_cusip(conn, iid, cusip)
        return library_meta(conn, iid)


# ── Request models ────────────────────────────────────────────────────────────

class CreditIntelRequest(BaseModel):
    cusip: str
    pdf_text: Optional[str] = None
    model: Optional[str] = None


class LookupRequest(BaseModel):
    cusip: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "CreditRadar Credit Intel API",
        "web_enrichment": bool(BRAVE_API_KEY),
        "bloomberg": "preferred (OpenFIGI, then EMMA fallback active)",
        "version": BACKEND_VERSION,
        "model": DEFAULT_MODEL,
        "web_search_last": BRAVE_STATUS,
    }


@app.get("/api/diag/search")
async def diag_search():
    """Run one live web search and report whether the search service is answering."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        res = await brave_search(client, "municipal bond rating news", count=3, freshness="pw")
    return {"working": bool(res), "results": len(res), "status": BRAVE_STATUS,
            "sample": [r["title"] for r in res][:3]}


@app.post("/api/credit-intel")
async def credit_intel(req: CreditIntelRequest):
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured on server")

    cusip = req.cusip.strip().upper()
    model = req.model or DEFAULT_MODEL

    # ── Corporate bond? (OpenFIGI market sector) -> data-first corporate report ──
    figi = await get_issuer_from_openfigi(cusip)
    if (figi or {}).get("market_sector") == "Corp":
        try:
            return await corp_report(cusip, figi, model)
        except (RuntimeError, ValueError) as e:
            raise HTTPException(status_code=500, detail=f"Corporate report failed: {e}")

    # ── Steps 1-2: Bloomberg -> OpenFIGI -> EMMA ──
    identity = await resolve_identity(cusip)
    data_source       = identity["data_source"]
    issuer_name       = identity["issuer_name"]
    bloomberg_section = identity["section"]

    # ── Step 3: Web enrichment — use more ratings search if no Bloomberg ──
    include_ratings_search = (data_source != "bloomberg")
    web_data = await gather_web_data(cusip, identity.get("search_name") or issuer_name,
                                     include_ratings_search=include_ratings_search)

    pdf_section = ""
    if req.pdf_text:
        pdf_section = f"\n\n## Uploaded Research / Document\n{req.pdf_text[:12000]}\n"

    # ── Step 4: Build prompt ──
    if data_source == "bloomberg":
        data_instructions = """Generate a complete credit intelligence card using the Bloomberg data above as the authoritative source for issuer identity and ratings.
1. Use ONLY the Bloomberg issuer name — do not alter or guess it
2. Use EXACTLY the Bloomberg ratings and outlooks — do not override with training data
3. Revenue sources and security pledge — infer from security type and sector
4. Key financial metrics vs sector benchmarks (use Bloomberg DSCR/DCOH if provided)
5. Recent developments — prioritize live web data for anything 2024 or later
6. Investability is ISSUER-LEVEL: for each horizon (1, 5, 10, 15, 20 years), answer "is this issuer's credit safe to own out to that horizon?" based on its credit trajectory (finances, pensions, economy, structural balance, event risk). The same answer must apply to ANY CUSIP from this issuer — ignore this bond's own maturity, call date, coupon and price entirely
7. In data_note, confirm Bloomberg was primary source"""
    elif data_source == "openfigi":
        data_instructions = """Generate a complete credit intelligence card. The issuer above is verified by Bloomberg's OpenFIGI service — that is the entity to analyze. Expand Bloomberg's short name to the full official issuer name (e.g. 'NEW YORK CITY-D' -> 'City of New York'), but do not substitute a different entity. The Bloomberg Terminal was unavailable, so ratings must be sourced from the live web data provided below.
1. Analyze ONLY the OpenFIGI-identified issuer — do not guess a different one
2. For ratings: take them from the live web data. Use the MOST RECENT dated rating or rating action found for each agency (an outlook change or affirmation also confirms the current rating). Older sources are acceptable if nothing newer exists — put the source date in last_action (e.g. "Affirmed A1, outlook revised to positive — Mar 2026")
3. Mark an agency NR only if no web source mentions that agency's rating at all, with a footnote that web search was inconclusive
4. Revenue sources and security pledge — infer from security type and sector
5. Recent developments — use live web data
6. Investability is ISSUER-LEVEL: for each horizon (1, 5, 10, 15, 20 years), answer "is this issuer's credit safe to own out to that horizon?" based on its credit trajectory (finances, pensions, economy, structural balance, event risk). The same answer must apply to ANY CUSIP from this issuer — ignore this bond's own maturity, call date, coupon and price entirely
7. In data_note, note that the issuer was verified via Bloomberg OpenFIGI and ratings sourced from web search"""
    elif data_source == "emma":
        data_instructions = """Generate a complete credit intelligence card. The issuer name above is verified from EMMA — use it exactly. Bloomberg was unavailable so ratings must be sourced from the live web data provided below.
1. Use ONLY the EMMA-verified issuer name — do not alter or guess it
2. For ratings: take them from the live web data. Use the MOST RECENT dated rating or rating action found for each agency (an outlook change or affirmation also confirms the current rating). Older sources are acceptable if nothing newer exists — put the source date in last_action (e.g. "Affirmed A1, outlook revised to positive — Mar 2026")
3. Mark an agency NR only if no web source mentions that agency's rating at all, with a footnote that web search was inconclusive
4. Revenue sources and security pledge — infer from security type and sector
5. Recent developments — use live web data
6. Investability is ISSUER-LEVEL: for each horizon (1, 5, 10, 15, 20 years), answer "is this issuer's credit safe to own out to that horizon?" based on its credit trajectory (finances, pensions, economy, structural balance, event risk). The same answer must apply to ANY CUSIP from this issuer — ignore this bond's own maturity, call date, coupon and price entirely
7. In data_note, note that issuer was verified via EMMA and ratings sourced from web search"""
    else:
        data_instructions = """WARNING: No verified issuer data was available from Bloomberg or EMMA. Do NOT guess the issuer from the CUSIP digits.
1. Set issuer name to the CUSIP only — do not fabricate a name
2. Mark all ratings NR
3. Note in data_note that no verified source was available
4. Still provide whatever sector analysis and investability framework you can based on any web data found"""

    ov = load_rating_overrides(cusip, issuer_key(identity.get("official_name") or identity.get("issuer_name") or "")) \
        if data_source != "none" else {}
    user_message = f"""Analyze CUSIP: {cusip}

{bloomberg_section}
{overrides_text(ov)}
{web_data}{pdf_section}

{data_instructions}"""

    async with httpx.AsyncClient(timeout=180.0) as client:
        response = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 16000,   # room for the model's thinking + the full JSON card
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_message}],
            },
        )

    if response.status_code != 200:
        err = response.json().get("error", {})
        raise HTTPException(status_code=response.status_code, detail=err.get("message", "Anthropic API error"))

    data = response.json()
    # Newer models may return a "thinking" block before the answer — read only the text blocks
    raw  = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()

    match = re.search(r'\{[\s\S]*\}', raw)
    if not match:
        raise HTTPException(status_code=500, detail="Could not parse model response as JSON")

    try:
        intel = json.loads(match.group())
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"JSON parse error: {e}")

    intel["overall_recommendation"] = normalize_rec(intel.get("overall_recommendation")) or intel.get("overall_recommendation")
    apply_rating_overrides(intel, ov)
    if not web_data.strip():
        intel["web_warning"] = ("Live web search returned no results for this report, so ratings, metrics and news may be "
                                "out of date (from the AI's background knowledge). Re-run once web search is working.")

    # ── Save to the issuer library (replaces any older report for this issuer) ──
    if data_source != "none":
        try:
            intel["library"] = save_report(cusip, identity, intel)
        except Exception:
            pass

    return intel


@app.post("/api/lookup")
async def lookup(req: LookupRequest):
    """Before running a new report: is this CUSIP's issuer already in the library?"""
    cusip = req.cusip.strip().upper()
    with db() as conn:
        iid = find_issuer(conn, cusip)
    if not iid:
        figi = await get_issuer_from_openfigi(cusip)
        if (figi or {}).get("market_sector") == "Corp":
            with db() as conn:
                iid = find_issuer(conn, cusip, issuer_key(corp_key(figi)))
            if not iid:
                return {"found": False}
    if not iid:
        identity = await resolve_identity(cusip)
        if identity["data_source"] != "none":
            with db() as conn:
                iid = find_issuer(conn, cusip, issuer_key(identity.get("official_name") or identity["issuer_name"]))
    if not iid:
        return {"found": False}
    with db() as conn:
        link_cusip(conn, iid, cusip)
        meta = library_meta(conn, iid)
    return {"found": True, **meta}


# ── Portfolio scan ────────────────────────────────────────────────────────────
# Upload CUSIP + par -> identify every holding -> quick credit scan per issuer
# (saved library report reused when available) -> par-weighted stats -> AI view
# of how conservative the portfolio is and its top risks. Runs as a background
# job; the page polls for progress. Nothing is saved.

_JOBS: dict = {}
SCAN_CONCURRENCY = 5

_MDY = ["AAA", "AA1", "AA2", "AA3", "A1", "A2", "A3", "BAA1", "BAA2", "BAA3", "BA1", "BA2", "BA3",
        "B1", "B2", "B3", "CAA1", "CAA2", "CAA3", "CA", "C"]
_SPF = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
        "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]


def cusip_valid(c: str) -> bool:
    c = (c or "").upper()
    if not re.fullmatch(r"[0-9A-Z*@#]{8}[0-9]", c):
        return False
    total = 0
    for i, ch in enumerate(c[:8]):
        v = int(ch) if ch.isdigit() else (ord(ch) - 55 if ch.isalpha() else {"*": 36, "@": 37, "#": 38}[ch])
        if i % 2:
            v *= 2
        total += v // 10 + v % 10
    return (10 - total % 10) % 10 == int(c[8])


def rating_notch(r) -> Optional[int]:
    """'Aa2' / 'AA-' / 'A1 (sf)' -> 1 (AAA) ... 22 (D). None for NR/WR/unknown."""
    t = re.sub(r"\(.*?\)|\*.*$|/.*$", "", str(r or "")).strip().upper().replace(" ", "")
    if not t or t in ("NR", "WR", "N/A", "NA"):
        return None
    if t in _MDY and not t.endswith(("+", "-")) and (t != "AAA" or str(r).strip().startswith("Aaa")):
        return _MDY.index(t) + 1
    if t in _SPF:
        return _SPF.index(t) + 1
    return _MDY.index(t) + 1 if t in _MDY else None


def rating_bucket(notch: Optional[int]) -> str:
    if notch is None:
        return "NR"
    return "AAA" if notch == 1 else "AA" if notch <= 4 else "A" if notch <= 7 else "BBB" if notch <= 10 else "Below IG"


async def claude_json(system: str, prompt: str, max_tokens: int = 6000, model: Optional[str] = None) -> dict:
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": model or DEFAULT_MODEL, "max_tokens": max_tokens, "system": system,
                  "messages": [{"role": "user", "content": prompt}]},
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Claude API error {resp.status_code}")
    text = "".join(b.get("text", "") for b in resp.json().get("content", []) if b.get("type") == "text")
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise RuntimeError("Could not read model response")
    return json.loads(m.group())


SCAN_SYSTEM = """You are a conservative municipal credit analyst at The Tribeca Group (Morgan Stanley) screening an outside portfolio for CREDIT RISK. Be skeptical and specific. Issuer-level credit only — ignore coupon, maturity, price and duration.
Ratings: take them ONLY from the evidence provided (saved report, web results, report text); use the most recent dated rating per agency — an outlook change or affirmation that names the rating also confirms it; older sources are acceptable if nothing newer exists. Use "NR" only if no evidence mentions that agency's rating for THIS obligor (not a related entity). Never invent ratings.
Return ONLY JSON:
{
  "issuer": "Full official name of the obligor/system",
  "sector": "GO | Water & Sewer | Electric | School District | Transportation | Airport | Toll Road | Healthcare | Higher Ed | Housing | Special Tax | Land-Secured | Appropriation/Lease | Other",
  "state": "Two-letter code",
  "ratings": {"moodys": {"rating": "", "outlook": ""}, "sp": {"rating": "", "outlook": ""}, "fitch": {"rating": "", "outlook": ""}},
  "risk_score": 1,
  "downgrade_risk": 1,
  "spread_beta": "low | medium | high",
  "key_risk": "The single biggest credit concern, <= 12 words",
  "risk_bullets": ["1-3 bullets, each <= 22 words, on WHY this credit is risky or what its credit challenges are — specific facts and figures (e.g. 'Enrollment down 18% since 2019; operating deficits in 4 of last 5 years'). For a genuinely low-risk credit, give 1 bullet on its main watch item. Bullets are about the CREDIT itself (finances, economy, structure, sector, trends, rating direction) — never about data gaps or sourcing; put those in flags (e.g. 'ratings unverified'). Keep each bullet to one short sentence."],
  "flags": ["short tags, e.g. negative outlook, below A, unrated, conduit, project finance, land-secured, appropriation risk, small private college, standalone hospital, pension stress, structural deficit, declining population, concentration in one employer/taxpayer, litigation, recent downgrade"]
}
risk_score: 1 = very low credit risk (e.g. AAA/AA essential-service, stable), 3 = moderate, 5 = high (spec-grade, distressed or highly speculative structure).
downgrade_risk: 1-5 likelihood of a downgrade in the next 12-24 months (negative outlooks/watches, deteriorating trends => higher).
spread_beta: how much this credit's spread would likely widen in a muni sell-off — high for lower-rated, negative-outlook, deteriorating or high-beta sectors (hospitals, higher ed, special tax, project finance), low for high-grade essential-service and strong GOs."""

PORTFOLIO_SYSTEM = """You are a conservative municipal credit portfolio manager at The Tribeca Group (Morgan Stanley) reviewing an OUTSIDE portfolio a prospect holds. Your job is to surface and emphasize its CREDIT RISKS clearly and specifically. Strengths are secondary. Issuer-level credit only — not duration or interest-rate risk.
Return ONLY JSON:
{
  "conservativeness": {"rank": 3, "label": "Very aggressive | Aggressive | Moderate | Conservative | Very conservative", "rationale": "2 sentences on why"},
  "summary": "2-3 sentence headline view of the portfolio's credit risk for a PM",
  "advisor_summary": "A short plain-English paragraph (4-6 sentences, <= 110 words) a financial advisor can read in 30 seconds and relay to a client: overall how risky the portfolio's credit is, the 2-3 biggest concerns naming the specific issuers and % of the portfolio involved, and what to watch or consider. No jargon or acronyms (say 'lower-rated' not 'BBB', 'risk of a downgrade' not 'negative outlook', 'concentrated in one state' not 'geographic concentration'). Calm, factual tone; no buy/sell instructions",
  "top_risks": [
    {"title": "2-4 word PORTFOLIO-LEVEL risk name (e.g. Sector concentration, State concentration, Lower-quality exposure, Downgrade exposure, Spread risk, Structural risk)",
     "severity": 4,
     "detail": "<= 25 words: what it is in this portfolio, with % of par where useful",
     "issuers": ["the issuers driving it"]}
  ],
  "strengths": ["<= 12 words each, at most 3"]
}
conservativeness.rank: 5 = very conservative (high-grade, diversified, stable), 1 = very aggressive. Severity: 1 = minor ... 5 = serious. Give exactly 3 top_risks, most severe first. They must be PORTFOLIO-LEVEL themes — sector or state concentration, credit-quality mix, share on negative outlook, structural or sector headwinds across holdings — not a single issuer's story (individual issuers are covered separately); name the issuers that drive each theme. Consider downgrade risk, spread risk (lower-rated, negative-outlook, deteriorating or high-beta credits will be more volatile), credit quality mix, unrated paper, issuer/sector/state concentration, sector headwinds and structural risks. Use the computed statistics — do not recompute them differently."""


def _report_context(report: dict) -> str:
    keep = {k: report.get(k) for k in ("issuer", "ratings", "risks", "strengths", "key_metrics", "recent_developments",
                                       "investability", "overall_recommendation", "analyst_note", "security_pledge")}
    return "## Saved CreditRadar report for this issuer\n" + json.dumps(keep)[:9000]


async def scan_issuer(group: dict) -> dict:
    name = group["official_name"] or group["issuer_name"]
    context = ""
    with db() as conn:
        iid = None
        for c in group["cusips"]:
            iid = find_issuer(conn, c)
            if iid:
                break
        iid = iid or find_issuer(conn, "", issuer_key(name))
        row = conn.execute("SELECT report_json FROM issuers WHERE id = ?", (iid,)).fetchone() if iid else None
    if row:
        group["library_id"] = iid
        context = _report_context(json.loads(row["report_json"]))
    else:
        search = group["search_name"] or name
        if search.isupper():
            search = plain_issuer_name(search)
        year = datetime.now().year
        # One search per agency (one agency's pages can't crowd out the others) + recent negative news
        async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0)) as client:
            rm, rs, rf, rn = await asyncio.gather(
                brave_search(client, f"{search} Moody's rating outlook", count=4),
                brave_search(client, f"{search} S&P Global Ratings rating outlook", count=4),
                brave_search(client, f"{search} Fitch Ratings rating outlook", count=4),
                brave_search(client, f"{search} downgrade negative outlook deficit lawsuit {year}", count=5, freshness="py"),
            )
        # Read the best rating-agency page in full — snippets often leave out the letter grade
        try:
            reports = await asyncio.wait_for(fetch_report_texts(pick_report_urls(rf, rs, rm, limit=2)), timeout=10.0)
        except asyncio.TimeoutError:
            reports = ""
        context = "\n\n".join(x for x in [format_search_results(rm, "Web (any date): Moody's rating references"),
                                         format_search_results(rs, "Web (any date): S&P rating references"),
                                         format_search_results(rf, "Web (any date): Fitch rating references"),
                                         format_search_results(rn, "Web (past 12 months): negative developments"),
                                         reports] if x)
    prompt = (f"Today is {datetime.now().strftime('%B %d, %Y')}.\n\n{group['section']}\n\n"
              f"CUSIPs held from this issuer: {', '.join(group['cusips'])}\n\n{context or '(no evidence found)'}")
    try:
        out = await claude_json(SCAN_SYSTEM, prompt, max_tokens=6000)
    except Exception as e:
        out = {"issuer": name, "risk_score": None, "key_risk": f"Scan failed ({e}) — review manually", "flags": ["scan failed"]}
    return out


def _clamp(v, lo=1, hi=5):
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except Exception:
        return None


def portfolio_stats(rows: list, total_par: float) -> dict:
    def share(pred):
        return round(100 * sum(r["par"] for r in rows if pred(r)) / total_par, 1) if total_par else 0.0

    def by(field):
        acc = {}
        for r in rows:
            acc[r.get(field) or "Unknown"] = acc.get(r.get(field) or "Unknown", 0) + r["par"]
        return [{"name": k, "pct": round(100 * v / total_par, 1)} for k, v in sorted(acc.items(), key=lambda x: -x[1])]

    neg = lambda r: any(re.search(r"neg|watch|review", str((r["ratings"].get(a) or {}).get("outlook", "")), re.I)
                        for a in ("moodys", "sp", "fitch"))
    scored = [r for r in rows if r.get("risk_score")]
    wavg = (sum(r["risk_score"] * r["par"] for r in scored) / sum(r["par"] for r in scored)) if scored else None
    return {
        "total_par": total_par,
        "holdings": sum(len(r["cusips"]) for r in rows),
        "issuers": len(rows),
        "top_issuers": [{"name": r["issuer"], "pct": r["pct"]} for r in sorted(rows, key=lambda r: -r["par"])[:5]],
        "by_sector": by("sector"),
        "by_state": by("state"),
        "by_rating": by("bucket"),
        "pct_below_A": share(lambda r: r["notch"] is not None and r["notch"] >= 8),
        "pct_below_IG": share(lambda r: r["notch"] is not None and r["notch"] >= 11),
        "pct_unrated": share(lambda r: r["notch"] is None),
        "pct_negative_outlook": share(neg),
        "pct_high_risk": share(lambda r: (r.get("risk_score") or 0) >= 4),
        "pct_high_downgrade_risk": share(lambda r: (r.get("downgrade_risk") or 0) >= 4),
        "pct_high_spread_beta": share(lambda r: r.get("spread_beta") == "high"),
        "weighted_risk_score": round(wavg, 2) if wavg else None,
    }


async def run_portfolio(job: dict, holdings: list):
    try:
        cusips = [h["cusip"] for h in holdings]
        job.update(status="running", stage="Identifying holdings", done=0, total=len(cusips))
        await openfigi_batch(cusips)

        sem = asyncio.Semaphore(4)
        identities = {}

        async def ident(c):
            async with sem:
                identities[c] = await resolve_identity(c)
                job["done"] += 1
        await asyncio.gather(*[ident(c) for c in cusips])

        # Group holdings by issuer/obligor
        groups = {}
        par_by_cusip = {h["cusip"]: h["par"] for h in holdings}
        for c in cusips:
            idt = identities[c]
            if idt["data_source"] == "none":
                key = f"UNKNOWN-{c}"
            else:
                key = issuer_key(idt.get("official_name") or idt["issuer_name"])
            g = groups.setdefault(key, {"cusips": [], "par": 0.0, "issuer_name": idt["issuer_name"],
                                        "official_name": idt.get("official_name", ""), "search_name": idt.get("search_name", ""),
                                        "section": idt["section"], "unknown": idt["data_source"] == "none"})
            g["cusips"].append(c)
            g["par"] += par_by_cusip[c]

        known = [g for g in groups.values() if not g["unknown"]]
        job.update(stage="Scanning issuer credits", done=0, total=len(known))
        sem2 = asyncio.Semaphore(SCAN_CONCURRENCY)

        async def scan(g):
            async with sem2:
                g["scan"] = await scan_issuer(g)
                job["done"] += 1
        await asyncio.gather(*[scan(g) for g in known])

        total_par = sum(g["par"] for g in groups.values()) or 1.0
        rows = []
        for g in groups.values():
            sc = g.get("scan") or {}
            ratings = sc.get("ratings") or {}
            notches = [n for n in (rating_notch((ratings.get(a) or {}).get("rating")) for a in ("moodys", "sp", "fitch")) if n]
            lowest = max(notches) if notches else None
            rows.append({
                "issuer": sc.get("issuer") or g["official_name"] or g["issuer_name"] or f"Unidentified — {g['cusips'][0]}",
                "cusips": g["cusips"], "par": g["par"], "pct": round(100 * g["par"] / total_par, 1),
                "sector": sc.get("sector") or ("Unknown" if g["unknown"] else ""), "state": sc.get("state") or "",
                "ratings": {a: (ratings.get(a) or {}) for a in ("moodys", "sp", "fitch")},
                "notch": lowest, "bucket": rating_bucket(lowest) if not g["unknown"] else "Unidentified",
                "risk_score": _clamp(sc.get("risk_score")), "downgrade_risk": _clamp(sc.get("downgrade_risk")),
                "spread_beta": sc.get("spread_beta") if sc.get("spread_beta") in ("low", "medium", "high") else None,
                "key_risk": sc.get("key_risk") or ("Issuer could not be identified — verify CUSIP" if g["unknown"] else ""),
                "risk_bullets": [str(b) for b in (sc.get("risk_bullets") or [])][:3]
                                or (["Issuer could not be identified from this CUSIP — verify it and review manually"] if g["unknown"] else []),
                "flags": sc.get("flags") or (["unidentified"] if g["unknown"] else []),
                "library_id": g.get("library_id"), "unknown": g["unknown"],
            })
        rows.sort(key=lambda r: (-(r["risk_score"] or 0), -r["par"]))
        stats = portfolio_stats([r for r in rows], total_par)

        job.update(stage="Building portfolio risk view", done=0, total=1)
        table = "\n".join(
            f"- {r['issuer']} | {r['pct']}% of par | {r['sector']} | {r['state']} | "
            f"Mdy {r['ratings']['moodys'].get('rating', 'NR')} {r['ratings']['moodys'].get('outlook', '')} / "
            f"S&P {r['ratings']['sp'].get('rating', 'NR')} {r['ratings']['sp'].get('outlook', '')} / "
            f"Fitch {r['ratings']['fitch'].get('rating', 'NR')} {r['ratings']['fitch'].get('outlook', '')} | "
            f"risk {r['risk_score']} | downgrade {r['downgrade_risk']} | spread beta {r['spread_beta']} | "
            f"{r['key_risk']} | flags: {', '.join(r['flags'])}" for r in rows)
        prompt = (f"Portfolio statistics (par-weighted):\n{json.dumps({k: v for k, v in stats.items() if k != 'total_par'})}\n\n"
                  f"Holdings by issuer (riskiest first):\n{table}")
        try:
            view = await claude_json(PORTFOLIO_SYSTEM, prompt, max_tokens=8000)
        except Exception as e:
            view = {"summary": f"Portfolio view could not be generated ({e}). Holding-level scan below is complete.",
                    "top_risks": [], "strengths": [], "conservativeness": {}}
        cons = view.get("conservativeness") or {}
        cons["rank"] = _clamp(cons.get("rank"))
        view["conservativeness"] = cons
        for r_ in view.get("top_risks") or []:
            r_["severity"] = _clamp(r_.get("severity"))
        job["done"] = 1
        job.update(status="done", stage="Done", result={"view": view, "stats": stats, "rows": rows,
                                                         "invalid": job.get("invalid", []),
                                                         "seconds": round(time.time() - job["started"])})
    except Exception as e:
        job.update(status="error", error=str(e))


class PortfolioRequest(BaseModel):
    holdings: list


@app.post("/api/portfolio/start")
async def portfolio_start(req: PortfolioRequest):
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured on server")
    agg, invalid = {}, []
    for h in req.holdings[:300]:
        c = str((h or {}).get("cusip", "")).strip().upper()
        try:
            par = float(re.sub(r"[^0-9.\-]", "", str((h or {}).get("par", "0"))) or 0)
        except ValueError:
            par = 0
        if not cusip_valid(c) or par <= 0:
            invalid.append({"cusip": c, "par": (h or {}).get("par"), "reason": "invalid CUSIP" if not cusip_valid(c) else "no quantity"})
            continue
        agg[c] = agg.get(c, 0) + par
    if not agg:
        raise HTTPException(status_code=400, detail="No valid CUSIP / quantity rows found")
    if len(agg) > 150:
        raise HTTPException(status_code=400, detail="Please scan at most 150 CUSIPs at a time")
    # forget jobs older than 2 hours
    for jid in [j for j, v in _JOBS.items() if time.time() - v["started"] > 7200]:
        _JOBS.pop(jid, None)
    jid = f"{int(time.time() * 1000):x}"
    job = {"id": jid, "status": "queued", "stage": "Queued", "done": 0, "total": len(agg),
           "started": time.time(), "invalid": invalid}
    _JOBS[jid] = job
    asyncio.create_task(run_portfolio(job, [{"cusip": c, "par": p} for c, p in agg.items()]))
    return {"job_id": jid, "valid": len(agg), "invalid": invalid}


@app.get("/api/portfolio/{job_id}")
def portfolio_status(job_id: str):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scan not found (it may have expired — please rerun)")
    return {k: v for k, v in job.items() if k != "started"} | {"elapsed": round(time.time() - job["started"])}


# ── Recent muni rating actions (banner) ───────────────────────────────────────
# Built from news search: highlights, not a complete feed. Cached for 4 hours.

_ACTIONS_CACHE = {"at": 0.0, "items": []}
_ACTIONS_LOCK  = asyncio.Lock()
ACTIONS_TTL    = 6 * 3600   # refreshed on demand when stale (served instantly from the saved list meanwhile)
ACTIONS_FILE   = os.path.join(os.path.dirname(DB_PATH), "rating_actions.json")   # last good list, survives restarts

try:
    with open(ACTIONS_FILE) as _f:
        _saved = json.load(_f)
    if isinstance(_saved.get("items"), list):
        _ACTIONS_CACHE.update(at=float(_saved.get("at") or 0), items=_saved["items"])
except Exception:
    pass
ACTIONS_DAYS   = 14

ACTION_QUERIES = [
    "Moody's upgrades municipal bonds",
    "Moody's downgrades municipal bonds",
    "S&P Global Ratings upgrades municipal bonds",
    "S&P Global Ratings downgrades municipal bonds",
    "Fitch upgrades municipal revenue bonds",
    "Fitch downgrades municipal bonds",
    "rating outlook revised positive negative municipal bonds",
    "KBRA assigns rating municipal bonds",
]


async def build_rating_actions() -> list:
    today = datetime.now()
    start = (today - timedelta(days=ACTIONS_DAYS)).strftime("%Y-%m-%d")
    window = f"{start}to{today.strftime('%Y-%m-%d')}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0)) as client:
        batches = await asyncio.gather(*[brave_search(client, q, count=10, freshness=window) for q in ACTION_QUERIES],
                                       return_exceptions=True)
    seen, lines = set(), []
    for batch in batches:
        if isinstance(batch, Exception):
            continue
        for r in batch:
            if r["url"] in seen:
                continue
            seen.add(r["url"])
            text = " ".join([r["snippet"]] + list(r.get("extra") or []))[:350]
            lines.append(f"- [{(r.get('date') or '')[:10]}] {r['title']} | {text} | URL: {r['url']}")
    if not lines or not ANTHROPIC_API_KEY:
        return []

    prompt = (f"Today is {today.strftime('%B %d, %Y')}. From these search results, list US MUNICIPAL credit rating actions "
              f"from the last {ACTIONS_DAYS} days (state/local governments, school districts, public authorities, utilities, "
              "airports, toll roads, and nonprofit hospitals/universities/housing that issue municipal bonds). Exclude corporates, "
              "sovereigns, banks and structured finance. Only include an action actually described in a result; never invent. "
              "One entry per action (merge duplicates). Return ONLY JSON: {\"actions\": [{\"headline\": \"<= 90 chars, e.g. "
              "Moody's upgrades Chicago O'Hare airport revenue bonds to A1\", \"agency\": \"Moody's|S&P|Fitch|KBRA\", "
              "\"direction\": \"up|down|neutral\", \"date\": \"YYYY-MM-DD\", \"url\": \"source URL from the result\"}]}. "
              "direction: up = upgrade or outlook/watch to positive; down = downgrade or outlook/watch to negative; neutral = "
              "affirmation or new rating. Newest first, at most 25.\n\n" + "\n".join(lines[:80]))
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={"model": NAME_MODEL, "max_tokens": 6000, "messages": [{"role": "user", "content": prompt}]},
            )
        if resp.status_code != 200:
            return []
        text = "".join(b.get("text", "") for b in resp.json().get("content", []) if b.get("type") == "text")
        m = re.search(r"\{[\s\S]*\}", text)
        actions = (json.loads(m.group()) if m else {}).get("actions", [])
    except Exception:
        return []

    cutoff = (today - timedelta(days=ACTIONS_DAYS + 1)).strftime("%Y-%m-%d")
    good = []
    for a in actions:
        if not isinstance(a, dict) or not a.get("headline") or not str(a.get("url", "")).startswith("http"):
            continue
        if a.get("date") and str(a["date"]) < cutoff:
            continue
        a["direction"] = a.get("direction") if a.get("direction") in ("up", "down", "neutral") else "neutral"
        good.append({k: str(a.get(k, "")) for k in ("headline", "agency", "direction", "date", "url")})
    good.sort(key=lambda a: a["date"], reverse=True)
    return good[:25]


async def refresh_rating_actions():
    """Rebuild the banner list; keep the last good list if the rebuild comes back empty."""
    if _ACTIONS_LOCK.locked():
        return
    async with _ACTIONS_LOCK:
        try:
            items = await build_rating_actions()
        except Exception:
            items = []
        if items or not _ACTIONS_CACHE["items"]:
            _ACTIONS_CACHE.update(at=time.time(), items=items)
        else:
            _ACTIONS_CACHE["at"] = time.time()
        try:
            with open(ACTIONS_FILE, "w") as f:
                json.dump(_ACTIONS_CACHE, f)
        except Exception:
            pass


def _actions_stale() -> bool:
    ttl = ACTIONS_TTL if _ACTIONS_CACHE["items"] else 30 * 60   # retry sooner if the last attempt came back empty
    return time.time() - _ACTIONS_CACHE["at"] > ttl


@app.get("/api/rating-actions")
async def rating_actions(refresh: bool = False):
    if refresh:
        await refresh_rating_actions()
    elif not _ACTIONS_CACHE["items"] and _ACTIONS_LOCK.locked():
        async with _ACTIONS_LOCK:   # first build already running (e.g. just after startup): wait for it
            pass
    elif _actions_stale() and not _ACTIONS_LOCK.locked():
        if _ACTIONS_CACHE["items"]:
            asyncio.create_task(refresh_rating_actions())   # serve the current list now, refresh behind it
        else:
            await refresh_rating_actions()                  # nothing to show yet: build it once
    return {"as_of": datetime.fromtimestamp(_ACTIONS_CACHE["at"], timezone.utc).isoformat(timespec="seconds")
                     if _ACTIONS_CACHE["at"] else None,
            "days": ACTIONS_DAYS, "items": _ACTIONS_CACHE["items"]}


@app.get("/api/issuers")
def list_issuers():
    with db() as conn:
        rows = conn.execute("""
            SELECT i.id, i.name, i.state, i.sector, i.saved_at, i.report_json,
                   (SELECT GROUP_CONCAT(cusip, ',') FROM issuer_cusips c WHERE c.issuer_id = i.id) AS cusips
            FROM issuers i ORDER BY i.saved_at DESC, i.id DESC
        """).fetchall()
    out = []
    for r in rows:
        rep = json.loads(r["report_json"] or "{}")
        out.append({
            "id": r["id"], "name": r["name"], "state": r["state"], "sector": r["sector"],
            "saved_at": r["saved_at"],
            "cusips": r["cusips"].split(",") if r["cusips"] else [],
            "recommendation": normalize_rec(rep.get("overall_recommendation")),
        })
    return out


@app.get("/api/issuers/{issuer_id}")
def get_issuer(issuer_id: int):
    with db() as conn:
        r = conn.execute("SELECT report_json FROM issuers WHERE id = ?", (issuer_id,)).fetchone()
        if not r:
            raise HTTPException(status_code=404, detail="Not found")
        intel = json.loads(r["report_json"])
        intel["library"] = library_meta(conn, issuer_id)
    cusips = intel["library"]["cusips"]
    return {"cusip": cusips[0] if cusips else "", "intel": intel}


# ── Verified ratings entered by a user (e.g. from Bloomberg) — authoritative, survive "Pull new" ──
_AGENCIES = ("moodys", "sp", "fitch")
_AG_NAME = {"moodys": "Moody's", "sp": "S&P", "fitch": "Fitch"}


def load_rating_overrides(cusip: str, key: str) -> dict:
    try:
        with db() as conn:
            iid = find_issuer(conn, cusip, key)
            row = conn.execute("SELECT report_json FROM issuers WHERE id = ?", (iid,)).fetchone() if iid else None
        return (json.loads(row["report_json"]).get("rating_overrides") or {}) if row else {}
    except Exception:
        return {}


def overrides_text(ov: dict) -> str:
    if not ov:
        return ""
    lines = ["## VERIFIED RATINGS (entered by an analyst from Bloomberg — authoritative: use exactly, do not footnote as uncertain)"]
    for ag in _AGENCIES:
        o = ov.get(ag) or {}
        bits = [f"{lbl} {o[k]}" for k, lbl in (("issue_rating", "this bond"), ("rating", "issuer"), ("outlook", "outlook")) if o.get(k)]
        if bits:
            lines.append(f"- {_AG_NAME[ag]}: " + ", ".join(bits) + f" (verified {o.get('at', '')})")
    return "\n".join(lines) if len(lines) > 1 else ""


def apply_rating_overrides(intel: dict, ov: dict) -> dict:
    if not ov:
        return intel
    rt = intel.setdefault("ratings", {})
    for ag in _AGENCIES:
        o = ov.get(ag) or {}
        if not any(o.get(k) for k in ("rating", "issue_rating", "outlook")):
            continue
        r = rt.setdefault(ag, {})
        for k in ("rating", "issue_rating", "outlook"):
            if o.get(k):
                r[k] = o[k]
        r.pop("carried", None)
        r["verified"] = o.get("at", "")
    intel["rating_overrides"] = ov
    return intel


class RatingsUpdate(BaseModel):
    moodys: Optional[dict] = None
    sp: Optional[dict] = None
    fitch: Optional[dict] = None


@app.put("/api/issuers/{issuer_id}/ratings")
def update_ratings(issuer_id: int, body: RatingsUpdate):
    today = datetime.now().strftime("%Y-%m-%d")
    with db() as conn:
        r = conn.execute("SELECT report_json FROM issuers WHERE id = ?", (issuer_id,)).fetchone()
        if not r:
            raise HTTPException(status_code=404, detail="Not found")
        intel = json.loads(r["report_json"])
        ov = intel.get("rating_overrides") or {}
        for ag in _AGENCIES:
            vals = getattr(body, ag)
            if vals is None:
                continue
            clean = {k: str(vals.get(k) or "").strip()[:20] for k in ("rating", "issue_rating", "outlook")}
            if any(clean.values()):
                ov[ag] = {**clean, "at": today}
            else:
                ov.pop(ag, None)            # cleared -> back to web-sourced ratings
                (intel.get("ratings") or {}).get(ag, {}).pop("verified", None)
        apply_rating_overrides(intel, ov)
        intel["rating_overrides"] = ov
        conn.execute("UPDATE issuers SET report_json=? WHERE id=?", (json.dumps(intel), issuer_id))
    return get_issuer(issuer_id)


@app.delete("/api/issuers/{issuer_id}")
def delete_issuer(issuer_id: int):
    with db() as conn:
        cur = conn.execute("DELETE FROM issuers WHERE id = ?", (issuer_id,))
        conn.execute("DELETE FROM issuer_cusips WHERE issuer_id = ?", (issuer_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Not found")
    return {"deleted": issuer_id}


# ══════════════════════════════════════════════════════════════════════════════
# CORPORATE BONDS — data-first issuer report (SEC financials, peer comps,
# ratings, filings, news). Detected from OpenFIGI's market sector ("Corp").
# All figures in the tables are computed here from SEC XBRL filings; Claude only
# writes the commentary around them.
# ══════════════════════════════════════════════════════════════════════════════

# SEC asks automated tools to identify themselves with a name + contact email.
SEC_UA = os.environ.get("SEC_USER_AGENT", "CreditRadar credit research tool")
SEC_HEADERS = {"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"}
SEC_TICKERS_FILE = os.path.join(os.path.dirname(DB_PATH), "sec_tickers.json")
_SEC_TICKERS: dict = {"at": 0.0, "by_ticker": {}, "rows": []}
_SEC_FACTS: dict = {}      # cik -> (time, parsed financials)
_SEC_SEM = asyncio.Semaphore(6)   # SEC allows 10 requests/second

CORP_CONCEPTS = {
    # flows (income statement / cash flow)
    "revenue":    ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                   "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet",
                   "RevenuesNetOfInterestExpense"],
    "op_income":  ["OperatingIncomeLoss"],
    "pretax":     ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                   "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
                   "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"],
    "impairment": ["GoodwillImpairmentLoss", "AssetImpairmentCharges", "ImpairmentOfLongLivedAssetsHeldForUse",
                   "GoodwillAndIntangibleAssetImpairment"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "da":         ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
                   "DepreciationAndAmortization", "Depreciation"],
    "interest":   ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
                   "InterestAndDebtExpense", "InterestPaidNet"],
    "cfo":        ["NetCashProvidedByUsedInOperatingActivities",
                   "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex":      ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
                   "PaymentsForCapitalImprovements"],
    "dividends":  ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    "buybacks":   ["PaymentsForRepurchaseOfCommonStock"],
    # instants (balance sheet)
    "cash":       ["CashAndCashEquivalentsAtCarryingValue",
                   "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"],
    "st_invest":  ["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
    "debt_total": ["LongTermDebt", "DebtLongtermAndShorttermCombinedAmount", "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"],
    "debt_lt":    ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"],
    "debt_cur":   ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent", "DebtCurrent"],
    "st_borrow":  ["CommercialPaper", "ShortTermBorrowings"],
    "assets":     ["Assets"],
    "equity":     ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cur_assets": ["AssetsCurrent"],
    "cur_liab":   ["LiabilitiesCurrent"],
}
_INSTANT_KEYS = {"cash", "st_invest", "debt_total", "debt_lt", "debt_cur", "st_borrow", "assets", "equity",
                 "cur_assets", "cur_liab"}

_8K_ITEMS = {
    "1.01": "Material agreement", "1.02": "Agreement terminated", "1.03": "Bankruptcy or receivership",
    "2.01": "Acquisition or disposition completed", "2.02": "Results of operations", "2.03": "New debt obligation",
    "2.04": "Debt acceleration trigger", "2.05": "Exit / restructuring costs", "2.06": "Material impairment",
    "3.01": "Listing notice", "3.02": "Unregistered equity sale", "3.03": "Change to security holders' rights",
    "4.01": "Auditor change", "4.02": "Prior financials no longer reliable", "5.01": "Change in control",
    "5.02": "Officer / director change", "5.03": "Bylaws or fiscal year change", "5.07": "Shareholder vote",
    "7.01": "Reg FD disclosure", "8.01": "Other events", "9.01": "Financial statements and exhibits",
}


def corp_ticker_root(figi: dict) -> str:
    """'AAPL 3.85 05/04/43' -> 'AAPL'."""
    return ((figi.get("ticker") or "").split() or [""])[0].upper()


def corp_key(figi: dict) -> str:
    return "CORP" + issuer_key(corp_ticker_root(figi) or figi.get("name", ""))


def corp_bond_terms(figi: dict) -> dict:
    """Coupon / maturity from Bloomberg's description, e.g. 'AAPL 3.85 05/04/43'."""
    desc = figi.get("security_description") or figi.get("ticker") or ""
    m = re.search(r"\s([\d.]+(?:\s\d/\d)?)\s+(\d{2}/\d{2}/\d{2,4})", " " + desc)
    out = {"description": desc}
    if m:
        out["coupon"] = m.group(1)
        mm, dd, yy = m.group(2).split("/")
        out["maturity"] = f"{mm}/{dd}/{('20' + yy) if len(yy) == 2 else yy}"
    return out


def _norm_co(name: str) -> str:
    n = re.sub(r"[^A-Z0-9 ]", " ", (name or "").upper())
    n = re.sub(r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LLC|LP|LTD|PLC|HOLDINGS?|GROUP|THE|NEW|DEL|DE)\b", " ", n)
    return re.sub(r"\s+", " ", n).strip()


async def sec_get(client: httpx.AsyncClient, url: str):
    async with _SEC_SEM:
        for attempt in range(3):
            try:
                r = await client.get(url, headers=SEC_HEADERS, timeout=30.0)
            except Exception:
                r = None
            if r is not None and r.status_code == 200:
                return r.json()
            if r is not None and r.status_code == 404:
                return None
            await asyncio.sleep(0.6 * (attempt + 1))
    return None


async def sec_tickers(client: httpx.AsyncClient) -> dict:
    """SEC's ticker -> CIK list, cached on disk for a week."""
    if _SEC_TICKERS["by_ticker"] and time.time() - _SEC_TICKERS["at"] < 7 * 86400:
        return _SEC_TICKERS
    data = None
    try:
        if time.time() - os.path.getmtime(SEC_TICKERS_FILE) < 7 * 86400:
            with open(SEC_TICKERS_FILE) as f:
                data = json.load(f)
    except Exception:
        data = None
    if data is None:
        data = await sec_get(client, "https://www.sec.gov/files/company_tickers.json")
        if data:
            try:
                with open(SEC_TICKERS_FILE, "w") as f:
                    json.dump(data, f)
            except Exception:
                pass
    rows = list((data or {}).values())
    _SEC_TICKERS.update(at=time.time(), rows=rows,
                        by_ticker={str(r.get("ticker", "")).upper(): r for r in rows})
    return _SEC_TICKERS


def sec_find_cik(tk: dict, ticker: str, name: str) -> Optional[dict]:
    hit = tk["by_ticker"].get((ticker or "").upper())
    if hit:
        return hit
    want = _norm_co(name)
    if not want:
        return None
    for r in tk["rows"]:
        if _norm_co(r.get("title", "")) == want:
            return r
    for r in tk["rows"]:   # looser: Bloomberg names are often truncated
        t = _norm_co(r.get("title", ""))
        if t and (t.startswith(want) or want.startswith(t)) and min(len(t), len(want)) >= 5:
            return r
    return None


def _d(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")


def _collect(facts: dict, names: list, instant: bool) -> list:
    """Merge one metric across candidate XBRL concepts. Returns [(start, end, val)], latest filing per period,
    first concept in the list wins for a period."""
    gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    best: dict = {}
    for rank, nm in enumerate(names):
        units = (gaap.get(nm) or {}).get("units") or {}
        for e in units.get("USD", []):
            if e.get("form") not in ("10-K", "10-K/A", "10-Q", "10-Q/A", "20-F", "40-F", "10-KT"):
                continue
            end, start = e.get("end"), e.get("start")
            if not end or (instant and start) or (not instant and not start):
                continue
            k = (start, end)
            cand = (rank, e.get("filed", ""))
            cur = best.get(k)
            if cur is None or cand[0] < cur[0] or (cand[0] == cur[0] and cand[1] > cur[1]):
                best[k] = (rank, e.get("filed", ""), float(e["val"]))
    return sorted(((s, e, v[2]) for (s, e), v in best.items()), key=lambda x: x[1])


def _days(s: str, e: str) -> int:
    return (_d(e) - _d(s)).days


def _near(a: str, b: str, tol: int = 20) -> bool:
    return abs((_d(a) - _d(b)).days) <= tol


def parse_financials(facts: dict, years: int = 4) -> dict:
    """Annual columns (last N fiscal years) + an LTM column when a later quarter exists."""
    flows = {k: _collect(facts, v, False) for k, v in CORP_CONCEPTS.items() if k not in _INSTANT_KEYS}
    inst  = {k: _collect(facts, v, True) for k, v in CORP_CONCEPTS.items() if k in _INSTANT_KEYS}

    # fiscal-year ends: use revenue (or op income / CFO) annual periods
    base = flows["revenue"] or flows["op_income"] or flows["pretax"] or flows["cfo"] or flows["net_income"]
    annual_ends = sorted({e for s, e, v in base if 340 <= _days(s, e) <= 380})
    annual_ends = annual_ends[-years:]
    if not annual_ends:
        return {}

    def fy_val(series, end):
        for s, e, v in series:
            if e == end and 340 <= _days(s, e) <= 380:
                return v
        return None

    def inst_val(series, end, tol=10):
        best = None
        for s, e, v in series:
            if _near(e, end, tol):
                best = v
        return best

    def ltm_val(series, last_fy_end):
        """LTM = last FY + current YTD - prior-year YTD, using the latest 10-Q year-to-date figure."""
        ytds = [(s, e, v) for s, e, v in series if 80 <= _days(s, e) <= 300 and _d(e) > _d(last_fy_end)]
        if not ytds:
            return None, None
        end = max(e for s, e, v in ytds)
        cur = max((x for x in ytds if x[1] == end), key=lambda x: _days(x[0], x[1]))
        fy = next(((s, e, v) for s, e, v in series if e == last_fy_end and 340 <= _days(s, e) <= 380), None)
        if not fy or not _near(cur[0], (_d(fy[1]) + timedelta(days=1)).strftime("%Y-%m-%d"), 20):
            return None, end
        prior = next(((s, e, v) for s, e, v in series
                      if _near(s, fy[0], 20) and _near(e, (_d(cur[1]) - timedelta(days=365)).strftime("%Y-%m-%d"), 20)
                      and abs(_days(s, e) - _days(cur[0], cur[1])) <= 20), None)
        if not prior:
            return None, end
        return fy[2] + cur[2] - prior[2], end

    cols = []
    for end in annual_ends:
        col = {"label": f"FY{end[:4]}", "end": end, "kind": "FY"}
        for k, series in flows.items():
            col[k] = fy_val(series, end)
        for k, series in inst.items():
            col[k] = inst_val(series, end)
        cols.append(col)

    # LTM column
    last_fy = annual_ends[-1]
    ltm = {"kind": "LTM"}
    ltm_end = None
    for k, series in flows.items():
        v, end = ltm_val(series, last_fy)
        ltm[k] = v
        if end and (ltm_end is None or end > ltm_end):
            ltm_end = end
    if ltm_end and any(ltm.get(k) is not None for k in ("revenue", "op_income", "pretax", "cfo")):
        for k, series in inst.items():
            ltm[k] = inst_val(series, ltm_end)
        q = (_d(ltm_end).month - 1) // 3 + 1
        ltm.update(label=f"LTM {_d(ltm_end).strftime('%b-%y')}", end=ltm_end)
        cols.append(ltm)

    for i, c in enumerate(cols):
        _ratios(c, cols[i - 1] if i and cols[i - 1]["kind"] == "FY" and c["kind"] == "FY" else None)
    return {"entity": facts.get("entityName", ""), "columns": cols, "maturities": parse_maturities(facts),
            "revolver": parse_revolver(facts)}


def parse_revolver(facts: dict) -> dict:
    """Revolver size / availability / drawn, when the company tags them without dimensions."""
    out = {}
    for k, names in (("capacity", ["LineOfCreditFacilityMaximumBorrowingCapacity"]),
                     ("available", ["LineOfCreditFacilityRemainingBorrowingCapacity"]),
                     ("drawn", ["LineOfCredit", "LongTermLineOfCredit", "LinesOfCreditCurrent"])):
        ser = _collect(facts, names, True)
        if ser:
            out[k] = ser[-1][2]
            out[k + "_as_of"] = ser[-1][1]
    return out


_MATURITY_CONCEPTS = [
    ("y1", ["LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths"]),
    ("y2", ["LongTermDebtMaturitiesRepaymentsOfPrincipalInYearTwo"]),
    ("y3", ["LongTermDebtMaturitiesRepaymentsOfPrincipalInYearThree"]),
    ("y4", ["LongTermDebtMaturitiesRepaymentsOfPrincipalInYearFour"]),
    ("y5", ["LongTermDebtMaturitiesRepaymentsOfPrincipalInYearFive"]),
    ("after", ["LongTermDebtMaturitiesRepaymentsOfPrincipalAfterYearFive"]),
]


def parse_maturities(facts: dict) -> dict:
    """Debt principal due by year, from the latest annual report's maturity schedule (XBRL)."""
    series = {k: _collect(facts, names, True) for k, names in _MATURITY_CONCEPTS}
    ends = [e for s, e, v in series["y1"]] or [e for s, e, v in series["y2"]]
    if not ends:
        return {}
    as_of = max(ends)
    out = {"as_of": as_of, "buckets": []}
    base_year = _d(as_of).year
    for i, (k, _) in enumerate(_MATURITY_CONCEPTS):
        val = next((v for s, e, v in reversed(series[k]) if e == as_of), None)
        label = f"After {base_year + 5}" if k == "after" else str(base_year + i + 1)
        out["buckets"].append({"label": label, "amount": val})
    if all(b["amount"] is None for b in out["buckets"]):
        return {}
    return out


def _div(a, b):
    try:
        return a / b if a is not None and b not in (None, 0) else None
    except Exception:
        return None


def _ratios(c: dict, prev: Optional[dict]):
    debt = c.get("debt_total")
    if debt is None and (c.get("debt_lt") is not None or c.get("debt_cur") is not None):
        debt = (c.get("debt_lt") or 0) + (c.get("debt_cur") or 0)
    if debt is not None or c.get("st_borrow"):
        debt = (debt or 0) + (c.get("st_borrow") or 0)
    c["total_debt"] = debt
    liq = None if c.get("cash") is None else c["cash"] + (c.get("st_invest") or 0)
    c["cash_liq"] = liq
    c["net_debt"] = None if debt is None or liq is None else debt - liq
    if c.get("op_income") is not None:
        c["ebitda"] = c["op_income"] + (c.get("da") or 0)
        c["ebitda_method"] = "op"
    elif c.get("pretax") is not None:
        # No operating-income line reported (common for industrials): rebuild from pre-tax income
        c["ebitda"] = c["pretax"] + abs(c.get("interest") or 0) + (c.get("da") or 0) + abs(c.get("impairment") or 0)
        c["ebitda_method"] = "pretax"
    else:
        c["ebitda"] = None
        c["ebitda_method"] = None
    c["fcf"] = None if c.get("cfo") is None else c["cfo"] - abs(c.get("capex") or 0)
    c["sh_returns"] = None if c.get("dividends") is None and c.get("buybacks") is None else \
        abs(c.get("dividends") or 0) + abs(c.get("buybacks") or 0)
    c["ebitda_margin"] = _div(c["ebitda"], c.get("revenue"))
    c["op_margin"] = _div(c.get("op_income"), c.get("revenue"))
    c["debt_ebitda"] = _div(debt, c["ebitda"]) if (c["ebitda"] or 0) > 0 else None
    c["net_debt_ebitda"] = _div(c["net_debt"], c["ebitda"]) if (c["ebitda"] or 0) > 0 else None
    c["ebitda_interest"] = _div(c["ebitda"], abs(c["interest"]) if c.get("interest") else None)
    c["fcf_debt"] = _div(c["fcf"], debt) if debt else None
    c["debt_cap"] = _div(debt, (debt or 0) + c["equity"]) if debt is not None and c.get("equity") is not None and (debt + c["equity"]) > 0 else None
    c["current_ratio"] = _div(c.get("cur_assets"), c.get("cur_liab"))
    c["rev_growth"] = _div((c.get("revenue") or 0) - (prev or {}).get("revenue", 0), (prev or {}).get("revenue")) \
        if prev and c.get("revenue") is not None and prev.get("revenue") else None


async def sec_financials(client: httpx.AsyncClient, cik: int) -> dict:
    hit = _SEC_FACTS.get(cik)
    if hit and time.time() - hit[0] < 86400:
        return hit[1]
    facts = await sec_get(client, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json")
    fin = parse_financials(facts) if facts else {}
    _SEC_FACTS[cik] = (time.time(), fin)
    return fin


async def sec_recent_filings(client: httpx.AsyncClient, cik: int, days: int = 180) -> dict:
    sub = await sec_get(client, f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
    if not sub:
        return {}
    r = (sub.get("filings") or {}).get("recent") or {}
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    out = []
    for i, form in enumerate(r.get("form", [])):
        if form not in ("8-K", "8-K/A", "10-K", "10-Q", "10-K/A", "20-F", "6-K", "S-4", "424B2", "SC TO-T", "DEFM14A"):
            continue
        date = r["filingDate"][i]
        if date < cutoff:
            break
        accn = r["accessionNumber"][i].replace("-", "")
        items = [x.strip() for x in (r.get("items", [""] * (i + 1))[i] or "").split(",") if x.strip()]
        desc = "; ".join(_8K_ITEMS.get(x, x) for x in items if x != "9.01") if form.startswith("8-K") else \
            {"10-K": "Annual report", "10-Q": "Quarterly report", "424B2": "Bond / note offering prospectus",
             "S-4": "Merger / exchange registration", "DEFM14A": "Merger proxy", "SC TO-T": "Tender offer"}.get(form, form)
        out.append({"date": date, "form": form, "desc": desc or "Current report",
                    "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn}/{r['primaryDocument'][i]}"})
        if len(out) >= 14:
            break
    def _doc(i):
        accn = r["accessionNumber"][i].replace("-", "")
        return {"form": r["form"][i], "date": r["filingDate"][i], "period": (r.get("reportDate") or [""] * (i + 1))[i],
                "items": (r.get("items") or [""] * (i + 1))[i] or "",
                "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn}/{r['primaryDocument'][i]}"}
    latest_periodic = latest_10k = None
    for i, form in enumerate(r.get("form", [])):
        if form in ("10-Q", "10-K", "10-K/A", "10-Q/A") and not latest_periodic:
            latest_periodic = _doc(i)
        if form in ("10-K", "10-KT") and not latest_10k:
            latest_10k = _doc(i)
        if latest_periodic and latest_10k:
            break
    # 8-Ks reporting new debt / financing after the latest periodic report
    debt_8ks = []
    if latest_periodic:
        for i, form in enumerate(r.get("form", [])):
            if r["filingDate"][i] <= latest_periodic["date"]:
                break
            if form.startswith("8-K") and re.search(r"\b(2\.03|1\.01|2\.04)\b", (r.get("items") or [""] * (i + 1))[i] or ""):
                debt_8ks.append(_doc(i))
                if len(debt_8ks) >= 3:
                    break
    return {"latest_periodic": latest_periodic, "latest_10k": latest_10k, "debt_8ks": debt_8ks,
            "sic": sub.get("sicDescription", ""), "name": sub.get("name", ""), "tickers": sub.get("tickers", []),
            "state": (sub.get("addresses") or {}).get("business", {}).get("stateOrCountry", ""),
            "fy_end": sub.get("fiscalYearEnd", ""), "filings": out}


_DEBT_WORDS = re.compile(r"senior notes|senior secured|term loan|revolving credit|credit agreement|credit facility|"
                         r"notes due|debentures|indenture|asset-based|ABL|second lien|first lien|convertible|"
                         r"commercial paper|SOFR|unsecured notes|subordinated", re.I)


def _debt_score(chunk: str) -> int:
    score = len(_DEBT_WORDS.findall(chunk)) * 3 + len(re.findall(r"due\s+20\d\d", chunk, re.I)) * 4 \
        + len(re.findall(r"\d\.\d{2,3}\s?%", chunk))
    # debt tables: lines with an instrument word followed by dollar amounts
    score += 3 * len(re.findall(r"(?im)^.*(notes|loan|facility|revolv|debentures|borrowings).{0,80}\$?\s?\d{1,3}(,\d{3})+", chunk))
    if re.search(r"\b(long-term debt|debt and credit|borrowings|financing arrangements|indebtedness|^\s*debt\b)", chunk[:2500], re.I | re.M):
        score += 25
    return score


_DEBT_NOTE = re.compile(r"(?im)^\s*(?:note\s*\d+\s*[:.\-–]?\s*|\d+\.\s+)"
                        r"(long[- ]term debt|debt(?: and credit (?:facilities|arrangements))?|borrowings|indebtedness|"
                        r"financing arrangements[^\n]{0,60}|notes payable and long[- ]term debt|credit facilities and debt)\s*$")
_NOTE_HEAD = re.compile(r"(?im)^\s*note\s*\d+\s*[:.\-–]?\s*\S")


def debt_note(text: str, max_chars: int = 26000) -> str:
    """The debt footnote itself, by its heading (e.g. 'Note 6: Long-Term Debt') up to the next note."""
    best = ""
    for m in _DEBT_NOTE.finditer(text):
        nxt = _NOTE_HEAD.search(text, m.end() + 50)
        chunk = text[m.start():(nxt.start() if nxt else m.start() + max_chars)][:max_chars]
        if len(chunk) > len(best):
            best = chunk
    return best if len(best) > 400 else ""


def find_debt_section(text: str, width: int = 14000, windows: int = 3) -> str:
    """The debt footnote (by heading) plus the stretches that read most like it, plus the liquidity discussion."""
    if not text:
        return ""
    note = debt_note(text)
    if note:
        windows = 2
    step = 2500
    scored = sorted(((_debt_score(text[i:i + width]), i) for i in range(0, max(1, len(text) - width // 3), step)), reverse=True)
    picked = []
    for sc, i in scored:
        if sc <= 0 or len(picked) >= windows:
            break
        if all(abs(i - j) >= width for j in picked):
            picked.append(i)
    parts = ([note] if note else []) + [text[i:i + width] for i in sorted(picked) if not (note and text[i:i + 2000] in note)]
    m = None
    for m in re.finditer(r"liquidity and capital resources", text, re.I):
        pass   # take the last mention (MD&A, not the table of contents)
    if m and all(abs(m.start() - j) >= width for j in picked):
        parts.append(text[m.start():m.start() + 10000])
    return "\n\n[...]\n\n".join(parts)


async def sec_filing_text(client: httpx.AsyncClient, url: str) -> str:
    async with _SEC_SEM:
        try:
            r = await client.get(url, headers=SEC_HEADERS, timeout=45.0, follow_redirects=True)
        except Exception:
            return ""
    if r.status_code != 200 or len(r.content) > 40_000_000:
        return ""
    return _html_to_text(r.text)


CAP_SYSTEM = """You extract a company's debt capital structure from its SEC filing text. Return ONLY JSON. Use only what the text says; never invent instruments or amounts."""

CAP_PROMPT = """Build {name}'s CURRENT debt capital structure from the SEC filing excerpts below.

How to combine them: the 10-K debt footnote is the full list of instruments (as of fiscal year-end). The 10-Q (if present)
shows changes since then and quarter-end amounts — apply them (refinancings, new facilities, repayments, revolver draws).
8-Ks filed after the quarter report NEW debt (e.g. a notes offering) or redemptions — add or remove those instruments too.
Reported total debt at the latest quarter-end (SEC XBRL): {reported_total}. Use it as a check; if the revolver's drawn
amount is not stated anywhere, you may derive it as that total minus all other stated amounts ONLY when every other
amount is stated — then say "derived" in note.

Return {{"as_of": "YYYY-MM-DD", "units_note": "what units the table used",
 "tranches": [{{"instrument": "e.g. 5.25% Senior Notes due 2031 / Term Loan B / Revolving credit facility",
   "issuer_entity": "issuing entity if stated, else parent",
   "ranking": "secured_1l | secured_2l | secured_abl | unsecured | subordinated | other",
   "rate": "coupon or spread, e.g. 5.25% or SOFR+2.50%",
   "maturity": "YYYY or YYYY-MM-DD",
   "amount_mm": 1234.5,
   "facility_size_mm": null, "available_mm": null,
   "as_of": "YYYY-MM-DD the amount is as of", "source": "10-K | 10-Q | 8-K", "note": "short note, e.g. 'issued Oct 2026 (8-K)', 'derived', 'refinanced Jul 2026'"}}],
 "revolver_note": "one sentence on revolver / ABL size, drawn and availability if stated",
 "other_debt_mm": null}}

Rules: amount_mm = principal outstanding in USD MILLIONS (convert thousands -> millions). For revolvers/ABLs put the
commitment in facility_size_mm, the drawn amount in amount_mm (0 if undrawn) and availability in available_mm if stated.
Use principal (face) amounts, not net of discounts, when both are shown. Leave finance leases, unamortized discounts and
debt issuance costs out of tranches (put finance leases and other small items in other_debt_mm). If a ranking is not
stated, notes are usually unsecured and bank term loans usually first-lien secured — pick that but only if the text
does not say otherwise. The excerpts may include the debt footnote and the MD&A liquidity section — use both, and
include the revolver even if it is undrawn (amount_mm 0, with its size).

TEXT:
{text}"""

_RANK_ORDER = {"secured_abl": 0, "secured_1l": 1, "secured_2l": 2, "unsecured": 3, "subordinated": 4, "other": 5}
_RANK_LABEL = {"secured_abl": "Secured (ABL)", "secured_1l": "First-lien secured", "secured_2l": "Second-lien secured",
               "unsecured": "Senior unsecured", "subordinated": "Subordinated", "other": "Other"}


async def build_cap_structure(client: httpx.AsyncClient, name: str, subs: dict, fin: dict,
                              terms: dict, model: str) -> dict:
    periodic, tenk = subs.get("latest_periodic"), subs.get("latest_10k")
    if not periodic and not tenk:
        return {}
    docs = []
    if tenk:
        docs.append(("10-K", tenk))
    if periodic and (not tenk or periodic["url"] != tenk["url"]):
        docs.append((periodic["form"], periodic))
    texts = await asyncio.gather(*[sec_filing_text(client, d["url"]) for _, d in docs])
    eights = subs.get("debt_8ks") or []
    e_texts = await asyncio.gather(*[sec_filing_text(client, d["url"]) for d in eights]) if eights else []
    blocks = []
    for (label, d), txt in zip(docs, texts):
        sec = find_debt_section(txt, windows=2 if label == "10-K" else 2)
        if len(sec) > 800:
            blocks.append(f"=== {label} for period ending {d.get('period') or 'n/a'} (filed {d['date']}) ===\n{sec[:30000]}")
    for d, txt in zip(eights, e_texts):
        if txt:
            blocks.append(f"=== 8-K filed {d['date']} (items {d.get('items')}) — events AFTER the latest quarter ===\n{txt[:6000]}")
    if not blocks:
        return {}
    reported_total = _latest_col(fin).get("total_debt")
    try:
        res = await claude_json(CAP_SYSTEM, CAP_PROMPT.format(
            name=name, reported_total=_fmt_money(reported_total), text="\n\n".join(blocks)), max_tokens=10000, model=model)
    except Exception:
        return {}
    periodic = periodic or tenk
    tr = [t for t in (res.get("tranches") or []) if isinstance(t, dict) and t.get("instrument")]
    if not tr or not any(isinstance(t.get("amount_mm"), (int, float)) and t["amount_mm"] > 0 for t in tr):
        return {}   # no usable amounts: better to show nothing than an empty table
    for t in tr:
        t["ranking"] = t.get("ranking") if t.get("ranking") in _RANK_ORDER else "other"
        for k in ("amount_mm", "facility_size_mm", "available_mm"):
            try:
                t[k] = None if t.get(k) in (None, "") else float(t[k])
            except (TypeError, ValueError):
                t[k] = None
    tr.sort(key=lambda t: (_RANK_ORDER[t["ranking"]], str(t.get("maturity") or "")))

    # drop facilities that are terminated / never drawn bridges with no commitment left
    tr = [t for t in tr if not re.search(r"terminated|repaid in full|redeemed in full|extinguished", str(t.get("note") or ""), re.I)]

    # Which tranche is this bond? match coupon + maturity year
    cpn = _cpn_float(terms.get("coupon"))
    myr = (terms.get("maturity") or "")[-4:]
    for t in tr:
        rate = _cpn_float(t.get("rate"))
        t["this_bond"] = bool(cpn is not None and rate is not None and myr and myr in str(t.get("maturity") or "")
                              and abs(rate - cpn) < 0.01)

    matches = [t for t in tr if t["this_bond"]]
    for t in tr:
        t["match"] = ("this" if len(matches) == 1 else "possible") if t["this_bond"] else ""

    col = _latest_col(fin)
    ebitda = col.get("ebitda") if (col.get("ebitda") or 0) > 0 else None
    cash = col.get("cash_liq")
    layers, cum = [], 0.0
    for rank in sorted({t["ranking"] for t in tr}, key=lambda r: _RANK_ORDER[r]):
        amt = sum((t.get("amount_mm") or 0) for t in tr if t["ranking"] == rank) * 1e6
        cum += amt
        layers.append({"ranking": rank, "label": _RANK_LABEL[rank], "amount": amt, "cumulative": cum,
                       "cum_leverage": (cum / ebitda) if ebitda else None})
    other = (res.get("other_debt_mm") or 0) * 1e6 if isinstance(res.get("other_debt_mm"), (int, float)) else 0
    total = cum + other
    q_total = total - sum((t.get("amount_mm") or 0) for t in tr if str(t.get("source", "")).upper().startswith("8-K")) * 1e6
    xbrl_total = col.get("total_debt")
    is_rev = lambda t: bool(re.search(r"revolv|\bABL\b|asset[- ]based|credit line|line of credit", str(t.get("instrument")), re.I)) \
        and not re.search(r"bridge", str(t.get("instrument")), re.I)
    revolver_avail = sum((t.get("available_mm") or 0) for t in tr if is_rev(t)) * 1e6 or None
    if not revolver_avail:
        revolver_avail = sum(max(0.0, t["facility_size_mm"] - t["amount_mm"]) for t in tr
                             if is_rev(t) and t.get("facility_size_mm") and isinstance(t.get("amount_mm"), (int, float))) * 1e6 or None
    if not revolver_avail and (fin.get("revolver") or {}).get("available"):
        revolver_avail = fin["revolver"]["available"]
    return {
        "as_of": res.get("as_of") or periodic.get("period"), "source_form": " + ".join(l for l, _ in docs) + (" + 8-K" if eights else ""),
        "source_url": periodic["url"], "source_date": periodic["date"],
        "sources": [{"form": l, "date": d["date"], "url": d["url"]} for l, d in docs] + [{"form": "8-K", "date": d["date"], "url": d["url"]} for d in eights], "units_note": res.get("units_note", ""), "tranches": tr, "layers": layers,
        "other_debt": other or None, "total": total, "xbrl_total": xbrl_total,
        # compare like with like: debt as of the quarter (exclude instruments added by later 8-Ks)
        "reconciles": (abs(q_total - xbrl_total) / xbrl_total <= 0.10) if xbrl_total else None,
        "quarter_total": q_total,
        "ebitda": ebitda, "ebitda_period": col.get("label"), "cash": cash,
        "net_leverage": ((total - (cash or 0)) / ebitda) if ebitda else None,
        "revolver_available": revolver_avail, "revolver_note": res.get("revolver_note", ""),
        "liquidity": ((cash or 0) + (revolver_avail or 0)) or None,
    }


def _cpn_float(x) -> Optional[float]:
    """'5.25%' / '5 1/4' / '5.25' -> 5.25 ; spreads like 'SOFR+2.50%' -> None."""
    s = str(x or "").strip()
    if not s or re.search(r"sofr|libor|prime|base|floating|\+", s, re.I):
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)?)(?:\s+(\d)/(\d))?", s)
    if not m:
        return None
    v = float(m.group(1))
    if m.group(2):
        v += int(m.group(2)) / int(m.group(3))
    return v


def cap_text(cap: dict) -> str:
    if not cap:
        return ""
    lines = [f"## Capital structure from the {cap['source_form']} filed {cap['source_date']} (as of {cap.get('as_of')}) — authoritative"]
    for t in cap["tranches"]:
        lines.append(f"- {_RANK_LABEL[t['ranking']]}: {t['instrument']} | {t.get('rate') or ''} | due {t.get('maturity') or 'n/a'} | "
                     f"{_fmt_money((t.get('amount_mm') or 0) * 1e6)}"
                     + (f" (facility {_fmt_money(t['facility_size_mm'] * 1e6)})" if t.get("facility_size_mm") else "")
                     + (" <- THIS BOND" if t.get("match") == "this" else " <- possibly this bond (same coupon/maturity as another tranche)" if t.get("match") == "possible" else ""))
    for l in cap["layers"]:
        lines.append(f"Through {l['label']}: {_fmt_money(l['cumulative'])} = {_fmt_x(l['cum_leverage'])} {cap.get('ebitda_period')} EBITDA")
    lines.append(f"Total {_fmt_money(cap['total'])}; net leverage {_fmt_x(cap.get('net_leverage'))}; liquidity "
                 f"(cash + undrawn revolver) {_fmt_money(cap.get('liquidity'))}. {cap.get('revolver_note') or ''}")
    if cap.get("reconciles") is False:
        lines.append(f"NOTE: tranches as of the quarter sum to {_fmt_money(cap.get('quarter_total'))} vs reported total debt "
                     f"{_fmt_money(cap['xbrl_total'])} (>10% gap, e.g. an undisclosed revolver balance) — footnote this.")
    return "\n".join(lines)


def maturities_text(m: dict) -> str:
    if not m:
        return ""
    return (f"## Debt maturity schedule (XBRL, as of {m['as_of']})\n"
            + " | ".join(f"{b['label']}: {_fmt_money(b['amount'])}" for b in m["buckets"]))


def _latest_col(fin: dict) -> dict:
    cols = (fin or {}).get("columns") or []
    return cols[-1] if cols else {}


async def pick_peers(name: str, ticker: str, sic: str, revenue: Optional[float] = None) -> list:
    """Ask a fast model for 5 US-listed peers (SEC filers) to compare against."""
    try:
        res = await claude_json(
            "You pick credit comparables. Return ONLY JSON.",
            f"Company: {name} (ticker {ticker}); SEC industry: {sic}; annual revenue about {_fmt_money(revenue)}.\n"
            "List the 5 best credit comparables: US-listed companies that file 10-Ks with the SEC (not foreign filers). "
            "First choice: same industry and business mix. If there are fewer than 5 of those, fill with the closest "
            "adjacent industry (e.g. a tire maker -> large auto-parts suppliers). Prefer similar scale (roughly 0.3x-3x the "
            "revenue) and active corporate bond issuers; avoid tiny companies. Use their primary US stock ticker. "
            'Return {"peers": [{"ticker": "XXX", "name": "Company"}]}. Do not include the company itself.',
            max_tokens=1500, model=NAME_MODEL)
        return [p for p in (res.get("peers") or []) if isinstance(p, dict) and p.get("ticker")][:6]
    except Exception:
        return []


def _comp_row(name: str, ticker: str, fin: dict) -> Optional[dict]:
    c = _latest_col(fin)
    if not c or c.get("revenue") is None:
        return None
    return {"name": name, "ticker": ticker, "period": c.get("label"),
            **{k: c.get(k) for k in ("revenue", "ebitda", "ebitda_margin", "debt_ebitda", "net_debt_ebitda",
                                     "ebitda_interest", "fcf_debt", "debt_cap", "total_debt")}}


def _median(vals):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _fmt_money(v):
    if v is None:
        return "n/a"
    a = abs(v)
    s = f"{a / 1e9:,.1f}B" if a >= 1e9 else f"{a / 1e6:,.0f}M"
    return ("-$" if v < 0 else "$") + s


def _fmt_x(v):
    return "n/a" if v is None else f"{v:.1f}x"


def _fmt_pct(v):
    return "n/a" if v is None else f"{v * 100:.1f}%"


def corp_tables_text(fin: dict, comps: list, med: dict) -> str:
    cols = fin.get("columns") or []
    lines = ["## Financials computed from SEC XBRL filings (authoritative — do not change these numbers)"]
    if any(c.get("ebitda_method") == "pretax" for c in cols):
        lines.append("Note: this company does not report an operating-income line in its XBRL data, so EBITDA = pre-tax income "
                     "+ interest expense + D&A + impairment charges (it still includes restructuring and other one-off items). "
                     "Add one footnote saying so.")
    lines.append("Period | " + " | ".join(c["label"] for c in cols))
    rows = [("Revenue", "revenue", _fmt_money), ("Revenue growth", "rev_growth", _fmt_pct),
            ("EBITDA (op. income + D&A)", "ebitda", _fmt_money), ("EBITDA margin", "ebitda_margin", _fmt_pct),
            ("Net income", "net_income", _fmt_money), ("Interest expense", "interest", _fmt_money),
            ("Cash from operations", "cfo", _fmt_money), ("Capex", "capex", _fmt_money),
            ("Free cash flow", "fcf", _fmt_money), ("Dividends + buybacks", "sh_returns", _fmt_money),
            ("Cash + ST investments", "cash_liq", _fmt_money), ("Total debt", "total_debt", _fmt_money),
            ("Net debt", "net_debt", _fmt_money), ("Debt / EBITDA", "debt_ebitda", _fmt_x),
            ("Net debt / EBITDA", "net_debt_ebitda", _fmt_x), ("EBITDA / interest", "ebitda_interest", _fmt_x),
            ("FCF / debt", "fcf_debt", _fmt_pct), ("Debt / capital", "debt_cap", _fmt_pct),
            ("Current ratio", "current_ratio", _fmt_x)]
    for label, k, f in rows:
        lines.append(f"{label} | " + " | ".join(f(c.get(k)) for c in cols))
    if comps:
        lines.append("\n## Peer comparison (latest period each, from SEC filings)")
        lines.append("Company | Period | Revenue | EBITDA margin | Debt/EBITDA | Net debt/EBITDA | EBITDA/interest | FCF/debt")
        for r in comps:
            lines.append(f"{r['name']} ({r['ticker']}) | {r['period']} | {_fmt_money(r['revenue'])} | {_fmt_pct(r['ebitda_margin'])} | "
                         f"{_fmt_x(r['debt_ebitda'])} | {_fmt_x(r['net_debt_ebitda'])} | {_fmt_x(r['ebitda_interest'])} | {_fmt_pct(r['fcf_debt'])}")
        lines.append(f"Peer median | | {_fmt_money(med.get('revenue'))} | {_fmt_pct(med.get('ebitda_margin'))} | "
                     f"{_fmt_x(med.get('debt_ebitda'))} | {_fmt_x(med.get('net_debt_ebitda'))} | {_fmt_x(med.get('ebitda_interest'))} | {_fmt_pct(med.get('fcf_debt'))}")
    return "\n".join(lines)


CORP_SYSTEM = """You are a corporate credit analyst at The Tribeca Group (Morgan Stanley) writing a DATA-DRIVEN issuer credit report for investment-grade and high-yield bond investors. Be analytical and specific: cite figures, periods and changes. No recommendation, no price targets, no investability horizons, no opinions about whether to buy.

RATINGS — issuer vs issue: agencies rate the ISSUER (Moody's CFR, S&P issuer credit rating, Fitch IDR) separately from each debt CLASS (secured loans are often rated above the issuer, unsecured/subordinated notes at or below it). "rating" must be the issuer-level rating; "issue_rating" the rating on the class this bond belongs to (from the capital structure section's ranking for this bond). Never put an instrument rating in "rating". If the evidence only gives instrument ratings, leave "rating" as the issuer rating if stated elsewhere, else "NR" with a footnote; put the rating for this bond's class in "issue_rating" and list EVERY instrument rating found (any class) in "class_ratings" so none is lost. Bonds of the same class from the same issuer rank pari passu and carry the same rating: a rating assigned to OTHER senior unsecured notes of this issuer (e.g. a new notes offering) IS this bond's issue_rating if this bond is also senior unsecured from the same entity. When sources conflict, the most recent dated action wins (a downgrade after an affirmation replaces it); say which in last_action. Use the newest dated action per agency; an affirmation or new-issue rating that restates the issuer rating confirms it.

The financial tables in the prompt were computed from the company's SEC filings and are authoritative: quote them exactly, never recompute differently or substitute other numbers. Ratings come only from the dated web evidence provided — use the most recent dated rating per agency (an outlook change or affirmation that names the rating also confirms it); NR only if no evidence mentions that agency's rating for THIS company. Never invent ratings.

FOOTNOTES — keep the body clean. Never write caveats like "not disclosed", "could not be retrieved", "unconfirmed", "estimated" or "verify" in the body. Write the statement plainly, append a numbered marker like [1], and put the explanation in "footnotes" (footnotes[0] is [1]). Reuse numbers for the same caveat. If nothing needs a caveat, return [].

Return ONLY JSON:
{
  "issuer": {"name": "Full legal name", "ticker": "Equity ticker", "sector": "Sector", "industry": "Industry",
             "hq": "City, State/Country", "description": "2-3 sentences: what the company does, its scale, business mix and market position"},
  "credit_profile": "IG | HY | Crossover | NR",
  "ratings": {
    "moodys": {"rating": "ISSUER-level: Corporate Family Rating (CFR), e.g. Ba2 | NR", "outlook": "Stable | Positive | Negative | Watch | NR",
               "issue_rating": "rating on THIS bond's class (e.g. senior unsecured notes Ba3) | NR",
               "class_ratings": [{"class": "e.g. Senior secured term loan B", "rating": "Ba1", "date": "Sep 2026"}],
               "last_action": "Brief, with date"},
    "sp":     {"rating": "ISSUER-level: issuer credit rating (ICR), e.g. BB", "outlook": "...", "issue_rating": "S&P rating on this bond's class", "last_action": "..."},
    "fitch":  {"rating": "ISSUER-level: Issuer Default Rating (IDR), e.g. BB", "outlook": "...", "issue_rating": "Fitch rating on this bond's class, e.g. BB/RR4", "last_action": "..."}
  },
  "bond": {"seniority": "Senior unsecured | Senior secured | Subordinated | ... (footnote if inferred)", "issuing_entity": "Parent / named subsidiary", "notes": "One sentence on where this bond sits in the capital structure, if known"},
  "key_takeaways": ["3-4 bullets, the most important credit facts with numbers"],
  "income_statement": ["2-4 bullets on revenue, margin and earnings trends across the periods shown, with figures and % changes"],
  "balance_sheet": ["2-4 bullets on debt, liquidity, leverage and capital structure changes across periods"],
  "cash_flow": ["2-4 bullets on operating cash flow, capex, free cash flow and shareholder returns vs debt reduction"],
  "peer_comparison": ["2-3 bullets positioning the company vs the peer table (leverage, margins, coverage, scale), naming peers"],
  "liquidity_and_maturities": "2-3 sentences: liquidity (cash + undrawn revolver, from the capital structure section) vs near-term maturities from the maturity schedule; name the next big maturity year (footnote if not found)",
  "cap_structure_notes": ["2-3 bullets: where THIS bond ranks and how much debt sits ahead of it (cumulative leverage through each layer), secured vs unsecured mix, notable structural features (subsidiary issuers, springing maturities, convertibles). Use the capital structure section's figures"],
  "recent_developments": [{"date": "Mon YYYY", "headline": "Short factual headline", "impact": "positive | negative | neutral", "detail": "1-2 sentences"}],
  "credit_strengths": ["3 specific strengths with figures"],
  "credit_risks": ["3-4 specific risks with figures: leverage trend, event risk (M&A, buybacks), cyclicality, refinancing, litigation"],
  "footnotes": [],
  "data_note": "One sentence on sources: SEC filings for financials, web for ratings/news"
}"""


async def corp_report(cusip: str, figi: dict, model: str) -> dict:
    t0 = time.time()
    ticker = corp_ticker_root(figi)
    terms = corp_bond_terms(figi)
    async with httpx.AsyncClient(timeout=30.0) as client:
        tk = await sec_tickers(client)
        hit = sec_find_cik(tk, ticker, figi.get("name", ""))
        cik = int(hit["cik_str"]) if hit else None
        name = (hit or {}).get("title") or figi.get("name", "")
        fin, subs = ({}, {})
        if cik:
            fin, subs = await asyncio.gather(sec_financials(client, cik), sec_recent_filings(client, cik))
        name = subs.get("name") or name

        # peers + web evidence in parallel
        async def peers_task():
            if not cik:
                return []
            picks = await pick_peers(name, ticker, subs.get("sic", ""), _latest_col(fin).get("revenue"))
            rows = []
            found = [(p, sec_find_cik(tk, p["ticker"], p.get("name", ""))) for p in picks]
            found = [(p, h) for p, h in found if h and int(h["cik_str"]) != cik][:5]
            fins = await asyncio.gather(*[sec_financials(client, int(h["cik_str"])) for p, h in found])
            for (p, h), f in zip(found, fins):
                r = _comp_row(h.get("title") or p.get("name", ""), str(h.get("ticker") or p["ticker"]).upper(), f)
                if r:
                    rows.append(r)
            return rows

        search = plain_issuer_name(name) if name.isupper() else name
        search = re.sub(r"^the\s+", "", search, flags=re.I)
        for _ in range(2):
            search = re.sub(r"[,\s]+(Inc|Incorporated|Corp|Corporation|Co|Company|LLC|Ltd|plc|Holdings|N\.?V|S\.?A)\.?$", "",
                            search, flags=re.I).strip(" ,.") or search

        async def web_task():
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0)) as wc:
                rm, rs, rf, news, debt, rchg, rnotes = await asyncio.gather(
                    brave_search(wc, f"{search} Moody's corporate family rating CFR outlook", count=6),
                    brave_search(wc, f"{search} S&P Global Ratings issuer credit rating outlook", count=6),
                    brave_search(wc, f"{search} Fitch Ratings IDR outlook", count=6),
                    brave_search(wc, f"{search} {ticker} earnings debt news", count=8, freshness="pm"),
                    brave_search(wc, f"{search} notes offering refinancing acquisition downgrade upgrade", count=6, freshness="py"),
                    brave_search(wc, f"{search} rating downgrade upgrade affirmed Moody's S&P Fitch", count=8, freshness="py"),
                    brave_search(wc, f"{search} senior unsecured notes rated Moody's S&P Fitch", count=6, freshness="py"),
                )
            try:
                # one full page per agency (plus the best rating-news article), so no agency is judged on snippets alone
                urls = []
                for lst in (rm, rs, rf, rchg):
                    for u in pick_report_urls(lst, limit=2):
                        if u not in urls:
                            urls.append(u)
                            break
                texts = await asyncio.wait_for(fetch_report_texts(urls[:4]), timeout=20.0)
            except Exception:
                texts = ""
            return (format_search_results(rm, "Moody's rating evidence") + format_search_results(rs, "S&P rating evidence")
                    + format_search_results(rf, "Fitch rating evidence") + format_search_results(news, "Recent news (past month)")
                    + format_search_results(debt, "Debt / M&A / rating news (past year)")
                    + format_search_results(rchg, "Rating changes (past year)")
                    + format_search_results(rnotes, "Note / issue-level ratings (past year)") + (texts or ""))

        async def cap_task():
            try:
                return await asyncio.wait_for(build_cap_structure(client, name, subs, fin, terms, model),
                                              timeout=90.0)
            except Exception:
                return {}

        comps, web, cap = await asyncio.gather(peers_task(), web_task(), cap_task())

    if not fin.get("columns"):
        fin = {"columns": []}
    med = {k: _median([r.get(k) for r in comps]) for k in
           ("revenue", "ebitda_margin", "debt_ebitda", "net_debt_ebitda", "ebitda_interest", "fcf_debt", "debt_cap")}
    filings_txt = "\n".join(f"- {f['date']} {f['form']}: {f['desc']}" for f in subs.get("filings", []))
    prompt = (f"Bond CUSIP {cusip}: {terms.get('description')} (Bloomberg OpenFIGI: issuer '{figi.get('name')}', "
              f"security type {figi.get('security_type')}).\nCompany per SEC: {name} (CIK {cik or 'not found'}), "
              f"industry: {subs.get('sic') or 'n/a'}, state/country: {subs.get('state') or 'n/a'}.\n\n"
              + (corp_tables_text(fin, comps, med) if fin["columns"] else
                 "## Financials\nNo SEC XBRL financials were found for this issuer (private, foreign or subsidiary issuer). "
                 "Use web evidence and footnote every figure.")
              + ("\n\n" + maturities_text(fin.get("maturities") or {}) if fin.get("maturities") else "")
              + ("\n\n" + cap_text(cap) if cap else "\n\n## Capital structure\nThe debt table could not be extracted from the filing — footnote anything said about it.")
              + (f"\n\n## Revolver (SEC XBRL tags)\n{json.dumps(fin.get('revolver'))}" if fin.get("revolver") else "")
              + (f"\n\n## Recent SEC filings (last 180 days)\n{filings_txt}" if filings_txt else "")
              + f"\n\n{web}")
    ov = load_rating_overrides(cusip, issuer_key(corp_key(figi)))
    if ov:
        prompt = overrides_text(ov) + "\n\n" + prompt
    intel = await claude_json(CORP_SYSTEM, prompt, max_tokens=16000, model=model)
    if not web.strip():
        intel["web_warning"] = ("Live web search returned no results, so ratings and news may be missing or out of date. "
                                "SEC financials are unaffected. Re-run once web search is working.")

    # Don't let a thinner search erase a rating a previous report found
    try:
        with db() as conn:
            iid = find_issuer(conn, cusip, issuer_key(corp_key(figi)))
            row = conn.execute("SELECT report_json, saved_at FROM issuers WHERE id = ?", (iid,)).fetchone() if iid else None
        prev = (json.loads(row["report_json"]).get("ratings") or {}) if row else {}
        bad = lambda x: not x or re.match(r"\s*(NR|N/A|none|not rated)\b", str(x), re.I)
        for ag in ("moodys", "sp", "fitch"):
            new, old = intel.setdefault("ratings", {}).setdefault(ag, {}), prev.get(ag) or {}
            for fld in ("rating", "issue_rating"):
                if bad(new.get(fld)) and not bad(old.get(fld)):
                    new[fld] = old[fld]
                    new.setdefault("carried", []).append(fld)
            if new.get("carried"):
                new["carried_from"] = (row["saved_at"] or "")[:10]
    except Exception:
        pass

    apply_rating_overrides(intel, ov)
    intel["kind"] = "corp"
    intel["bond_terms"] = terms
    intel["financials"] = fin["columns"]
    intel["comps"] = comps
    if not cap and (fin.get("revolver") or {}).get("available") is not None:
        col = _latest_col(fin)
        rv = fin["revolver"]
        cap = {"tranches": [], "cash": col.get("cash_liq"), "revolver_available": rv.get("available"),
               "revolver_note": f"Revolver capacity {_fmt_money(rv.get('capacity'))}, available {_fmt_money(rv.get('available'))} "
                                f"as of {rv.get('available_as_of')} (SEC XBRL).",
               "liquidity": (col.get("cash_liq") or 0) + (rv.get("available") or 0)}
    intel["cap_structure"] = cap or {}
    intel["maturities"] = fin.get("maturities") or {}
    intel["comps_median"] = med
    intel["filings"] = subs.get("filings", [])
    intel["sec_cik"] = cik
    intel["seconds"] = round(time.time() - t0, 1)
    iss = intel.setdefault("issuer", {})
    iss.setdefault("name", name)
    iss["state"] = ticker                              # library list shows ticker in place of state
    iss["sector"] = "Corporate · " + (iss.get("industry") or iss.get("sector") or subs.get("sic") or "")
    try:
        identity = {"issuer_name": name, "official_name": corp_key(figi), "blp_data": {}}
        intel["library"] = save_report(cusip, identity, intel)
    except Exception:
        pass
    return intel
