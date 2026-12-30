"""Fetch 10-year daily prices, historical risk-free rate (^IRX), and strictly
point-in-time SEC EDGAR XBRL quarterly fundamentals for ThinkAlpha's benchmark.

Zero lookahead bias:
  - Every quarterly/annual fundamental fact keeps its exact SEC EDGAR `filed` date.
  - Downstream feature builders only consume facts with `filed <= decision_date`.
  - Split-invariant dollar figures (`NetIncomeLoss`, `Revenue`, `GrossProfit`,
    `OperatingCashFlow`, `Assets`) are used alongside same-filing YoY diluted EPS
    comparisons so stock splits never fabricate earnings surprises.

Usage:
    python scripts/fetch_10y_fundamentals.py
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "research_10y"
PRICE_DIR = OUT_DIR / "prices"
FUND_DIR = OUT_DIR / "fundamentals"

SEC_UA = "ThinkAlpha Research contact@thinkalpha.dev"
START_DATE = "2015-01-01"
END_DATE = "2026-12-30"

# Diversified US large-cap SEC-filing panel (~100 tickers across all 11 sectors,
# including all 7 US universe.json tickers plus mature/declining names such as
# INTC, IBM, T, VZ, CVS, F, BA, PFE, BMY, NKE, PYPL, HPQ, KHC, MMM, C).
# NOTE: Current large-cap membership carries known survivorship bias vs CRSP/Compustat
# point-in-time constituents — disclosed explicitly in alpha_model_card.json.
US_PANEL_TICKERS: list[str] = [
    # Technology
    "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "ADBE", "CRM", "CSCO", "ACN", "IBM",
    "INTC", "AMD", "TXN", "QCOM", "MU", "AMAT", "LRCX", "ADI", "NOW", "INTU",
    "HPQ", "MSI",
    # Communication Services
    "GOOGL", "META", "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS", "CHTR",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "LOW", "MCD", "SBUX", "NKE", "BKNG", "TJX", "CMG",
    "F", "GM", "TGT",
    # Consumer Staples
    "PG", "KO", "PEP", "COST", "WMT", "MDLZ", "CL", "PM", "MO", "KHC", "KMB", "GIS",
    # Healthcare
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "DHR", "BMY",
    "AMGN", "GILD", "MDT", "CVS", "CI", "ELV", "ISRG",
    # Financials
    "JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "SCHW", "AXP", "V", "MA", "PYPL",
    "CB", "PGR", "BRK-B",
    # Industrials
    "CAT", "DE", "HON", "UNP", "UPS", "RTX", "LMT", "BA", "GE", "MMM", "EMR", "ETN",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "MPC",
    # Utilities / Materials / Real Estate
    "NEE", "DUK", "SO", "D", "LIN", "APD", "SHW", "FCX", "NEM", "AMT", "PLD", "SPG",
]

# Ordered by preference (us-gaap namespace)
REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "TotalRevenuesAndOtherIncome",
]
COST_OF_REV_TAGS = [
    "CostOfGoodsAndServicesSold",
    "CostOfRevenue",
    "CostOfGoodsSold",
    "CostOfSales",
]
GROSS_PROFIT_TAGS = ["GrossProfit"]
NET_INCOME_TAGS = [
    "NetIncomeLoss",
    "ProfitLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
]
OCF_TAGS = [
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
]
ASSETS_TAGS = ["Assets"]
EPS_DILUTED_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]


def _http_json(url: str, *, retries: int = 3) -> dict[str, Any] | None:
    req = urllib.request.Request(url, headers={"User-Agent": SEC_UA, "Accept-Encoding": "identity"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt + 1 == retries:
                print(f"  [WARN] GET {url} failed: {exc}")
                return None
            time.sleep(1.0 + attempt)
    return None


def load_sec_ticker_cik_map(cache_path: Path) -> dict[str, str]:
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    raw = _http_json("https://www.sec.gov/files/company_tickers.json")
    if not raw:
        raise RuntimeError("Could not fetch SEC company_tickers.json")
    mapping: dict[str, str] = {}
    for item in raw.values():
        tkr = str(item.get("ticker", "")).strip().upper().replace(".", "-")
        cik = str(item.get("cik_str", "")).strip().zfill(10)
        if tkr and cik:
            mapping[tkr] = cik
    cache_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


def _days_between(start_s: str | None, end_s: str | None) -> int | None:
    if not start_s or not end_s:
        return None
    try:
        return (date.fromisoformat(end_s) - date.fromisoformat(start_s)).days
    except ValueError:
        return None


def extract_tag_records(
    us_gaap: dict[str, Any],
    tags: list[str],
    *,
    unit_prefs: tuple[str, ...] = ("USD",),
    is_instant: bool = False,
) -> list[dict[str, Any]]:
    """Collect deduplicated filing-dated records across prioritized US-GAAP tags."""
    valid_forms = {"10-Q", "10-K", "10-Q/A", "10-K/A"}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str | None, str, str]] = set()
    for priority, tag in enumerate(tags):
        node = us_gaap.get(tag)
        if not node:
            continue
        units = node.get("units") or {}
        chosen_unit = next((u for u in unit_prefs if u in units), None)
        if not chosen_unit:
            continue
        for item in units[chosen_unit]:
            form = str(item.get("form") or "")
            if form not in valid_forms:
                continue
            end_s = str(item.get("end") or "")
            filed_s = str(item.get("filed") or "")
            if not end_s or not filed_s or end_s < "2014-01-01":
                continue
            val = item.get("val")
            if val is None or not math.isfinite(float(val)):
                continue
            start_s = None if is_instant else item.get("start")
            if not is_instant:
                dur = _days_between(start_s, end_s)
                # Keep ~quarter (65-115d), 6m (160-200d), 9m (250-290d), or full year (340-390d)
                if dur is None:
                    continue
                if 65 <= dur <= 115:
                    kind = "Q"
                elif 160 <= dur <= 200:
                    kind = "6M"
                elif 250 <= dur <= 290:
                    kind = "9M"
                elif 340 <= dur <= 390:
                    kind = "FY"
                else:
                    continue
            else:
                kind = "INST"
            # Deduplicate preferring higher-priority tag; keep distinct (start, end, filed)
            key = (start_s, end_s, filed_s)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "tag": tag,
                    "pri": priority,
                    "kind": kind,
                    "start": start_s,
                    "end": end_s,
                    "filed": filed_s,
                    "form": form,
                    "val": float(val),
                }
            )
    rows.sort(key=lambda r: (r["filed"], r["end"], r["pri"]))
    return rows


def derive_quarterly_flows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build strictly point-in-time standalone quarterly flows (Q1-Q4) with exact filed dates.

    When a company only reports Q4 inside a 10-K (FY minus 9M), the derived Q4 carries
    `filed = max(fy.filed, nine_m.filed)` — zero lookahead!
    """
    direct_q: list[dict[str, Any]] = []
    seen_q: set[tuple[str, str]] = set()
    by_filed_9m: list[dict[str, Any]] = []
    by_filed_6m: list[dict[str, Any]] = []
    by_filed_fy: list[dict[str, Any]] = []

    for r in records:
        if r["kind"] == "Q":
            key = (r["end"], r["filed"])
            if key not in seen_q:
                seen_q.add(key)
                direct_q.append({"end": r["end"], "filed": r["filed"], "val": r["val"], "src": "Q"})
        elif r["kind"] == "6M":
            by_filed_6m.append(r)
        elif r["kind"] == "9M":
            by_filed_9m.append(r)
        elif r["kind"] == "FY":
            by_filed_fy.append(r)

    # Derive Q from YTD flows using only filings with filed <= ytd.filed (strictly causal)
    derived: list[dict[str, Any]] = []
    # Map (start, filed_up_to) lookups for Q1/6M/9M
    for r9 in by_filed_9m:
        # 9M - 6M (same fiscal start) => Q3
        cands = [r6 for r6 in by_filed_6m if r6["start"] == r9["start"] and r6["filed"] <= r9["filed"]]
        if cands:
            r6 = max(cands, key=lambda x: (x["end"], x["filed"]))
            dur_gap = _days_between(r6["end"], r9["end"])
            if dur_gap is not None and 70 <= dur_gap <= 115:
                key = (r9["end"], r9["filed"])
                if key not in seen_q:
                    seen_q.add(key)
                    derived.append({"end": r9["end"], "filed": r9["filed"], "val": r9["val"] - r6["val"], "src": "9M-6M"})

    for r6 in by_filed_6m:
        cands = [rq for rq in records if rq["kind"] == "Q" and rq["start"] == r6["start"] and rq["filed"] <= r6["filed"]]
        if cands:
            rq = max(cands, key=lambda x: (x["end"], x["filed"]))
            dur_gap = _days_between(rq["end"], r6["end"])
            if dur_gap is not None and 70 <= dur_gap <= 115:
                key = (r6["end"], r6["filed"])
                if key not in seen_q:
                    seen_q.add(key)
                    derived.append({"end": r6["end"], "filed": r6["filed"], "val": r6["val"] - rq["val"], "src": "6M-Q1"})

    for rfy in by_filed_fy:
        cands = [r9 for r9 in by_filed_9m if r9["start"] == rfy["start"] and r9["filed"] <= rfy["filed"]]
        if cands:
            r9 = max(cands, key=lambda x: (x["end"], x["filed"]))
            dur_gap = _days_between(r9["end"], rfy["end"])
            if dur_gap is not None and 70 <= dur_gap <= 115:
                key = (rfy["end"], rfy["filed"])
                if key not in seen_q:
                    seen_q.add(key)
                    derived.append({"end": rfy["end"], "filed": rfy["filed"], "val": rfy["val"] - r9["val"], "src": "FY-9M"})

    out = direct_q + derived
    out.sort(key=lambda r: (r["filed"], r["end"]))
    return out


def fetch_prices() -> None:
    import yfinance as yf

    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    symbols = list(dict.fromkeys(US_PANEL_TICKERS + ["SPY", "^IRX"]))
    print(f"Downloading 10y+ daily prices for {len(symbols)} symbols ({START_DATE} .. {END_DATE})...")
    data = yf.download(
        symbols,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    saved = 0
    for sym in symbols:
        if sym not in close.columns:
            print(f"  [WARN] Missing price series for {sym}")
            continue
        s = close[sym].dropna()
        if len(s) < 250:
            print(f"  [WARN] Too few bars ({len(s)}) for {sym}")
            continue
        out_name = sym.replace("^", "IDX_") + ".csv"
        df_out = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in s.index], "close": s.values})
        df_out.to_csv(PRICE_DIR / out_name, index=False)
        saved += 1
    print(f"Saved {saved}/{len(symbols)} price CSVs -> {PRICE_DIR}")


def fetch_fundamentals(cik_map: dict[str, str]) -> None:
    FUND_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for idx, tkr in enumerate(US_PANEL_TICKERS, 1):
        out_path = FUND_DIR / f"{tkr}.json"
        if out_path.is_file() and out_path.stat().st_size > 200:
            ok += 1
            continue
        cik = cik_map.get(tkr)
        if not cik:
            print(f"  [SKIP] No SEC CIK for {tkr}")
            continue
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        payload = _http_json(url)
        if not payload:
            continue
        us_gaap = (payload.get("facts") or {}).get("us-gaap") or {}
        if not us_gaap:
            print(f"  [SKIP] No us-gaap facts for {tkr} (CIK {cik})")
            continue

        rev_rec = extract_tag_records(us_gaap, REVENUE_TAGS)
        gp_rec = extract_tag_records(us_gaap, GROSS_PROFIT_TAGS)
        cor_rec = extract_tag_records(us_gaap, COST_OF_REV_TAGS)
        ni_rec = extract_tag_records(us_gaap, NET_INCOME_TAGS)
        ocf_rec = extract_tag_records(us_gaap, OCF_TAGS)
        assets_rec = extract_tag_records(us_gaap, ASSETS_TAGS, is_instant=True)
        eps_rec = extract_tag_records(us_gaap, EPS_DILUTED_TAGS, unit_prefs=("USD/shares",))

        rev_q = derive_quarterly_flows(rev_rec)
        gp_q = derive_quarterly_flows(gp_rec)
        cor_q = derive_quarterly_flows(cor_rec)
        # If GrossProfit isn't directly reported, derive Revenue - CostOfRevenue causally
        if len(gp_q) < 12 and rev_q and cor_q:
            cor_map: dict[str, list[dict[str, Any]]] = {}
            for c in cor_q:
                cor_map.setdefault(c["end"], []).append(c)
            for rq in rev_q:
                cands = [c for c in cor_map.get(rq["end"], []) if c["filed"] <= rq["filed"]]
                if cands:
                    c_pick = max(cands, key=lambda x: x["filed"])
                    gp_q.append({"end": rq["end"], "filed": max(rq["filed"], c_pick["filed"]), "val": rq["val"] - c_pick["val"], "src": "R-C"})
            gp_q.sort(key=lambda r: (r["filed"], r["end"]))

        ni_q = derive_quarterly_flows(ni_rec)
        ocf_q = derive_quarterly_flows(ocf_rec)
        eps_q = [
            {"end": r["end"], "filed": r["filed"], "val": r["val"], "start": r["start"]}
            for r in eps_rec if r["kind"] == "Q"
        ]
        assets_i = [{"end": r["end"], "filed": r["filed"], "val": r["val"]} for r in assets_rec]

        summary = {
            "ticker": tkr,
            "cik": cik,
            "entity_name": payload.get("entityName"),
            "revenue_q": rev_q,
            "gross_profit_q": gp_q,
            "net_income_q": ni_q,
            "ocf_q": ocf_q,
            "assets": assets_i,
            "eps_diluted_q": eps_q,
        }
        out_path.write_text(json.dumps(summary), encoding="utf-8")
        ok += 1
        if idx % 20 == 0 or idx == len(US_PANEL_TICKERS):
            print(f"  [{idx}/{len(US_PANEL_TICKERS)}] Fetched SEC EDGAR fundamentals (ok={ok}, last={tkr}: rev_q={len(rev_q)}, gp_q={len(gp_q)}, ni_q={len(ni_q)}, ocf_q={len(ocf_q)})")
        time.sleep(0.14)  # Stay well under SEC 10 req/sec guideline
    print(f"Saved {ok}/{len(US_PANEL_TICKERS)} fundamental files -> {FUND_DIR}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fetch_prices()
    cik_map = load_sec_ticker_cik_map(OUT_DIR / "sec_ticker_cik_map.json")
    fetch_fundamentals(cik_map)


if __name__ == "__main__":
    main()
