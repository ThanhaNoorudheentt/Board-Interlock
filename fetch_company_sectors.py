#!/usr/bin/env python3
"""
Fetch sector classification from NSE Market Lens for every company in the board panel.
======================================================================================
Reads symbols from data/clean/nse_board_panel_*.csv (read-only, safe to run while the
board scraper is still working) and writes data/clean/company_sectors.csv.

SETUP: paste the Request URL from DevTools -> Network -> (the request whose Preview
shows data.sector) into LENS_API below, replacing the symbol with {symbol}.
Example shape:  https://marketlens.nseindia.com/api/<path>/{symbol}

    python fetch_sectors_lens.py --sample 10
    python fetch_sectors_lens.py --workers 3

Fields used (everything else in the response is ignored on purpose):
    data.sector     -> lens_sector     (finer level, e.g. "Petroleum Products")
    data.subSector  -> lens_subsector  (broader level, e.g. "Energy")
Do NOT use the financial fields from this endpoint; several looked wrong in the
Reliance sample (dma20, returnOnEquity, netProfit, patGrowth).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

import pandas as pd
from curl_cffi import requests as creq
from tqdm import tqdm

from nse_board_scraper import BASE_DIR, RAW_DIR, polite_sleep

log = logging.getLogger("sector_lens")

LENS_API = "https://marketlens.nseindia.com/api/stocks/{symbol}"   # <-- paste real URL here
CLEAN_DIR = BASE_DIR / "clean"
OUT_PATH = CLEAN_DIR / "company_sectors.csv"


def make_session() -> creq.Session:
    s = creq.Session(impersonate="chrome", timeout=20)
    s.headers.update({
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://marketlens.nseindia.com/",
    })
    return s


def panel_symbols() -> pd.DataFrame:
    frames = []
    for path in sorted(CLEAN_DIR.glob("nse_board_panel_*.csv")):
        year = int(path.stem.rsplit("_", 1)[1])
        df = pd.read_csv(path, usecols=["symbol"], dtype=str)
        df["symbol"] = df["symbol"].str.strip().str.upper()
        df["year"] = year
        frames.append(df.drop_duplicates())
    if not frames:
        raise SystemExit(f"No nse_board_panel_*.csv found in {CLEAN_DIR}")
    allrows = pd.concat(frames)
    return (allrows.groupby("symbol")["year"]
            .agg(first_year_in_panel="min", last_year_in_panel="max").reset_index())


def equity_list_metadata() -> pd.DataFrame:
    """Name, ISIN, listing date from the equity list already cached by the board scraper."""
    eq = pd.read_csv(RAW_DIR / "nse_equity_list.csv")
    eq.columns = [c.strip() for c in eq.columns]
    eq = eq.rename(columns={"SYMBOL": "symbol", "NAME OF COMPANY": "company_name",
                            "ISIN NUMBER": "isin", "DATE OF LISTING": "listing_date"})
    eq["symbol"] = eq["symbol"].astype(str).str.strip().str.upper()
    keep = [c for c in ("symbol", "company_name", "isin", "listing_date") if c in eq.columns]
    return eq[keep].drop_duplicates("symbol")


def fetch_sector(session: creq.Session, symbol: str, retries: int = 3) -> dict | None:
    cache = RAW_DIR / f"lens_{symbol.replace('/', '_')}.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("sector"):
            return cached

    url = LENS_API.format(symbol=quote(symbol, safe=""))
    for attempt in range(retries):
        try:
            r = session.get(url)
            if r.status_code == 200:
                body = r.json()
                data = body.get("data") if isinstance(body, dict) else None
                if data and data.get("sector"):
                    out = {"symbol": symbol, "sector": data.get("sector"),
                           "subSector": data.get("subSector"), "name": data.get("name")}
                    cache.write_text(json.dumps(out))      # never cache empty replies
                    polite_sleep()
                    return out
            elif r.status_code == 404:
                polite_sleep()
                return None          # genuinely unknown symbol, don't retry
            else:
                log.warning("[%s] HTTP %s: %s", symbol, r.status_code, r.text[:150])
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] attempt %d failed: %s", symbol, attempt + 1, exc)
        time.sleep(1.5 * (attempt + 1))
    polite_sleep()
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if "REPLACE_ME" in LENS_API:
        raise SystemExit("Edit LENS_API first: paste the Request URL from DevTools.")

    symbols = panel_symbols()
    if args.sample:
        symbols = symbols.head(args.sample)
    log.info("%d symbols in the panel", len(symbols))

    session = make_session()
    results: dict[str, dict | None] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_sector, session, s): s for s in symbols["symbol"]}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="sectors"):
            results[futures[fut]] = fut.result()

    rows = []
    for sym in symbols["symbol"]:
        info = results.get(sym) or {}
        rows.append({"symbol": sym, "lens_sector": info.get("sector"),
                     "lens_subsector": info.get("subSector"),
                     "sector_source": "NSE Market Lens (current classification)" if info else None,
                     "status": "ok" if info else "not_found"})
    out = (symbols.merge(equity_list_metadata(), on="symbol", how="left")
                  .merge(pd.DataFrame(rows), on="symbol", how="left"))
    out.to_csv(OUT_PATH, index=False)

    ok = (out["status"] == "ok").sum()
    print(f"\nWrote {OUT_PATH}\nClassified {ok} of {len(out)} symbols ({100 * ok / len(out):.1f}%)")
    miss = out[out["status"] != "ok"]
    if len(miss):
        print("\nNot classified, by last year seen in the panel:")
        print(miss["last_year_in_panel"].value_counts().sort_index().to_string())
    print("\nSubsector counts:")
    print(out["lens_subsector"].value_counts(dropna=False).head(25).to_string())


if __name__ == "__main__":
    main()