#!/usr/bin/env python3
"""
Fill remaining sectors from Cogencis iNVEST (NSE-linked quote pages).
=====================================================================
Run from the project folder, next to nse_board_scraper.py, AFTER fetch_sectors_bse.py
(re-running that script rebuilds company_sectors_final.csv and would drop these fills).

    python fetch_sectors_cogencis.py --sample 5
    python fetch_sectors_cogencis.py
    python fetch_sectors_cogencis.py --all --sample 100     # cross-check against Lens/BSE

INPUT   data/clean/company_sectors_final.csv   (rows with empty subsector_final are fetched)
OUTPUT  same file, updated in place, plus a one-time backup company_sectors_final.pre_cogencis.csv
CACHE   data/raw/cogencis_<SYMBOL>.json       (successes only; reruns resume)

PAGE    https://iinvest.cogencis.com/<ISIN>/symbol/ns/<SYMBOL>/<Company Name>?tab=overview
        The classification is embedded in the page's JSON:
            nse_sector_level_four_name -> cg_macro            (Macro-Economic Sector)
            nse_sector_level_two_name  -> cg_sector           (Sector)
            nse_sector_level_one_name  -> cg_industry         (Industry)
            nseSectorName              -> cg_basic_industry   (Basic Industry)
The page's own ISIN must equal the ISIN we asked for, otherwise the row is rejected.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

import pandas as pd
from curl_cffi import requests as creq
from tqdm import tqdm

from nse_board_scraper import BASE_DIR, RAW_DIR, polite_sleep

log = logging.getLogger("sector_cogencis")

PAGE = "https://iinvest.cogencis.com/{isin}/symbol/ns/{symbol}/{name}?tab=overview"
PAGE_NO_NAME = "https://iinvest.cogencis.com/{isin}/symbol/ns/{symbol}?tab=overview"
CLEAN_DIR = BASE_DIR / "clean"
FINAL = CLEAN_DIR / "company_sectors_final.csv"
BACKUP = CLEAN_DIR / "company_sectors_final.pre_cogencis.csv"

FIELDS = {"cg_macro": "nse_sector_level_four_name", "cg_sector": "nse_sector_level_two_name",
          "cg_industry": "nse_sector_level_one_name", "cg_basic_industry": "nseSectorName"}


def make_session() -> creq.Session:
    s = creq.Session(impersonate="chrome", timeout=30)
    s.headers.update({"Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
                      "Accept-Language": "en-US,en;q=0.9"})
    return s


def find_value(html: str, key: str) -> str | None:
    """First string value of a JSON key, whether embedded plainly or backslash-escaped."""
    for pat in (r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % re.escape(key),
                r'\\"%s\\"\s*:\s*\\"((?:(?!\\").)*?)\\"' % re.escape(key)):
        m = re.search(pat, html)
        if m:
            raw = m.group(1)
            try:
                val = json.loads('"' + raw + '"')
            except Exception:  # noqa: BLE001
                val = raw
            val = val.strip()
            if val:
                return val
    return None


def extract_levels(html: str) -> dict:
    out = {col: find_value(html, key) for col, key in FIELDS.items()}
    out["page_isin"] = (find_value(html, "isin") or "").upper() or None
    return out


def fetch_cogencis(session: creq.Session, symbol: str, isin: str, name: str,
                   retries: int = 3) -> dict | None:
    cache = RAW_DIR / f"cogencis_{symbol.replace('/', '_')}.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("cg_macro") and cached.get("isin") == isin:
            return cached

    urls = [PAGE.format(isin=isin, symbol=quote(symbol, safe=""), name=quote(name, safe="")),
            PAGE_NO_NAME.format(isin=isin, symbol=quote(symbol, safe=""))]
    for url in urls:
        for attempt in range(retries):
            try:
                r = session.get(url)
                if r.status_code == 200:
                    got = extract_levels(r.text)
                    if got["cg_macro"] and got["page_isin"] == isin:
                        out = {"symbol": symbol, "isin": isin,
                               **{c: got[c] for c in FIELDS}}
                        cache.write_text(json.dumps(out))
                        polite_sleep()
                        return out
                    if got["page_isin"] and got["page_isin"] != isin:
                        log.warning("[%s] ISIN mismatch: asked %s, page says %s", symbol, isin, got["page_isin"])
                        break
                    title = re.search(r"<title>(.*?)</title>", r.text, re.S)
                    log.warning("[%s] HTTP 200 but no classification: len=%d, has_nseSectorName=%s, "
                                "isin_on_page=%s, title=%r, url=%s", symbol, len(r.text),
                                "nseSectorName" in r.text, got["page_isin"],
                                title.group(1).strip()[:80] if title else None, url)
                    break                          # page loaded but no classification; try next URL form
                elif r.status_code == 404:
                    log.warning("[%s] HTTP 404 for %s", symbol, url)
                    break                          # definitive for this URL form
                else:
                    log.warning("[%s] HTTP %s", symbol, r.status_code)
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] attempt %d failed: %s", symbol, attempt + 1, exc)
            time.sleep(1.5 * (attempt + 1))
    polite_sleep()
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="fetch every company (cross-check mode)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = pd.read_csv(FINAL, dtype=str)
    df["isin"] = df["isin"].str.strip().str.upper()
    if not BACKUP.exists():
        shutil.copy(FINAL, BACKUP)

    todo = df if args.all else df[df["subsector_final"].isna()]
    todo = todo.dropna(subset=["isin", "company_name"])
    if args.sample:
        todo = todo.head(args.sample)
    log.info("%d companies to fetch", len(todo))

    session = make_session()
    results: dict[str, dict | None] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch_cogencis, session, r.symbol, r.isin, r.company_name): r.symbol
                for r in todo.itertuples()}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="cogencis"):
            results[futs[fut]] = fut.result()

    got = pd.DataFrame([v for v in results.values() if v])
    if got.empty:
        raise SystemExit("Nothing fetched; check the warnings above.")
    df = df.drop(columns=[c for c in FIELDS if c in df.columns]).merge(
        got[["symbol", *FIELDS]], on="symbol", how="left")

    fill = df["subsector_final"].isna() & df["cg_macro"].notna()
    known = set(df["lens_subsector"].dropna()) | set(df["bse_macro"].dropna())
    odd = sorted(set(df.loc[fill, "cg_macro"]) - known)
    if odd:
        log.warning("Cogencis macro labels not in the known label set (NOT applied): %s", odd)
        fill &= df["cg_macro"].isin(known)
    df.loc[fill, "subsector_final"] = df.loc[fill, "cg_macro"]
    df.loc[fill, "sector_source"] = "Cogencis iNVEST (NSE classification)"
    df.to_csv(FINAL, index=False)

    both = df.dropna(subset=["cg_macro"]).copy()
    both["ref"] = both["lens_subsector"].fillna(both["bse_macro"])
    both = both.dropna(subset=["ref"])
    if len(both):
        print(f"\nCogencis vs Lens/BSE agreement: {100 * (both['cg_macro'] == both['ref']).mean():.1f}% "
              f"({len(both)} companies with both)")
    print(f"\nWrote {FINAL} (backup: {BACKUP.name})")
    print(f"Filled from Cogencis: {int(fill.sum())}")
    print(f"Classified: {df['subsector_final'].notna().sum()} of {len(df)} "
          f"({100 * df['subsector_final'].notna().mean():.1f}%)")
    left = df[df["subsector_final"].isna()]
    print(f"Still unclassified: {len(left)}")
    if len(left):
        print(left[["symbol", "company_name", "last_year_in_panel"]].to_string(index=False))


if __name__ == "__main__":
    main()