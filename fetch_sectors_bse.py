#!/usr/bin/env python3
"""
Fill missing sectors from BSE (4-level classification), joined on ISIN.
=======================================================================
Run from the project folder, next to nse_board_scraper.py.

    python fetch_sectors_bse.py --sample 10
    python fetch_sectors_bse.py --index-check missing_sectors_index_match_check.csv

HOW IT WORKS
  1. Downloads BSE's full securities list (ISIN -> scrip code) from the same API the
     "List of Securities" page uses; cached in data/raw/bse_scrip_list_<status>.json.
  2. For every company NOT classified by Market Lens, looks up its scrip code by ISIN and
     fetches BSE's four-level classification (cached per company; reruns resume).
  3. Optionally fills rows from your index-constituent match file (exact matches only).
  4. Writes data/clean/company_sectors_final.csv, leaving company_sectors.csv untouched.

BSE endpoints (from DevTools):
    list : https://api.bseindia.com/BseIndiaAPI/api/ListofScripData_new/w?Group=&Scripcode=&segment=Equity&status=<Status>&scripName=
    quote: https://api.bseindia.com/BseIndiaAPI/api/ComHeadernew_par/w?quotetype=&scripcode=<code>&seriesid=
Field mapping on the quote reply (matches the popup on the BSE quote page):
    Sector -> bse_macro, IndustryNew -> bse_sector, IGroup -> bse_industry, ISubGroup -> bse_basic_industry

Use --statuses "Active,Suspended" to also try other statuses (value names unverified;
a status that returns nothing is skipped with a warning). Use --scrips <csv> to supply
your own ISIN/scrip-code file instead of the API.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from curl_cffi import requests as creq
from tqdm import tqdm

from nse_board_scraper import BASE_DIR, RAW_DIR, polite_sleep

log = logging.getLogger("sector_bse")

LIST_API = ("https://api.bseindia.com/BseIndiaAPI/api/ListofScripData_new/w"
            "?Group=&Scripcode=&segment=Equity&status={status}&scripName=")
QUOTE_API = ("https://api.bseindia.com/BseIndiaAPI/api/ComHeadernew_par/w"
             "?quotetype=&scripcode={code}&seriesid=")
CLEAN_DIR = BASE_DIR / "clean"
IN_PATH = CLEAN_DIR / "company_sectors.csv"
OUT_PATH = CLEAN_DIR / "company_sectors_final.csv"


def make_session() -> creq.Session:
    s = creq.Session(impersonate="chrome", timeout=60)
    s.headers.update({
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.bseindia.com/",
        "Origin": "https://www.bseindia.com",
    })
    return s


def rows_from_reply(body) -> list[dict]:
    if isinstance(body, list):
        return body
    if isinstance(body, dict):
        for k in ("Table", "data", "Data"):
            if isinstance(body.get(k), list):
                return body[k]
        for v in body.values():
            if isinstance(v, list):
                return v
    return []


def scrip_map_from_rows(rows: list[dict]) -> dict[str, str]:
    keys = list(rows[0].keys())
    k_isin = next((k for k in keys if re.search(r"isin", k, re.I)), None)
    k_code = next((k for k in keys if re.fullmatch(r"scrip_?cd|scrip_?code|security_?code|scripcode", k, re.I)), None)
    if not k_isin or not k_code:
        raise SystemExit(f"Could not find ISIN / scrip-code fields in the BSE list. Fields are: {keys}")
    return {str(r[k_isin]).strip().upper(): str(r[k_code]).strip()
            for r in rows if r.get(k_isin) and r.get(k_code)}


def fetch_scrip_list(session: creq.Session, statuses: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for status in statuses:
        cache = RAW_DIR / f"bse_scrip_list_{status.lower()}.json"
        rows: list[dict] = []
        if cache.exists():
            rows = json.loads(cache.read_text())
        if not rows:
            for attempt in range(3):
                try:
                    r = session.get(LIST_API.format(status=status))
                    if r.status_code == 200:
                        rows = rows_from_reply(r.json())
                        if rows:
                            cache.write_text(json.dumps(rows))
                            break
                    else:
                        log.warning("[list:%s] HTTP %s: %s", status, r.status_code, r.text[:150])
                except Exception as exc:  # noqa: BLE001
                    log.warning("[list:%s] attempt %d failed: %s", status, attempt + 1, exc)
                time.sleep(2 * (attempt + 1))
        if not rows:
            log.warning("BSE list for status=%s returned nothing; skipping", status)
            continue
        log.info("BSE list status=%s: %d securities", status, len(rows))
        for isin, code in scrip_map_from_rows(rows).items():
            mapping.setdefault(isin, code)        # earlier status wins
    if not mapping:
        raise SystemExit("No BSE securities list could be fetched. Check the errors above.")
    return mapping


def load_scrip_csv(path: str) -> dict[str, str]:
    try:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, dtype=str, encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    low = {c.lower().replace("_", " "): c for c in df.columns}
    isin_col = next((low[k] for k in low if "isin" in k), None)
    code_col = next((low[k] for k in low if k in ("security code", "scrip code", "scripcode", "securitycode", "scrip cd")), None)
    if not isin_col or not code_col:
        raise SystemExit(f"Could not find ISIN / scrip-code columns in {path}. Columns: {list(df.columns)}")
    df = df[[isin_col, code_col]].dropna()
    return dict(zip(df[isin_col].str.strip().str.upper(), df[code_col].str.strip()))


def pick(d: dict, key: str):
    for k, v in d.items():
        if k.lower() == key.lower():
            return (v or "").strip() or None
    return None


def fetch_bse(session: creq.Session, code: str, isin: str, retries: int = 3) -> dict | None:
    cache = RAW_DIR / f"bse_{code}.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("bse_macro") and cached.get("isin", "").upper() == isin:
            return cached

    url = QUOTE_API.format(code=code)
    for attempt in range(retries):
        try:
            r = session.get(url)
            if r.status_code == 200:
                body = r.json()
                if isinstance(body, list):
                    body = body[0] if body else {}
                got_isin = (pick(body, "ISIN") or "").upper()
                macro = pick(body, "Sector")
                if macro and got_isin == isin:
                    out = {"isin": isin, "bse_code": code, "bse_macro": macro,
                           "bse_sector": pick(body, "IndustryNew"),
                           "bse_industry": pick(body, "IGroup"),
                           "bse_basic_industry": pick(body, "ISubGroup")}
                    cache.write_text(json.dumps(out))
                    polite_sleep()
                    return out
                if got_isin and got_isin != isin:
                    log.warning("[%s] ISIN mismatch: asked %s, got %s", code, isin, got_isin)
                    return None
            else:
                log.warning("[%s] HTTP %s: %s", code, r.status_code, r.text[:150])
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] attempt %d failed: %s", code, attempt + 1, exc)
        time.sleep(1.5 * (attempt + 1))
    polite_sleep()
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="fetch every company, not just the Lens gaps")
    ap.add_argument("--statuses", default="Active", help='comma-separated, e.g. "Active,Suspended"')
    ap.add_argument("--scrips", default=None, help="optional CSV with ISIN + scrip code (skips the list API)")
    ap.add_argument("--index-check", default=None,
                    help="missing_sectors_index_match_check.csv; fills exact index matches")
    ap.add_argument("--manual", default=None,
                    help="CSV with columns symbol,subsector (hand-filled); applied last")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    base = pd.read_csv(IN_PATH, dtype=str)
    base["isin"] = base["isin"].str.strip().str.upper()
    session = make_session()
    scrip = (load_scrip_csv(args.scrips) if args.scrips
             else fetch_scrip_list(session, [s.strip() for s in args.statuses.split(",") if s.strip()]))

    gaps = base if args.all else base[base["status"] != "ok"]
    gaps = gaps.dropna(subset=["isin"])
    no_code = gaps[~gaps["isin"].isin(scrip)]
    todo = gaps[gaps["isin"].isin(scrip)]
    log.info("%d to fetch; %d have no BSE scrip code (likely delisted/suspended)", len(todo), len(no_code))
    if args.sample:
        todo = todo.head(args.sample)

    results: dict[str, dict | None] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fetch_bse, session, scrip[i], i): i for i in todo["isin"]}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="bse"):
            results[futs[fut]] = fut.result()

    bse = pd.DataFrame([v for v in results.values() if v])
    if bse.empty:
        raise SystemExit("No BSE rows fetched; check the errors above.")
    out = base.merge(bse, on="isin", how="left")

    out["index_macro"] = None
    if args.index_check:
        chk = pd.read_csv(args.index_check, dtype=str)
        chk = chk[(chk["match_type"] == "exact_normalized") & chk["index_macro_sector"].notna()]
        out["index_macro"] = out["isin"].map(dict(zip(chk["isin"].str.upper(), chk["index_macro_sector"])))

    out["manual_macro"] = None
    out["manual_source"] = None
    if args.manual:
        man = pd.read_csv(args.manual, dtype=str).dropna(subset=["subsector"])
        man["symbol"] = man["symbol"].str.strip().str.upper()
        man["subsector"] = man["subsector"].str.strip()
        man = man[man["subsector"] != ""]
        known = set(out["lens_subsector"].dropna()) | set(out["bse_macro"].dropna())
        bad = man[~man["subsector"].isin(known)]
        if len(bad):
            log.warning("Manual labels not in the known 12-label set (check spelling): %s",
                        bad[["symbol", "subsector"]].values.tolist())
        out["manual_macro"] = out["symbol"].map(dict(zip(man["symbol"], man["subsector"])))
        if "source" in man.columns:
            out["manual_source"] = out["symbol"].map(dict(zip(man["symbol"], man["source"])))

    out["subsector_final"] = (out["lens_subsector"].fillna(out["bse_macro"])
                              .fillna(out["index_macro"]).fillna(out["manual_macro"]))
    src = out["sector_source"].where(out["lens_subsector"].notna(), None)
    src = src.where(src.notna() | out["bse_macro"].isna(), "BSE (via ISIN)")
    src = src.where(src.notna() | out["index_macro"].isna(), "Index constituent file")
    src = src.where(src.notna() | out["manual_macro"].isna(), out["manual_source"].fillna("Manual lookup"))
    out["sector_source"] = src
    out.to_csv(OUT_PATH, index=False)

    n = len(out)
    print(f"\nWrote {OUT_PATH}")
    print(f"Classified: {out['subsector_final'].notna().sum()} of {n} "
          f"({100 * out['subsector_final'].notna().mean():.1f}%)")
    print(out["sector_source"].value_counts(dropna=False).to_string())
    both = out.dropna(subset=["lens_subsector", "bse_macro"])
    if len(both):
        print(f"\nLens vs BSE agreement ({len(both)} companies with both): "
              f"{100 * (both['lens_subsector'] == both['bse_macro']).mean():.1f}%")
    print("\nBSE macro labels not present among Lens labels (taxonomy check):",
          sorted(set(out["bse_macro"].dropna()) - set(out["lens_subsector"].dropna())))
    print("\nSubsector counts:")
    print(out["subsector_final"].value_counts(dropna=False).to_string())
    left = out[out["subsector_final"].isna()]
    print(f"\nStill unclassified: {len(left)}")
    if len(left):
        print(left["last_year_in_panel"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()