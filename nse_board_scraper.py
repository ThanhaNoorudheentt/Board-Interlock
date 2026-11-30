"""
NSE Board Interlock Data Collector — local (VS Code) version
================================================================
Covers two of NSE's three governance-disclosure regimes:

  Regime B — "Corporate Governance" quarterly JSON filings
             (31-MAR-2020 through 31-DEC-2024, confirmed working)
  Regime C — "Integrated Filing - Governance" (31-MAR-2025 onward,
             replaced Regime B; served as structured HTML, not JSON)

A third regime (Annual Report PDFs, ~2010-2019) is out of scope for this
script — that requires a separate PDF-parsing pipeline, not a web scraper.

USAGE (from a terminal, inside your project's virtualenv):

    python nse_board_scraper.py --regime b --t1 31-MAR-2024 --t2 31-DEC-2024 --sample 10
    python nse_board_scraper.py --regime b --t1 31-MAR-2024 --t2 31-DEC-2024
    python nse_board_scraper.py --regime c --quarter 31-MAR-2025 --sample 10

SETUP (VS Code / local machine):

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
    pip install -r requirements.txt
    # Google Chrome must be installed on your system. Selenium >=4.6's
    # built-in Selenium Manager auto-downloads a matching chromedriver —
    # no manual driver setup needed, unlike the Colab version.

NOTE ON REGIME C: both the master-list endpoint (which quarters/companies
have an Integrated Filing) and the detail-page parser are now CONFIRMED
against live captured responses (Aug 2026). The master list is a separate
endpoint from Regime B's, not a reuse — see `RegimeC.MASTER_API`. One
caveat: the exact query-parameter set beyond symbol/issuer/integratedType
was inferred from the page URL pattern rather than a full captured request
URL, so if you see 400/404s specifically on `RegimeC.MASTER_API` (not on
the detail fetch), re-check DevTools for any missing param.

NOTE ON PARALLELISM: scraping is I/O-bound (waiting on NSE's servers), not
compute-bound, so extra CPU/GPU power (e.g. a DGX) does not meaningfully
speed this up. `--workers` controls a modest thread pool for the fast HTTP
calls only (Selenium itself stays single-instance, used only once to
bootstrap a trusted session). Keep --workers low (4-8) — going higher
mainly increases your risk of being soft-blocked, not your throughput.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from curl_cffi import requests as creq
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent / "data"
RAW_DIR = BASE_DIR / "raw"
CLEAN_DIR = BASE_DIR / "clean"
LOG_DIR = BASE_DIR / "logs"
for d in (RAW_DIR, CLEAN_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

MIN_DELAY, MAX_DELAY = 0.8, 2.0  # randomized delay between requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "scrape.log"),
        logging.StreamHandler(),  # also print to console, useful in VS Code
    ],
)
log = logging.getLogger("nse_scraper")


def polite_sleep():
    time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))


# ---------------------------------------------------------------------------
# Browser bootstrap (local Chrome — no Colab-specific install steps needed)
# ---------------------------------------------------------------------------

def make_driver(headless: bool = True) -> webdriver.Chrome:
    options = Options()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 "
        "(research project; contact: your_email@example.com)"
    )
    options.add_argument("--window-size=1366,900")
    # No explicit Service/driver path: Selenium Manager (built into
    # Selenium >=4.6) auto-detects your installed Chrome and downloads a
    # matching chromedriver. Just make sure Chrome itself is installed.
    driver = webdriver.Chrome(options=options)
    return driver


def selenium_cookies_to_requests(driver: webdriver.Chrome) -> creq.Session:
    """curl_cffi's impersonate='chrome' replicates a real Chrome TLS
    fingerprint, which is what actually gets you past NSE's Akamai bot
    protection (plain `requests` has a detectably different fingerprint
    even with a spoofed User-Agent header)."""
    s = creq.Session(impersonate="chrome", timeout=30)
    s.headers.update({
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
        "From": "your_email@example.com",  # transparent research contact
    })
    for c in driver.get_cookies():
        s.cookies.set(c["name"], c["value"])
    return s


class NSESession:
    """Shared session bootstrap used by both regime scrapers."""

    HOME = "https://www.nseindia.com"

    def __init__(self, driver: webdriver.Chrome):
        self.driver = driver
        self.driver.get(self.HOME)
        WebDriverWait(self.driver, 15).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )
        polite_sleep()
        self.session = selenium_cookies_to_requests(self.driver)
        # Selenium's Python client is NOT thread-safe -- concurrent
        # driver.get() calls from multiple worker threads corrupt the
        # connection (this is what caused "Connection pool is full").
        # Serialize all browser access through this lock.
        self._refresh_lock = threading.Lock()
        self._last_refresh = time.time()

    def refresh(self, target_url: Optional[str] = None):
        """Re-warm cookies via the real browser if the fast session's
        trust tokens have gone stale. Thread-safe: only one worker drives
        the browser at a time, and redundant near-simultaneous refresh
        requests from other threads are skipped (they'll just reuse the
        session the first thread just refreshed)."""
        with self._refresh_lock:
            if time.time() - self._last_refresh < 5:
                return  # another thread just refreshed; reuse that
            target_url = target_url or self.HOME
            try:
                self.driver.get(target_url)
                WebDriverWait(self.driver, 15).until(
                    EC.presence_of_element_located((By.TAG_NAME, "body"))
                )
                time.sleep(2)
                self.session = selenium_cookies_to_requests(self.driver)
                self._last_refresh = time.time()
                log.info("Session refreshed.")
            except TimeoutException:
                log.warning(f"Session refresh timed out on {target_url}")

    def get_equity_list(self) -> pd.DataFrame:
        cache = RAW_DIR / "nse_equity_list.csv"
        if cache.exists():
            return pd.read_csv(cache)
        url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
        for attempt in range(3):
            try:
                r = self.session.get(url, timeout=30)
                r.raise_for_status()
                cache.write_bytes(r.content)
                return pd.read_csv(cache)
            except Exception as e:
                log.warning(f"equity-list fetch attempt {attempt + 1} failed: {e}")
                time.sleep(2 * (attempt + 1))
                self.refresh()
        raise RuntimeError("Equity list fetch failed after 3 attempts.")


# ---------------------------------------------------------------------------
# REGIME B — Corporate Governance quarterly JSON (31-MAR-2020 to 31-DEC-2024)
# Confirmed working against live NSE responses.
# ---------------------------------------------------------------------------

class RegimeB:
    MASTER_API = (
        "https://www.nseindia.com/api/corporate-governance-master"
        "?index=equities&symbol={symbol}&issuer={issuer}"
    )
    DETAIL_API = "https://www.nseindia.com/api/corporate-governance?recId={rec_id}"

    def __init__(self, nse: NSESession):
        self.nse = nse

    @staticmethod
    def _date_to_iso(d) -> Optional[str]:
        if not d or str(d).strip() in ("-", ""):
            return None
        for fmt in ("%d-%b-%Y", "%d-%B-%Y"):
            try:
                return pd.to_datetime(d, format=fmt).strftime("%Y-%m-%d")
            except Exception:
                continue
        return None

    def get_filings_list(self, symbol: str, issuer_name: str) -> Optional[dict]:
        cache = RAW_DIR / f"b_master_{symbol}.json"
        if cache.exists():
            cached = json.loads(cache.read_text())
            if cached.get("data"):  # don't trust cached empty results
                return cached

        url = self.MASTER_API.format(symbol=symbol, issuer=requests.utils.quote(issuer_name))
        try:
            r = self.nse.session.get(url, timeout=10)
            if r.status_code != 200:
                self.nse.refresh(url)
                r = self.nse.session.get(url, timeout=10)
            data = r.json() if r.status_code == 200 else None
        except Exception as e:
            log.warning(f"[B] master fetch failed for {symbol}: {e}")
            data = None

        if data and data.get("data"):  # only cache non-empty results
            cache.write_text(json.dumps(data))
        polite_sleep()
        return data

    def get_detail(self, rec_id: str) -> Optional[dict]:
        cache = RAW_DIR / f"b_detail_{rec_id}.json"
        if cache.exists():
            return json.loads(cache.read_text())

        url = self.DETAIL_API.format(rec_id=rec_id)
        try:
            r = self.nse.session.get(url, timeout=10)
            if r.status_code != 200:
                self.nse.refresh(url)
                r = self.nse.session.get(url, timeout=10)
            data = r.json() if r.status_code == 200 else None
        except Exception as e:
            log.warning(f"[B] detail fetch failed for recId={rec_id}: {e}")
            data = None

        if data:
            cache.write_text(json.dumps(data))
        polite_sleep()
        return data

    def pick_record_id(self, filings: dict, target_quarter_end: str) -> Optional[str]:
        if not filings or "data" not in filings:
            return None
        for row in filings["data"]:
            if row.get("date") == target_quarter_end:
                return row.get("recordId")
        # fallback: nearest available quarter, but only if genuinely close
        # (guards against the "future date silently maps to old quarter" bug)
        try:
            target = pd.to_datetime(target_quarter_end, format="%d-%b-%Y")
            best, best_diff = None, None
            for row in filings["data"]:
                d = pd.to_datetime(row.get("date"), format="%d-%b-%Y", errors="coerce")
                if pd.isna(d):
                    continue
                diff = abs((d - target).days)
                if best_diff is None or diff < best_diff:
                    best, best_diff = row.get("recordId"), diff
            if best is not None and best_diff is not None:
                if best_diff > 120:  # >~4 months off is suspicious, warn loudly
                    log.warning(
                        f"[B] Target {target_quarter_end} is {best_diff} days from the "
                        f"nearest available filing — this smells like a wrong/future "
                        f"target date, not a genuine gap. Double-check before trusting "
                        f"this result."
                    )
                else:
                    log.info(f"[B] No exact match for {target_quarter_end}; using closest (recId={best})")
            return best
        except Exception:
            return None

    def get_board(self, symbol: str, issuer_name: str, target_quarter_end: str) -> Optional[list]:
        filings = self.get_filings_list(symbol, issuer_name)
        rec_id = self.pick_record_id(filings, target_quarter_end)
        if not rec_id:
            log.warning(f"[B] No filing found for {symbol} near {target_quarter_end}")
            return None
        data = self.get_detail(rec_id)
        if not data:
            return None
        try:
            board_list = data["cobod"][0]["data"]["CompositionBOD"]
        except (KeyError, IndexError, TypeError):
            log.warning(f"[B] Unexpected JSON shape for {symbol} (recId={rec_id})")
            return None

        records = []
        for d in board_list:
            records.append({
                "regime": "B",
                "symbol": symbol,
                "rec_id": rec_id,
                "title": d.get("title"),
                "director_name": d.get("directorName"),
                "din": d.get("din"),
                "category": d.get("category"),
                "dob": self._date_to_iso(d.get("dob")),
                "date_of_initial_appointment": self._date_to_iso(d.get("dateOfInitialAppo")),
                "date_of_current_appointment": self._date_to_iso(d.get("dateOfAppointment")),
                "date_of_cessation": self._date_to_iso(d.get("dateOfCessation")),
                "status": d.get("status"),
                "tenure_months": d.get("tenure"),
                "num_directorships": d.get("noOfDirShp"),
                "num_independent_directorships": d.get("noOfindpntDirShp"),
                "num_committee_memberships": d.get("noOfMemberships"),
                "num_committee_chairs": d.get("noOfChairperson"),
                "filing_quarter_end": target_quarter_end,
            })
        return records


# ---------------------------------------------------------------------------
# REGIME C — Integrated Filing - Governance (31-MAR-2025 onward)
# Detail-page parser is CONFIRMED (built from a real captured sample).
# Master-list resolver is UNVERIFIED — see docstring at top of file.
# ---------------------------------------------------------------------------

class RegimeC:
    # CONFIRMED (Aug 2026) via full DevTools capture — this was NOT the
    # `corporate-integrated-filing` path guessed earlier (that 404'd for
    # every request). Two params are required beyond symbol/issuer that
    # couldn't have been guessed from the page URL: `period_ended=all` and
    # the exact `type` string (note: "Filing-" then a space, no space
    # before the hyphen). Also paginated (page/size) -- kept generous
    # (size=100) since a handful of companies may exceed 20 filings.
    MASTER_API = (
        "https://www.nseindia.com/api/integrated-filing-results"
        "?index=equities&symbol={symbol}&issuer={issuer}"
        "&period_ended=all&type=Integrated%20Filing-%20Governance"
        "&page=1&size=100"
    )

    # CONFIRMED from captured sample: no separate detail-lookup call needed —
    # the master list's 'ixbrl' field IS the ready-to-fetch detail page URL.
    # This is actually simpler than Regime B's two-stage (master -> recordId
    # -> detail) flow.

    # Column order CONFIRMED from the captured board-composition table.
    BOARD_COLUMNS = [
        "title", "director_name", "pan", "din",
        "category_1", "category_2", "category_3", "dob",
        "is_disqualified", "disqualification_start", "disqualification_end",
        "disqualification_details", "current_status",
        "special_resolution_passed", "special_resolution_date",
        "date_of_initial_appointment", "date_of_reappointment", "date_of_cessation",
        "tenure_months", "num_directorships", "num_independent_directorships",
        "num_committee_memberships", "num_committee_chairs",
        "reason_for_cessation", "notes_no_pan", "notes_no_din",
    ]

    def __init__(self, nse: NSESession):
        self.nse = nse

    def get_filings_list(self, symbol: str, issuer_name: str) -> Optional[dict]:
        cache = RAW_DIR / f"c_master_{symbol}.json"
        if cache.exists():
            cached = json.loads(cache.read_text())
            if cached.get("data"):
                return cached

        url = self.MASTER_API.format(symbol=symbol, issuer=requests.utils.quote(issuer_name))
        try:
            r = self.nse.session.get(url, timeout=10)
            if r.status_code != 200:
                log.warning(f"[C] master fetch got status {r.status_code} for {symbol}. "
                            f"URL: {url} | Response (first 300 chars): {r.text[:300]!r}")
                self.nse.refresh(url)
                r = self.nse.session.get(url, timeout=10)
                if r.status_code != 200:
                    log.warning(f"[C] master fetch STILL failing after refresh for {symbol}: "
                                f"status {r.status_code}, body: {r.text[:300]!r}")
            data = r.json() if r.status_code == 200 else None
        except Exception as e:
            log.warning(f"[C] master fetch failed for {symbol}: {e}")
            data = None

        if data and data.get("data"):
            cache.write_text(json.dumps(data))
        polite_sleep()
        return data

    def get_detail_html(self, detail_url: str, cache_key: str) -> Optional[str]:
        cache = RAW_DIR / f"c_detail_{cache_key}.html"
        if cache.exists():
            return cache.read_text()
        try:
            r = self.nse.session.get(detail_url, timeout=15)
            if r.status_code != 200:
                self.nse.refresh(detail_url)
                r = self.nse.session.get(detail_url, timeout=15)
            html = r.text if r.status_code == 200 else None
        except Exception as e:
            log.warning(f"[C] detail HTML fetch failed for {detail_url}: {e}")
            html = None

        if html:
            cache.write_text(html)
        polite_sleep()
        return html

    @staticmethod
    def _date_to_iso(d) -> Optional[str]:
        if not d or str(d).strip() in ("-", ""):
            return None
        try:
            return pd.to_datetime(d, format="%d-%b-%Y").strftime("%Y-%m-%d")
        except Exception:
            return None

    def parse_board_table(self, html: str, symbol: str, filing_quarter_end: str) -> list:
        """CONFIRMED parser, built from the real captured HTML structure.
        Locates the 'Composition of Board of Directors' table and extracts
        each director row using the fixed column order confirmed above."""
        soup = BeautifulSoup(html, "lxml")
        records = []

        # The board table's data rows are the <tr> elements whose first
        # cell is <th class="firstColumn">N</th> (a row number), inside
        # the section following the "I. Composition of Board of Directors"
        # heading. We find all such rows document-wide, then filter out
        # any that don't have enough cells to be a board row (committee
        # tables also use "firstColumn" but have far fewer columns).
        candidate_rows = soup.select("tr")
        for row in candidate_rows:
            row_num_cell = row.find("th", class_="firstColumn")
            if not row_num_cell:
                continue
            cells = row.find_all("td")
            if len(cells) != len(self.BOARD_COLUMNS):
                continue  # not a board-composition row (likely a committee row)

            values = [c.get_text(strip=True) for c in cells]
            record = dict(zip(self.BOARD_COLUMNS, values))

            # normalize dates
            for date_field in ("dob", "date_of_initial_appointment",
                                "date_of_reappointment", "date_of_cessation",
                                "disqualification_start", "disqualification_end",
                                "special_resolution_date"):
                record[date_field] = self._date_to_iso(record.get(date_field))

            record["regime"] = "C"
            record["symbol"] = symbol
            record["filing_quarter_end"] = filing_quarter_end
            records.append(record)

        return records

    def get_board(self, symbol: str, issuer_name: str, target_quarter_end: str) -> Optional[list]:
        filings = self.get_filings_list(symbol, issuer_name)
        if not filings or not filings.get("data"):
            log.warning(f"[C] No filings list for {symbol}")
            return None

        # CONFIRMED field names: quarter-end is 'qe_Date', detail page URL
        # is directly in 'ixbrl' — no separate ID-lookup call needed here,
        # unlike Regime B's two-stage flow.
        match = next((row for row in filings["data"] if row.get("qe_Date") == target_quarter_end), None)
        if not match:
            available = [row.get("qe_Date") for row in filings["data"]]
            log.warning(f"[C] No filing found for {symbol} at {target_quarter_end} "
                        f"(available: {available})")
            return None

        detail_url = match.get("ixbrl")
        if not detail_url:
            log.warning(f"[C] No 'ixbrl' URL in filing row for {symbol} — "
                        f"row keys: {list(match.keys())}")
            return None

        html = self.get_detail_html(detail_url, cache_key=f"{symbol}_{target_quarter_end}")
        if not html:
            return None

        return self.parse_board_table(html, symbol, target_quarter_end)


def scrape_single_snapshot(nse: NSESession, companies: pd.DataFrame, scraper,
                            target_date: str, regime_label: str, workers: int) -> pd.DataFrame:
    """Shared single-snapshot scraping logic used by both scrape_regime_b/c
    and scrape_march_panel, so the two code paths can't drift apart."""
    def fetch(row):
        return scraper.get_board(row["SYMBOL"], row["NAME OF COMPANY"], target_date)

    all_records = []
    consecutive_empty = 0
    rows = list(companies.iterrows())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, row): row["SYMBOL"] for _, row in rows}
        for fut in tqdm(as_completed(futures), total=len(futures),
                         desc=f"Regime {regime_label} ({target_date})"):
            symbol = futures[fut]
            try:
                recs = fut.result()
            except Exception as e:
                log.warning(f"[{regime_label}] worker error for {symbol}: {e}")
                recs = None
            if recs:
                all_records.extend(recs)
                consecutive_empty = 0
            else:
                consecutive_empty += 1
            if consecutive_empty >= 15:
                log.warning("15 consecutive empty results — possible soft-block. "
                            "Pausing 90s and refreshing session.")
                time.sleep(90)
                nse.refresh()
                consecutive_empty = 0
    return pd.DataFrame(all_records)


def scrape_march_panel(nse: NSESession, companies: pd.DataFrame,
                        start_year: int, end_year: int, workers: int) -> dict:
    """Pulls one 31-MAR snapshot per fiscal year across start_year..end_year,
    automatically routing each year to Regime B (<=2024) or Regime C (>=2025)
    -- Regime B's last quarter is 31-DEC-2024; Regime C begins 31-MAR-2025.
    Writes one CSV per year: data/clean/nse_board_panel_<year>.csv, and
    skips re-scraping a year if that file already exists (idempotent —
    safe to re-run after an interruption without redoing finished years)."""
    scraper_b = RegimeB(nse)
    scraper_c = RegimeC(nse)

    # Reuse data you've already scraped under different filenames from
    # earlier in the project, instead of re-scraping ~2,000 companies:
    #   - 31-MAR-2024 was already pulled as your original t1 (regimeB_board_t1.csv)
    #   - 31-MAR-2025 was already pulled as regimeC_board_31_MAR_2025.csv
    LEGACY_FILE_MAP = {
        2024: CLEAN_DIR / "regimeB_board_t1.csv",
        2025: CLEAN_DIR / "regimeC_board_31_MAR_2025.csv",
    }

    results = {}
    for year in range(start_year, end_year + 1):
        target_date = f"31-MAR-{year}"
        out_path = CLEAN_DIR / f"nse_board_panel_{year}.csv"

        if out_path.exists():
            log.info(f"{year}: {out_path.name} already exists, skipping (delete it to re-scrape)")
            results[year] = pd.read_csv(out_path)
            continue

        legacy_path = LEGACY_FILE_MAP.get(year)
        if legacy_path and legacy_path.exists():
            log.info(f"{year}: reusing already-scraped {legacy_path.name} instead of re-scraping")
            df = pd.read_csv(legacy_path)
            df.to_csv(out_path, index=False)  # also save under the panel naming convention
            results[year] = df
            continue

        # Regime B covers 31-MAR-2020 through 31-DEC-2024; Regime C takes
        # over from 31-MAR-2025 onward.
        if year <= 2024:
            scraper, label = scraper_b, "B"
        else:
            scraper, label = scraper_c, "C"

        df = scrape_single_snapshot(nse, companies, scraper, target_date, label, workers)
        df.to_csv(out_path, index=False)
        log.info(f"{year} ({label}, {target_date}): {len(df)} records, "
                  f"{df['symbol'].nunique() if not df.empty else 0} companies -> {out_path.name}")
        results[year] = df

    return results


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def scrape_regime_b(nse: NSESession, companies: pd.DataFrame,
                     t1: str, t2: str, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    scraper = RegimeB(nse)
    df_t1 = scrape_single_snapshot(nse, companies, scraper, t1, "B", workers)
    df_t1.to_csv(CLEAN_DIR / "regimeB_board_t1.csv", index=False)
    df_t2 = scrape_single_snapshot(nse, companies, scraper, t2, "B", workers)
    df_t2.to_csv(CLEAN_DIR / "regimeB_board_t2.csv", index=False)
    return df_t1, df_t2


def scrape_regime_c(nse: NSESession, companies: pd.DataFrame,
                     quarter: str, workers: int) -> pd.DataFrame:
    scraper = RegimeC(nse)
    df = scrape_single_snapshot(nse, companies, scraper, quarter, "C", workers)
    df.to_csv(CLEAN_DIR / f"regimeC_board_{quarter.replace('-', '_')}.csv", index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description="NSE board interlock data collector")
    parser.add_argument("--regime", choices=["b", "c", "panel"], required=True,
                         help="'panel' pulls one 31-MAR snapshot per year across "
                              "--start-year..--end-year, auto-routing each year to "
                              "the correct regime.")
    parser.add_argument("--t1", help="Regime B: t1 quarter end, e.g. 31-MAR-2024")
    parser.add_argument("--t2", help="Regime B: t2 quarter end, e.g. 31-DEC-2024")
    parser.add_argument("--quarter", help="Regime C: target quarter end, e.g. 31-MAR-2025")
    parser.add_argument("--start-year", type=int, default=2020,
                         help="Panel mode: first fiscal year's 31-MAR snapshot")
    parser.add_argument("--end-year", type=int, default=2026,
                         help="Panel mode: last fiscal year's 31-MAR snapshot")
    parser.add_argument("--sample", type=int, default=None,
                         help="Limit to first N companies (test run)")
    parser.add_argument("--workers", type=int, default=6,
                         help="Parallel HTTP workers (keep modest — see module docstring)")
    parser.add_argument("--headless", action="store_true", default=True)
    args = parser.parse_args()

    driver = make_driver(headless=args.headless)
    try:
        nse = NSESession(driver)
        companies = nse.get_equity_list()
        log.info(f"{len(companies)} companies in universe")

        if args.sample:
            companies = companies.head(args.sample)
            log.info(f"Sampling first {args.sample} companies for this run")

        if args.regime == "b":
            if not args.t1 or not args.t2:
                parser.error("--regime b requires --t1 and --t2")
            df_t1, df_t2 = scrape_regime_b(nse, companies, args.t1, args.t2, args.workers)
            print(f"Done. t1: {len(df_t1)} records, t2: {len(df_t2)} records")

        elif args.regime == "c":
            if not args.quarter:
                parser.error("--regime c requires --quarter")
            df = scrape_regime_c(nse, companies, args.quarter, args.workers)
            print(f"Done. {len(df)} records for {args.quarter}")

        elif args.regime == "panel":
            results = scrape_march_panel(nse, companies, args.start_year, args.end_year, args.workers)
            print("\nDone. Panel summary:")
            for year, df in sorted(results.items()):
                n_companies = df['symbol'].nunique() if not df.empty else 0
                print(f"  31-MAR-{year}: {len(df)} records, {n_companies} companies")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()