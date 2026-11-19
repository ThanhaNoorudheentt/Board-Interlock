"""
Regime A — Annual Report Downloader (2010-2020 pre-digitization era)
========================================================================
Downloads annual report PDF/ZIP files from NSE's Annual Report archive
for the target pre-2020 years. This is STAGE 1 of Regime A (download).
STAGE 2 (locating and parsing the Corporate Governance section inside
each PDF) is a separate script -- see extract_governance_section.py --
built only once we have real downloaded PDFs to inspect, since format
varies by company and by year in ways that can't be guessed in advance.

CRITICAL — endpoint confirmed (Aug 2026) via DevTools capture:
    GET https://www.nseindia.com/api/annual-reports?index=equities&symbol=RELIANCE
Simpler than the guessed version: no `issuer` parameter needed, just
`symbol`. Response confirmed to go back to fromYr=2009 for long-listed
companies, matching Regime A's target range. Older years (pre-2023) are
ZIP files; recent years are direct PDFs -- both handled below.

USAGE:
    python download_annual_reports.py --from-year 2010 --to-year 2020 --sample 10
    python download_annual_reports.py --from-year 2010 --to-year 2020

SETUP: same venv/requirements as nse_board_scraper.py, plus:
    pip install pypdf --break-system-packages   # or add to requirements.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from curl_cffi import requests as creq
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from tqdm import tqdm

BASE_DIR = Path(__file__).parent / "data"
CLEAN_DIR = BASE_DIR / "clean"
RAW_DIR = BASE_DIR / "raw"
AR_DIR = BASE_DIR / "raw" / "annual_reports"
LOG_DIR = BASE_DIR / "logs"
for d in (RAW_DIR, AR_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

MIN_DELAY, MAX_DELAY = 1.0, 2.5  # annual report files are large -- gentler pacing

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / "regime_a.log"), logging.StreamHandler()],
)
log = logging.getLogger("regime_a")


def polite_sleep():
    time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))


# ---------------------------------------------------------------------------
# Browser bootstrap (identical pattern to nse_board_scraper.py)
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
    driver = webdriver.Chrome(options=options)
    return driver


def selenium_cookies_to_requests(driver: webdriver.Chrome) -> creq.Session:
    s = creq.Session(impersonate="chrome", timeout=60)  # longer timeout: PDFs are large
    s.headers.update({
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
        "From": "your_email@example.com",
    })
    for c in driver.get_cookies():
        s.cookies.set(c["name"], c["value"])
    return s


class NSESession:
    HOME = "https://www.nseindia.com"

    def __init__(self, driver: webdriver.Chrome):
        self.driver = driver
        self.driver.get(self.HOME)
        WebDriverWait(self.driver, 15).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        polite_sleep()
        self.session = selenium_cookies_to_requests(self.driver)

    def refresh(self, target_url: Optional[str] = None):
        target_url = target_url or self.HOME
        try:
            self.driver.get(target_url)
            WebDriverWait(self.driver, 15).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
            time.sleep(2)
            self.session = selenium_cookies_to_requests(self.driver)
            log.info("Session refreshed.")
        except TimeoutException:
            log.warning(f"Session refresh timed out on {target_url}")

    def get_equity_list(self) -> pd.DataFrame:
        cache = RAW_DIR / "nse_equity_list.csv"
        if cache.exists():
            return pd.read_csv(cache)
        url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
        r = self.session.get(url, timeout=30)
        r.raise_for_status()
        cache.write_bytes(r.content)
        return pd.read_csv(cache)


# ---------------------------------------------------------------------------
# Regime A: Annual Report list + download
# ---------------------------------------------------------------------------

class RegimeA:
    # CONFIRMED (Aug 2026): no issuer param needed, unlike Regimes B/C.
    MASTER_API = "https://www.nseindia.com/api/annual-reports?index=equities&symbol={symbol}"

    def __init__(self, nse: NSESession):
        self.nse = nse

    def get_report_list(self, symbol: str) -> Optional[dict]:
        cache = RAW_DIR / f"a_master_{symbol}.json"
        if cache.exists():
            cached = json.loads(cache.read_text())
            if cached.get("data"):
                return cached

        url = self.MASTER_API.format(symbol=symbol)
        try:
            r = self.nse.session.get(url, timeout=15)
            if r.status_code != 200:
                log.warning(f"master fetch got status {r.status_code} for {symbol}. "
                            f"URL: {url} | Response (first 200 chars): {r.text[:200]!r}")
                self.nse.refresh(url)
                r = self.nse.session.get(url, timeout=15)
            data = r.json() if r.status_code == 200 else None
        except Exception as e:
            log.warning(f"master fetch failed for {symbol}: {e}")
            data = None

        if data and data.get("data"):
            cache.write_text(json.dumps(data))
        polite_sleep()
        return data

    def download_report(self, file_url: str, symbol: str, from_yr: str, to_yr: str) -> Optional[Path]:
        """Downloads the PDF/ZIP for one company-year. If it's a ZIP, extracts
        the first PDF found inside it. Returns the path to the usable PDF,
        or None on failure."""
        ext = ".zip" if file_url.lower().endswith(".zip") else ".pdf"
        raw_path = AR_DIR / f"{symbol}_{from_yr}_{to_yr}{ext}"
        pdf_path = AR_DIR / f"{symbol}_{from_yr}_{to_yr}.pdf"

        if pdf_path.exists():
            return pdf_path  # already downloaded and extracted

        if not raw_path.exists():
            try:
                r = self.nse.session.get(file_url, timeout=60)
                if r.status_code != 200:
                    log.warning(f"Download failed ({r.status_code}) for {symbol} {from_yr}-{to_yr}: {file_url}")
                    return None
                raw_path.write_bytes(r.content)
            except Exception as e:
                log.warning(f"Download error for {symbol} {from_yr}-{to_yr}: {e}")
                return None
            polite_sleep()

        if ext == ".zip":
            # Check if the server actually sent a PDF despite the .zip filename
            try:
                with open(raw_path, "rb") as f:
                    magic = f.read(4)
                if magic.startswith(b"%PDF"):
                    raw_path.replace(pdf_path)
                    return pdf_path
            except Exception as e:
                log.warning(f"Error inspecting {raw_path}: {e}")

            try:
                with zipfile.ZipFile(raw_path) as z:
                    pdf_names = [n for n in z.namelist() if n.lower().endswith(".pdf")]
                    if not pdf_names:
                        log.warning(f"No PDF found inside ZIP for {symbol} {from_yr}-{to_yr}")
                        return None
                    # take the largest PDF in the archive (usually the actual
                    # annual report; smaller ones can be cover letters etc.)
                    largest = max(pdf_names, key=lambda n: z.getinfo(n).file_size)
                    with z.open(largest) as src, open(pdf_path, "wb") as dst:
                        dst.write(src.read())
            except (zipfile.BadZipFile, OSError, Exception) as e:
                log.warning(f"Corrupt or unreadable ZIP for {symbol} {from_yr}-{to_yr}: {e}")
                return None
            return pdf_path
        else:
            raw_path.replace(pdf_path)
            return pdf_path

    def process_company(self, symbol: str, from_year: int, to_year: int) -> list:
        """Returns a list of dicts describing what was downloaded (or why
        not) for this company across the target year range -- used to
        build a manifest for Stage 2."""
        report_list = self.get_report_list(symbol)
        if not report_list or not report_list.get("data"):
            return [{"symbol": symbol, "status": "no_report_list"}]

        results = []
        for row in report_list["data"]:
            try:
                fy_start = int(row.get("fromYr"))
            except (TypeError, ValueError):
                continue
            if not (from_year <= fy_start <= to_year):
                continue

            file_url = row.get("fileName") or row.get("attachment")
            if not file_url:
                results.append({"symbol": symbol, "from_yr": row.get("fromYr"),
                                 "to_yr": row.get("toYr"), "status": "no_file_url"})
                continue

            pdf_path = self.download_report(file_url, symbol, row.get("fromYr"), row.get("toYr"))
            results.append({
                "symbol": symbol,
                "from_yr": row.get("fromYr"),
                "to_yr": row.get("toYr"),
                "source_url": file_url,
                "pdf_path": str(pdf_path) if pdf_path else None,
                "status": "downloaded" if pdf_path else "download_failed",
            })
        return results


def main():
    parser = argparse.ArgumentParser(description="Regime A annual report downloader")
    parser.add_argument("--from-year", type=int, default=2009,
                         help="Report fiscal-year-start filter (fromYr in the API). "
                              "Default 2009 captures the FY2009-10 report, the earliest "
                              "confirmed available (see project report Section 7).")
    parser.add_argument("--to-year", type=int, default=2019,
                         help="Default 2019 captures FY2019-20, the last pre-Regime-B year "
                              "(Regime B begins at the 31-MAR-2020 quarter).")
    parser.add_argument("--sample", type=int, default=None)
    args = parser.parse_args()

    driver = make_driver()
    try:
        nse = NSESession(driver)
        companies = nse.get_equity_list()
        if args.sample:
            companies = companies.head(args.sample)
            log.info(f"Sampling first {args.sample} companies")

        regime_a = RegimeA(nse)
        manifest = []
        manifest_file = CLEAN_DIR / "regimeA_download_manifest.csv"
        for i, (_, row) in enumerate(tqdm(companies.iterrows(), total=len(companies), desc="Regime A downloads")):
            manifest.extend(
                regime_a.process_company(row["SYMBOL"], args.from_year, args.to_year)
            )
            if (i + 1) % 25 == 0 and manifest:
                pd.DataFrame(manifest).to_csv(manifest_file, index=False)

        manifest_df = pd.DataFrame(manifest)
        manifest_df.to_csv(manifest_file, index=False)

        print("\nDone.")
        print(manifest_df["status"].value_counts() if not manifest_df.empty else "No results.")
        print(f"\nManifest written to {CLEAN_DIR / 'regimeA_download_manifest.csv'}")
        print(f"PDFs saved to {AR_DIR}")
    finally:
        driver.quit()


if __name__ == "__main__":
    main()