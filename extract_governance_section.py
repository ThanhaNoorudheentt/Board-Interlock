"""
Regime A — Corporate Governance Section Extractor (STAGE 2)
================================================================
Given a downloaded annual report PDF (from download_annual_reports.py),
locates the "Report on Corporate Governance" section and extracts
candidate director tables from it.

IMPORTANT: because report formatting varies significantly by company and
by year across a 15-year span (different templates, table layouts, and
in the oldest filings possibly scanned/image-based pages), this script
does NOT attempt to produce a single clean, fully-automated output. It
extracts CANDIDATE tables for a human to review, matching the manual-
verification step described in the project plan (Section 7 of the
project report). Run this on a representative sample (30-50 PDFs across
different years/sectors) before deciding whether full automation is
feasible or whether more targeted per-era parsing rules are needed.

USAGE:
    python extract_governance_section.py path/to/report.pdf
    python extract_governance_section.py --batch data/raw/annual_reports/

Outputs one CSV per PDF into data/clean/regimeA_extraction_review/,
containing every candidate table found near a governance-section heading,
tagged with page number, for manual verification.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from pathlib import Path
from typing import Optional

import pandas as pd
import pdfplumber

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("governance_extractor")

# Heading patterns that mark the start of the governance section, seen
# across different report eras/templates. Matched case-insensitively.
SECTION_START_PATTERNS = [
    "report on corporate governance",
    "corporate governance report",
    "corporate governance",  # broadest fallback, checked last
]

# Headings that typically mark the END of the governance section (the
# next major report section) -- used to bound how many pages we scan.
SECTION_END_PATTERNS = [
    "management discussion and analysis",
    "auditor's report",
    "auditors' report",
    "independent auditor's report",
    "business responsibility report",
    "secretarial audit report",
    "cfo certification",
    "ceo/cfo certification",
]

# Column-header keywords that suggest a table is a director/board
# composition table specifically (as opposed to a committee-meeting-dates
# table or an unrelated table that happens to be on the same pages).
DIRECTOR_TABLE_HINTS = ["din", "director", "designation", "category"]


def check_pdf_extractable(pdf_path: Path) -> bool:
    """Quick check: does this PDF have a text layer at all, or is it
    scanned/image-only? (see pdf-reading skill guidance). Returns False
    if it looks like it needs OCR instead of direct text extraction."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    try:
        result = subprocess.run(
            ["pdffonts", str(pdf_path)], capture_output=True, text=True, timeout=30
        )
        # pdffonts prints a header + one line per font; if there's no
        # font data at all beyond the header, the PDF is likely scanned
        lines = [l for l in result.stdout.strip().split("\n") if l.strip()]
        return len(lines) > 2
    except Exception as e:
        log.warning(f"pdffonts check failed for {pdf_path}: {e}")
        return True  # assume extractable, let downstream steps fail loudly if not


def find_governance_section_pages(pdf_path: Path) -> Optional[tuple[int, int]]:
    """Returns (start_page, end_page), 0-indexed, inclusive, or None if no
    governance section heading was found at all. Resilient to individual
    malformed pages -- older NSE annual report PDFs (pre-~2012) sometimes
    have non-standard content streams that crash pdfminer on specific
    pages; such pages are logged and skipped rather than aborting the
    whole document."""
    with pdfplumber.open(pdf_path) as pdf:
        n_pages = len(pdf.pages)
        start_page = None

        # Find the start: first page whose text contains a start pattern
        for i, page in enumerate(pdf.pages):
            try:
                text = (page.extract_text() or "").lower()
            except Exception as e:
                log.warning(f"{pdf_path.name}: could not extract text from page {i+1} "
                            f"(malformed content stream, skipping page): {e}")
                continue
            for pattern in SECTION_START_PATTERNS:
                if pattern in text:
                    start_page = i
                    break
            if start_page is not None:
                break

        if start_page is None:
            return None

        # Find the end: first page AFTER start_page whose text contains
        # an end pattern. Cap the scan at start_page + 15.
        end_page = min(start_page + 15, n_pages - 1)
        for i in range(start_page + 1, min(start_page + 16, n_pages)):
            try:
                text = (pdf.pages[i].extract_text() or "").lower()
            except Exception as e:
                log.warning(f"{pdf_path.name}: could not extract text from page {i+1} "
                            f"(malformed content stream, skipping page): {e}")
                continue
            if any(pattern in text for pattern in SECTION_END_PATTERNS):
                end_page = i - 1
                break

        return (start_page, max(end_page, start_page))


def extract_candidate_tables(pdf_path: Path, page_range: tuple[int, int]) -> list[dict]:
    start, end = page_range
    candidates = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num in range(start, end + 1):
            page = pdf.pages[page_num]
            try:
                tables = page.extract_tables()
            except Exception as e:
                log.warning(f"{pdf_path.name}: could not extract tables from page {page_num+1} "
                            f"(malformed content stream, skipping page): {e}")
                continue
            for t_idx, table in enumerate(tables):
                if not table or len(table) < 2:
                    continue  # need at least a header + one data row

                header_text = " ".join(str(c) for c in table[0] if c).lower()
                looks_like_director_table = any(hint in header_text for hint in DIRECTOR_TABLE_HINTS)

                candidates.append({
                    "page_number": page_num + 1,  # human-readable, 1-indexed
                    "table_index_on_page": t_idx,
                    "num_rows": len(table),
                    "num_cols": len(table[0]) if table else 0,
                    "header_row": " | ".join(str(c or "") for c in table[0]),
                    "looks_like_director_table": looks_like_director_table,
                    "raw_table": table,  # kept for full CSV dump below
                })

    return candidates


def process_pdf(pdf_path: Path, output_dir: Path) -> dict:
    result = {"pdf": str(pdf_path), "status": None, "num_candidate_tables": 0}

    try:
        if not check_pdf_extractable(pdf_path):
            result["status"] = "no_text_layer_needs_ocr"
            log.warning(f"{pdf_path.name}: no text layer detected -- likely scanned, needs OCR (see pdf-reading skill)")
            return result
    except FileNotFoundError:
        result["status"] = "file_not_found"
        log.error(f"{pdf_path}: file does not exist")
        return result

    try:
        section = find_governance_section_pages(pdf_path)
    except Exception as e:
        # Catches unrecoverable pdfplumber/pdfminer failures (e.g. malformed
        # filter/compression streams in older PDFs) that per-page handling
        # inside find_governance_section_pages couldn't isolate -- this PDF
        # is skipped, but the batch continues with the rest.
        result["status"] = "corrupt_or_malformed_pdf"
        log.error(f"{pdf_path.name}: unrecoverable PDF parsing error, skipping this file: {e}")
        return result

    if section is None:
        result["status"] = "no_governance_section_found"
        log.warning(f"{pdf_path.name}: no 'Corporate Governance' heading found")
        return result

    start, end = section
    log.info(f"{pdf_path.name}: governance section found on pages {start+1}-{end+1}")

    try:
        candidates = extract_candidate_tables(pdf_path, section)
    except Exception as e:
        result["status"] = "corrupt_or_malformed_pdf"
        result["section_pages"] = f"{start+1}-{end+1}"
        log.error(f"{pdf_path.name}: unrecoverable error extracting tables, skipping this file: {e}")
        return result

    if not candidates:
        result["status"] = "section_found_no_tables"
        result["section_pages"] = f"{start+1}-{end+1}"
        return result

    # Write one row per table cell-row for manual review, flattened
    review_rows = []
    for cand in candidates:
        for row_idx, row in enumerate(cand["raw_table"]):
            review_rows.append({
                "pdf": pdf_path.name,
                "page_number": cand["page_number"],
                "table_index_on_page": cand["table_index_on_page"],
                "looks_like_director_table": cand["looks_like_director_table"],
                "row_index": row_idx,
                "row_data": " | ".join(str(c or "") for c in row),
            })

    out_path = output_dir / f"{pdf_path.stem}_candidate_tables.csv"
    pd.DataFrame(review_rows).to_csv(out_path, index=False)

    result["status"] = "extracted"
    result["section_pages"] = f"{start+1}-{end+1}"
    result["num_candidate_tables"] = len(candidates)
    result["num_director_like_tables"] = sum(1 for c in candidates if c["looks_like_director_table"])
    result["output_csv"] = str(out_path)
    return result


def main():
    parser = argparse.ArgumentParser(description="Extract Corporate Governance section tables from annual report PDFs")
    parser.add_argument("input", help="Path to a single PDF, or a directory (with --batch)")
    parser.add_argument("--batch", action="store_true", help="Treat input as a directory of PDFs")
    parser.add_argument("--output-dir", default="data/clean/regimeA_extraction_review")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.batch:
        pdf_paths = sorted(Path(args.input).glob("*.pdf"))
    else:
        pdf_paths = [Path(args.input)]

    summary = []
    for pdf_path in pdf_paths:
        try:
            summary.append(process_pdf(pdf_path, output_dir))
        except Exception as e:
            # Last-resort safety net: process_pdf already handles the known
            # failure modes internally, but this ensures a single company's
            # file can never take down a multi-hundred-file batch run.
            log.error(f"{pdf_path.name}: unexpected error, skipping this file: {e}")
            summary.append({"pdf": str(pdf_path), "status": "unexpected_error", "num_candidate_tables": 0})

    summary_df = pd.DataFrame(summary)
    summary_path = output_dir / "_extraction_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n=== Extraction summary ===")
    print(summary_df["status"].value_counts() if not summary_df.empty else "No PDFs processed.")
    print(f"\nFull summary: {summary_path}")
    print(f"Per-PDF candidate tables (for manual review): {output_dir}")


if __name__ == "__main__":
    main()