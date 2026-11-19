#!/usr/bin/env python3
"""
Board-Interlock Networks of NSE-listed Companies, 2020-2026
============================================================

Constructs annual affiliation (director x company) networks and their one-mode
projections from the scraped NSE board-composition panel, and computes the
statistics needed for a network-science paper in the tradition of
Sankar, Asokan & Kumar (2015), "Exploratory social network analysis of
affiliation networks of Indian listed companies", Social Networks 43, 113-120.

WHY THIS SCRIPT EXISTS (differences from build_graph.py)
--------------------------------------------------------
1. Director identity is resolved from NAMES, not DINs.  In 2020-2022 roughly
   77-83 % of DIN fields are empty, so DIN cannot identify directors across
   boards.  Name matching is error-prone (initials, middle names, spelling), so
   it is done by an explicit, rule-based entity-resolution step that uses date
   of birth as the anchor, forbids merging two people who sit on the same board
   in the same year, and is *validated* against DIN wherever DIN exists
   (2023-2026 plus the small share of valid DINs before that).
2. DINs are zero-padded to 8 digits before use as validation ground truth
   (the raw files mix "00019161" and "19161").
3. Directors who ceased before the snapshot date are excluded.
4. Both one-mode projections (company and director networks) are analysed, as in
   the reference paper, and the small-world test uses two null models: an
   Erdos-Renyi graph (as in the paper) and a bipartite configuration model that
   preserves director degrees and board sizes (a fairer null for projections).
5. Year-over-year edge dynamics are computed on the full universe AND on the
   persistent universe (companies present in both years), so that listing
   entry/exit is not mistaken for tie formation/dissolution.

USAGE
-----
    python build_interlock_networks.py                       # defaults
    python build_interlock_networks.py --data-dir ./data/clean --out-dir ./data/graph_v2
    python build_interlock_networks.py --years 2023 2024 --er-reps 5

INPUT   <data-dir>/nse_board_panel_<year>.csv   (schema differs between 2020-2024
        and 2025-2026: the latter has category_1..3; both are handled)
OUTPUT  <out-dir>/  (see write_outputs / README block at the end of this file)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.sparse import csgraph

try:  # optional: only used for typo-tolerant token matching
    from rapidfuzz import fuzz as _fuzz
    import rapidfuzz as _rapidfuzz
    _RAPIDFUZZ_VERSION = getattr(_rapidfuzz, "__version__", "unknown")
except ImportError:  # pragma: no cover
    _fuzz = None
    _RAPIDFUZZ_VERSION = None

LOG = logging.getLogger("interlock")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_YEARS = tuple(range(2020, 2027))          # snapshots at 31 March of each year
DIN_LENGTH = 8                                     # DINs are 8-digit identifiers
DUMMY_DINS = frozenset({"00000000", "99999999"})   # placeholders, never real identities
PLACEHOLDER_DIN_STRINGS = frozenset({"", "-", "NAN", "NA", "NONE", "NULL"})

# Honorifics stripped from the *start* of a name before matching.
HONORIFICS = frozenset({
    "MR", "MRS", "MS", "MISS", "DR", "PROF", "PROFESSOR", "SHRI", "SRI", "SMT",
    "SHRIMATI", "CA", "CS", "CMA", "ADV", "ADVOCATE", "JUSTICE", "COL", "GEN",
    "BRIG", "MAJ", "CAPT", "LT", "ADM", "VADM", "SIR", "LATE", "HON",
})
# Strings that are data-entry artefacts rather than names (checked after normalisation).
JUNK_NAME_RE = re.compile(
    r"TECHNICAL ERROR|ADDED TO RESOLVE|^(NA|N A|NIL|NONE|NOT APPLICABLE|TBD|TEST|DUMMY|VACANT)$"
)
DOB_MIN_YEAR, DOB_MAX_YEAR = 1900, 2010            # plausibility window for a director's birth year


@dataclass(frozen=True)
class Config:
    """All analysis parameters in one place; serialised into run_metadata.json."""
    data_dir: Path
    out_dir: Path
    years: tuple[int, ...] = DEFAULT_YEARS
    high_board_threshold: int = 4      # 'highly boarded' = >=4 directorships (Sankar et al. 2015)
    dob_min_agreement: int = 2         # of 3 components (Y, M, D) for exact-name matches
    use_fuzzy_tokens: bool = True      # typo-tolerant token match (only with an identical DOB)
    fuzzy_ratio: int = 90              # rapidfuzz ratio threshold (0-100)
    fuzzy_min_token_len: int = 5       # never fuzzy-match short tokens
    exclude_ceased: bool = True        # drop directors whose cessation precedes the snapshot
    er_replicates: int = 10            # null-model replicates per network-year
    null_path_sources: int = 200       # BFS sources used to estimate L in each null replicate
    betweenness_k_company: int | None = None   # None = exact betweenness (company network is small)
    betweenness_k_director: int | None = 1000  # sampled pivots; exact is O(nm) on ~10^4 nodes
    seed: int = 42
    write_director_graphs: bool = False


# ---------------------------------------------------------------------------
# 1. Name normalisation and DIN cleaning
# ---------------------------------------------------------------------------

def normalise_name(raw: object) -> str:
    """Canonical matching form of a director name.

    Upper-cases, transliterates to ASCII, removes parentheticals, turns every
    non-letter (including '.' so that 'K.V.' -> 'K V') into a space, and strips
    leading honorifics.  Token order is preserved (it is ignored later at
    comparison time, since sources disagree on surname position).
    """
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return ""
    text = unicodedata.normalize("NFKD", str(raw)).encode("ascii", "ignore").decode()
    text = re.sub(r"\(.*?\)", " ", text.upper())
    tokens = re.sub(r"[^A-Z]+", " ", text).split()
    while tokens and tokens[0] in HONORIFICS and len(tokens) > 1:
        tokens.pop(0)
    return " ".join(tokens)


def is_junk_name(name_key: str) -> bool:
    """True if a normalised name is empty, an artefact, or has no full word."""
    if not name_key or JUNK_NAME_RE.search(name_key):
        return True
    return not any(len(tok) > 1 for tok in name_key.split())


def clean_din(raw: object) -> str | None:
    """Zero-padded 8-digit DIN, or None for missing / dummy / malformed values."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    text = str(raw).strip()
    if text.upper() in PLACEHOLDER_DIN_STRINGS or not text.isdigit() or len(text) > DIN_LENGTH:
        return None
    text = text.zfill(DIN_LENGTH)
    return None if text in DUMMY_DINS else text


def parse_dob(raw: object) -> tuple[str, str, str] | None:
    """(year, month, day) strings from an ISO-like date, or None if absent/implausible."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", str(raw).strip())
    if not m:
        return None
    year, month, day = m.groups()
    if not (DOB_MIN_YEAR <= int(year) <= DOB_MAX_YEAR and 1 <= int(month) <= 12 and 1 <= int(day) <= 31):
        return None
    return year, month, day


# ---------------------------------------------------------------------------
# 2. Loading and cleaning one annual snapshot
# ---------------------------------------------------------------------------

def _combine_categories(row: pd.Series) -> str | None:
    """Merge category_1..3 (2025-26 schema) into the single 'category' string of earlier years."""
    parts = []
    for col in ("category_1", "category_2", "category_3"):
        val = row.get(col)
        if isinstance(val, str) and val.strip() not in ("", "Not Applicable", "nan"):
            parts.append(val.strip())
    return ",".join(parts) if parts else None


def snapshot_date(df: pd.DataFrame, year: int) -> pd.Timestamp:
    """Snapshot date from filing_quarter_end (e.g. '31-MAR-2023'); falls back to 31 March."""
    if "filing_quarter_end" in df.columns:
        parsed = pd.to_datetime(df["filing_quarter_end"], format="%d-%b-%Y", errors="coerce").dropna()
        if not parsed.empty:
            return parsed.mode().iloc[0]
    return pd.Timestamp(year=year, month=3, day=31)


def load_snapshot(cfg: Config, year: int) -> tuple[pd.DataFrame, dict]:
    """Load one year, apply row-level cleaning, and return (rows, QC counters)."""
    path = cfg.data_dir / f"nse_board_panel_{year}.csv"
    raw = pd.read_csv(path, dtype=str)
    qc: dict = {"year": year, "rows_raw": len(raw)}

    if "category" not in raw.columns:
        if "category_1" not in raw.columns:
            raise ValueError(f"{path.name}: neither 'category' nor 'category_1' present")
        raw["category"] = raw.apply(_combine_categories, axis=1)

    snap = snapshot_date(raw, year)
    df = pd.DataFrame({
        "year": year,
        "symbol": raw["symbol"].astype(str).str.strip().str.upper(),
        "name_key": raw["director_name"].map(normalise_name),
        "dob": raw["dob"].map(parse_dob),
        "din": raw["din"].map(clean_din),
        "category": raw["category"],
        "ceased": pd.to_datetime(raw.get("date_of_cessation"), errors="coerce") < snap,
    })

    junk = df["name_key"].map(is_junk_name)
    qc["rows_junk_name_dropped"] = int(junk.sum())
    df = df[~junk]

    qc["rows_ceased_before_snapshot"] = int(df["ceased"].sum())
    if cfg.exclude_ceased:
        df = df[~df["ceased"]]
    df = df.drop(columns="ceased")

    qc["rows_analysed"] = len(df)
    qc["pct_missing_dob"] = round(100 * df["dob"].isna().mean(), 2)
    qc["pct_valid_din"] = round(100 * df["din"].notna().mean(), 2)
    qc["snapshot_date"] = snap.date().isoformat()
    return df.reset_index(drop=True), qc


# ---------------------------------------------------------------------------
# 3. Entity resolution: names -> director identities
# ---------------------------------------------------------------------------
# Rules, in decreasing order of evidence (each pair of name mentions is
# assigned the strongest tier it satisfies; merges are applied tier by tier):
#   tier 0  identical name tokens (any order) and identical DOB
#   tier 1  identical name tokens and DOB agreeing on >= 2 of (year, month, day)
#           -- tolerates single-field DOB typos and 1-Jan placeholders
#   tier 2  one name is an abbreviation of the other ('N Sivaraman' ~ 'Sivaraman
#           Narayanaswami') and DOB identical
#   tier 3  as tier 2 but with typo-tolerant token matching, DOB identical
# Hard constraint: two mentions that occupy the same board in the same year
# under different names are different people and are never merged.
# Mentions WITHOUT a DOB (mostly 2020) are attached afterwards, and only to an
# identity whose name is compatible AND which shares a company with the mention
# (company continuity is the tie-breaker); otherwise they stay separate.

@dataclass
class Mention:
    """One distinct (name, DOB) pair with everything needed to compare it."""
    tokens: tuple[str, ...]
    dob: tuple[str, str, str] | None
    slots: set            # {(symbol, year)} where this mention appears
    symbols: set          # {symbol}

    def __post_init__(self) -> None:
        self.full = tuple(t for t in self.tokens if len(t) > 1)
        self.initials = tuple(t for t in self.tokens if len(t) == 1)
        self.sorted_key = " ".join(sorted(self.tokens))


def _pop_token(remaining: list[str], token: str, cfg: Config, fuzzy: bool) -> bool:
    """Remove one occurrence of `token` (exact, else fuzzy) from `remaining`."""
    if token in remaining:
        remaining.remove(token)
        return True
    if fuzzy and _fuzz is not None and len(token) >= cfg.fuzzy_min_token_len:
        best, best_score = None, cfg.fuzzy_ratio - 1
        for cand in remaining:
            if len(cand) >= cfg.fuzzy_min_token_len:
                score = _fuzz.ratio(token, cand)
                if score > best_score:
                    best, best_score = cand, score
        if best is not None:
            remaining.remove(best)
            return True
    return False


def abbreviates(a: Mention, b: Mention, cfg: Config, fuzzy: bool) -> bool:
    """True if `a` can be an abbreviated/partial form of `b`.

    Every full word of `a` must occur in `b`; every initial of `a` must match
    the first letter of a distinct remaining word of `b`.  `a` needs >= 1 full
    word so that bare initials never match anything.
    """
    if not a.full:
        return False
    remaining = list(b.tokens)
    if not all(_pop_token(remaining, tok, cfg, fuzzy) for tok in a.full):
        return False
    for ini in a.initials:
        idx = next((i for i, t in enumerate(remaining) if t[0] == ini), None)
        if idx is None:
            return False
        remaining.pop(idx)
    return True


class _UnionFind:
    """Union-find over mentions that enforces the same-board-same-year constraint."""

    def __init__(self, mentions: list[Mention]) -> None:
        self.parent = list(range(len(mentions)))
        # root -> {(symbol, year): set of sorted-name keys seen in that slot}
        self.slots: dict[int, dict] = {}
        for i, m in enumerate(mentions):
            self.slots[i] = {s: {m.sorted_key} for s in m.slots}

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def try_union(self, i: int, j: int) -> bool:
        ri, rj = self.find(i), self.find(j)
        if ri == rj:
            return True
        a, b = self.slots[ri], self.slots[rj]
        for slot in a.keys() & b.keys():
            if not (len(a[slot]) == 1 and a[slot] == b[slot]):
                return False           # different people on the same board-year
        if len(a) < len(b):
            ri, rj, a, b = rj, ri, b, a
        for slot, names in b.items():
            a.setdefault(slot, set()).update(names)
        self.parent[rj] = ri
        del self.slots[rj]
        return True


def _dob_agreement(a: tuple, b: tuple) -> int:
    return sum(x == y for x, y in zip(a, b))


def resolve_identities(rows: pd.DataFrame, cfg: Config) -> tuple[pd.Series, dict]:
    """Assign an integer identity to every row; returns (identity per row, diagnostics)."""
    tokens_sorted = rows["name_key"].map(lambda s: " ".join(sorted(s.split())))
    dob_str = rows["dob"].map(lambda d: "-".join(d) if d else "")
    mention_id, mention_keys = pd.factorize(tokens_sorted + "|" + dob_str)
    rows = rows.assign(_mid=mention_id)

    first_name = rows.groupby("_mid")["name_key"].first()
    first_dob = rows.groupby("_mid")["dob"].first()
    slot_map = rows.groupby("_mid").apply(
        lambda g: set(zip(g["symbol"], g["year"])), include_groups=False)
    mentions = [Mention(tuple(first_name[i].split()), first_dob[i], slot_map[i],
                        {s for s, _ in slot_map[i]}) for i in range(len(mention_keys))]

    uf = _UnionFind(mentions)
    diag: Counter = Counter()
    with_dob = [i for i, m in enumerate(mentions) if m.dob]
    without_dob = [i for i, m in enumerate(mentions) if not m.dob]
    diag["mentions_total"], diag["mentions_with_dob"] = len(mentions), len(with_dob)

    # ---- Stage A: DOB-anchored merging (blocked by DOB components) --------
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i in with_dob:
        y, mo, d = mentions[i].dob
        blocks[("ym", y, mo)].append(i)
        blocks[("yd", y, d)].append(i)
        blocks[("md", mo, d)].append(i)

    candidates: dict[tuple[int, int], int] = {}
    for members in blocks.values():
        for i, j in combinations(sorted(members), 2):
            if (i, j) in candidates:
                continue
            a, b = mentions[i], mentions[j]
            agree = _dob_agreement(a.dob, b.dob)
            if agree < cfg.dob_min_agreement:
                continue
            tier = None
            if a.sorted_key == b.sorted_key:
                tier = 0 if agree == 3 else 1
            elif agree == 3:
                if abbreviates(a, b, cfg, False) or abbreviates(b, a, cfg, False):
                    tier = 2
                elif cfg.use_fuzzy_tokens and (abbreviates(a, b, cfg, True) or abbreviates(b, a, cfg, True)):
                    tier = 3
            if tier is not None:
                candidates[(i, j)] = tier

    for (i, j), tier in sorted(candidates.items(), key=lambda kv: (kv[1], kv[0])):
        if uf.try_union(i, j):
            diag[f"merged_tier{tier}"] += 1
        else:
            diag["blocked_same_board_conflict"] += 1

    # ---- Stage B: attach mentions lacking a DOB ----------------------------
    by_key: dict[str, list[int]] = defaultdict(list)
    postings: dict[str, list[int]] = defaultdict(list)
    for i in with_dob:
        by_key[mentions[i].sorted_key].append(i)
        for tok in mentions[i].full:
            postings[tok].append(i)
    cluster_symbols: dict[int, set] = defaultdict(set)
    for i in with_dob:
        cluster_symbols[uf.find(i)] |= mentions[i].symbols

    for i in without_dob:
        m = mentions[i]
        exact = {uf.find(j) for j in by_key.get(m.sorted_key, [])}
        candidate_roots = exact
        if not candidate_roots and m.full:
            rarest = min(m.full, key=lambda t: len(postings.get(t, [])) or 10**9)
            candidate_roots = {
                uf.find(j) for j in postings.get(rarest, [])
                if abbreviates(m, mentions[j], cfg, False) or abbreviates(mentions[j], m, cfg, False)
            }
        if not candidate_roots:
            diag["nodob_no_candidate"] += 1
            continue
        overlaps = {r: len(m.symbols & cluster_symbols[r]) for r in candidate_roots}
        best = max(overlaps.values())
        winners = [r for r, v in overlaps.items() if v == best]
        if best == 0:
            diag["nodob_no_company_continuity"] += 1
        elif len(winners) > 1:
            diag["nodob_ambiguous"] += 1
        elif uf.try_union(i, winners[0]):
            cluster_symbols[uf.find(i)] |= m.symbols
            diag["nodob_attached"] += 1
        else:
            diag["nodob_blocked_same_board_conflict"] += 1

    root = np.fromiter((uf.find(i) for i in range(len(mentions))), dtype=int)
    identity = pd.Series(root[mention_id], index=rows.index, name="identity_raw")
    diag["identities"] = int(identity.nunique())
    return identity, dict(diag)


def label_identities(rows: pd.DataFrame, identity_raw: pd.Series) -> pd.DataFrame:
    """Registry of resolved directors with stable IDs (D000001...) ordered by display name.

    The display name is the least abbreviated variant (most words, then longest, then
    alphabetical), so that 'N SIVARAMAN' and 'SIVARAMAN NARAYANASWAMI' display as the latter.
    """
    df = rows.assign(_raw=identity_raw.values)
    variants = df.drop_duplicates(["_raw", "name_key"])[["_raw", "name_key"]].copy()
    variants["_rank"] = list(zip(variants["name_key"].str.split().map(len),
                                 variants["name_key"].str.len()))
    display = (variants.sort_values(["_raw", "_rank", "name_key"], ascending=[True, False, True, ])
                       .groupby("_raw").first()["name_key"].rename("canonical_name"))
    registry = df.groupby("_raw").agg(
        n_name_variants=("name_key", "nunique"), n_memberships=("symbol", "size"),
        n_boards_ever=("symbol", "nunique"), first_year=("year", "min"), last_year=("year", "max"),
        has_dob=("dob", lambda s: bool(s.notna().any()))).join(display).reset_index()
    registry = registry.sort_values(["canonical_name", "_raw"]).reset_index(drop=True)
    registry["director_id"] = [f"D{i:06d}" for i in range(1, len(registry) + 1)]
    return registry


# ---------------------------------------------------------------------------
# 4. Validation of the name-based identities against DIN
# ---------------------------------------------------------------------------

def _pairs(n: pd.Series) -> float:
    return float((n * (n - 1) / 2).sum())


def pairwise_scores(pred: pd.Series, gold: pd.Series) -> dict:
    """Pairwise precision / recall / F1 of a clustering against gold labels."""
    joint = pd.DataFrame({"p": pred.values, "g": gold.values}).groupby(["p", "g"]).size()
    tp = _pairs(joint)
    pred_pairs = _pairs(pd.Series(pred.values).value_counts())
    gold_pairs = _pairs(pd.Series(gold.values).value_counts())
    precision = tp / pred_pairs if pred_pairs else float("nan")
    recall = tp / gold_pairs if gold_pairs else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else float("nan")
    return {"precision": precision, "recall": recall, "f1": f1,
            "n_records": len(pred), "n_gold_identities": int(pd.Series(gold.values).nunique())}


def validate_identities(rows: pd.DataFrame) -> pd.DataFrame:
    """Score three identity rules on every record that carries a valid DIN.

    Records are de-duplicated on (year, symbol, DIN) so a director is counted once per board-year.
    """
    gold_rows = rows[rows["din"].notna()].drop_duplicates(["year", "symbol", "din"]).copy()
    gold_rows["exact_name"] = gold_rows["name_key"].map(lambda s: " ".join(sorted(s.split())))
    gold_rows["exact_name_dob"] = gold_rows["exact_name"] + "|" + gold_rows["dob"].map(
        lambda d: "-".join(d) if d else "")
    out = []
    for label, col in (("exact normalised name (baseline)", "exact_name"),
                       ("exact name + exact DOB (baseline)", "exact_name_dob"),
                       ("entity resolution (this script)", "identity_raw")):
        out.append({"method": label, **pairwise_scores(gold_rows[col], gold_rows["din"])})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 5. Affiliation network and projections
# ---------------------------------------------------------------------------

def build_bipartite(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per unique (director_id, symbol) membership in a snapshot."""
    return (rows.sort_values(["symbol", "director_id"])
                .drop_duplicates(["symbol", "director_id"])
                [["symbol", "director_id", "category"]].reset_index(drop=True))


def project_company_network(bip: pd.DataFrame) -> nx.Graph:
    """Companies linked when they share >= 1 director; weight = number of shared directors."""
    G = nx.Graph()
    G.add_nodes_from(bip["symbol"].unique())
    shared: dict[tuple[str, str], list[str]] = defaultdict(list)
    for director, boards in bip.groupby("director_id")["symbol"]:
        boards = sorted(boards)
        for u, v in combinations(boards, 2):
            shared[(u, v)].append(director)
    G.add_edges_from((u, v, {"weight": len(d), "shared_directors": ";".join(sorted(d))})
                     for (u, v), d in shared.items())
    return G


def project_director_network(bip: pd.DataFrame) -> nx.Graph:
    """Directors linked when they share >= 1 board; weight = number of shared boards."""
    G = nx.Graph()
    G.add_nodes_from(bip["director_id"].unique())
    weight: Counter = Counter()
    for _, members in bip.groupby("symbol")["director_id"]:
        for u, v in combinations(sorted(members), 2):
            weight[(u, v)] += 1
    G.add_weighted_edges_from((u, v, w) for (u, v), w in weight.items())
    return G


def giant_subgraph(G: nx.Graph) -> nx.Graph:
    if G.number_of_nodes() == 0:
        return G.copy()
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


# ---------------------------------------------------------------------------
# 6. Descriptive statistics (Tables 1-3 / 8 of the reference paper)
# ---------------------------------------------------------------------------

def affiliation_summary(bip: pd.DataFrame, cfg: Config, year: int) -> dict:
    """Two-mode summary: interlocking prevalence and concentration among 'highly boarded' directors."""
    seats = bip.groupby("director_id").size()
    board_size = bip.groupby("symbol").size()
    interlocking = seats[seats >= 2].index
    highly = seats[seats >= cfg.high_board_threshold].index
    n_dir, n_co = len(seats), len(board_size)
    co_interlocked = bip[bip["director_id"].isin(interlocking)]["symbol"].nunique()
    co_highly = bip[bip["director_id"].isin(highly)]["symbol"].nunique()
    return {
        "year": year, "companies": n_co, "directors": n_dir, "directorships": len(bip),
        "mean_board_size": board_size.mean(), "median_board_size": board_size.median(),
        "max_board_size": int(board_size.max()),
        "interlocking_directors": len(interlocking), "pct_interlocking_directors": 100 * len(interlocking) / n_dir,
        "interlocking_directorships": int(seats[interlocking].sum()),
        "mean_seats_of_interlocking_directors": seats[interlocking].mean() if len(interlocking) else np.nan,
        "max_directorships_one_person": int(seats.max()),
        "interlocked_companies": co_interlocked, "pct_interlocked_companies": 100 * co_interlocked / n_co,
        f"highly_boarded_directors_ge{cfg.high_board_threshold}": len(highly),
        "pct_highly_boarded_directors": 100 * len(highly) / n_dir,
        "companies_touched_by_highly_boarded": co_highly,
        "pct_companies_touched_by_highly_boarded": 100 * co_highly / n_co,
    }


def path_stats(G: nx.Graph, n_sources: int | None = None, seed: int = 0,
               chunk: int = 400) -> tuple[float, int]:
    """Mean geodesic length and diameter of a *connected* graph via chunked BFS (scipy).

    n_sources=None runs BFS from every node: L and the diameter are exact.  With an integer,
    BFS runs from that many uniformly sampled sources: L is then an unbiased estimate and the
    returned diameter is only a lower bound (used solely for null-model replicates).
    """
    n = G.number_of_nodes()
    if n < 2:
        return float("nan"), 0
    A = nx.to_scipy_sparse_array(G, weight=None, format="csr")
    if n_sources is None or n_sources >= n:
        sources = np.arange(n)
    else:
        sources = np.sort(np.random.default_rng(seed).choice(n, n_sources, replace=False))
    total, diameter = 0.0, 0
    for i in range(0, len(sources), chunk):
        d = csgraph.shortest_path(A, method="D", directed=False, unweighted=True, indices=sources[i:i + chunk])
        total += d.sum()
        diameter = max(diameter, int(d.max()))
    return total / (len(sources) * (n - 1)), diameter


def closeness_connected(G: nx.Graph, chunk: int = 400) -> dict:
    """Exact closeness (n-1)/sum(distances) for every node of a connected graph, via chunked BFS."""
    nodes = list(G.nodes())
    n = len(nodes)
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight=None, format="csr")
    out = np.empty(n)
    for i in range(0, n, chunk):
        idx = np.arange(i, min(i + chunk, n))
        d = csgraph.shortest_path(A, method="D", directed=False, unweighted=True, indices=idx)
        out[idx] = (n - 1) / d.sum(axis=1)
    return dict(zip(nodes, out))


def network_structure(G: nx.Graph, year: int, kind: str) -> dict:
    """Component structure and topology of one one-mode network."""
    n, m = G.number_of_nodes(), G.number_of_edges()
    comps = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
    giant = giant_subgraph(G)
    L, diam = path_stats(giant)
    return {
        "year": year, "network": kind, "nodes": n, "edges": m,
        "mean_degree": 2 * m / n if n else np.nan, "density": nx.density(G),
        "isolates": nx.number_of_isolates(G), "components": len(comps),
        "giant_nodes": giant.number_of_nodes(), "pct_in_giant": 100 * giant.number_of_nodes() / n if n else np.nan,
        "second_largest_component": comps[1] if len(comps) > 1 else 0,
        "giant_edges": giant.number_of_edges(),
        "giant_mean_degree": 2 * giant.number_of_edges() / giant.number_of_nodes() if giant.number_of_nodes() else np.nan,
        "giant_diameter": diam, "giant_mean_path_length": L,
        "avg_local_clustering_full": nx.average_clustering(G),
        "avg_local_clustering_giant": nx.average_clustering(giant),
        "global_clustering_transitivity_giant": nx.transitivity(giant),
        "degree_assortativity": nx.degree_assortativity_coefficient(G) if m else np.nan,
    }


def fit_power_law(degrees: np.ndarray, min_tail: int = 30) -> dict:
    """Clauset-Shalizi-Newman (2009) MLE with KS-selected x_min (continuity-corrected approximation).

    Reports the fit only; it does NOT establish a power law (no goodness-of-fit
    bootstrap, no likelihood-ratio test against log-normal / exponential).
    """
    k = np.sort(degrees[degrees > 0]).astype(float)
    best = {"alpha": np.nan, "xmin": np.nan, "ks": np.nan, "n_tail": 0}
    for xmin in np.unique(k):
        tail = k[k >= xmin]
        if len(tail) < min_tail:
            break
        alpha = 1 + len(tail) / np.log(tail / (xmin - 0.5)).sum()
        uniq = np.unique(tail)
        emp = 1 - np.searchsorted(tail, uniq, side="left") / len(tail)     # empirical P(K >= k)
        model = (uniq / (xmin - 0.5)) ** (1 - alpha)                       # fitted P(K >= k)
        ks = float(np.abs(emp - model).max())
        if np.isnan(best["ks"]) or ks < best["ks"]:
            best = {"alpha": alpha, "xmin": xmin, "ks": ks, "n_tail": len(tail)}
    return best


# ---------------------------------------------------------------------------
# 7. Small-world tests against two null models
# ---------------------------------------------------------------------------

def bipartite_configuration_null(bip: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Shuffle board stubs among director stubs: preserves every director's number of seats
    and every board's size (a handful of repeated pairs are collapsed)."""
    shuffled = bip.copy()
    shuffled["symbol"] = rng.permutation(bip["symbol"].to_numpy())
    return shuffled.drop_duplicates(["symbol", "director_id"])


def _path_and_clustering(G: nx.Graph, n_sources: int | None = None, seed: int = 0) -> tuple[float, float]:
    """(L on the giant component, transitivity of the whole graph)."""
    return path_stats(giant_subgraph(G), n_sources, seed)[0], nx.transitivity(G)


def small_world_table(bip: pd.DataFrame, G_co: nx.Graph, G_dir: nx.Graph,
                      cfg: Config, year: int) -> list[dict]:
    """L, C and sigma = (C/C_rand)/(L/L_rand) (Humphries & Gurney 2008) for each network and null.

    C is transitivity of the whole network; L is measured on the giant component,
    following Sankar et al. (2015).  ER nulls have the same n and m; the
    bipartite-configuration null is re-projected, so it inherits the clique
    structure that inflates clustering in any projection.
    """
    rng = np.random.default_rng(cfg.seed + year)
    observed = {"company": G_co, "director": G_dir}
    obs_stats = {k: _path_and_clustering(g) for k, g in observed.items()}     # exact
    ns = cfg.null_path_sources                                               # sampled for nulls
    reps = {(k, null): [] for k in observed for null in ("erdos_renyi", "bipartite_configuration")}

    for r in range(cfg.er_replicates):
        for kind, g in observed.items():
            er = nx.gnm_random_graph(g.number_of_nodes(), g.number_of_edges(), seed=int(rng.integers(2**31)))
            reps[(kind, "erdos_renyi")].append(_path_and_clustering(er, ns, r))
        nb = bipartite_configuration_null(bip, rng)
        reps[("company", "bipartite_configuration")].append(_path_and_clustering(project_company_network(nb), ns, r))
        reps[("director", "bipartite_configuration")].append(_path_and_clustering(project_director_network(nb), ns, r))

    table = []
    for (kind, null), vals in reps.items():
        L, C = obs_stats[kind]
        arr = np.array(vals, dtype=float)
        L_r, C_r = np.nanmean(arr[:, 0]), np.nanmean(arr[:, 1])
        sigma = (C / C_r) / (L / L_r) if C_r > 0 and L > 0 and L_r > 0 else np.nan
        table.append({"year": year, "network": kind, "null_model": null, "replicates": len(vals),
                      "L": L, "L_null": L_r, "L_null_sd": np.nanstd(arr[:, 0], ddof=1) if len(vals) > 1 else np.nan,
                      "C": C, "C_null": C_r, "C_null_sd": np.nanstd(arr[:, 1], ddof=1) if len(vals) > 1 else np.nan,
                      "sigma": sigma})
    return table


# ---------------------------------------------------------------------------
# 8. Centrality
# ---------------------------------------------------------------------------

def centrality_table(G: nx.Graph, node_col: str, year: int, cfg: Config,
                     betweenness_k: int | None = None) -> pd.DataFrame:
    """Degree and strength for every node; closeness, betweenness and eigenvector centrality on
    the giant component only (NaN elsewhere), as in the reference paper.  Weights are used
    only for strength and eigenvector centrality; path-based measures are unweighted.
    Closeness is exact; betweenness is exact when betweenness_k is None, else estimated from
    that many sampled pivots (Brandes & Pich 2007)."""
    giant = giant_subgraph(G)
    df = pd.DataFrame({node_col: list(G.nodes())})
    df["year"] = year
    df["degree"] = df[node_col].map(dict(G.degree()))
    df["strength"] = df[node_col].map(dict(G.degree(weight="weight")))
    df["in_giant"] = df[node_col].isin(giant.nodes)
    df["closeness"] = df["betweenness"] = df["eigenvector"] = np.nan
    if giant.number_of_nodes() > 2:
        k = betweenness_k if betweenness_k and betweenness_k < giant.number_of_nodes() else None
        df["closeness"] = df[node_col].map(closeness_connected(giant))
        df["betweenness"] = df[node_col].map(nx.betweenness_centrality(giant, k=k, seed=cfg.seed))
        try:
            df["eigenvector"] = df[node_col].map(nx.eigenvector_centrality_numpy(giant, weight="weight"))
        except Exception as exc:  # noqa: BLE001 - report and continue
            LOG.warning("[%s] eigenvector centrality failed (%s); left as NaN", year, exc)
    df["betweenness_exact"] = betweenness_k is None or betweenness_k >= giant.number_of_nodes()
    return df


def centrality_rank_correlations(cent: pd.DataFrame, kind: str, year: int) -> list[dict]:
    """Spearman rank correlations among the four centralities on the giant component."""
    g = cent[cent["in_giant"]]
    measures = ["degree", "closeness", "betweenness", "eigenvector"]
    out = []
    for a, b in combinations(measures, 2):
        pair = g[[a, b]].dropna()
        rho = sps.spearmanr(pair[a], pair[b])[0] if len(pair) > 2 else np.nan
        out.append({"year": year, "network": kind, "measure_a": a, "measure_b": b,
                    "spearman_rho": rho, "n": len(pair)})
    return out


# ---------------------------------------------------------------------------
# 9. Longitudinal dynamics
# ---------------------------------------------------------------------------

def edge_set(G: nx.Graph) -> set[tuple[str, str]]:
    return {tuple(sorted(e)) for e in G.edges()}


def edge_turnover(G0: nx.Graph, G1: nx.Graph, y0: int, y1: int) -> tuple[pd.DataFrame, list[dict]]:
    """Formed / dissolved / stable company-company ties between consecutive years.

    Each tie is tagged 'persistent' when both companies exist in both years; only these
    are informative about relationship change (the others reflect listing entry/exit).
    Summary rows are given for the full universe and the persistent universe.
    """
    universe = set(G0.nodes) & set(G1.nodes)
    e0, e1 = edge_set(G0), edge_set(G1)
    rows = []
    for status, edges in (("stable", e0 & e1), ("dissolved", e0 - e1), ("formed", e1 - e0)):
        for u, v in sorted(edges):
            rows.append({
                "year_from": y0, "year_to": y1, "company_1": u, "company_2": v, "status": status,
                "weight_from": G0[u][v]["weight"] if G0.has_edge(u, v) else np.nan,
                "weight_to": G1[u][v]["weight"] if G1.has_edge(u, v) else np.nan,
                "universe": "persistent" if u in universe and v in universe else "entry_exit"})
    labels = pd.DataFrame(rows)

    summary = []
    for scope, keep in (("full", None), ("persistent", universe)):
        a = e0 if keep is None else {e for e in e0 if e[0] in keep and e[1] in keep}
        b = e1 if keep is None else {e for e in e1 if e[0] in keep and e[1] in keep}
        union = len(a | b)
        summary.append({
            "year_from": y0, "year_to": y1, "scope": scope,
            "companies_from": G0.number_of_nodes(), "companies_to": G1.number_of_nodes(),
            "companies_common": len(universe),
            "edges_from": len(a), "edges_to": len(b), "stable": len(a & b),
            "dissolved": len(a - b), "formed": len(b - a),
            "edge_retention": len(a & b) / len(a) if a else np.nan,
            "edge_jaccard": len(a & b) / union if union else np.nan})
    return labels, summary


def director_persistence(bip0: pd.DataFrame, bip1: pd.DataFrame, y0: int, y1: int, cfg: Config) -> dict:
    """Retention of directors, of board seats, and of highly boarded directors across years."""
    d0, d1 = set(bip0["director_id"]), set(bip1["director_id"])
    s0 = set(zip(bip0["symbol"], bip0["director_id"]))
    s1 = set(zip(bip1["symbol"], bip1["director_id"]))
    common_co = set(bip0["symbol"]) & set(bip1["symbol"])
    s0c = {s for s in s0 if s[0] in common_co}
    s1c = {s for s in s1 if s[0] in common_co}
    seats0 = bip0.groupby("director_id").size()
    hb0 = set(seats0[seats0 >= cfg.high_board_threshold].index)
    return {
        "year_from": y0, "year_to": y1,
        "directors_from": len(d0), "directors_to": len(d1), "directors_retained": len(d0 & d1),
        "director_retention": len(d0 & d1) / len(d0) if d0 else np.nan,
        "seat_retention_common_companies": len(s0c & s1c) / len(s0c) if s0c else np.nan,
        "highly_boarded_from": len(hb0),
        "highly_boarded_retention": len(hb0 & d1) / len(hb0) if hb0 else np.nan}


# ---------------------------------------------------------------------------
# 10. Cross-check: name-based networks vs DIN-based networks
# ---------------------------------------------------------------------------

def compare_with_din_network(rows_year: pd.DataFrame, G_name: nx.Graph, year: int) -> dict | None:
    """Company-network agreement between name-based and DIN-based identities (years with DIN)."""
    have = rows_year[rows_year["din"].notna()]
    coverage = len(have) / len(rows_year) if len(rows_year) else 0
    if coverage < 0.95:
        return None
    bip = (have[["symbol", "din", "category"]].rename(columns={"din": "director_id"})
           .drop_duplicates(["symbol", "director_id"]))
    G_din = project_company_network(bip)
    common = set(G_din.nodes) & set(G_name.nodes)
    e_name = {e for e in edge_set(G_name) if e[0] in common and e[1] in common}
    e_din = {e for e in edge_set(G_din) if e[0] in common and e[1] in common}
    tp = len(e_name & e_din)
    deg_n, deg_d = dict(G_name.degree()), dict(G_din.degree())
    nodes = sorted(common)
    rho = sps.spearmanr([deg_n[n] for n in nodes], [deg_d[n] for n in nodes])[0]
    return {"year": year, "din_coverage_pct": 100 * coverage, "edges_name_based": len(e_name),
            "edges_din_based": len(e_din), "edge_precision": tp / len(e_name) if e_name else np.nan,
            "edge_recall": tp / len(e_din) if e_din else np.nan,
            "edge_jaccard": tp / len(e_name | e_din) if e_name | e_din else np.nan,
            "degree_spearman": rho}


# ---------------------------------------------------------------------------
# 11. Orchestration
# ---------------------------------------------------------------------------

def _save(df: pd.DataFrame | list, path: Path) -> None:
    pd.DataFrame(df).to_csv(path, index=False, float_format="%.6g")
    LOG.info("wrote %s", path.name)


def run(cfg: Config) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("Loading snapshots %s", list(cfg.years))
    frames, qc_rows = [], []
    for year in cfg.years:
        if not (cfg.data_dir / f"nse_board_panel_{year}.csv").exists():
            LOG.warning("no file for %s - skipped", year)
            continue
        df, qc = load_snapshot(cfg, year)
        frames.append(df)
        qc_rows.append(qc)
    if not frames:
        raise SystemExit("No panel files found; nothing to do.")
    rows = pd.concat(frames, ignore_index=True)

    # ---- identity resolution across ALL years jointly ----------------------
    LOG.info("Resolving director identities from names (%d records)", len(rows))
    identity_raw, diag = resolve_identities(rows, cfg)
    rows["identity_raw"] = identity_raw
    registry = label_identities(rows, identity_raw)
    rows["director_id"] = rows["identity_raw"].map(dict(zip(registry["_raw"], registry["director_id"])))
    LOG.info("Identity diagnostics: %s", diag)

    validation = validate_identities(rows)
    LOG.info("Validation against DIN:\n%s", validation.to_string(index=False))

    # ---- per-year networks and statistics -----------------------------------
    graphs_co, bips = {}, {}
    affil, structure, smallworld, powerlaw, cent_co, cent_dir, corr, din_cmp = ([] for _ in range(8))
    name_of = dict(zip(registry["director_id"], registry["canonical_name"]))

    for year in sorted(rows["year"].unique()):
        LOG.info("=== %s ===", year)
        ry = rows[rows["year"] == year]
        bip = build_bipartite(ry)
        G_co, G_dir = project_company_network(bip), project_director_network(bip)
        graphs_co[year], bips[year] = G_co, bip
        bip.to_csv(cfg.out_dir / f"director_company_edges_{year}.csv", index=False)
        nx.write_graphml(G_co, cfg.out_dir / f"company_network_{year}.graphml")
        if cfg.write_director_graphs:
            nx.write_graphml(G_dir, cfg.out_dir / f"director_network_{year}.graphml")

        affil.append(affiliation_summary(bip, cfg, year))
        structure += [network_structure(G_co, year, "company"), network_structure(G_dir, year, "director")]
        for kind, G in (("company", G_co), ("director", G_dir)):
            fit = fit_power_law(np.array([d for _, d in G.degree()]))
            powerlaw.append({"year": year, "network": kind, **fit})
        smallworld += small_world_table(bip, G_co, G_dir, cfg, year)

        c_co = centrality_table(G_co, "symbol", year, cfg, cfg.betweenness_k_company)
        c_dir = centrality_table(G_dir, "director_id", year, cfg, cfg.betweenness_k_director)
        c_dir.insert(1, "director_name", c_dir["director_id"].map(name_of))
        c_dir["directorships"] = c_dir["director_id"].map(bip.groupby("director_id").size())
        cent_co.append(c_co)
        cent_dir.append(c_dir)
        corr += centrality_rank_correlations(c_co, "company", year)
        corr += centrality_rank_correlations(c_dir, "director", year)

        cmp_row = compare_with_din_network(ry, G_co, year)
        if cmp_row:
            din_cmp.append(cmp_row)

    # ---- longitudinal ----------------------------------------------------------
    labels, turnover, persistence = [], [], []
    years = sorted(graphs_co)
    for y0, y1 in zip(years, years[1:]):
        lab, summ = edge_turnover(graphs_co[y0], graphs_co[y1], y0, y1)
        labels.append(lab)
        turnover += summ
        persistence.append(director_persistence(bips[y0], bips[y1], y0, y1, cfg))

    # ---- write ----------------------------------------------------------------
    quality = pd.DataFrame(qc_rows)
    quality = quality.merge(pd.DataFrame([{"year": y, "directors_resolved": bips[y]["director_id"].nunique(),
                                           "name_variants_seen": rows[rows["year"] == y]["name_key"].nunique()}
                                          for y in years]), on="year", how="left")
    _save(quality, cfg.out_dir / "data_quality_by_year.csv")
    _save(pd.DataFrame([diag]), cfg.out_dir / "identity_resolution_diagnostics.csv")
    _save(validation, cfg.out_dir / "identity_validation_vs_din.csv")
    _save(din_cmp, cfg.out_dir / "network_validation_vs_din.csv")
    _save(registry.drop(columns="_raw"), cfg.out_dir / "director_registry.csv")
    _save(affil, cfg.out_dir / "table1_affiliation_summary.csv")
    _save(structure, cfg.out_dir / "table2_network_structure.csv")
    _save(smallworld, cfg.out_dir / "table3_small_world.csv")
    _save(powerlaw, cfg.out_dir / "table4_degree_power_law_fit.csv")
    _save(pd.concat(cent_co), cfg.out_dir / "centrality_company_panel.csv")
    _save(pd.concat(cent_dir), cfg.out_dir / "centrality_director_panel.csv")
    _save(corr, cfg.out_dir / "table5_centrality_rank_correlations.csv")
    _save(pd.concat(labels, ignore_index=True), cfg.out_dir / "edge_labels_panel.csv")
    _save(turnover, cfg.out_dir / "table6_edge_turnover.csv")
    _save(persistence, cfg.out_dir / "table7_director_persistence.csv")

    meta = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            "python": platform.python_version(), "networkx": nx.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "rapidfuzz": _RAPIDFUZZ_VERSION,
            "identity_diagnostics": diag}
    (cfg.out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== Table 1: affiliation summary ===")
    print(pd.DataFrame(affil).round(2).T.to_string(header=False))
    print("\n=== Identity validation vs DIN ===")
    print(validation.round(4).to_string(index=False))
    print(f"\nAll outputs written to {cfg.out_dir}")


def parse_args(argv: list[str] | None = None) -> Config:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", type=Path, default=here / "data" / "clean")
    p.add_argument("--out-dir", type=Path, default=here / "data" / "graph_v2")
    p.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS))
    p.add_argument("--er-reps", type=int, default=Config.er_replicates)
    p.add_argument("--betweenness-k-director", type=int, default=Config.betweenness_k_director,
                   help="sampled pivots for director-network betweenness (0 = exact; slow)")
    p.add_argument("--null-path-sources", type=int, default=Config.null_path_sources)
    p.add_argument("--keep-ceased", action="store_true", help="do not drop directors who ceased pre-snapshot")
    p.add_argument("--no-fuzzy", action="store_true", help="disable typo-tolerant token matching")
    p.add_argument("--write-director-graphs", action="store_true")
    p.add_argument("--seed", type=int, default=Config.seed)
    a = p.parse_args(argv)
    return Config(data_dir=a.data_dir, out_dir=a.out_dir, years=tuple(sorted(a.years)),
                  er_replicates=a.er_reps, null_path_sources=a.null_path_sources,
                  betweenness_k_director=a.betweenness_k_director or None,
                  exclude_ceased=not a.keep_ceased, use_fuzzy_tokens=not a.no_fuzzy,
                  write_director_graphs=a.write_director_graphs, seed=a.seed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(parse_args())