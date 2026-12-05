"""
preprocess.py  --  Cleaning and director-identity resolution for the NSE board panels (2020-2026)

Input : data/nse_board_panel_{2020..2026}.csv   (two schemas: "B" 2020-24, "C" 2025-26)
Output: outputs/clean_board_panel.csv   one row per (year, company, person)
        outputs/preprocessing_report.json

Main steps
 1. Harmonise the two NSE schemas to a common set of columns.
 2. Drop placeholder rows, exact duplicates (2026 has KRBL repeated 6x) and
    directors whose cessation date is on/before the snapshot date.
 3. Zero-pad DINs (2025 files drop leading zeros) and treat '-' / 0-filled as missing.
 4. Resolve director identity.  DIN is missing for 83-92% of rows in 2020-22, so identity is
    keyed on the *name* (token-order-insensitive, initial-aware, honorific-stripped) and
    disambiguated by date of birth where it is present.  Valid DINs are used as extra
    evidence, never as the only key.
 5. Validate the name-based identity against DIN in the years where DIN is complete.
"""
import json, re, sys, unicodedata
from difflib import SequenceMatcher
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

YEARS = list(range(2020, 2027))
HONORIFICS = (r"DR|MR|MRS|MS|MISS|SHRI|SMT|SHREEMATI|SRI|PROF|PROFESSOR|CA|CS|CMA|ADV|ADVOCATE|"
              r"JUSTICE|RETD|RTD|RETIRED|IAS|IPS|IFS|COL|GEN|LT|MAJ|BRIG|CAPT|SIR|LATE|HON|HONBLE")
PLACEHOLDER_PAT = re.compile(r"resolve technical error|^\s*na\s*$|^\s*-\s*$", re.I)


# ----------------------------------------------------------------------------- loading
def _parse_q(s):
    return pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")


def load_year(path: Path, year: int) -> pd.DataFrame:
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d.columns = [c.strip() for c in d.columns]
    out = pd.DataFrame({
        "year": year,
        "symbol": d["symbol"].str.strip().str.upper(),
        "name_raw": d["director_name"].str.strip(),
        "din_raw": d["din"].str.strip(),
        "dob": pd.to_datetime(d["dob"].replace("", np.nan), errors="coerce"),
        "date_initial": pd.to_datetime(d["date_of_initial_appointment"].replace("", np.nan), errors="coerce"),
        "date_cessation": pd.to_datetime(d["date_of_cessation"].replace("", np.nan), errors="coerce"),
        "snapshot": _parse_q(d["filing_quarter_end"]),
        "n_dir_reported": pd.to_numeric(d["num_directorships"], errors="coerce"),
    })
    if "category" in d.columns:                                   # schema B (2020-2024)
        cat = d["category"].str.upper()
        out["status"] = d["status"].str.strip().replace({"-": ""})
        out["is_chair"] = cat.str.contains("CHAIRPERSON")
        out["is_promoter_chair"] = cat.str.contains("PROMOTER")
        out["role"] = np.select(
            [cat.str.contains("INDEPENDENT"), cat.str.contains("NOMINEE"),
             cat.str.contains("NON-EXECUTIVE|NON EXECUTIVE"), cat.str.contains("ALTERNATE"),
             cat.str.contains("EXECUTIVE")],
            ["independent", "nominee", "non_executive", "alternate", "executive"], "other")
    else:                                                          # schema C (2025-2026)
        c1 = d["category_1"].str.upper(); c2 = d["category_2"].str.upper()
        out["status"] = d["current_status"].str.strip().str.title()
        out["is_chair"] = c2.str.contains("CHAIRPERSON")
        out["is_promoter_chair"] = c2.str.contains("PROMOTER")
        out["role"] = np.select(
            [c1.str.contains("NON INDEPENDENT|NON-INDEPENDENT"), c1.str.contains("INDEPENDENT"),
             c1.str.contains("NOMINEE"), c1.str.contains("ALTERNATE"), c1.str.contains("EXECUTIVE")],
            ["non_executive", "independent", "nominee", "alternate", "executive"], "other")
    return out


# ----------------------------------------------------------------------------- names
def name_tokens(s: str):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().upper()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(rf"\b({HONORIFICS})\b", " ", s)
    s = re.sub(r"[^A-Z ]", " ", s)
    return tuple(s.split())


def _tok_eq(a, b):
    """Token-level match: equal, prefix (>=4 chars, 'SANJIV' ~ 'SANJIVNAYAN'), or near-spelling (ratio >= .86)."""
    if a == b:
        return True
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    if len(s) >= 4 and l.startswith(s):
        return True
    return len(s) >= 5 and SequenceMatcher(None, a, b).ratio() >= 0.86


def _compatible(t1, t2):
    """Order-insensitive, initial-aware, spelling-tolerant name compatibility.
    Every token of the shorter name must match a distinct token of the longer one
    (token-equal, or an initial of it) and at least one full-token match is required.
    Also accepts names that are the same letters run together ('VIJAYRAGHUNATH' ~ 'VIJAY RAGHUNATH')."""
    if sorted("".join(t1)) == sorted("".join(t2)):
        return True
    if len(t1) > len(t2):
        t1, t2 = t2, t1
    if len(t1) < 2:
        return False
    pool = list(t2)
    shared_full = 0
    for t in sorted(t1, key=lambda x: -len(x)):
        if len(t) > 1:
            m = next((p for p in pool if len(p) > 1 and _tok_eq(t, p)), None)
            if m is None:                                  # t2 may hold only an initial for this token
                m = next((p for p in pool if len(p) == 1 and p == t[0]), None)
                if m is None:
                    return False
            else:
                shared_full += 1
            pool.remove(m)
        else:
            m = next((p for p in pool if p[0] == t), None)
            if m is None:
                return False
            pool.remove(m)
    return shared_full >= 1


def _dob_near(d1, d2):
    """Equal, or same year with exactly one of (month, day) differing -- keystroke-typo tolerance."""
    if d1 == d2:
        return True
    return d1.year == d2.year and ((d1.month == d2.month) != (d1.day == d2.day))


class UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.p[b] = a


def resolve_identity(df: pd.DataFrame, use_din=True, dob_col="dob", seed_missing_dob=True) -> pd.Series:
    """Assign a person_id to every row, pooled over all years.

    Atoms = unique (name tokens, dob).  (a) atoms sharing a DOB are merged if names are compatible;
    (b) atoms sharing a valid DIN are merged; (c) atoms lacking DOB attach to the unique compatible
    DOB-bearing person if there is exactly one, else are merged only on exact token-set identity.
    """
    toks = df["name_raw"].map(name_tokens)
    key = pd.DataFrame({"tok": toks, "dob": df[dob_col], "din": df["din8"] if use_din else None})
    atoms = key.assign(_i=np.arange(len(df))).groupby(["tok", "dob"], dropna=False, sort=False)["_i"].apply(list)
    atom_list = [(k[0], k[1], rows) for k, rows in atoms.items()]
    uf = UF(len(atom_list))

    by_dob = defaultdict(list)
    for a, (t, dob, rows) in enumerate(atom_list):
        if pd.notna(dob):
            by_dob[dob].append(a)
    for dob, members in by_dob.items():                               # (a) same DOB + compatible name
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                if _compatible(atom_list[members[i]][0], atom_list[members[j]][0]):
                    uf.union(members[i], members[j])
    # (a') DOB typos: same year, one of month/day differs, and a *strong* name match (>=2 full-token matches)
    by_year = defaultdict(list)
    for a, (t, dob, rows) in enumerate(atom_list):
        if pd.notna(dob):
            by_year[dob.year].append(a)
    for yr, members in by_year.items():
        pref = defaultdict(list)
        for a in members:
            for tk in atom_list[a][0]:
                if len(tk) > 3:
                    pref[tk[:4]].append(a)
        seen = set()
        for lst in pref.values():
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    a, b = lst[i], lst[j]
                    if (a, b) in seen or uf.find(a) == uf.find(b):
                        continue
                    seen.add((a, b))
                    da, db = atom_list[a][1], atom_list[b][1]
                    if da != db and _dob_near(da, db):
                        ta, tb = atom_list[a][0], atom_list[b][0]
                        if _compatible(ta, tb) and sum(len(x) > 1 for x in ta) >= 2 and sum(len(x) > 1 for x in tb) >= 2:
                            uf.union(a, b)
    if use_din:                                                       # (b) shared valid DIN (+ not contradicting DOB)
        din_first = {}
        for a, (t, dob, rows) in enumerate(atom_list):
            for d in set(df["din8"].iloc[rows].dropna()):
                if d in din_first:
                    b = din_first[d]
                    db = atom_list[b][1]
                    if pd.isna(dob) or pd.isna(db) or dob == db:
                        uf.union(a, b)
                else:
                    din_first[d] = a
    if seed_missing_dob:                                              # (c) attach DOB-less atoms
        # index of DOB-bearing roots by long token
        idx = defaultdict(set)
        for a, (t, dob, rows) in enumerate(atom_list):
            if pd.notna(dob):
                for tk in t:
                    if len(tk) > 1:
                        idx[tk].add(a)
        exact = {}
        for a, (t, dob, rows) in enumerate(atom_list):
            if pd.isna(dob):
                cands = None
                for tk in sorted((x for x in t if len(x) > 1), key=lambda x: len(idx[x])):
                    cands = idx[tk] if cands is None else cands & idx[tk]
                roots = {uf.find(c) for c in (cands or ()) if _compatible(t, atom_list[c][0])}
                if len(roots) == 1 and len(t) >= 2:
                    uf.union(a, next(iter(roots)))
                else:                                                 # fall back: exact token-set match
                    k = tuple(sorted(t))
                    if k in exact: uf.union(a, exact[k])
                    else: exact[k] = a
    root_of_row = np.empty(len(df), dtype=int)
    for a, (t, dob, rows) in enumerate(atom_list):
        root_of_row[rows] = uf.find(a)
    return pd.Series(pd.factorize(root_of_row)[0], index=df.index, name="person_id")


# ----------------------------------------------------------------------------- validation
def pairwise_prf(df, pid_col, truth_col):
    """Pairwise precision / recall of co-board links within a snapshot (rows on distinct firms)."""
    def npairs(g):
        n = g["symbol"].value_counts().to_numpy()
        return (n.sum() ** 2 - (n ** 2).sum()) // 2
    pk = sum(npairs(g) for _, g in df.groupby(pid_col))
    pt = sum(npairs(g) for _, g in df.groupby(truth_col))
    pb = sum(npairs(g) for _, g in df.groupby([pid_col, truth_col]))
    p, r = pb / max(pk, 1), pb / max(pt, 1)
    return dict(pairs_name=int(pk), pairs_din=int(pt), pairs_both=int(pb),
                precision=round(p, 4), recall=round(r, 4), f1=round(2 * p * r / max(p + r, 1e-9), 4))


# ----------------------------------------------------------------------------- main
def main(data_dir="data", out_dir="outputs"):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    rep = {"rows": {}}
    frames = [load_year(data_dir / f"nse_board_panel_{y}.csv", y) for y in YEARS]
    df = pd.concat(frames, ignore_index=True)
    rep["rows"]["raw"] = df.groupby("year").size().to_dict()

    # --- DIN: strip, zero-pad, mark placeholders missing
    din = df["din_raw"].str.replace(r"\D", "", regex=True)
    din = din.where(din.str.len().between(1, 8))
    din = din.str.zfill(8)
    din = din.where(~din.isin(["00000000"]))
    df["din8"] = din

    # --- placeholders / empty names
    ph = df["name_raw"].str.contains(PLACEHOLDER_PAT) | (df["name_raw"].str.strip() == "")
    rep["dropped_placeholder"] = int(ph.sum()); df = df[~ph].copy()

    # --- exact duplicates inside a snapshot
    key_cols = ["year", "symbol", "name_raw", "din_raw", "dob", "date_initial", "date_cessation", "role"]
    n0 = len(df); df = df.drop_duplicates(key_cols).copy()
    rep["dropped_exact_duplicates"] = int(n0 - len(df))

    # --- directors who had already left by the snapshot date
    left = df["date_cessation"].notna() & (df["date_cessation"] <= df["snapshot"])
    rep["dropped_ceased_before_snapshot"] = df[left].groupby("year").size().to_dict()
    df = df[~left].copy()

    # --- date-integrity flags (2020-22 rows carry appointment dates later than the snapshot)
    df["flag_appt_after_snapshot"] = df["date_initial"].notna() & (df["date_initial"] > df["snapshot"])
    rep["flag_appt_after_snapshot"] = df.groupby("year")["flag_appt_after_snapshot"].sum().astype(int).to_dict()
    rep["dob_missing_pct"] = (df.groupby("year")["dob"].apply(lambda s: s.isna().mean()) * 100).round(1).to_dict()
    rep["din_missing_pct"] = (df.groupby("year")["din8"].apply(lambda s: s.isna().mean()) * 100).round(1).to_dict()

    # --- identity resolution (pooled over all years -> persistent person_id)
    df = df.reset_index(drop=True)
    df["person_id"] = resolve_identity(df, use_din=True)
    # one row per (year, firm, person): keep the most complete
    df["_c"] = df[["dob", "din8", "date_initial"]].notna().sum(axis=1)
    n0 = len(df)
    df = (df.sort_values("_c", ascending=False)
            .drop_duplicates(["year", "symbol", "person_id"]).drop(columns="_c")
            .sort_values(["year", "symbol", "person_id"]).reset_index(drop=True))
    rep["dropped_same_person_same_firm"] = int(n0 - len(df))
    rep["rows"]["clean"] = df.groupby("year").size().to_dict()

    # --- validation vs DIN (DIN-blind rerun), years with ~complete DIN
    val = {}
    for y in [2023, 2026]:
        s = df[(df.year == y) & df.din8.notna()].copy()
        blind = resolve_identity(s.reset_index(drop=True), use_din=False)
        s["pid_blind"] = blind.to_numpy()
        val[str(y)] = pairwise_prf(s, "pid_blind", "din8")
        # stress test: mimic 2020 (57% DOB missing)
        rng = np.random.default_rng(7)
        s2 = s.reset_index(drop=True).copy()
        s2.loc[rng.random(len(s2)) < 0.57, "dob"] = pd.NaT
        s["pid_stress"] = resolve_identity(s2, use_din=False).to_numpy()
        val[str(y) + "_dob57pct_missing"] = pairwise_prf(s, "pid_stress", "din8")
    rep["identity_validation_vs_DIN"] = val

    df.to_csv(out_dir / "clean_board_panel.csv", index=False)
    with open(out_dir / "preprocessing_report.json", "w") as f:
        json.dump(rep, f, indent=2, default=str)
    print(json.dumps(rep, indent=2, default=str))
    return df


if __name__ == "__main__":
    main(*(sys.argv[1:3]))
