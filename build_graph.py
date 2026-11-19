"""
Board Interlock Network — Graph Construction
==============================================
Builds the company-company interlock network from the scraped board
membership data (Regime B t1/t2), computes structural statistics, and
constructs formed/dissolved/stable edge labels for link prediction.

USAGE:
    python build_graph.py

Reads from ./data/clean/regimeB_board_t1.csv and regimeB_board_t2.csv
Writes to ./data/graph/

Pipeline:
    1. Load + clean board membership data (dedupe, drop missing-DIN rows
       from edge construction, but keep a record of how many were dropped)
    2. Build bipartite (director-company) edge lists per snapshot
    3. Project to one-mode company-company networks, weighted by number
       of shared directors
    4. Compute structural statistics per snapshot (density, clustering,
       giant component, average path length, degree distribution)
    5. Compare t1 and t2 company-company edge sets to build formed/
       dissolved/stable labels -- the ground truth for link prediction
"""

from __future__ import annotations

import logging
from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd

BASE_DIR = Path(__file__).parent / "data"
CLEAN_DIR = BASE_DIR / "clean"
GRAPH_DIR = BASE_DIR / "graph"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("graph_builder")


# ---------------------------------------------------------------------------
# 1. Load and clean board membership data
# ---------------------------------------------------------------------------

def normalize_category_column(df: pd.DataFrame) -> pd.DataFrame:
    """Reconciles the schema difference between Regime B (single 'category'
    column, e.g. 'Independent Director,Chairperson & Non-Executive Director')
    and Regime C (separate category_1/category_2/category_3 columns) into
    one consistent 'category' field, so downstream code doesn't need to
    know which regime a given year came from."""
    if "category" in df.columns:
        return df  # Regime B: already in the target shape

    if "category_1" in df.columns:
        def combine(row):
            parts = [row.get(f"category_{i}") for i in (1, 2, 3)]
            parts = [p for p in parts if p and str(p).strip() not in ("", "Not Applicable", "nan")]
            return ",".join(parts) if parts else None
        df = df.copy()
        df["category"] = df.apply(combine, axis=1)
        return df

    raise ValueError("Neither 'category' nor 'category_1' found -- unrecognized schema")


def load_board_data(path: Path, snapshot_label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    n_raw = len(df)

    df = normalize_category_column(df)

    # Drop exact duplicate (symbol, director_name, din) rows -- confirmed
    # during verification to be a small number (3 in t1, 3 in t2)
    df = df.drop_duplicates(subset=["symbol", "director_name", "din"])
    n_after_dedup = len(df)

    # Rows with missing DIN ("-" placeholder) can't be reliably used to
    # identify a unique director across companies -- excluded from the
    # bipartite edge list, but logged so the exclusion rate is visible
    # and reproducible, not silently lost.
    # Excludes both the blank placeholder ("-", used before NSE's April 2023
    # DIN-completion FAQ standardized the convention) and the dummy DIN
    # 99999999 that companies are now instructed to use when a director
    # genuinely has no DIN -- see NSE Circular NSE/CML/2023/31, Q1. Neither
    # represents a real, matchable director identity.
    missing_din = df["din"].astype(str).str.strip().isin(["-", "99999999", ""])
    n_missing_din = missing_din.sum()
    df_clean = df[~missing_din].copy()

    log.info(
        f"[{snapshot_label}] Loaded {n_raw} rows -> {n_after_dedup} after dedup "
        f"-> {len(df_clean)} after dropping {n_missing_din} missing-DIN rows "
        f"({n_missing_din / n_after_dedup:.1%})"
    )
    df_clean["din"] = df_clean["din"].astype(str).str.strip()
    df_clean["symbol"] = df_clean["symbol"].astype(str).str.strip()
    return df_clean


# ---------------------------------------------------------------------------
# 2. Bipartite director-company edges
# ---------------------------------------------------------------------------

def build_bipartite_edges(df: pd.DataFrame) -> pd.DataFrame:
    """One row per unique (company, director) pair, identified by DIN only
    -- director_name is dropped since DIN is the unique key used
    throughout the graph construction and name carries no structural
    information. If you need names for readability later (e.g. labeling
    a visualization), join back against the original board CSVs using DIN."""
    edges = df[["symbol", "din", "category"]].drop_duplicates(
        subset=["symbol", "din"]
    )
    return edges.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. One-mode company-company projection
# ---------------------------------------------------------------------------

def project_company_network(bipartite_edges: pd.DataFrame) -> nx.Graph:
    """Two companies are connected if they share >=1 director. Edge weight
    = number of distinct shared directors. This follows the standard
    board-interlock projection method (e.g. Sankar et al. 2015)."""
    G = nx.Graph()

    # add all companies as nodes even if they end up isolated (no shared directors)
    for symbol in bipartite_edges["symbol"].unique():
        G.add_node(symbol)

    # group directors by the set of companies they sit on; for each
    # director, connect every pair of companies they bridge
    director_to_companies = bipartite_edges.groupby("din")["symbol"].apply(set)

    for din, companies in director_to_companies.items():
        if len(companies) < 2:
            continue  # director sits on only one board -- no interlock created
        for c1, c2 in combinations(sorted(companies), 2):
            if G.has_edge(c1, c2):
                G[c1][c2]["weight"] += 1
                G[c1][c2]["_shared_directors_list"].append(din)
            else:
                G.add_edge(c1, c2, weight=1, _shared_directors_list=[din])

    # GraphML doesn't support list-valued attributes -- store the list as
    # a comma-joined string for the graph file, matching the DIN values
    # used elsewhere in the pipeline.
    for u, v, data in G.edges(data=True):
        data["shared_directors"] = ",".join(data.pop("_shared_directors_list"))

    return G


# ---------------------------------------------------------------------------
# 4. Structural statistics
# ---------------------------------------------------------------------------

def compute_structural_stats(G: nx.Graph, label: str) -> dict:
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    isolates = nx.number_of_isolates(G)

    components = list(nx.connected_components(G))
    giant = max(components, key=len) if components else set()
    G_giant = G.subgraph(giant).copy()

    stats = {
        "snapshot": label,
        "num_nodes": n_nodes,
        "num_edges": n_edges,
        "num_isolates": isolates,
        "num_components": len(components),
        "giant_component_size": len(giant),
        "giant_component_pct": len(giant) / n_nodes if n_nodes else 0,
        "density": nx.density(G),
        "avg_clustering": nx.average_clustering(G),
        "avg_degree": sum(dict(G.degree()).values()) / n_nodes if n_nodes else 0,
    }

    # average shortest path length is only meaningful (and only fast) on
    # the giant component, and only if it has more than one node
    if G_giant.number_of_nodes() > 1:
        stats["avg_path_length_giant"] = nx.average_shortest_path_length(G_giant)
        stats["diameter_giant"] = nx.diameter(G_giant)
    else:
        stats["avg_path_length_giant"] = None
        stats["diameter_giant"] = None

    log.info(f"[{label}] nodes={n_nodes} edges={n_edges} "
              f"giant_component={len(giant)} ({stats['giant_component_pct']:.1%}) "
              f"density={stats['density']:.5f}")

    return stats


def compute_centrality(G: nx.Graph, label: str) -> pd.DataFrame:
    """Per-node centrality measures for one snapshot: degree, weighted
    degree (strength -- sum of shared-director counts), closeness,
    betweenness, and eigenvector centrality. Returned in long format
    (one row per company) tagged with the snapshot label, so multiple
    years stack cleanly into one combined panel file."""
    n_nodes = G.number_of_nodes()
    if n_nodes == 0:
        return pd.DataFrame()

    degree = dict(G.degree())
    weighted_degree = dict(G.degree(weight="weight"))
    closeness = nx.closeness_centrality(G)
    betweenness = nx.betweenness_centrality(G)

    # Eigenvector centrality can fail to converge with the standard power-
    # iteration method on graphs with many disconnected components (common
    # here -- ~500+ isolates/small islands per snapshot). The numpy variant
    # (dense eigenvalue solve) is slower but far more robust for a network
    # this size (~2,000 nodes) and handles disconnected components fine
    # (non-dominant components simply get near-zero scores, which is
    # the mathematically correct result, not a failure).
    # try:
    #     eigenvector = nx.eigenvector_centrality_numpy(G, weight="weight")
    # except Exception as e:
    #     log.warning(f"[{label}] eigenvector centrality failed ({e}); filling with None")
    #     eigenvector = {n: None for n in G.nodes()}

    # Eigenvector centrality on the giant component.
    # The full graph is disconnected, so NetworkX's NumPy
    # eigenvector implementation does not provide a consistent
    # result across all components.
    components = list(nx.connected_components(G))

    if components:
        giant = max(components, key=len)
        G_giant_for_eigen = G.subgraph(giant).copy()

        try:
            eigenvector_giant = nx.eigenvector_centrality_numpy(
                G_giant_for_eigen,
                weight="weight"
            )

            # Companies outside the giant component get NaN.
            eigenvector = {
                node: eigenvector_giant.get(node, None)
                for node in G.nodes()
            }

        except Exception as e:
            log.warning(
                f"[{label}] giant-component eigenvector centrality failed ({e}); "
                "filling with None"
            )
            eigenvector = {n: None for n in G.nodes()}
    else:
        eigenvector = {n: None for n in G.nodes()}

    records = []
    for node in G.nodes():
        records.append({
            "snapshot": label,
            "symbol": node,
            "degree": degree.get(node, 0),
            "weighted_degree": weighted_degree.get(node, 0),
            "closeness_centrality": closeness.get(node),
            "betweenness_centrality": betweenness.get(node),
            "eigenvector_centrality": eigenvector.get(node),
        })

    df = pd.DataFrame(records)
    log.info(f"[{label}] centrality computed for {len(df)} nodes")
    return df


# ---------------------------------------------------------------------------
# 5. Link-prediction labels (formed / dissolved / stable)
# ---------------------------------------------------------------------------

def build_edge_labels(G_t1: nx.Graph, G_t2: nx.Graph) -> pd.DataFrame:
    edges_t1 = {tuple(sorted(e)) for e in G_t1.edges()}
    edges_t2 = {tuple(sorted(e)) for e in G_t2.edges()}

    stable = edges_t1 & edges_t2
    dissolved = edges_t1 - edges_t2
    formed = edges_t2 - edges_t1

    log.info(f"Edge comparison: {len(stable)} stable, {len(dissolved)} dissolved, "
              f"{len(formed)} formed (t1 total: {len(edges_t1)}, t2 total: {len(edges_t2)})")

    records = []
    for c1, c2 in stable:
        records.append({"company_1": c1, "company_2": c2, "status": "stable",
                         "weight_from": G_t1[c1][c2]["weight"], "weight_to": G_t2[c1][c2]["weight"]})
    for c1, c2 in dissolved:
        records.append({"company_1": c1, "company_2": c2, "status": "dissolved",
                         "weight_from": G_t1[c1][c2]["weight"], "weight_to": None})
    for c1, c2 in formed:
        records.append({"company_1": c1, "company_2": c2, "status": "formed",
                         "weight_from": None, "weight_to": G_t2[c1][c2]["weight"]})

    df = pd.DataFrame(records)

    # Sanity flag: a very high formed/dissolved rate relative to stable
    # ties usually means a data or matching problem (e.g. t1/t2 too close
    # together, or a company-symbol mismatch between snapshots) rather
    # than genuine turnover -- worth an eyeball check, not a hard failure.
    total = len(stable) + len(dissolved) + len(formed)
    if total > 0:
        stable_rate = len(stable) / total
        if stable_rate < 0.3:
            log.warning(
                f"Only {stable_rate:.1%} of edges are stable across t1->t2 -- "
                f"this is a low retention rate for a ~9-month gap. Worth checking "
                f"for symbol mismatches or an unexpectedly large t1/t2 gap before "
                f"trusting these labels for model training."
            )

    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def process_snapshot(csv_path: Path, label: str) -> tuple[nx.Graph, pd.DataFrame]:
    df = load_board_data(csv_path, label)
    bipartite = build_bipartite_edges(df)
    bipartite.to_csv(GRAPH_DIR / f"director_company_edges_{label}.csv", index=False)

    G = project_company_network(bipartite)
    nx.write_graphml(G, GRAPH_DIR / f"company_network_{label}.graphml")

    return G, bipartite


PANEL_YEARS = list(range(2023, 2027))  # 31-MAR-2023 through 31-MAR-2026
# Scoped to 2023+ deliberately: 2020-2022 have severe DIN completeness gaps
# (77-83% missing) traced to a real regulatory cause -- NSE's DIN-completion
# convention wasn't standardized until Circular NSE/CML/2023/31 (10-Apr-2023).
# Without a reliable DIN, cross-company director identity (the whole basis
# for an interlock edge) can't be trusted for those years. 2020-2022 data is
# still usable for non-identity-dependent analysis (board size, title-based
# gender composition) -- just not for centrality/interlock/link-prediction
# work. See project report, Data Limitations & Regulatory Context section.


def process_panel_snapshot(year: int) -> tuple[nx.Graph, pd.DataFrame] | None:
    """Same as process_snapshot but sourced from the panel file naming
    convention (nse_board_panel_<year>.csv) written by nse_board_scraper.py
    --regime panel. Returns None (with a warning) if that year's file
    doesn't exist yet -- lets the panel build proceed on whatever years
    are available rather than failing entirely."""
    path = CLEAN_DIR / f"nse_board_panel_{year}.csv"
    if not path.exists():
        log.warning(f"{path.name} not found -- skipping {year} (run the scraper for this year first)")
        return None
    return process_snapshot(path, str(year))


def build_consecutive_year_labels(graphs: dict[int, nx.Graph]) -> pd.DataFrame:
    """Formed/dissolved/stable edge labels for every consecutive pair of
    available years (2020->2021, 2021->2022, ...), not just a single t1/t2
    pair -- this is the actual 'dynamic analysis' dataset: it shows you
    edge turnover at every year-over-year step across the full panel."""
    years = sorted(graphs.keys())
    all_labels = []
    for y1, y2 in zip(years, years[1:]):
        df = build_edge_labels(graphs[y1], graphs[y2])
        df["year_from"] = y1
        df["year_to"] = y2
        all_labels.append(df)
    return pd.concat(all_labels, ignore_index=True) if all_labels else pd.DataFrame()


def main():
    graphs = {}
    all_stats = []
    all_centrality = []

    for year in PANEL_YEARS:
        result = process_panel_snapshot(year)
        if result is None:
            continue
        G, bipartite = result
        graphs[year] = G

        all_stats.append(compute_structural_stats(G, str(year)))
        all_centrality.append(compute_centrality(G, str(year)))

    if not graphs:
        print("No panel year files found. Run nse_board_scraper.py --regime panel first.")
        return

    # --- Structural stats trend across all available years ---
    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(GRAPH_DIR / "structural_stats_panel.csv", index=False)

    # --- Centrality: one combined long-format file across all years ---
    centrality_df = pd.concat(all_centrality, ignore_index=True)
    centrality_df.to_csv(GRAPH_DIR / "centrality_panel.csv", index=False)

    # --- Year-over-year formed/dissolved/stable, for every consecutive pair ---
    log.info("=== Building year-over-year edge labels ===")
    labels_df = build_consecutive_year_labels(graphs)
    labels_df.to_csv(GRAPH_DIR / "edge_labels_panel.csv", index=False)

    print(f"\n=== Structural statistics, {min(graphs.keys())}-{max(graphs.keys())} ===")
    print(stats_df.to_string(index=False))

    print("\n=== Top 10 companies by degree centrality, most recent year ===")
    latest_year = max(graphs.keys())
    top10 = (centrality_df[centrality_df["snapshot"] == str(latest_year)]
             .sort_values("degree", ascending=False).head(10))
    print(top10[["symbol", "degree", "weighted_degree", "closeness_centrality",
                  "betweenness_centrality", "eigenvector_centrality"]].to_string(index=False))

    print("\n=== Year-over-year edge turnover ===")
    for (y1, y2), grp in labels_df.groupby(["year_from", "year_to"]):
        counts = grp["status"].value_counts().to_dict()
        print(f"  {y1}->{y2}: {counts}")

    print(f"\nAll outputs written to: {GRAPH_DIR}")


if __name__ == "__main__":
    main()