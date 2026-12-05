"""
analyze.py  --  Board-interlock network analysis of NSE-listed companies, 2020-2026
Follows the design of Sankar, Asokan & Kumar (2015, Social Networks 43:113-120) and extends it
to a seven-snapshot panel.

Reads  outputs/clean_board_panel.csv   (from preprocess.py)
Writes outputs/*.csv, outputs/figures/*.png
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

OUT = Path("outputs"); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
HB = 4                       # "highly boarded" threshold used by Sankar et al. (>= 4 boards)
ER_DRAWS = 5
SEED = 42


# ------------------------------------------------------------------ graph construction
def bipartite(d):
    G = nx.Graph()
    G.add_edges_from((("p", p), ("c", s)) for p, s in zip(d.person_id, d.symbol))
    return G


def company_projection(d, deg):
    """Firms tied when they share >=1 director; edge weight = number of shared directors."""
    W = Counter()
    for _, boards in d[d.person_id.map(deg) >= 2].groupby("person_id").symbol:
        for a, b in itertools.combinations(sorted(set(boards)), 2):
            W[(a, b)] += 1
    G = nx.Graph(); G.add_weighted_edges_from((a, b, w) for (a, b), w in W.items())
    return G


def director_projection(d, deg):
    """Interlocking directors (>=2 boards) tied when they co-sit on >=1 board
    (single-board directors are dropped first, as in Sankar et al.)."""
    W = Counter()
    sub = d[d.person_id.map(deg) >= 2]
    for _, ppl in sub.groupby("symbol").person_id:
        for a, b in itertools.combinations(sorted(set(ppl)), 2):
            W[(a, b)] += 1
    G = nx.Graph(); G.add_weighted_edges_from((a, b, w) for (a, b), w in W.items())
    return G


def giant(G):
    if G.number_of_nodes() == 0:
        return G
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


# ------------------------------------------------------------------ statistics
def net_stats(G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    if n < 3:
        return {}
    return dict(nodes=n, edges=m, avg_degree=2 * m / n, density=nx.density(G),
                avg_clustering=nx.average_clustering(G), global_clustering=nx.transitivity(G),
                avg_path_length=nx.average_shortest_path_length(G), diameter=nx.diameter(G))


def small_world(G, label):
    """L, C against equivalent Erdos-Renyi G(n,m) (mean of ER_DRAWS draws, giant component),
    plus Humphries-Gurney sigma = (C/Cr)/(L/Lr).  Sigma > 1 (typically > 3) = small-world."""
    n, m = G.number_of_nodes(), G.number_of_edges()
    L, C = nx.average_shortest_path_length(G), nx.transitivity(G)
    Ls, Cs = [], []
    for r in range(ER_DRAWS):
        R = giant(nx.gnm_random_graph(n, m, seed=SEED + r))
        Ls.append(nx.average_shortest_path_length(R)); Cs.append(nx.transitivity(R))
    Lr, Cr = float(np.mean(Ls)), float(np.mean(Cs))
    return dict(network=label, L=L, L_rand=Lr, C=C, C_rand=Cr, sigma=(C / Cr) / (L / Lr))


def powerlaw_fit(deg, min_tail=30):
    """Discrete-approximation MLE of alpha with Clauset-style KS choice of kmin.  Returns alpha, kmin, KS, n_tail.
    Reported as a descriptive fit only; a heavy tail is not by itself evidence of small-world structure."""
    k = np.sort(np.asarray(deg)); best = None
    for kmin in sorted(set(k[k >= 1]))[:20]:
        t = k[k >= kmin]
        if len(t) < min_tail:
            break
        alpha = 1 + len(t) / np.sum(np.log(t / (kmin - 0.5)))
        xs = np.unique(t)
        emp = np.array([(t >= x).mean() for x in xs])
        mod = ((xs - 0.5) / (kmin - 0.5)) ** (1 - alpha)
        ks = np.max(np.abs(emp - mod))
        if best is None or ks < best[2]:
            best = (alpha, int(kmin), ks, len(t))
    return dict(zip(["alpha", "kmin", "ks", "n_tail"], best)) if best else {}


def centralities(G):
    """Degree, closeness, betweenness, eigenvector on the giant component (all unweighted)."""
    return pd.DataFrame({
        "degree": pd.Series(nx.degree_centrality(G)),
        "closeness": pd.Series(nx.closeness_centrality(G)),
        "betweenness": pd.Series(nx.betweenness_centrality(G)),
        "eigenvector": pd.Series(nx.eigenvector_centrality_numpy(G)),
    })


def louvain(G, resolution=1.0):
    comms = nx.community.louvain_communities(G, seed=SEED, resolution=resolution)
    comms = sorted(comms, key=len, reverse=True)
    return dict(n_clusters=len(comms), modularity=nx.community.modularity(G, comms),
                top_sizes_pct=[round(100 * len(c) / G.number_of_nodes(), 1) for c in comms[:6]]), comms


# ------------------------------------------------------------------ one snapshot
def analyse_year(d, year, keep_graphs=False):
    deg = d.groupby("person_id").symbol.nunique()
    multi, hb = deg[deg >= 2].index, deg[deg >= HB].index
    firms = d.symbol.nunique()
    ilk_rows = d.person_id.isin(multi)
    firms_ilk = d[ilk_rows].symbol.nunique()
    firms_hb = d[d.person_id.isin(hb)].symbol.nunique()

    B = bipartite(d)
    comps = sorted(nx.connected_components(B), key=lambda c: sum(1 for t, _ in c if t == "c"), reverse=True)
    nfirm = [sum(1 for t, _ in c if t == "c") for c in comps]
    S = dict(year=year, firms=firms, directors=len(deg), directorships=len(d),
             interlocking_firms=firms_ilk, interlocking_firms_pct=100 * firms_ilk / firms,
             interlocking_directors=len(multi), interlocking_directors_pct=100 * len(multi) / len(deg),
             interlocking_directorships=int(ilk_rows.sum()),
             highly_boarded_directors=len(hb), highly_boarded_pct=100 * len(hb) / len(deg),
             firms_with_highly_boarded=firms_hb, firms_with_highly_boarded_pct=100 * firms_hb / firms,
             max_boards_one_director=int(deg.max()), mean_boards_interlockers=float(deg[multi].mean()),
             components_total=len(comps), components_ge2_firms=sum(x >= 2 for x in nfirm),
             isolated_firms=sum(x == 1 for x in nfirm),
             giant_firms=nfirm[0], giant_firms_pct=100 * nfirm[0] / firms,
             largest_island_firms=nfirm[1] if len(nfirm) > 1 else 0)

    # role mix of interlockers (reference paper discusses expertise; the panel carries board role)
    roles = d.assign(ilk=ilk_rows).groupby(["ilk", "role"]).size().unstack(fill_value=0)
    for flag, nm in [(True, "interlockers"), (False, "single_board")]:
        if flag in roles.index:
            r = roles.loc[flag]
            S[f"seat_share_independent_{nm}"] = 100 * r.get("independent", 0) / r.sum()
            S[f"seat_share_executive_{nm}"] = 100 * r.get("executive", 0) / r.sum()

    CN, DN = giant(company_projection(d, deg)), giant(director_projection(d, deg))
    ns = {"company": net_stats(CN), "director": net_stats(DN)}
    sw = [small_world(CN, "company"), small_world(DN, "director")]
    pl = {"company": powerlaw_fit([x for _, x in CN.degree()]), "director": powerlaw_fit([x for _, x in DN.degree()])}
    cl, comms = {}, {}
    for lab, G in [("company", CN), ("director", DN)]:
        cl[lab], comms[lab] = louvain(G)
    cen = {"company": centralities(CN), "director": centralities(DN)}
    res = dict(summary=S, net=ns, small_world=sw, powerlaw=pl, clusters=cl, cen=cen, CN=CN, DN=DN, deg=deg, comms=comms)
    return res


# ------------------------------------------------------------------ longitudinal
def longitudinal(df, res):
    yrs = sorted(res)
    rows = []
    for a, b in zip(yrs[:-1], yrs[1:]):
        fa, fb = set(df[df.year == a].symbol), set(df[df.year == b].symbol)
        both = fa & fb
        ea = {frozenset(e) for e in res[a]["CN"].edges if set(e) <= both}
        eb = {frozenset(e) for e in res[b]["CN"].edges if set(e) <= both}
        da, db = res[a]["deg"], res[b]["deg"]
        ia, ib = set(da[da >= 2].index), set(db[db >= 2].index)
        pa = set(df[df.year == a].person_id); pb = set(df[df.year == b].person_id)
        top = lambda s: set(s.sort_values(ascending=False).head(20).index)
        rows.append(dict(from_year=a, to_year=b, firms_entering=len(fb - fa), firms_exiting=len(fa - fb),
                         company_edge_jaccard=len(ea & eb) / max(len(ea | eb), 1),
                         interlockers_retained_pct=100 * len(ia & ib) / len(ia),
                         interlockers_still_on_any_board_pct=100 * len(ia & pb) / len(ia),
                         top20_boardcount_overlap=len(top(da) & top(db))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ driver
def main(clean=OUT / "clean_board_panel.csv"):
    df = pd.read_csv(clean, low_memory=False)
    label = df.groupby("person_id").name_raw.agg(lambda s: s.value_counts().index[0])
    res, bal_rows = {}, []
    yrs = sorted(df.year.unique())

    for y in yrs:
        print("year", y, flush=True)
        res[y] = analyse_year(df[df.year == y], y)

    # balanced panel: only firms observed in every snapshot (controls for universe growth 1,700 -> 2,291 firms)
    core_firms = set.intersection(*[set(df[df.year == y].symbol) for y in yrs])
    for y in yrs:
        r = analyse_year(df[(df.year == y) & df.symbol.isin(core_firms)], y)
        bal_rows.append({**r["summary"], "company_giant_nodes": r["net"]["company"].get("nodes"),
                         "company_L": r["small_world"][0]["L"], "company_C": r["small_world"][0]["C"]})

    # ---- tables
    summ = pd.DataFrame([res[y]["summary"] for y in yrs]).set_index("year")
    summ.round(3).to_csv(OUT / "yearly_summary.csv")
    pd.DataFrame(bal_rows).set_index("year").round(3).to_csv(OUT / "balanced_panel_summary.csv")
    nrows = [{"year": y, "network": k, **v} for y in yrs for k, v in res[y]["net"].items()]
    pd.DataFrame(nrows).round(4).to_csv(OUT / "giant_component_stats.csv", index=False)
    pd.DataFrame([{"year": y, **s} for y in yrs for s in res[y]["small_world"]]).round(4).to_csv(OUT / "small_world.csv", index=False)
    pd.DataFrame([{"year": y, "network": k, **v} for y in yrs for k, v in res[y]["powerlaw"].items()]).round(4).to_csv(OUT / "degree_powerlaw_fit.csv", index=False)
    pd.DataFrame([{"year": y, "network": k, **{kk: (str(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}}
                  for y in yrs for k, v in res[y]["clusters"].items()]).round(4).to_csv(OUT / "louvain_clusters.csv", index=False)
    longitudinal(df, res).round(4).to_csv(OUT / "longitudinal_persistence.csv", index=False)

    # centrality: top-10 per measure, every year; rank correlations
    top_rows, corr_rows = [], []
    for y in yrs:
        for kind in ["director", "company"]:
            C = res[y]["cen"][kind]; deg = res[y]["deg"]
            for m in C.columns:
                for rk, (node, v) in enumerate(C[m].sort_values(ascending=False).head(10).items(), 1):
                    top_rows.append(dict(year=y, network=kind, measure=m, rank=rk, node=node,
                                         label=label.get(node, node) if kind == "director" else node,
                                         boards=int(deg.get(node, np.nan)) if kind == "director" else np.nan,
                                         score=round(v, 5)))
            cm = C.corr(method="spearman")
            for a, b in itertools.combinations(C.columns, 2):
                corr_rows.append(dict(year=y, network=kind, pair=f"{a}~{b}", spearman=round(cm.loc[a, b], 3)))
    pd.DataFrame(top_rows).to_csv(OUT / "top_central_actors.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(OUT / "centrality_rank_correlations.csv", index=False)

    # persistent core: directors interlocking in >= 5 of 7 snapshots
    degs = pd.DataFrame({y: res[y]["deg"] for y in yrs}).fillna(0)
    core = pd.DataFrame({"label": label, "years_interlocking": (degs >= 2).sum(axis=1), "years_present": (degs > 0).sum(axis=1),
                         "max_boards": degs.max(axis=1)}).loc[lambda x: x.years_interlocking >= 5]
    core.sort_values(["years_interlocking", "max_boards"], ascending=False).to_csv(OUT / "persistent_interlock_core.csv")

    # DIN cross-check where DIN is ~complete (2023-26)
    x = []
    for y in [2023, 2024, 2025, 2026]:
        s = df[df.year == y]
        sd = s.assign(k=s.din8.fillna(pd.Series(["n%d" % i for i in range(len(s))], index=s.index)))
        dd = sd.groupby("k").symbol.nunique(); dp = s.groupby("person_id").symbol.nunique()
        x.append(dict(year=y, interlockers_by_DIN=int((dd >= 2).sum()), interlockers_by_name_identity=int((dp >= 2).sum()),
                      highly_boarded_by_DIN=int((dd >= HB).sum()), highly_boarded_by_name_identity=int((dp >= HB).sum())))
    pd.DataFrame(x).to_csv(OUT / "identity_crosscheck.csv", index=False)

    # NSE's own directorship counter vs our computed board count
    chk = []
    for y in yrs:
        s = df[df.year == y].copy(); s["computed"] = s.person_id.map(res[y]["deg"])
        s = s[s.n_dir_reported.notna()]
        chk.append(dict(year=y, spearman=round(s[["computed", "n_dir_reported"]].corr(method="spearman").iloc[0, 1], 3),
                        pct_exact=round(100 * (s.computed == s.n_dir_reported).mean(), 1),
                        pct_reported_higher=round(100 * (s.n_dir_reported > s.computed).mean(), 1)))
    pd.DataFrame(chk).to_csv(OUT / "nse_reported_vs_computed_boards.csv", index=False)

    # ---- figures
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].plot(summ.index, summ.interlocking_firms_pct, "o-", label="% firms interlocked")
    ax[0].plot(summ.index, summ.giant_firms_pct, "s-", label="% firms in giant component")
    bal = pd.DataFrame(bal_rows).set_index("year")
    ax[0].plot(bal.index, bal.interlocking_firms_pct, "o--", c="grey", label="% interlocked (balanced panel)")
    ax[0].set_title("Firm-level connectivity"); ax[0].legend(fontsize=7); ax[0].set_ylim(0, 100)
    ax[1].plot(summ.index, summ.interlocking_directors_pct, "o-", label="% directors on >=2 boards")
    ax[1].plot(summ.index, summ.highly_boarded_pct, "s-", label=f"% directors on >={HB} boards")
    ax[1].set_title("Director-level concentration"); ax[1].legend(fontsize=7)
    sw = pd.DataFrame([{"year": y, **res[y]["small_world"][0]} for y in yrs]).set_index("year")
    swd = pd.DataFrame([{"year": y, **res[y]["small_world"][1]} for y in yrs]).set_index("year")
    ax[2].plot(sw.index, sw.sigma, "o-", label="company net"); ax[2].plot(swd.index, swd.sigma, "s-", label="director net")
    ax[2].axhline(1, ls=":", c="k"); ax[2].set_title("Small-world index sigma"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "fig1_trends.png", dpi=160); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for a, kind, G in [(ax[0], "company", "CN"), (ax[1], "director", "DN")]:
        for y, c in [(yrs[0], "tab:blue"), (yrs[-1], "tab:red")]:
            ks = pd.Series([k for _, k in res[y][G].degree()]).value_counts(normalize=True).sort_index()
            a.loglog(ks.index, ks.values, "o", ms=3.5, c=c, alpha=.7, label=str(y))
        a.set_title(f"{kind} network degree distribution"); a.set_xlabel("degree k"); a.set_ylabel("P(k)"); a.legend()
    plt.tight_layout(); plt.savefig(FIG / "fig2_degree_distributions.png", dpi=160); plt.close()

    last = yrs[-1]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    for a, G, ttl in [(ax[0], res[last]["CN"], f"Company network {last} (giant component)"),
                      (ax[1], res[last]["DN"], f"Director network {last} (giant component)")]:
        pos = nx.spring_layout(G, seed=SEED, k=1.6 / np.sqrt(G.number_of_nodes()), iterations=60)
        cm = {n: i for i, c in enumerate(nx.community.louvain_communities(G, seed=SEED)) for n in c}
        nx.draw_networkx_edges(G, pos, ax=a, alpha=.06, width=.4)
        nx.draw_networkx_nodes(G, pos, ax=a, node_size=[5 + 2 * d for _, d in G.degree()],
                               node_color=[cm[n] for n in G], cmap="tab10", alpha=.85, linewidths=0)
        a.set_title(ttl); a.axis("off")
    plt.tight_layout(); plt.savefig(FIG / "fig3_giant_components.png", dpi=160); plt.close()

    # ---- console digest
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60)
    print(summ.round(2).T)
    return res


if __name__ == "__main__":
    main()
