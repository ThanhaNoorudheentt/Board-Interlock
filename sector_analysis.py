"""
sector_analysis.py -- Sector structure of the interlock network (uses NSE Market Lens sector labels).

Labels: `broad` (12 groups, e.g. Financial Services) and `industry` (59 groups, e.g. Banks) from NSE Market Lens, completed from BSE (via ISIN)
for 291 symbols and from Cogencis iNVEST (NSE classification, broad sector only) for 35 symbols NSE did not return; 2 symbols remain unlabelled and are excluded. Labels are the *current* classification, not point-in-time.

Outputs (outputs/paper/): sector_coverage.csv, sector_rates_{year}.csv, sector_chi2.csv, homophily.csv,
director_sector_span.csv, community_sector_nmi.csv, sector_pair_matrix_2026.csv
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx
from scipy.stats import chi2_contingency
from sklearn.metrics import normalized_mutual_info_score as nmi
import analyze as A

OUT = A.OUT / "paper"; OUT.mkdir(exist_ok=True)
NPERM = 500
rng = np.random.default_rng(A.SEED)
df = pd.read_csv(A.OUT / "clean_board_panel.csv", low_memory=False)
sec = pd.read_csv("data_sectors/company_sectors_final.csv", dtype=str, keep_default_na=False).set_index("symbol")
# broad sector (12) = subsector_final; industry (59) = NSE Market Lens industry, else the BSE industry (same common classification)
broad = sec.subsector_final.replace("", np.nan)
ind = sec.lens_sector.where(sec.lens_sector != "", sec.bse_industry).replace("", np.nan)
not_nse = ~sec.sector_source.str.startswith("NSE")
YEARS = sorted(df.year.unique())


def codes(series, nodes):
    lab = series.reindex(nodes)
    c, uniq = pd.factorize(lab)                       # NaN -> -1
    return c, list(uniq)


def assortativity(eu, ev, lab, k):
    """Newman's attribute assortativity coefficient from edge endpoints (lab=-1 are ignored)."""
    m = (lab[eu] >= 0) & (lab[ev] >= 0)
    a, b = lab[eu][m], lab[ev][m]
    e = np.zeros((k, k)); np.add.at(e, (a, b), 1); np.add.at(e, (b, a), 1); e /= e.sum()
    ai = e.sum(1); s = (ai ** 2).sum()
    return (np.trace(e) - s) / (1 - s), np.trace(e)


def perm_test(eu, ev, lab, k, nperm=NPERM):
    obs, same = assortativity(eu, ev, lab, k)
    known = np.flatnonzero(lab >= 0); r, sm = [], []
    for _ in range(nperm):
        p = lab.copy(); p[known] = lab[rng.permutation(known)]
        x, y = assortativity(eu, ev, p, k); r.append(x); sm.append(y)
    r, sm = np.array(r), np.array(sm)
    return dict(r_obs=obs, r_null=r.mean(), r_null_sd=r.std(), z=(obs - r.mean()) / r.std(),
                same_obs=same, same_null=sm.mean(), enrichment=same / sm.mean(), p_perm=(1 + (r >= obs).sum()) / (1 + nperm))


cov, rates, chi, hom, span, nm_rows = [], {}, [], [], [], []
pair_2026 = None
for y in YEARS:
    print(y, flush=True)
    d = df[df.year == y][["person_id", "symbol"]]
    deg = d.groupby("person_id").symbol.nunique()
    firms = pd.Index(sorted(d.symbol.unique()))
    ilk = d[d.person_id.map(deg) >= 2].symbol.unique()
    f = pd.DataFrame(index=firms); f["interlocked"] = f.index.isin(ilk)
    f["broad"] = broad.reindex(firms).to_numpy(); f["industry"] = ind.reindex(firms).to_numpy()
    f["board_size"] = d.groupby("symbol").person_id.nunique().reindex(firms).to_numpy()
    CN = A.company_projection(d, deg); G = A.giant(CN)
    f["in_giant"] = f.index.isin(G.nodes); f["degree"] = pd.Series(dict(CN.degree())).reindex(firms).fillna(0).to_numpy()
    cov.append(dict(year=y, firms=len(f), with_sector=int(f.broad.notna().sum()), coverage_pct=100 * f.broad.notna().mean(),
                    interlocked_pct_covered=100 * f[f.broad.notna()].interlocked.mean(), interlocked_pct_uncovered=100 * f[f.broad.isna()].interlocked.mean(),
                    median_board_covered=f[f.broad.notna()].board_size.median(), median_board_uncovered=f[f.broad.isna()].board_size.median()))
    for lvl in ["broad", "industry"]:
        g = f[f[lvl].notna()].groupby(lvl).agg(firms=("interlocked", "size"), interlocked=("interlocked", "sum"),
                                              in_giant=("in_giant", "sum"), mean_degree=("degree", "mean"), mean_board_size=("board_size", "mean"))
        g["interlocked_pct"] = 100 * g.interlocked / g.firms; g["giant_pct"] = 100 * g.in_giant / g.firms
        rates[(y, lvl)] = g.reset_index().rename(columns={lvl: "sector"}).assign(year=y, level=lvl)
        ct = pd.crosstab(f[lvl].dropna(), f.loc[f[lvl].notna(), "interlocked"])
        c2, p, dof, _ = chi2_contingency(ct)
        chi.append(dict(year=y, level=lvl, chi2=c2, dof=dof, p=p, cramers_v=np.sqrt(c2 / (ct.values.sum() * (min(ct.shape) - 1)))))

    # ---- homophily on the giant component of the company network
    nodes = list(G.nodes); idx = {n: i for i, n in enumerate(nodes)}
    E = np.array([(idx[u], idx[v]) for u, v in G.edges]); eu, ev = E[:, 0], E[:, 1]
    for lvl, ser in [("broad", broad), ("industry", ind), ("broad_nse_only", broad.where(~not_nse))]:
        lab, uniq = codes(ser, nodes)
        hom.append(dict(year=y, level=lvl, nodes_labelled=int((lab >= 0).sum()), nodes=len(nodes), **perm_test(eu, ev, lab, len(uniq))))

    # ---- generalist directors: do multi-board directors span sectors?
    dd = d.assign(b=d.symbol.map(lambda s: broad.get(s, np.nan))).dropna(subset=["b"])
    dd["bc"] = pd.factorize(dd.b)[0]; fi = pd.factorize(dd.symbol)[0]
    dg = dd.groupby("person_id").symbol.nunique(); keep = dg[dg >= 2].index
    sub = dd[dd.person_id.isin(keep)].assign(fi=fi[dd.person_id.isin(keep).to_numpy()]).sort_values("person_id")
    starts = np.r_[0, np.flatnonzero(np.diff(sub.person_id.to_numpy())) + 1]
    firm_lab = dd.drop_duplicates("symbol").set_index("symbol").bc
    fl_syms = pd.factorize(dd.symbol)[1]; base = firm_lab.reindex(fl_syms).to_numpy()
    fi_sub = sub.fi.to_numpy()

    def stats(lab):
        v = lab[fi_sub]
        mn, mx = np.minimum.reduceat(v, starts), np.maximum.reduceat(v, starts)
        return (mn == mx).mean()
    # distinct sectors per director: need nunique per segment -> use pandas on observed only
    obs_single = stats(base)
    obs_distinct = sub.assign(l=base[fi_sub]).groupby("person_id").l.nunique().mean()
    null_s, null_d = [], []
    for _ in range(NPERM // 2):
        lab = rng.permutation(base); null_s.append(stats(lab))
    for _ in range(40):
        lab = rng.permutation(base); null_d.append(sub.assign(l=lab[fi_sub]).groupby("person_id").l.nunique().mean())
    span.append(dict(year=y, multi_board_directors=len(keep), single_sector_share_obs=obs_single, single_sector_share_null=np.mean(null_s),
                     null_sd=np.std(null_s), z=(obs_single - np.mean(null_s)) / np.std(null_s),
                     mean_distinct_sectors_obs=obs_distinct, mean_distinct_sectors_null=np.mean(null_d)))

    # ---- communities vs sector (Louvain gamma = 1 and coarse gamma = 0.45)
    for gname, gam in [("gamma=1", 1.0), ("gamma=0.45", 0.45)]:
        comms = nx.community.louvain_communities(G, seed=A.SEED, resolution=gam)
        cl = np.zeros(len(nodes), int)
        for ci, c in enumerate(comms):
            for n in c: cl[idx[n]] = ci
        for lvl, ser in [("broad", broad), ("industry", ind)]:
            lab, _ = codes(ser, nodes); m = lab >= 0
            obs = nmi(cl[m], lab[m]); null = [nmi(cl[m], rng.permutation(lab[m])) for _ in range(200)]
            nm_rows.append(dict(year=y, resolution=gname, level=lvl, n_communities=len(comms), nmi=obs, nmi_null=np.mean(null), nmi_null_sd=np.std(null),
                                z=(obs - np.mean(null)) / np.std(null)))

    # ---- sector-pair tie matrix (2026): observed / expected under label permutation
    if y == YEARS[-1]:
        lab, uniq = codes(broad, nodes); k = len(uniq); m = (lab[eu] >= 0) & (lab[ev] >= 0)
        def mat(l):
            M = np.zeros((k, k)); a, b = l[eu][m], l[ev][m]; np.add.at(M, (a, b), 1); np.add.at(M, (b, a), 1); return M
        obs = mat(lab); known = np.flatnonzero(lab >= 0); acc = np.zeros((k, k))
        for _ in range(300):
            p = lab.copy(); p[known] = lab[rng.permutation(known)]; acc += mat(p)
        exp = acc / 300
        pair_2026 = pd.DataFrame(np.log2((obs + 0.5) / (exp + 0.5)), index=uniq, columns=uniq)
        pd.DataFrame(obs, index=uniq, columns=uniq).to_csv(OUT / "sector_pair_obs_2026.csv")

pd.DataFrame(cov).round(3).to_csv(OUT / "sector_coverage.csv", index=False)
pd.concat(rates.values()).round(3).to_csv(OUT / "sector_rates_all.csv", index=False)
pd.DataFrame(chi).to_csv(OUT / "sector_chi2.csv", index=False)
pd.DataFrame(hom).round(4).to_csv(OUT / "homophily.csv", index=False)
pd.DataFrame(span).round(4).to_csv(OUT / "director_sector_span.csv", index=False)
pd.DataFrame(nm_rows).round(4).to_csv(OUT / "community_sector_nmi.csv", index=False)
pair_2026.round(3).to_csv(OUT / "sector_pair_log2ratio_2026.csv")
print("done")
pd.set_option("display.width", 250)
print(pd.DataFrame(cov).round(1).to_string()); print(pd.DataFrame(chi).round(4).to_string()); print(pd.DataFrame(hom).round(3).to_string())
print(pd.DataFrame(span).round(3).to_string()); print(pd.DataFrame(nm_rows).round(3).to_string())
