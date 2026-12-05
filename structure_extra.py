"""Extra structural analyses for the paper: heavy-tail model comparison, bipartite null model, matched-resolution Louvain."""
import warnings; warnings.filterwarnings("ignore")
import json, random, sys
import numpy as np, pandas as pd, networkx as nx, powerlaw
import analyze as A
OUT = A.OUT / "paper"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(A.OUT / "clean_board_panel.csv", low_memory=False)
rows_pl, rows_null, rows_res = [], [], []

def rewire(pairs, rng, nswap):
    P = pairs.copy(); E = set(map(tuple, P)); m = len(P); done = 0; tries = 0
    while done < nswap and tries < 20 * nswap:
        tries += 1
        i, j = rng.integers(0, m, 2)
        (p1, f1), (p2, f2) = P[i], P[j]
        if p1 == p2 or f1 == f2 or (p1, f2) in E or (p2, f1) in E: continue
        E.discard((p1, f1)); E.discard((p2, f2)); E.add((p1, f2)); E.add((p2, f1))
        P[i] = (p1, f2); P[j] = (p2, f1); done += 1
    return P

for y in sorted(df.year.unique()):
    print(y, flush=True)
    d = df[df.year == y][["person_id", "symbol"]]
    deg = d.groupby("person_id").symbol.nunique()
    CN = A.giant(A.company_projection(d, deg)); DN = A.giant(A.director_projection(d, deg))
    # (1) heavy-tail comparison on giant-component degree sequences
    for lab, G in [("company", CN), ("director", DN)]:
        k = np.array([x for _, x in G.degree()])
        f = powerlaw.Fit(k, discrete=True, verbose=False)
        r = dict(year=y, network=lab, alpha=f.power_law.alpha, xmin=f.power_law.xmin, n_tail=int((k >= f.power_law.xmin).sum()), n=len(k))
        for alt in ["lognormal", "exponential", "truncated_power_law", "stretched_exponential"]:
            R, p = f.distribution_compare("power_law", alt, normalized_ratio=True)
            r[f"R_pl_vs_{alt}"] = R; r[f"p_{alt}"] = p
        rows_pl.append(r)
    # (2) bipartite degree-preserving null model
    pairs = list(zip(d.person_id.to_numpy(), d.symbol.to_numpy()))
    pairs = np.array(pairs, dtype=object)
    rng = np.random.default_rng(A.SEED + int(y))
    obs = {}
    for lab, G in [("company", CN), ("director", DN)]:
        obs[lab] = dict(L=nx.average_shortest_path_length(G), C=nx.transitivity(G), nodes=G.number_of_nodes())
    nul = {"company": [], "director": []}
    for r_ in range(10):
        P = rewire([tuple(x) for x in pairs], rng, 10 * len(pairs))
        dn = pd.DataFrame(P, columns=["person_id", "symbol"])
        dn["person_id"] = dn.person_id.astype(int)
        dg = dn.groupby("person_id").symbol.nunique()
        for lab, fn in [("company", A.company_projection), ("director", A.director_projection)]:
            G = A.giant(fn(dn, dg))
            nul[lab].append(dict(L=nx.average_shortest_path_length(G), C=nx.transitivity(G), nodes=G.number_of_nodes()))
    for lab in obs:
        nd = pd.DataFrame(nul[lab])
        rows_null.append(dict(year=y, network=lab, L_obs=obs[lab]["L"], L_null=nd.L.mean(), L_null_sd=nd.L.std(),
                              C_obs=obs[lab]["C"], C_null=nd.C.mean(), C_null_sd=nd.C.std(),
                              nodes_obs=obs[lab]["nodes"], nodes_null=nd.nodes.mean(),
                              z_C=(obs[lab]["C"] - nd.C.mean()) / nd.C.std(), z_L=(obs[lab]["L"] - nd.L.mean()) / nd.L.std(),
                              C_ratio=obs[lab]["C"] / nd.C.mean(), L_ratio=obs[lab]["L"] / nd.L.mean()))
    # (3) Louvain at several resolutions
    for lab, G in [("company", CN), ("director", DN)]:
        for res in [1.0, 2.5, 2.75]:
            st, _ = A.louvain(G, res)
            rows_res.append(dict(year=y, network=lab, resolution=res, n_clusters=st["n_clusters"], modularity=st["modularity"], top_sizes_pct=str(st["top_sizes_pct"])))
    pd.DataFrame(rows_pl).to_csv(OUT / "heavy_tail_comparison.csv", index=False)
    pd.DataFrame(rows_null).to_csv(OUT / "bipartite_null_smallworld.csv", index=False)
    pd.DataFrame(rows_res).to_csv(OUT / "louvain_resolutions.csv", index=False)
print("done")
