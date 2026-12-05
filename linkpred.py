"""
linkpred.py -- Predicting formation and dissolution of company-company interlock ties between consecutive annual snapshots.

Design
  * Firms F_t = firms observed in both snapshot t and t+1 (so firm entry/exit is not mistaken for tie change).
  * Company network G_t: firms tied if they share >=1 director (person_id) in snapshot t.
  * Formation task : candidate pairs = all non-adjacent firm pairs in G_t; label = tie present in G_{t+1}.
  * Dissolution task: candidate pairs = ties in G_t; label = tie absent in G_{t+1}.
  * Temporal (expanding-window) evaluation: test transition T is predicted by models trained only on transitions whose
    outcome year is <= the feature year of T. Test transitions: 2023->24, 2024->25, 2025->26.
  * Features come only from the board data (no sector / market-cap, which the panel does not contain).
"""
import warnings; warnings.filterwarnings("ignore")
import itertools, json
import numpy as np, pandas as pd, networkx as nx
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from analyze import OUT, SEED
OUT = OUT / "paper"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(OUT.parent / "clean_board_panel.csv", low_memory=False)
YEARS = sorted(df.year.unique())
_sec = pd.read_csv("data_sectors/company_sectors_final.csv", dtype=str, keep_default_na=False).set_index("symbol")
_broad_s = _sec.subsector_final                                                      # 12 broad sectors (NSE, completed from BSE)
_ind_s = _sec.lens_sector.where(_sec.lens_sector != "", _sec.bse_industry)           # 59 industries
_BROAD = {k: i for i, k in enumerate(sorted(set(_broad_s) - {""}))}
_IND = {k: i for i, k in enumerate(sorted(set(_ind_s) - {""}))}


def sector_codes(F):
    b = np.array([_BROAD.get(_broad_s.get(f, ""), -1) for f in F])
    i = np.array([_IND.get(_ind_s.get(f, ""), -1) for f in F])
    return b, i

rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------- snapshot objects restricted to a firm index
def incidence(d, idx, mask=None):
    dd = d if mask is None else d[mask(d)]
    pid = pd.factorize(d.person_id)[0]                      # shared person codes
    persons = pd.Series(pid, index=d.index)
    r = persons.loc[dd.index].to_numpy(); c = dd.symbol.map(idx).to_numpy()
    return sp.csr_matrix((np.ones(len(dd)), (r, c)), shape=(pid.max() + 1, len(idx)))


def snapshot(y, F):
    idx = {s: i for i, s in enumerate(F)}
    d = df[(df.year == y) & df.symbol.isin(idx)].reset_index(drop=True)
    n = len(F)
    if d.empty:
        return dict(A=np.zeros((n, n), bool), W=np.zeros((n, n)), present=np.zeros(n, bool))
    M = incidence(d, idx)
    W = (M.T @ M).toarray(); np.fill_diagonal(W, 0)
    out = dict(A=W > 0, W=W, d=d, M=M, idx=idx)
    for nm, m in [("exec", lambda x: x.role == "executive"), ("ind", lambda x: x.role == "independent"),
                  ("pc", lambda x: x.is_promoter_chair | x.is_chair)]:
        Mx = incidence(d, idx, m)
        out[nm] = (Mx.T @ Mx).toarray() if nm != "pc" else ((Mx.T @ M) + (M.T @ Mx) - (Mx.T @ Mx)).toarray()
    # firm-level board covariates
    pb = np.asarray(M.sum(0)).ravel()                            # board size (directors)
    dirboards = np.asarray(M.sum(1)).ravel()                     # boards per director (within F)
    multi = (dirboards >= 2).astype(float)
    node = pd.DataFrame({"board_size": pb,
                         "n_multi": np.asarray(M.T @ multi).ravel(),
                         "max_boards": np.asarray([dirboards[M[:, j].nonzero()[0]].max() if pb[j] else 0 for j in range(n)]),
                         "indep_share": np.asarray(incidence(d, idx, lambda x: x.role == "independent").sum(0)).ravel() / np.maximum(pb, 1)})
    out["node"] = node; out["present"] = pb > 0
    return out


def spectral_embed(A, k=16):
    A = A.astype(float); deg = A.sum(1); inv = np.where(deg > 0, deg ** -0.5, 0)
    N = sp.csr_matrix(A * inv[:, None] * inv[None, :])
    u, s, _ = svds(N, k=min(k, A.shape[0] - 2), random_state=SEED)
    e = u * np.sqrt(np.abs(s)); nrm = np.linalg.norm(e, axis=1, keepdims=True)
    return np.where(nrm > 0, e / np.maximum(nrm, 1e-12), 0)


# ---------------------------------------------------------------- features
FEATS_S = ["CN", "jaccard", "AA", "RA", "PA", "dist", "same_comm", "emb_cos"]
FEATS_B = ["bs_min", "bs_max", "multi_min", "multi_max", "maxb_min", "maxb_max", "ind_min", "ind_max"]
FEATS_H = ["past_tie"]
FEATS_X = ["same_broad", "same_ind", "known_both"]


def pair_features(S, Sprev, comm, emb, I, J, F=None):
    A = S["A"].astype(np.float32); n = A.shape[0]
    deg = A.sum(1)
    CN = A @ A
    inv_log = np.where(deg > 1, 1 / np.log(np.maximum(deg, 2)), 0).astype(np.float32)
    inv = np.where(deg > 0, 1 / np.maximum(deg, 1), 0).astype(np.float32)
    AA = (A * inv_log[None, :]) @ A; RA = (A * inv[None, :]) @ A
    A3 = A @ CN
    f = {}
    cn = CN[I, J]; f["CN"] = cn
    f["jaccard"] = cn / np.maximum(deg[I] + deg[J] - cn, 1)
    f["AA"] = AA[I, J]; f["RA"] = RA[I, J]; f["PA"] = deg[I] * deg[J]
    f["dist"] = np.where(cn > 0, 2, np.where(A3[I, J] > 0, 3, 4)).astype(np.float32)
    f["same_comm"] = (comm[I] == comm[J]).astype(np.float32)
    f["emb_cos"] = (emb[I] * emb[J]).sum(1)
    nd = S["node"]
    for nm, col in [("bs", "board_size"), ("multi", "n_multi"), ("maxb", "max_boards"), ("ind", "indep_share")]:
        a, b = nd[col].to_numpy()[I], nd[col].to_numpy()[J]
        f[f"{nm}_min"] = np.minimum(a, b); f[f"{nm}_max"] = np.maximum(a, b)
    f["past_tie"] = Sprev["A"][I, J].astype(np.float32) if Sprev is not None else np.zeros(len(I), np.float32)
    bc, ic = sector_codes(F)
    kb = (bc[I] >= 0) & (bc[J] >= 0); ki = (ic[I] >= 0) & (ic[J] >= 0)
    f["same_broad"] = (kb & (bc[I] == bc[J])).astype(np.float32)
    f["same_ind"] = (ki & (ic[I] == ic[J])).astype(np.float32)
    f["known_both"] = kb.astype(np.float32)
    return pd.DataFrame(f).astype(np.float32)


def louvain_labels(A):
    G = nx.from_numpy_array(A.astype(int))
    lab = np.zeros(A.shape[0], int)
    for c, nodes in enumerate(nx.community.louvain_communities(G, seed=SEED)):
        lab[list(nodes)] = c
    return lab


def transition(y):
    F = sorted(set(df[df.year == y].symbol) & set(df[df.year == y + 1].symbol))
    S0, S1 = snapshot(y, F), snapshot(y + 1, F)
    Sp = snapshot(y - 1, F) if (y - 1) in YEARS else None
    return F, S0, S1, Sp


# ---------------------------------------------------------------- formation task
def formation_data(y, sample_neg=None):
    F, S0, S1, Sp = transition(y)
    n = len(F)
    I, J = np.triu_indices(n, 1)
    keep = ~S0["A"][I, J]; I, J = I[keep], J[keep]                    # non-adjacent at t
    comm = louvain_labels(S0["A"]); emb = spectral_embed(S0["A"])
    lab = S1["A"][I, J].astype(int)
    X = pair_features(S0, Sp, comm, emb, I, J, F)
    return X, lab, dict(F=n, edges0=int(S0["A"].sum() // 2), edges1=int(S1["A"].sum() // 2),
                        formed=int(lab.sum()), candidates=len(lab))


def subsample(X, y, rng, n_neg_uniform=200_000, n_neg_local=100_000):
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    loc = neg[X["dist"].to_numpy()[neg] <= 3]
    take = np.concatenate([pos, rng.choice(neg, min(n_neg_uniform, len(neg)), replace=False),
                           rng.choice(loc, min(n_neg_local, len(loc)), replace=False)])
    take = np.unique(take)
    return X.iloc[take], y[take]


def evaluate(y, s, mask=None):
    if mask is not None: y, s = y[mask], s[mask]
    return dict(AUC=roc_auc_score(y, s), AP=average_precision_score(y, s), prevalence=y.mean(),
                P_at_n=y[np.argsort(-s)[:int(y.sum())]].mean())


def run_formation():
    data, subs = {}, {}
    for y_ in YEARS[:-1]:                                   # keep full matrices only for test transitions (RAM)
        Xf, yf, inf = formation_data(y_)
        subs[y_] = subsample(Xf, yf, rng)
        data[y_] = (Xf, yf, inf) if y_ in (2023, 2024, 2025) else (None, None, inf)
        print("built", y_, flush=True)
    turnover = []
    res, curves, imp = [], {}, []
    for T in [2023, 2024, 2025]:
        Xte, yte, info = data[T]
        trn = [t for t in YEARS[:-1] if t + 1 <= T]
        parts = [subs[t] for t in trn]
        Xtr = pd.concat([p[0] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
        local = Xte["dist"].to_numpy() <= 3
        # single heuristics
        for h in ["CN", "jaccard", "AA", "RA", "PA", "emb_cos", "past_tie", "same_broad", "same_ind"]:
            s = Xte[h].to_numpy()
            for scope, m in [("all pairs", None), ("distance 2-3", local)]:
                res.append(dict(test=f"{T}->{T+1}", model=h, scope=scope, **evaluate(yte, s, m)))
        models = {
            "LR (S+B+H)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
            "GBM (S)": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=SEED),
            "GBM (S+B)": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=SEED),
            "GBM (S+B+H)": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=SEED),
            "LR (S+B+H+X)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
            "GBM (S+B+H+X)": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=SEED),
        }
        cols = {"LR (S+B+H)": FEATS_S + FEATS_B + FEATS_H, "GBM (S)": FEATS_S, "GBM (S+B)": FEATS_S + FEATS_B,
                "GBM (S+B+H)": FEATS_S + FEATS_B + FEATS_H,
                "LR (S+B+H+X)": FEATS_S + FEATS_B + FEATS_H + FEATS_X, "GBM (S+B+H+X)": FEATS_S + FEATS_B + FEATS_H + FEATS_X}
        for nm, mdl in models.items():
            Xa, Xb = Xtr[cols[nm]].copy(), Xte[cols[nm]].copy()
            if nm.startswith("LR"):
                for c in ["CN", "AA", "RA", "PA", "bs_min", "bs_max", "multi_min", "multi_max", "maxb_min", "maxb_max"]:
                    Xa[c] = np.log1p(Xa[c]); Xb[c] = np.log1p(Xb[c])
            mdl.fit(Xa, ytr)
            s = mdl.predict_proba(Xb)[:, 1]
            for scope, m in [("all pairs", None), ("distance 2-3", local)]:
                res.append(dict(test=f"{T}->{T+1}", model=nm, scope=scope, **evaluate(yte, s, m)))
            if T == 2025 and nm in ("LR (S+B+H)", "LR (S+B+H+X)", "GBM (S+B+H+X)"):
                p, r, _ = precision_recall_curve(yte, s); fpr, tpr, _ = roc_curve(yte, s)
                curves[nm] = dict(prec=p[::max(len(p) // 400, 1)], rec=r[::max(len(r) // 400, 1)],
                                  fpr=fpr[::max(len(fpr) // 400, 1)], tpr=tpr[::max(len(tpr) // 400, 1)])
            if T == 2025 and nm == "GBM (S+B+H+X)":                    # permutation importance (AP) on a subsample
                Xs, ys = subsample(Xte, yte, np.random.default_rng(1), 60_000, 40_000)
                pi = permutation_importance(mdl, Xs[cols[nm]], ys, scoring="average_precision", n_repeats=5, random_state=SEED)
                imp = pd.DataFrame({"feature": cols[nm], "importance": pi.importances_mean, "sd": pi.importances_std})
        print("formation", T, flush=True)
    for t in YEARS[:-1]:
        i = data[t][2]; turnover.append(dict(from_year=t, to_year=t + 1, **i))
    pd.DataFrame(res).to_csv(OUT / "linkpred_formation_results.csv", index=False)
    imp.sort_values("importance", ascending=False).to_csv(OUT / "linkpred_feature_importance.csv", index=False)
    np.savez(OUT / "linkpred_curves.npz", **{f"{k}|{kk}": vv for k, v in curves.items() for kk, vv in v.items()})
    return turnover


# ---------------------------------------------------------------- dissolution task
def dissolution_data(y):
    F, S0, S1, Sp = transition(y)
    n = len(F); I, J = np.nonzero(np.triu(S0["A"], 1))
    comm = louvain_labels(S0["A"]); emb = spectral_embed(S0["A"])
    X = pair_features(S0, Sp, comm, emb, I, J, F)
    X["weight"] = S0["W"][I, J]; X["shared_exec"] = S0["exec"][I, J]; X["shared_ind"] = S0["ind"][I, J]
    X["shared_pc"] = S0["pc"][I, J] > 0
    # tie age: consecutive earlier snapshots in which the tie existed
    age = np.zeros(len(I)); alive = np.ones(len(I), bool)
    for k in range(1, 6):
        if (y - k) not in YEARS: break
        Sk = snapshot(y - k, F); alive &= Sk["A"][I, J]; age += alive
    X["tie_age"] = age
    X["deg_min"] = np.minimum(S0["A"].sum(1)[I], S0["A"].sum(1)[J]); X["deg_max"] = np.maximum(S0["A"].sum(1)[I], S0["A"].sum(1)[J])
    lab = (~S1["A"][I, J]).astype(int)
    return X.astype(np.float32), lab, (F, S0, S1, I, J)


DIS_FEATS = ["weight", "shared_exec", "shared_ind", "shared_pc", "tie_age", "deg_min", "deg_max", "CN", "jaccard", "AA", "RA",
             "same_comm", "emb_cos", "bs_min", "bs_max", "multi_min", "multi_max", "ind_min", "ind_max"]
DIS_X = ["same_broad", "same_ind", "known_both"]


def run_dissolution():
    data = {y: dissolution_data(y) for y in YEARS[:-1]}
    res = []
    for T in [2023, 2024, 2025]:
        Xte, yte, _ = data[T]
        trn = [t for t in YEARS[:-1] if t + 1 <= T]
        Xtr = pd.concat([data[t][0] for t in trn]); ytr = np.concatenate([data[t][1] for t in trn])
        for h, sgn in [("weight", -1), ("tie_age", -1), ("jaccard", -1), ("CN", -1), ("shared_exec", -1), ("same_broad", -1)]:
            res.append(dict(test=f"{T}->{T+1}", model=f"{h} (single, lower=dissolves)", **evaluate(yte, sgn * Xte[h].to_numpy())))
        for nm, mdl, cols_ in [("LR", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), DIS_FEATS),
                               ("GBM", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=SEED), DIS_FEATS),
                               ("LR + sector", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), DIS_FEATS + DIS_X),
                               ("GBM + sector", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=SEED), DIS_FEATS + DIS_X)]:
            mdl.fit(Xtr[cols_], ytr); s = mdl.predict_proba(Xte[cols_])[:, 1]
            res.append(dict(test=f"{T}->{T+1}", model=nm, **evaluate(yte, s)))
        print("dissolution", T, flush=True)
    pd.DataFrame(res).to_csv(OUT / "linkpred_dissolution_results.csv", index=False)
    return data


# ---------------------------------------------------------------- mechanisms of tie turnover
def mechanisms(y, diss):
    """How do new ties form and old ties disappear?  Classified by what the shared director(s) did."""
    F, S0, S1, I1, J1 = None, None, None, None, None
    F, S0, S1, Sp = transition(y)
    n = len(F)
    seat0 = set(zip(S0["d"].person_id, S0["d"].symbol)) if "d" in S0 else set()
    seat1 = set(zip(S1["d"].person_id, S1["d"].symbol)) if "d" in S1 else set()
    anyb0 = set(df[df.year == y].person_id); anyb1 = set(df[df.year == y + 1].person_id)
    by0 = S0["d"].groupby("symbol").person_id.apply(set).to_dict(); by1 = S1["d"].groupby("symbol").person_id.apply(set).to_dict()
    form, dis = {"one_board_before": 0, "elsewhere_before": 0, "new_to_panel": 0}, {"kept_one_board": 0, "left_both_still_elsewhere": 0, "left_panel": 0}
    I, J = np.nonzero(np.triu(S1["A"] & ~S0["A"], 1))
    for i, j in zip(I, J):
        a, b = F[i], F[j]; shared = by1.get(a, set()) & by1.get(b, set())
        kinds = []
        for p in shared:
            ina, inb = p in by0.get(a, set()), p in by0.get(b, set())
            kinds.append("one_board_before" if (ina or inb) else ("elsewhere_before" if p in anyb0 else "new_to_panel"))
        form[min(kinds, key=["one_board_before", "elsewhere_before", "new_to_panel"].index)] += 1
    I, J = np.nonzero(np.triu(S0["A"] & ~S1["A"], 1))
    for i, j in zip(I, J):
        a, b = F[i], F[j]; shared = by0.get(a, set()) & by0.get(b, set())
        kinds = []
        for p in shared:
            ina, inb = p in by1.get(a, set()), p in by1.get(b, set())
            kinds.append("kept_one_board" if (ina or inb) else ("left_both_still_elsewhere" if p in anyb1 else "left_panel"))
        dis[min(kinds, key=["kept_one_board", "left_both_still_elsewhere", "left_panel"].index)] += 1
    return dict(from_year=y, to_year=y + 1, **{f"form_{k}": v for k, v in form.items()}, **{f"diss_{k}": v for k, v in dis.items()})


if __name__ == "__main__":
    turn = run_formation()
    data = run_dissolution()
    mech = []
    for y in YEARS[:-1]:
        m = mechanisms(y, data); mech.append(m)
        t = next(x for x in turn if x["from_year"] == y)
        t["dissolved"] = m["diss_kept_one_board"] + m["diss_left_both_still_elsewhere"] + m["diss_left_panel"]
        t["stable"] = t["edges0"] - t["dissolved"]
    pd.DataFrame(turn).to_csv(OUT / "tie_turnover.csv", index=False)
    pd.DataFrame(mech).to_csv(OUT / "tie_mechanisms.csv", index=False)
    print("done")
