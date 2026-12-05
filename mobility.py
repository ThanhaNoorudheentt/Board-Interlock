"""
mobility.py -- Predicting NEW BOARD SEATS (director -> firm) and converting the predictions into company-company tie scores.
Transition t -> t+1, firms F present in both snapshots.  Candidates: every (director present at t, firm in F) without a seat at t.
Positive: the director holds a seat at the firm in snapshot t+1.  Features use snapshot t (and t-1 for recent-mobility features).
Models: logistic regression, histogram gradient boosting; single-feature baselines.  Conversion to firm-pair scores:
score(a,b) = sum_{p on a} P(p takes seat at b) + sum_{p on b} P(p takes seat at a), scored on the same candidates as the formation task.
"""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import linkpred as L

OUT = L.OUT; df = L.df; YEARS = L.YEARS[:-1]; SEED = L.SEED
rng = np.random.default_rng(SEED)
dob = pd.to_datetime(df.dob, errors="coerce")
BIRTH = pd.Series(dob.dt.year.to_numpy(), index=df.index).groupby(df.person_id).first()
PRES = df.groupby("person_id").year.apply(lambda s: set(s))
FEATS = ["p_nb", "p_bs", "p_ind", "p_exec", "p_age", "p_nsec", "p_maxdeg", "p_years", "p_added", "p_left",
         "f_bs", "f_multi", "f_ind", "f_deg", "f_churn", "f_dbs", "f_sec", "s2", "s2n", "aff"]
LOGF = ["p_nb", "p_bs", "p_maxdeg", "f_bs", "f_multi", "f_deg", "f_churn", "s2", "p_added", "p_left"]


def prep(y):
    F, S0, S1, Sp = L.transition(y); n = len(F)
    d0, d1 = S0["d"], S1["d"]; idx = S0["idx"]
    pers = pd.factorize(d0.person_id)[1]; pid2row = {p: i for i, p in enumerate(pers)}; npers = len(pers)
    M = S0["M"].tocsr().astype(np.float32)
    A = S0["A"].astype(np.float32); deg = A.sum(1)
    C = (M.T @ M).toarray(); np.fill_diagonal(C, 0)
    S2 = (M @ C).astype(np.float32)
    nb = np.asarray(M.sum(1)).ravel()
    nd = S0["node"]; bs, nm, ind = nd.board_size.to_numpy(), nd.n_multi.to_numpy(), nd.indep_share.to_numpy()
    bc, _ = L.sector_codes(F); oh = np.zeros((n, 13), np.float32); oh[np.arange(n), np.where(bc >= 0, bc, 12)] = 1
    Msec = (M @ oh).astype(np.float32)
    own_bs = np.asarray(M @ bs.astype(np.float32)).ravel() / np.maximum(nb, 1)
    role = d0.assign(r=d0.person_id.map(pid2row))
    ind_seats = np.bincount(role[role.role == "independent"].r, minlength=npers) / np.maximum(nb, 1)
    exe_seats = np.bincount(role[role.role == "executive"].r, minlength=npers) / np.maximum(nb, 1)
    maxdeg = np.asarray(M.multiply(deg[None, :]).max(1).todense()).ravel()
    age = (y - BIRTH.reindex(pers).to_numpy())
    yrs = np.array([sum(1 for k in PRES[p] if k < y) for p in pers], np.float32)
    nsec = (Msec[:, :12] > 0).sum(1)
    added = np.zeros(npers, np.float32); left = np.zeros(npers, np.float32); churn = np.zeros(n, np.float32); dbs = np.zeros(n, np.float32)
    if Sp is not None and "d" in Sp:
        dp = Sp["d"]; s_prev = set(zip(dp.person_id, dp.symbol)); s_now = set(zip(d0.person_id, d0.symbol)); pp = set(dp.person_id)
        for p, f in s_now - s_prev:
            if p in pp: added[pid2row[p]] += 1
        for p, f in s_prev - s_now:
            if p in pid2row: left[pid2row[p]] += 1
        fb = dp.groupby("symbol").person_id.apply(set); fn = d0.groupby("symbol").person_id.apply(set)
        for f in F:
            a, b = fb.get(f, set()), fn.get(f, set()); churn[idx[f]] = len(a ^ b); dbs[idx[f]] = len(b) - len(a)
    seats0 = set(zip(d0.person_id.map(pid2row), d0.symbol.map(idx)))
    new = {(pid2row[p], idx[f]) for p, f in zip(d1.person_id, d1.symbol) if p in pid2row and f in idx} - seats0
    pos = np.array(sorted(new), dtype=np.int64).reshape(-1, 2)
    return dict(F=F, n=n, npers=npers, M=M, S2=S2, A0=S0["A"], A1=S1["A"], Msec=Msec, nb=nb, bc=bc,
                P=np.c_[nb, own_bs, ind_seats, exe_seats, age, nsec, maxdeg, yrs, added, left].astype(np.float32),
                Fm=np.c_[bs, nm, ind, deg, churn, dbs, bc].astype(np.float32), pos=pos, seats=M.toarray().astype(bool))


def feats(D, p, f):
    P, Fm = D["P"][p], D["Fm"][f]; s2 = D["S2"][p, f]
    aff = np.where(D["bc"][f] >= 0, D["Msec"][p, np.maximum(D["bc"][f], 0)] / np.maximum(D["nb"][p], 1), np.nan)
    return np.c_[P, Fm, s2, s2 / np.maximum(D["nb"][p], 1), aff].astype(np.float32)


def sample_train(D, k=20):
    pos = D["pos"]; npos = len(pos); seats = D["seats"]; newset = set(map(tuple, pos))
    ps = np.repeat(pos[:, 0], k); fs = rng.integers(0, D["n"], len(ps))
    hard = rng.random(len(ps)) < 0.5
    for i in np.flatnonzero(hard):
        cand = np.flatnonzero(D["S2"][ps[i]] > 0)
        if len(cand): fs[i] = rng.choice(cand)
    ok = ~seats[ps, fs] & np.array([(a, b) not in newset for a, b in zip(ps, fs)])
    ps, fs = ps[ok], fs[ok]
    p = np.r_[pos[:, 0], ps]; f = np.r_[pos[:, 1], fs]; y = np.r_[np.ones(npos), np.zeros(len(ps))]
    return feats(D, p, f), y


def models():
    return {"LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            "GBM": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=SEED, categorical_features=[FEATS.index("f_sec")])}


def prep_X(X, name):
    X = X.copy()
    if name == "LR":
        for c in LOGF: X[:, FEATS.index(c)] = np.log1p(np.maximum(X[:, FEATS.index(c)], 0))
        X[:, FEATS.index("f_sec")] = 0
        X = np.where(np.isnan(X), np.nanmedian(X, 0), X)
    return X


def full_scores(D, mdl, name, block=800):
    S = np.empty((D["npers"], D["n"]), np.float32); fa = np.arange(D["n"])
    for s in range(0, D["npers"], block):
        pb = np.arange(s, min(s + block, D["npers"])); p = np.repeat(pb, D["n"]); f = np.tile(fa, len(pb))
        S[pb] = mdl.predict_proba(prep_X(feats(D, p, f), name))[:, 1].reshape(len(pb), D["n"])
    return S


def rank_metrics(D, S, nneg=99):
    pos = D["pos"]; seats = D["seats"]; newset = set(map(tuple, pos)); hits, rr, auc = [], [], []
    for p, f in pos:
        cand = rng.integers(0, D["n"], nneg * 2); cand = [c for c in cand if not seats[p, c] and (p, c) not in newset][:nneg]
        s_pos, s_neg = S[p, f], S[p, cand]; rank = 1 + (s_neg > s_pos).sum() + 0.5 * (s_neg == s_pos).sum()
        hits.append(rank <= 10); rr.append(1 / rank); auc.append(1 - (rank - 1) / len(cand))
    return dict(AUC_sampled=np.mean(auc), Hit10=np.mean(hits), MRR=np.mean(rr), n_pos=len(pos))


def full_metrics(D, S):
    y = np.zeros_like(S, bool); y[D["pos"][:, 0], D["pos"][:, 1]] = True; mask = ~D["seats"]
    s, yy = S[mask], y[mask]
    return dict(AUC_full=roc_auc_score(yy, s), AP_full=average_precision_score(yy, s), prev_full=yy.mean())


def derived_pairs(D, S):
    """Seat probabilities -> firm-pair tie scores; scored on the formation task (all non-adjacent pairs and distance 2-3)."""
    P = np.where(D["seats"], 0, S).astype(np.float32)
    T = D["M"].T.toarray() @ P
    sc = T + T.T
    n = D["n"]; A0 = D["A0"]; I, J = np.triu_indices(n, 1); k = ~A0[I, J]; I, J = I[k], J[k]
    y = D["A1"][I, J]; A = A0.astype(np.float32); CN = A @ A; dist = np.where(CN > 0, 2, np.where((A @ CN) > 0, 3, 4))[I, J]
    s = sc[I, J]; loc = dist <= 3
    return dict(AUC_all=roc_auc_score(y, s), AP_all=average_precision_score(y, s), AUC_local=roc_auc_score(y[loc], s[loc]),
                AP_local=average_precision_score(y[loc], s[loc]), prev_all=y.mean(), prev_local=y[loc].mean())


if __name__ == "__main__":
    t0 = time.time(); data = {}
    for y in YEARS:
        data[y] = prep(y); print("prep", y, data[y]["npers"], data[y]["n"], len(data[y]["pos"]), round(time.time() - t0), flush=True)
    train = {y: sample_train(data[y]) for y in YEARS}
    import os
    f1, f2 = OUT / "mobility_seat_results.csv", OUT / "mobility_tie_results.csv"
    seat_rows = pd.read_csv(f1).to_dict("records") if f1.exists() else []; tie_rows = pd.read_csv(f2).to_dict("records") if f2.exists() else []
    done = {(r["test"], r["model"]) for r in seat_rows}
    def save():
        pd.DataFrame(seat_rows).to_csv(OUT / "mobility_seat_results.csv", index=False); pd.DataFrame(tie_rows).to_csv(OUT / "mobility_tie_results.csv", index=False)
    for T in [2023, 2024, 2025]:
        D = data[T]; Xtr = np.vstack([train[t][0] for t in YEARS if t <= T - 1]); ytr = np.concatenate([train[t][1] for t in YEARS if t <= T - 1])
        base = {"PA (firm degree)": lambda D: np.tile(D["Fm"][:, 3], (D["npers"], 1)), "S2 (co-director paths)": lambda D: D["S2"],
                "sector affinity": lambda D: np.nan_to_num(D["Msec"][:, np.maximum(D["bc"], 0)] / np.maximum(D["nb"][:, None], 1)) * (D["bc"] >= 0)[None, :]}
        for nm, fn in base.items():
            if (f"{T}->{T+1}", nm) in done: continue
            S = fn(D).astype(np.float32)
            seat_rows.append(dict(test=f"{T}->{T+1}", model=nm, **rank_metrics(D, S), **full_metrics(D, S))); tie_rows.append(dict(test=f"{T}->{T+1}", model=nm, **derived_pairs(D, S)))
        save()
        for name, mdl in models().items():
            if (f"{T}->{T+1}", name) in done: continue
            mdl.fit(prep_X(Xtr, name), ytr); S = full_scores(D, mdl, name)
            seat_rows.append(dict(test=f"{T}->{T+1}", model=name, **rank_metrics(D, S), **full_metrics(D, S))); tie_rows.append(dict(test=f"{T}->{T+1}", model=name, **derived_pairs(D, S)))
            print(T, name, {k: round(v, 4) for k, v in seat_rows[-1].items() if k not in ("test", "model")}, "| tie AUC", round(tie_rows[-1]["AUC_all"], 3), "AP", round(tie_rows[-1]["AP_all"] * 1000, 2), round(time.time() - t0), flush=True)
            save()
    print("done", round(time.time() - t0))
