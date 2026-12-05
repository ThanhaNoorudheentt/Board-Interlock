"""
gnn_bip.py -- Graph neural network on the BIPARTITE director-firm graph (LightGCN-style with side information).
Task and metrics are those of mobility.py: predict which (director, firm) seats appear at t+1, then convert to firm-pair ties.
Model: initial embeddings = linear maps of director / firm features; K rounds of symmetric-normalised propagation on the seat graph at t
(K=2: 'GNN', K=0: no message passing); final embedding = mean over layers; score = <z_p, z_f> + firm bias.
Protocol (expanding window, as in gnn_firm.py): epochs chosen on transition T-1 with training on <= T-2, then retrain on <= T-1.  3 seeds.
"""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np, pandas as pd, jax, jax.numpy as jnp, optax
import mobility as MB

OUT, YEARS = MB.OUT, MB.YEARS
DIM, K_NEG, LR, WD, EPOCHS, EVAL_EVERY, SEEDS = 32, 20, 5e-3, 1e-4, 60, 5, [0, 1, 2]


def build(y):
    D = MB.prep(y); n = D["n"]
    P = D["P"].copy(); miss = np.isnan(P[:, 4]).astype(np.float32); P = np.where(np.isnan(P), np.nanmedian(P, 0), P)
    for c in (0, 1, 6, 8, 9): P[:, c] = np.log1p(np.maximum(P[:, c], 0))
    Xp = np.c_[P, miss]; Xp = (Xp - Xp.mean(0)) / (Xp.std(0) + 1e-6)
    bc = D["bc"]; oh = np.zeros((n, 13), np.float32); oh[np.arange(n), np.where(bc >= 0, bc, 12)] = 1
    Ff = D["Fm"][:, :6].copy()
    for c in (0, 1, 3, 4): Ff[:, c] = np.log1p(np.maximum(Ff[:, c], 0))
    Ff = (Ff - Ff.mean(0)) / (Ff.std(0) + 1e-6)
    pi, fi = D["M"].nonzero(); dp = np.asarray(D["M"].sum(1)).ravel(); dfm = np.asarray(D["M"].sum(0)).ravel()
    D.update(Xp=Xp.astype(np.float32), Xf=np.c_[Ff, oh].astype(np.float32), ei=pi.astype(np.int32), ej=fi.astype(np.int32),
             ew=(1 / np.sqrt(dp[pi] * np.maximum(dfm[fi], 1))).astype(np.float32), cand={}, keys=D["pos"][:, 0] * n + D["pos"][:, 1])
    return D


def init(key, dp, df_):
    k = jax.random.split(key, 3); g = lambda kk, a, b: jax.random.normal(kk, (a, b)) * np.sqrt(2.0 / (a + b))
    return dict(Wp=g(k[0], dp, DIM), bp=jnp.zeros(DIM), Wf=g(k[1], df_, DIM), bf=jnp.zeros(DIM), wb=jnp.zeros(df_), b0=jnp.zeros(()))


def embed(p, D, K):
    Ep = D["Xp"] @ p["Wp"] + p["bp"]; Ef = D["Xf"] @ p["Wf"] + p["bf"]; zp, zf = [Ep], [Ef]
    for _ in range(K):
        Ep, Ef = (jax.ops.segment_sum(Ef[D["ej"]] * D["ew"][:, None], D["ei"], D["Xp"].shape[0]),
                  jax.ops.segment_sum(Ep[D["ei"]] * D["ew"][:, None], D["ej"], D["Xf"].shape[0]))
        zp.append(Ep); zf.append(Ef)
    return sum(zp) / (K + 1), sum(zf) / (K + 1), D["Xf"] @ p["wb"] + p["b0"]


def make_step(K):
    def loss(p, Dj, pp, pf, npp, nf, nm):
        zp, zf, b = embed(p, Dj, K)
        sp_ = (zp[pp] * zf[pf]).sum(1) + b[pf]; sn = (zp[npp] * zf[nf]).sum(1) + b[nf]
        l2 = sum((v ** 2).sum() for k, v in p.items() if k[0] == "W")
        return jax.nn.softplus(-sp_).mean() + (jax.nn.softplus(sn) * nm).sum() / nm.sum() + WD * l2
    opt = optax.adam(LR)
    @jax.jit
    def step(p, st, Dj, pp, pf, npp, nf, nm):
        l, g = jax.value_and_grad(loss)(p, Dj, pp, pf, npp, nf, nm); up, st = opt.update(g, st, p); return optax.apply_updates(p, up), st, l
    return step, opt


def to_jax(D):
    return dict(Xp=jnp.asarray(D["Xp"]), Xf=jnp.asarray(D["Xf"]), ei=jnp.asarray(D["ei"]), ej=jnp.asarray(D["ej"]), ew=jnp.asarray(D["ew"]))


def sample(D, rng):
    pos = D["pos"]; ps = np.repeat(pos[:, 0], K_NEG); fs = rng.integers(0, D["n"], len(ps)); hard = rng.random(len(ps)) < 0.5
    for i in np.flatnonzero(hard):
        p = ps[i]; c = D["cand"].get(p)
        if c is None: c = D["cand"][p] = np.flatnonzero(D["S2"][p] > 0)
        if len(c): fs[i] = c[rng.integers(len(c))]
    ok = ~D["seats"][ps, fs] & ~np.isin(ps * D["n"] + fs, D["keys"])
    return pos[:, 0], pos[:, 1], ps, fs, ok.astype(np.float32)


def scores(p, D, Dj, K):
    zp, zf, b = embed(p, Dj, K)
    return np.asarray(zp @ zf.T + b[None, :], dtype=np.float32)


def train(trainD, K, seed, epochs, valD=None):
    rng = np.random.default_rng(seed); step, opt = make_step(K); trainJ = [to_jax(D) for D in trainD]
    p = init(jax.random.PRNGKey(seed), trainD[0]["Xp"].shape[1], trainD[0]["Xf"].shape[1]); st = opt.init(p); hist = []
    for ep in range(1, epochs + 1):
        for D, Dj in zip(trainD, trainJ):
            a, b_, c, d, m = sample(D, rng); p, st, _ = step(p, st, Dj, jnp.asarray(a), jnp.asarray(b_), jnp.asarray(c), jnp.asarray(d), jnp.asarray(m))
        if valD is not None and ep % EVAL_EVERY == 0:
            MB.rng = np.random.default_rng(123); S = scores(p, valD, to_jax(valD), K); hist.append((ep, MB.rank_metrics(valD, S)["MRR"]))
    return p, hist


if __name__ == "__main__":
    t0 = time.time(); data = {y: build(y) for y in YEARS}; print("built", round(time.time() - t0), flush=True)
    f1, f2 = OUT / "gnn_bip_seat_results.csv", OUT / "gnn_bip_tie_results.csv"
    seat_rows = pd.read_csv(f1).to_dict("records") if f1.exists() else []; tie_rows = pd.read_csv(f2).to_dict("records") if f2.exists() else []
    done = {(r["test"], r["model"]) for r in seat_rows}
    for T in [2023, 2024, 2025]:
        for K, name in [(2, "GNN (2 layers)"), (0, "no message passing")]:
            if (f"{T}->{T+1}", name) in done: continue
            res_s, res_t = [], []
            for seed in SEEDS:
                _, hist = train([data[t] for t in YEARS if t <= T - 2], K, seed, EPOCHS, data[T - 1]); best = max(hist, key=lambda x: x[1])[0]
                p, _ = train([data[t] for t in YEARS if t <= T - 1], K, seed, best)
                D = data[T]; S = scores(p, D, to_jax(D), K); MB.rng = np.random.default_rng(7)
                rs = dict(**MB.rank_metrics(D, S), **MB.full_metrics(D, S), best_epoch=best); Pm = 1 / (1 + np.exp(-S)); rt = MB.derived_pairs(D, Pm)
                res_s.append(rs); res_t.append(rt); print(T, name, seed, {k: round(float(v), 4) for k, v in {**rs, **{'tieAUC': rt['AUC_all'], 'tieAP': rt['AP_all']}}.items()}, round(time.time() - t0), flush=True)
            for rows, res in ((seat_rows, res_s), (tie_rows, res_t)):
                r = pd.DataFrame(res); m = r.mean().to_dict(); sd = r.std().to_dict()
                rows.append(dict(test=f"{T}->{T+1}", model=name, **m, **{k + "_sd": v for k, v in sd.items() if k in ("AUC_full", "Hit10", "MRR", "AUC_all", "AP_all")}))
            pd.DataFrame(seat_rows).to_csv(OUT / "gnn_bip_seat_results.csv", index=False); pd.DataFrame(tie_rows).to_csv(OUT / "gnn_bip_tie_results.csv", index=False)
    print("done", round(time.time() - t0))
