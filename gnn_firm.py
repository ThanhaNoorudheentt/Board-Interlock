"""
gnn_firm.py -- GNN link prediction on the company network (same temporal protocol as linkpred.py).
Encoder: 2-layer GraphSAGE-style network on the company graph at snapshot t (dense, mean-normalised adjacency).
Decoder: MLP on [z_i * z_j, |z_i - z_j|].  Trained to separate pairs that become tied at t+1 from other non-adjacent pairs.
Protocol (expanding window): for test transition T the epoch count is chosen on transition T-1 using a model trained on transitions <= T-2,
then retrained on transitions <= T-1.  Mean over 3 seeds.  Variants: 'structure' (log degree only), 'full' (+ board composition + sector one-hot).
Implemented in JAX (CPU); PyTorch could not be installed in the sandbox.
"""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np, pandas as pd
import jax, jax.numpy as jnp, optax
from sklearn.metrics import roc_auc_score, average_precision_score
import linkpred as L

OUT = L.OUT; YEARS = L.YEARS[:-1]
H, O, K_NEG, LR, WD = 64, 32, 20000, 3e-3, 1e-4
EPOCHS, EVAL_EVERY, SEEDS = 120, 10, [0, 1, 2]


def prep(y):
    F, S0, S1, Sp = L.transition(y)
    n = len(F); A = S0["A"].astype(np.float32); nd = S0["node"]
    deg = A.sum(1); bc, _ = L.sector_codes(F)
    oh = np.zeros((n, 13), np.float32); oh[np.arange(n), np.where(bc >= 0, bc, 12)] = 1
    Xs = np.c_[np.log1p(deg)].astype(np.float32)
    Xb = np.c_[np.log1p(nd.board_size), np.log1p(nd.n_multi), np.log1p(nd.max_boards), nd.indep_share].astype(np.float32)
    Xf = np.c_[Xs, Xb, oh]
    Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-6)
    mu, sd = Xf[:, :5].mean(0), Xf[:, :5].std(0) + 1e-6; Xf[:, :5] = (Xf[:, :5] - mu) / sd
    Ah = A + np.eye(n, dtype=np.float32); dinv = 1 / np.sqrt(Ah.sum(1)); Ahat = (Ah * dinv[:, None] * dinv[None, :]).astype(np.float32)
    CN = A @ A; dist = np.where(CN > 0, 2, np.where((A @ CN) > 0, 3, 4)).astype(np.int8)
    I, J = np.triu_indices(n, 1); keep = A[I, J] == 0; I, J = I[keep].astype(np.int32), J[keep].astype(np.int32)
    lab = S1["A"][I, J]; d = dist[I, J]
    return dict(n=n, Ahat=Ahat, X={"structure": Xs, "full": Xf}, I=I, J=J, y=lab, dist=d, pos=np.flatnonzero(lab), local=np.flatnonzero((~lab) & (d <= 3)), neg=np.flatnonzero(~lab))


def init(key, d_in):
    ks = jax.random.split(key, 6); g = lambda k, a, b: jax.random.normal(k, (a, b)) * np.sqrt(2.0 / (a + b))
    return dict(W1s=g(ks[0], d_in, H), W1n=g(ks[1], d_in, H), b1=jnp.zeros(H), W2s=g(ks[2], H, O), W2n=g(ks[3], H, O), b2=jnp.zeros(O),
                D1=g(ks[4], 2 * O, 32), d1=jnp.zeros(32), D2=g(ks[5], 32, 1), d2=jnp.zeros(1))


def encode(p, X, Ahat):
    h = jax.nn.relu(X @ p["W1s"] + (Ahat @ X) @ p["W1n"] + p["b1"])
    return h @ p["W2s"] + (Ahat @ h) @ p["W2n"] + p["b2"]


def decode(p, zi, zj):
    f = jnp.concatenate([zi * zj, jnp.abs(zi - zj)], -1)
    return (jax.nn.relu(f @ p["D1"] + p["d1"]) @ p["D2"] + p["d2"])[:, 0]


def loss_fn(p, X, Ahat, pi, pj, ni, nj):
    z = encode(p, X, Ahat)
    sp, sn = decode(p, z[pi], z[pj]), decode(p, z[ni], z[nj])
    l2 = sum((v ** 2).sum() for k, v in p.items() if k[0] in "WD")
    return jax.nn.softplus(-sp).mean() + jax.nn.softplus(sn).mean() + WD * l2


opt = optax.adam(LR)


@jax.jit
def step(p, st, X, Ahat, pi, pj, ni, nj):
    l, g = jax.value_and_grad(loss_fn)(p, X, Ahat, pi, pj, ni, nj)
    up, st = opt.update(g, st, p); return optax.apply_updates(p, up), st, l


enc_j = jax.jit(encode); dec_j = jax.jit(decode)


def score_all(p, D, variant):
    z = enc_j(p, D["X"][variant], D["Ahat"]); out = np.empty(len(D["I"]), np.float32)
    for s in range(0, len(out), 400_000):
        out[s:s + 400_000] = np.asarray(dec_j(p, z[D["I"][s:s + 400_000]], z[D["J"][s:s + 400_000]]))
    return out


def metrics(D, s):
    loc = D["dist"] <= 3; y = D["y"]
    return dict(AUC_all=roc_auc_score(y, s), AP_all=average_precision_score(y, s), AUC_local=roc_auc_score(y[loc], s[loc]), AP_local=average_precision_score(y[loc], s[loc]),
                prev_all=y.mean(), prev_local=y[loc].mean())


def train(train_D, variant, seed, epochs, val_D=None):
    rng = np.random.default_rng(seed); p = init(jax.random.PRNGKey(seed), train_D[0]["X"][variant].shape[1]); st = opt.init(p); hist = []
    for ep in range(1, epochs + 1):
        for D in train_D:
            pi = D["pos"]; half = K_NEG // 2
            ni = np.concatenate([rng.choice(D["local"], half), rng.choice(D["neg"], half)])
            p, st, l = step(p, st, D["X"][variant], D["Ahat"], D["I"][pi], D["J"][pi], D["I"][ni], D["J"][ni])
        if val_D is not None and ep % EVAL_EVERY == 0:
            hist.append((ep, average_precision_score(val_D["y"], score_all(p, val_D, variant))))
    return p, hist


if __name__ == "__main__":
    t0 = time.time(); data = {}
    ff = OUT / "gnn_firm_results.csv"; rows = pd.read_csv(ff).to_dict("records") if ff.exists() else []; done = {(r["test"], r["model"]) for r in rows}
    for y in YEARS:
        data[y] = prep(y); print("prep", y, data[y]["n"], len(data[y]["pos"]), round(time.time() - t0), flush=True)
    for T in [2023, 2024, 2025]:
        for variant in ["structure", "full"]:
            if (f"{T}->{T+1}", f"GNN ({variant})") in done: continue
            res = []
            for seed in SEEDS:
                _, hist = train([data[t] for t in YEARS if t <= T - 2], variant, seed, EPOCHS, data[T - 1])
                best = max(hist, key=lambda x: x[1])[0]
                p, _ = train([data[t] for t in YEARS if t <= T - 1], variant, seed, best)
                m = metrics(data[T], score_all(p, data[T], variant)); m.update(best_epoch=best, seed=seed); res.append(m)
                print(T, variant, seed, {k: round(float(v), 4) for k, v in m.items()}, round(time.time() - t0), flush=True)
            r = pd.DataFrame(res); rows.append(dict(test=f"{T}->{T+1}", model=f"GNN ({variant})", **r.drop(columns="seed").mean().to_dict(),
                                                   **{c + "_sd": r[c].std() for c in ["AUC_all", "AP_all", "AUC_local", "AP_local"]}))
            pd.DataFrame(rows).to_csv(OUT / "gnn_firm_results.csv", index=False)
    print("done", round(time.time() - t0))
