"""Sector homophily of formed / dissolved / stable ties between consecutive snapshots (uses linkpred snapshot builders)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import linkpred as L
rows = []
for y in L.YEARS[:-1]:
    F, S0, S1, Sp = L.transition(y)
    bc, ic = L.sector_codes(F)
    A0, A1 = S0["A"], S1["A"]; n = len(F)
    iu = np.triu(np.ones((n, n), bool), 1)
    for lvl, c in [("broad", bc), ("industry", ic)]:
        k = c >= 0; both = k[:, None] & k[None, :]; same = both & (c[:, None] == c[None, :])
        def share(mask):
            m = mask & iu & both
            return same[m].sum() / max(m.sum(), 1), int(m.sum())
        cand, nc = share(~A0); form, nf = share(A1 & ~A0); diss, nd = share(A0 & ~A1); stab, ns = share(A0 & A1)
        rows.append(dict(from_year=y, level=lvl, candidates_share=cand, formed_share=form, n_formed=nf, dissolved_share=diss, n_dissolved=nd,
                         stable_share=stab, n_stable=ns, formed_enrichment=form / cand, dissolved_enrichment=diss / cand, stable_enrichment=stab / cand))
pd.DataFrame(rows).round(4).to_csv(L.OUT / "tie_sector_homophily.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
