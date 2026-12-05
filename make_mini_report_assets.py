"""
make_mini_report_assets.py -- builds the tables (t1-t6.tex) and the two charts (fig_trends.pdf, fig_sectors.pdf) used in the mini-project report.

Reads the CSV/JSON files written by preprocess.py, analyze.py, sector_analysis.py and linkpred.py / gnn_firm.py (folder `outputs/`, sub-folder `outputs/paper/`).
Writes to  report_assets/tables/t1.tex ... t6.tex  and  report_assets/figs/fig_trends.pdf, fig_sectors.pdf
    t1 data by year | t2 interlocking summary | t3 interlocking by broad sector | t4 giant components | t5 tie turnover | t6 link-prediction AUC/AP
Usage:  python make_mini_report_assets.py [outputs_dir] [report_assets_dir]
"""
import json, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUTD = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs"); RA = Path(sys.argv[2] if len(sys.argv) > 2 else "report_assets")
O, P = OUTD, OUTD / "paper"; T, F = RA / "tables", RA / "figs"; T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
S = pd.read_csv(O / "yearly_summary.csv"); rep = json.load(open(O / "preprocessing_report.json")); G = pd.read_csv(O / "giant_component_stats.csv")
f = lambda x, d=1: f"{x:,.{d}f}"; yrs = list(range(2020, 2027))
def wr(name, txt): (T / name).write_text(txt)

# ---- t1: data by snapshot
rows = [" & ".join([str(y), f(rep["rows"]["raw"][str(y)], 0), f(rep["rows"]["clean"][str(y)], 0), f(S.loc[S.year == y, "firms"].iloc[0], 0), f(S.loc[S.year == y, "directors"].iloc[0], 0)]) + r" \\" for y in yrs]
wr("t1.tex", "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nYear & Raw rows & Clean rows & Firms & Directors \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
# ---- t2: interlocking summary
rows = []
for y in yrs:
    s = S[S.year == y].iloc[0]
    rows.append(" & ".join([str(y), f(s.interlocking_firms_pct), f(s.interlocking_directors_pct), f(s.highly_boarded_directors, 0), f(s.highly_boarded_pct, 2), f(s.giant_firms_pct)]) + r" \\")
wr("t2.tex", "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nYear & Firms interlocked (\\%) & Directors on $\\geq$2 boards (\\%) & Directors on $\\geq$4 boards (n) & Directors on $\\geq$4 boards (\\%) & Firms in giant component (\\%) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
# ---- t3: broad sectors (from sector_analysis.py)
R = pd.read_csv(P / "sector_rates_all.csv"); b26 = R[(R.year == 2026) & (R.level == "broad")].sort_values("firms", ascending=False); b20 = R[(R.year == 2020) & (R.level == "broad")].set_index("sector")
SH = {"Consumer Discretionary": "Consumer discretionary", "Fast Moving Consumer Goods": "FMCG", "Information Technology": "IT", "Financial Services": "Financial services", "Telecommunication": "Telecom"}
rows = [" & ".join([SH.get(x.sector, x.sector), f(x.firms, 0), f(x.interlocked, 0), f(x.interlocked_pct), f(b20.loc[x.sector, "interlocked_pct"])]) + r" \\" for _, x in b26.iterrows()]
wr("t3.tex", "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nBroad sector & Firms (2026) & Interlocked (2026) & Interlocked 2026 (\\%) & Interlocked 2020 (\\%) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
# ---- t4: giant components
def gr(y, net):
    c = G[(G.year == y) & (G.network == net)].iloc[0]; return [f(c.nodes, 0), f(c.edges, 0), f(c.avg_degree, 2), f(c.global_clustering, 3), f(c.avg_path_length, 2), f(c.diameter, 0)]
rows = [" & ".join([f"{net.capitalize()} network, {y}"] + gr(y, net)) + r" \\" for net in ("company", "director") for y in (2020, 2026)]
wr("t4.tex", "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nGiant component & Nodes & Edges & Mean degree & Clustering & Mean path length & Diameter \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
# ---- t5: tie turnover (from linkpred.py)
TO = pd.read_csv(P / "tie_turnover.csv"); M = pd.read_csv(P / "tie_mechanisms.csv"); rows = []
for i, r in TO.iterrows():
    m = M.iloc[i]; fm = m.form_one_board_before + m.form_elsewhere_before + m.form_new_to_panel
    rows.append(" & ".join([f"{int(r.from_year)}$\\to${str(int(r.to_year))[2:]}", f(r.edges0, 0), f(r.formed, 0), f(r.dissolved, 0), f(100 * (1 - r.dissolved / r.edges0)), f(100 * m.form_one_board_before / fm, 0)]) + r" \\")
wr("t5.tex", "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nTransition & Ties at $t$ & Formed & Dissolved & Ties surviving (\\%) & New ties via existing director (\\%) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
# ---- t6: link prediction (linkpred.py + gnn_firm.py)
Fm = pd.read_csv(P / "linkpred_formation_results.csv"); Gn = pd.read_csv(P / "gnn_firm_results.csv"); tests = ["2023->2024", "2024->2025", "2025->2026"]
def row(label, getter):
    r = [label]
    for t in tests: a, b = getter(t); r += [f(a, 3), f(b * 1000, 2)]
    return " & ".join(r) + r" \\"
fa = lambda m: (lambda t: (Fm[(Fm.test == t) & (Fm.model == m) & (Fm.scope == "all pairs")].AUC.iloc[0], Fm[(Fm.test == t) & (Fm.model == m) & (Fm.scope == "all pairs")].AP.iloc[0]))
rows = [row("Preferential attachment (hub score)", fa("PA")), row("Adamic--Adar (common neighbours)", fa("AA")), row("Logistic regression, all features", fa("LR (S+B+H+X)")),
        row("Gradient boosting, all features", fa("GBM (S+B+H+X)")),
        row("Graph neural network (company graph)", lambda t: (Gn[(Gn.test == t) & (Gn.model == "GNN (full)")].AUC_all.iloc[0], Gn[(Gn.test == t) & (Gn.model == "GNN (full)")].AP_all.iloc[0]))]
prev = [Fm[(Fm.test == t) & (Fm.scope == "all pairs")].prevalence.iloc[0] for t in tests]
rows += ["\\midrule", "Random guessing & 0.500 & " + f(prev[0] * 1000, 2) + " & 0.500 & " + f(prev[1] * 1000, 2) + " & 0.500 & " + f(prev[2] * 1000, 2) + r" \\"]
wr("t6.tex", "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n & \\multicolumn{2}{c}{2023$\\to$24} & \\multicolumn{2}{c}{2024$\\to$25} & \\multicolumn{2}{c}{2025$\\to$26} \\\\\nMethod & AUC & AP$\\times10^3$ & AUC & AP$\\times10^3$ & AUC & AP$\\times10^3$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---- charts
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
B1, R1 = "#1f6fb5", "#d1495b"; y = S.year.values
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
ax[0].plot(y, S.interlocking_firms_pct, "o-", c=B1, ms=3, label="firms interlocked"); ax[0].plot(y, S.giant_firms_pct, "s-", c=R1, ms=3, label="firms in giant component")
ax[0].set_ylim(50, 80); ax[0].set_ylabel("% of firms"); ax[0].legend(fontsize=7.5, loc="lower right"); ax[0].set_title("(a) Firms", fontsize=9)
ax[1].plot(y, S.interlocking_directors_pct, "o-", c=B1, ms=3); ax[1].set_ylim(12, 16); ax[1].set_ylabel("% directors on 2+ boards", color=B1)
a2 = ax[1].twinx(); a2.spines["right"].set_visible(True); a2.plot(y, S.highly_boarded_pct, "s-", c=R1, ms=3); a2.set_ylim(1.4, 2.4); a2.set_ylabel("% on 4+ boards", color=R1); ax[1].set_title("(b) Directors", fontsize=9)
for a in ax: a.set_xticks(y); a.set_xticklabels([str(v) for v in y], fontsize=7.5)
plt.tight_layout(); plt.savefig(F / "fig_trends.pdf"); plt.close()
x = b26.sort_values("interlocked_pct"); fig, ax = plt.subplots(figsize=(4.6, 2.9)); ax.barh([SH.get(s, s) for s in x.sector], x.interlocked_pct, color=B1)
for i, (p, n) in enumerate(zip(x.interlocked_pct, x.firms)): ax.text(p + 1, i, f"{p:.0f}%  (n={n})", va="center", fontsize=7)
ax.set_xlim(0, 125); ax.set_xlabel("% of firms interlocked, 2026"); ax.tick_params(axis="y", labelsize=8); plt.tight_layout(); plt.savefig(F / "fig_sectors.pdf"); plt.close()
print("wrote", sorted(p.name for p in T.glob("*.tex")), "and", sorted(p.name for p in F.glob("*.pdf")), "in", RA)
