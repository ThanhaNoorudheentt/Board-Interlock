"""
export_gephi.py -- exports the company and director networks (giant components) for Gephi.
Writes gephi/<net>_<year>_nodes.csv, _edges.csv (desktop Gephi) and gephi/<net>_<year>.gexf (Gephi Lite opens GEXF only).
Company nodes: BroadSector, Industry, BoardSize, Community (Louvain).  Director nodes (anonymised D<id>): Boards, MainSector, Community.
Needs outputs/clean_board_panel.csv (preprocess.py), data_sectors/company_sectors_final.csv and analyze.py in the same folder.
Usage:  python export_gephi.py [year ...]      (default: 2020 2026)
"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
import analyze as A

years = [int(a) for a in sys.argv[1:]] or [2020, 2026]; out = Path("gephi"); out.mkdir(exist_ok=True)
df = pd.read_csv("outputs/clean_board_panel.csv", low_memory=False)
sec = pd.read_csv("data_sectors/company_sectors_final.csv", dtype=str, keep_default_na=False).set_index("symbol")
broad = sec.subsector_final.replace("", np.nan); ind = sec.lens_sector.where(sec.lens_sector != "", sec.bse_industry).replace("", np.nan)

def louvain(G):
    comm = {}
    for i, c in enumerate(sorted(nx.community.louvain_communities(G, seed=42), key=len, reverse=True)):
        for n in c: comm[n] = i + 1
    return comm

def gexf(nodes, edges, path):
    G = nx.Graph()
    for _, r in nodes.iterrows():
        G.add_node(str(r.Id), **{k: (v.item() if hasattr(v, "item") else v) for k, v in r.drop("Id").items()})
    for _, r in edges.iterrows(): G.add_edge(str(r.Source), str(r.Target), weight=float(r.Weight))
    nx.write_gexf(G, path)

for y in years:
    d = df[df.year == y][["person_id", "symbol"]]; deg = d.groupby("person_id").symbol.nunique(); bs = d.groupby("symbol").person_id.nunique()
    G = A.giant(A.company_projection(d, deg)); comm = louvain(G)
    nodes = pd.DataFrame({"Id": list(G.nodes)}); nodes["Label"] = nodes.Id; nodes["BroadSector"] = nodes.Id.map(broad).fillna("Unlabelled"); nodes["Industry"] = nodes.Id.map(ind).fillna("Unlabelled")
    nodes["BoardSize"] = nodes.Id.map(bs); nodes["Community"] = nodes.Id.map(comm)
    edges = pd.DataFrame([(u, v, int(w["weight"])) for u, v, w in G.edges(data=True)], columns=["Source", "Target", "Weight"]).assign(Type="Undirected")
    nodes.to_csv(out / f"company_{y}_nodes.csv", index=False); edges.to_csv(out / f"company_{y}_edges.csv", index=False); gexf(nodes, edges, out / f"company_{y}.gexf")
    H = A.giant(A.director_projection(d, deg)); comm = louvain(H)
    dd = d.assign(b=d.symbol.map(broad)).dropna(subset=["b"]); main = dd.groupby("person_id").b.agg(lambda s: s.value_counts().index[0])
    nd = pd.DataFrame({"Id": [f"D{p}" for p in H.nodes]}); nd["Label"] = nd.Id; nd["Boards"] = [int(deg[p]) for p in H.nodes]
    nd["MainSector"] = [main.get(p, "Unlabelled") for p in H.nodes]; nd["Community"] = [comm[p] for p in H.nodes]
    ed = pd.DataFrame([(f"D{u}", f"D{v}", int(w["weight"])) for u, v, w in H.edges(data=True)], columns=["Source", "Target", "Weight"]).assign(Type="Undirected")
    nd.to_csv(out / f"director_{y}_nodes.csv", index=False); ed.to_csv(out / f"director_{y}_edges.csv", index=False); gexf(nd, ed, out / f"director_{y}.gexf")
    print(y, "company", G.number_of_nodes(), G.number_of_edges(), "| director", H.number_of_nodes(), H.number_of_edges())
