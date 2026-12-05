# Board-Interlock Networks of Indian Listed Companies (2020–2026)

Data collection, cleaning, network analysis, link prediction, and report asset generation for NSE-listed company board interlocks.

## Setup

```bash
pip install -r requirements.txt
```

## Pipeline & Scripts

### 1. Data Collection
- `nse_board_scraper.py` — scrapes quarterly corporate governance filings from NSE (2020–2026).
- `fetch_company_sectors.py`, `fetch_sectors_bse.py`, `fetch_sectors_cogencis.py` — fetches sector classifications (NSE Market Lens, BSE via ISIN, Cogencis).
- `download_annual_reports.py`, `extract_governance_section.py` — pre-2020 annual report downloader and governance section parser (Regime A).

### 2. Cleaning, Network Analysis & Link Prediction
Expected inputs:
- `data/nse_board_panel_2020.csv` ... `nse_board_panel_2026.csv`
- `data_sectors/company_sectors_final.csv`

Run order (~1 hour total, ~4 GB RAM):

```bash
python preprocess.py data outputs            # cleaning + entity resolution -> outputs/
python analyze.py                            # network statistics, centrality, small-world
python structure_extra.py                    # degree-preserving bipartite null model
python sector_analysis.py                    # sector rates, chi-square, homophily, NMI
python linkpred.py                           # tie turnover & link prediction (PA, AA, LR, GBM)
python gnn_firm.py                           # GNN on company network (JAX)
python mobility.py && python gnn_bip.py      # director-level seat prediction & bipartite GNN
python make_mini_report_assets.py            # report tables t1-t6 & figures -> report_assets/
python export_gephi.py                       # Gephi / Gephi Lite files -> gephi/
```

Additional / legacy scripts:
- `build_interlock_networks.py`, `build_graph.py` — earlier network-building pipeline.
- `formation_sector.py` — sector homophily of formed / stable / dissolved ties (optional).

## Gephi & Centrality Notes

```bash
cd ~/Downloads/gephi-0.11.2
./bin/gephi
```

Split `centrality_panel.csv` by year:

```bash
python - <<'PY'
import pandas as pd
from pathlib import Path

p = Path("data/graph/centrality_panel.csv")
df = pd.read_csv(p)

for year in range(2023, 2027):
    out = df[df["snapshot"].astype(str) == str(year)].copy()
    out.to_csv(f"data/graph/centrality_{year}.csv", index=False)
    print(year, len(out), "rows")
PY
```
