cd ~/Downloads/gephi-0.11.2
./bin/gephi


centrality_year.csv:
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