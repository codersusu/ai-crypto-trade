"""Generate the local cohort comparison from settled round 6 summaries."""
import json
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
folder=root.parent/'results/round6'
s={}
for panel,prefix in [('raw',''),('units','units_')]:
    source=pd.read_csv(folder/(prefix+'windows.csv.gz'))
    s[panel]={}
    for (name,cap),v in source.groupby(['name','cap']):
        assert len(v)==49
        s[panel].setdefault(name,{})[str(cap)]=(v.sort_values('start')[['cagr','dd']]*100).round(5).values.tolist()
fragment=(root/'cohorts6.html.in').read_text().replace('SERIES_DATA',json.dumps(s,separators=(',',':'),allow_nan=False))
(folder/'entry-month.html').write_text(fragment)
(folder/'cohorts.html').write_text((root/'offline6.html.in').read_text().replace('COHORT_FRAGMENT',fragment))
