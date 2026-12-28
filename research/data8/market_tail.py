"""Only fill hours after a name has left the liquid shortlist.

Reduce-only exits can outlive the warm-up and liquidity windows. Requests are
the union of contract-months at which an order actually lacked an hour in
alternative pools. They do not affect the signal cache.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB/'research/data7'))
from aggregate import FIELDS, reduce_file, archive, tail, write, jobs, load
from collect import DAY

OUT = HERE/'inputs'
CACHE = LAB/'cache/round8'
SRC = HERE/'tail_sources.csv'


def get(job):
    return tail(job) if job[-1]=='2026-12' else archive(job)


def recover(check):
    if check:
        sources = load(SRC)
    else:
        frames = [pd.read_csv(HERE/'tail_needs.csv',na_filter=False)]
        gaps = pd.concat(frames, ignore_index=True)
        needed = {('perp',x[2:].rstrip('@'),'klines','1h',d[:7]) for x,d in zip(gaps.symbol,gaps.date)}
        # Do not replace an incomplete historical archive with itself.
        known = {(r['symbol'],r['month']) for label in ('hours_core','hours_priority','add_hours','hours_dec')
                 for r in load(LAB/'research/data7/inputs'/(label+'_sources.csv')) if r['side']=='perp'}
        tasks = [k for k in sorted(needed) if (k[1],k[4]) not in known]
        if SRC.exists():
            tasks += [tuple(r[k] for k in ['side','symbol','kind','step','month']) for r in load(SRC)]
        tasks = sorted(set(tasks))
        print('additional months',len(tasks),flush=True)
        sources = sorted(jobs(tasks,get,workers=3),key=lambda r:r['url'])
        assert len(sources)==len(tasks)
    rows = [day for row in sources if row['sha256'] for day in reduce_file(row)]
    raw = pd.DataFrame(rows,columns=FIELDS)
    assert not raw.duplicated(['symbol','time']).any()
    daily = pd.read_csv(LAB/'cache/round7/perp.csv',na_filter=False)
    z = raw.merge(daily,on=['symbol','time'],validate='one_to_one',suffixes=['','_daily'])
    match = (z.slots==7)&(z.errors==0)
    for k in ('quote','taker','volume','o','h','l','c'):
        match &= np.isclose(z[k],z[k+'_daily'],rtol=1.e-4,atol=1.e-7)
    out = z[match][FIELDS].to_csv(index=False)
    if check:
        assert out==(OUT/'tail.csv').read_text()
    else:
        write(SRC,sources)
        (OUT/'tail.csv').write_text(out)
        z[~match][['symbol','time','slots','errors']].to_csv(HERE/'tail_rejected.csv',index=False)
    print('additional contract-days',len(raw),'matched days',match.sum(),'rejected',int((~match).sum()),flush=True)


if __name__ == '__main__':
    recover('--check' in sys.argv)
