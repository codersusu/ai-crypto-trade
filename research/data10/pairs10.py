"""Additional minute/hour validation of exchange archive gaps.

Only supply an execution bar when complete one-minute and one-hour bars agree
and independently match the entire daily trade totals. No change to signals.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB/'research/data7'))
from sessions import info,jobs,write,load

PREFIX = 'tail' if '--tail' in sys.argv else 'pair'
TARGET = HERE/'inputs'/('tail.csv.gz' if PREFIX=='tail' else 'extra.csv.gz')


def main(check=False):
    items = load(HERE/(PREFIX+'_needs.csv'))
    work = [('perp',q['symbol'][2:].rstrip('@'),q['date'],'klines') for q in items]
    assert len(set(work))==len(items)
    results = jobs(work,info,workers=4)
    assert len(results)==len(work)
    urls = sorted([dict(url=r['url'],sha256=r['sha256']) for src,_,_ in results for r in src],
                  key=lambda z:z['url'])
    ref = pd.read_csv(LAB/'cache/round7/perp.csv',na_filter=False).set_index(['symbol','time'])
    assert ref.index.is_unique
    final, audit = [], []
    for _,day,bars in sorted(results,key=lambda tup:(tup[1]['symbol'],tup[1]['date'])):
        symbol = day['symbol']
        ts = pd.Timestamp(day['date']).value//1000000
        base = ref.loc[(symbol,ts)]
        ok = day['joined']==day['agree']==24 and day['n1m']==1440 and day['n1h']==24
        ok = ok and all(np.isclose(base[k],day[k+'_'+step],rtol=1.e-6,atol=1.e-6)
                       for k in ('quote','taker','trades') for step in ('1m','1h'))
        audit.append(dict(symbol=symbol,date=day['date'],minutes=day['n1m'],hours=day['n1h'],
                          agree=day['agree'],verified=ok))
        if not ok:
            continue
        row = dict(symbol=symbol,time=ts,slots=7)
        b = {rec['hour']:rec for rec in bars}
        for h in range(3):
            v = b[h]['volume']
            row['v'+str(h)] = v
            if h:
                row['px'+str(h)] = b[h]['quote']/v if v>0 else 0.
        final.append(row)
    data = pd.DataFrame(final).to_csv(index=False)
    if check:
        import gzip
        assert data==gzip.decompress(TARGET.read_bytes()).decode()
        assert urls==load(HERE/(PREFIX+'_sources.csv'))
    else:
        write(HERE/(PREFIX+'_sources.csv'),urls)
        pd.DataFrame(audit).to_csv(HERE/(PREFIX+'_audit.csv'),index=False)
        pd.DataFrame(final).to_csv(TARGET,index=False,compression=dict(method='gzip',mtime=0))
    print('minute and hourly pairs verified',len(final),'of',len(results))


if __name__ == '__main__':
    main('--check' in sys.argv)
