"""Cross-check all incomplete reductions under a short veto against two archived granularities."""
from new9 import HOME, LAB, read, store, DAY, HOUR, OUT
from sessions import info,jobs
import numpy as np
import pandas as pd
import sys


def main(check):
    x=read(LAB/'results/round9/exit_tails.csv.gz')
    z=x[x.alert&x.name.str.endswith(('_guard','_veto'))]
    jobs0=sorted(set(('perp',s.rstrip('@'),d,'klines') for s,d in zip(z.symbol,z.time)))
    print('checking',len(jobs0),'sessions',flush=True)
    data=jobs(jobs0,info,workers=3)
    assert len(data)==len(jobs0)
    sources=[];allbars=[];summary=[]
    for src,report,bars in data:
        sources.extend(dict(url=p['url'],sha256=p['sha256']) for p in src)
        for bar in bars:
            assert bar['agree']
            allbars.append({k:bar[k] for k in ('symbol','time','hour','volume','quote','h','l')})
        summary.append({k:report[k] for k in ('symbol','date','n1m','n1h','joined','agree')})
    key=['symbol','time','hour']
    panel=pd.DataFrame(allbars).sort_values(key)
    assert not panel.duplicated(key).any()
    print(len(panel),'verified hour pairs, expected',24*len(data))
    store(panel,OUT/'unwind.csv.gz',check)
    store(pd.DataFrame(summary).sort_values(['symbol','date']),HOME/'unwind_audit.csv',check)
    src=pd.DataFrame(sources).sort_values('url')
    src['sha256']=src.sha256.replace('',np.nan)
    store(src,HOME/'unwind_sources.csv',check)


if __name__=='__main__':
    main('--check' in sys.argv)
