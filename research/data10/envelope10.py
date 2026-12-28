"""Additional independent minutes for both dates with a settlement discrepancy.
Only expand intraday bounds. Do not edit historical signals or settlement prices.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
sys.path.insert(0,str(LAB/'research/data9'))
from envelope9 import one,jobs,store,read


def main(check=False):
    keys=LAB/'cache/round10'
    held=np.union1d(np.load(keys/'held.npy'),np.load(keys/'months.npy'))
    symbols=np.load(keys/'symbols.npy')
    days=pd.Timestamp('2019-01-01')+pd.to_timedelta(held//len(symbols),unit='D')
    headers=pd.DataFrame(dict(symbol=symbols[held%len(symbols)],date=days.strftime('%Y-%m-%d')))
    known=read(LAB/'research/data9/inputs/envelope.csv.gz')
    earlier=set(zip(known.symbol,known.date))
    focus=headers[headers.date.isin(['2026-02-11','2026-12-22'])]
    items=sorted(set(zip(focus.symbol.str[2:].str.rstrip('@'),focus.date))-earlier)
    print('checking',len(items),'new contract-days out of',len(focus))
    raw=jobs(items,one,workers=3)
    assert len(raw)==len(items)
    src=pd.DataFrame([s for group,j in raw for s in group]).sort_values('url')
    data=pd.DataFrame([q for s,j in raw for q in j]).sort_values(['symbol','date','hour'])
    assert not data.duplicated(['symbol','date','hour']).any()
    assert data.n.eq(60).all() and len(data)==len(items)*24
    src['sha256']=src.sha256.replace('',np.nan)
    store(src,HERE/'envelope_sources.csv',check)
    store(data,HERE/'inputs'/'envelope.csv.gz',check)
    print('minute dates',len(items),'covered hours',len(data))
    print(data[(data.symbol=='GTC')&(data.hour==0)].to_string(index=False))


if __name__=='__main__':main('--check' in sys.argv)
