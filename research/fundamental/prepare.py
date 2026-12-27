"""Private offline extraction from raw public snapshots. Only derived data needed for research."""
import datetime,hashlib,json
from pathlib import Path
import pandas as pd
from global_signal import START,END
def parse(x):
    return datetime.datetime.fromtimestamp(int(x),tz=datetime.timezone.utc).isoformat()
def supply(fp):
    x=json.loads(fp.read_bytes())
    df=pd.DataFrame([[parse(q['date'])[:10],q['totalCirculating'].get('peggedUSD')] for q in x],columns=['date','peggedUSD'])
    return df[df.date.between(START,END)].set_index('date')
if __name__=='__main__':
    fp=Path('test.json')
    a=supply(fp)
    assert len(a)==len(pd.date_range(START,END))
    a.to_csv('supply.csv.gz',compression={'method':'gzip','mtime':0})
    pd.DataFrame([{'source':'https://stablecoins.llama.fi/stablecoincharts/all','data':'totalCirculating.peggedUSD','raw_bytes':fp.stat().st_size,'raw_sha256':hashlib.sha256(fp.read_bytes()).hexdigest(),'download_utc':parse(fp.stat().st_mtime),'first':a.index[0],'last':a.index[-1],'total':len(a)}]).to_csv('global_sources.csv',index=False)

def chains():
    from fetch5 import CHAINS,BASE
    docs=[];series=[]
    for group in BASE:
        for symbol,chain in CHAINS.items():
            import gzip
            fp=Path('raw')/f'{group}.{symbol}.json.gz'
            rec=json.load(gzip.open(fp,'rt'));x=rec.pop('data')
            assert rec['source']==BASE[group]+chain
            assert not any(int(row['date'])%86400 for row in x)
            if group=='stable':a=pd.DataFrame([[parse(q['date'])[:10],q['totalCirculating'].get('peggedUSD')] for q in x],columns=['date','value'])
            else:a=pd.DataFrame([[parse(q['date'])[:10],q['tvl']] for q in x],columns=['date','value'])
            a=a[a.date.between(START,END)].set_index('date')
            assert a.index.is_unique and a.index.is_monotonic_increasing,(chain,group)
            val=a.value.where(a.value>0)
            docs.append(dict(symbol=symbol,chain=chain,metric=group,first=a.index.min(),last=a.index.max(),count=len(a),usable=val.notna().sum(),**rec))
            series.append(val.rename((symbol,group)))
    t=pd.concat(series,axis=1).sort_index()
    t.columns.names=['symbol','metric']
    out=t.stack(level='symbol',future_stack=True).dropna(how='all').reset_index()
    out.to_csv('chains.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    m=pd.DataFrame(docs)
    m.to_csv('chain_sources.csv',index=False)
    print(m.groupby('metric')[['count','usable']].sum())
if __name__=='__main__':chains()
