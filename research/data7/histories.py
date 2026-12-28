"""Reacquire the histories of absent instruments. Do not select by returns or success."""
from collect import *
def dates():
    for s,x in names():
        if s=='perp' and x not in {a['symbol'] for a in load(LAB/'inputs/data/contracts.csv')}:
            for tag in ('klines','markPriceKlines','fundingRate'):yield s,x,tag
        elif s=='spot' and x=='NBT':yield s,x,'klines'
def data(job):
    side,x,tag=job
    r=[];src=[]
    for meta,obs in apipages('missing',side,x,tag,'1d',FIRST,END):
        src.append({**meta,'side':side})
        if tag=='fundingRate':
            for v in obs:
                assert v['symbol']==x+'USDT'
                r.append((x,int(v['fundingTime']),float(v['fundingRate']),float(v.get('markPrice') or 'nan')))
        else:
            for v in obs:r.append((x,int(v[0]),*[float(v[k]) for k in (1,2,3,4,7,10,5,8)]))
    return [(job,src,r)]
def store(df,stem):
    df.to_csv(IN/(stem+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
def tolerate_archive_only(job):
    try:return data(job)
    except HTTPError as exc:
        # Some delisted tickers still expose marks and funding but reject klines.
        # All are independently recovered from the public bulk archive.
        if exc.code!=400 or job[0]!='perp' or job[2]!='klines':raise
        return [(job,[],[])]
def recover():
    work=list(dates());res=jobs(work,tolerate_archive_only,6)
    logs=[];seen={}
    for (s,x,tag),src,parts in sorted(res):
        if not src:print("archive only",s,x,tag,flush=True)
        logs+=src
        seen.setdefault(s+'_'+tag,[]).extend(parts)
    write(HERE/'additional_sources.csv',logs)
    for k,rows in seen.items():
        fields='symbol time rate mark' if k.endswith('fundingRate') else 'symbol time o h l c quote taker volume trades'
        f=pd.DataFrame(rows,columns=fields.split());assert not f.duplicated(['symbol','time']).any()
        print(k,len(f),f.symbol.nunique(),flush=True)
        store(f,k)
    assert len(work)==len(res)
def extra_marks():
    f=pd.read_csv(IN/'perp_fundingRate.csv.gz')
    needs=list(bounds(f[f.mark.fillna(0)<=0]))
    found=jobs(needs,getmarks,5)
    logs=[s for r in found for s in r[0]]
    write(HERE/'more_marks_sources.csv',sorted(logs,key=lambda s:(s['symbol'],s['step'],s['start'])))
    x=pd.DataFrame([s for r in found for s in r[1]],columns='symbol time o h l c step'.split())
    x=x.sort_values(['symbol','time','step']).drop_duplicates(['symbol','time'],keep='last')
    store(x,'more_marks')
    print('added',len(x));assert len(found)==len(needs)
if __name__=='__main__':recover();extra_marks()
