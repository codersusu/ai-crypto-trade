"""Escalate discrepancies from the daily raw-trades survey using a pre-set coverage rule.
One flagged symbol triggers follow-up on that symbol. Two on a day trigger its entire cross section.
"""
from survey import *
def additional():
    from edges import read7
    g,dates=report()
    hints=g[g.flag]
    targets=set(zip(hints.symbol,hints.time))
    across=dates[dates.conflicts>=2].index.astype('int64')//1000000
    d=pd.concat([inputs('perp'),read7('perp_klines'),read7('recovery_perp_klines_1d'),read7('edges_perp_klines_1d')],ignore_index=True)
    d=d[(d.quote>0)&d.time.isin(across)].drop_duplicates(['symbol','time'])
    targets.update(zip(d.symbol,d.time))
    prior=set((x,t) for s,x,t,k in work('all') if s=='perp')
    targets=sorted(targets-prior)
    costs=d.set_index(['symbol','time']).trades.reindex(pd.MultiIndex.from_tuples(targets,names=['symbol','time'])).sum()
    print('survey extensions',len(targets),'possible additional contract fills',int(costs),flush=True)
    return targets
def probe(job):
    from witness import assess
    x,t=job
    day=pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d')
    path=CACHE/'crosscheck'/(x+'_'+day+'.json')
    if path.exists():return [json.loads(path.read_text())]
    profile={}
    bar=('perp',x,t,'minute')
    low=check(bar)
    fills=one((day,x),minute_profile=profile)
    evidence=None
    if profile and low[0][1] is not None:
        k=np.array([v[:11] for v in csvzip((CACHE/endpoint(bar)[0]).read_bytes())],float)
        if len(k)==1440:evidence=assess(job,k,**profile)
    broad=check(('perp',x,t,'trades'),retain=False)
    # Keep the hashes and sufficient statistics, not a second local copy of all trade archives.
    result=dict(records=fills+low+broad,witness=evidence)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(result,default=lambda v:v.item(),allow_nan=False))
    tmp.replace(path)
    return [result]
def main():
    tasks=additional()
    if 'collect' not in sys.argv:return
    result=jobs(tasks,probe,workers=5)
    got=[r for item in result for r in item['records']]
    assert len(got)==len(tasks)*3
    evidence=[item['witness'] for item in result if item['witness'] is not None]
    if evidence:store(pd.DataFrame(evidence).sort_values(['symbol','time']),'extension_witness')
    got.sort(key=lambda t:t[0]['url'])
    dst=HERE/'extension_sources.csv'
    if got:
        write(dst,[{k:r[0][k] for k in ('symbol','time','url','sha256')} for r in got])
    else:dst.write_text('symbol,time,url,sha256\n')
    extra=[r[1] for r in got if r[1] is not None]
    df=pd.DataFrame(extra) if extra else pd.DataFrame(columns=['side','symbol','time','kind'])
    store(df,'extension')
    print('follow-up observations',len(df),flush=True)
if __name__=='__main__':main()
