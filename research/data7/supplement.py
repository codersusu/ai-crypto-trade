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
    x,t=job
    day=pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d')
    return one((day,x))+check(('perp',x,t,'minute'))+check(('perp',x,t,'trades'))
def main():
    tasks=additional()
    if 'collect' not in sys.argv:return
    got=jobs(tasks,probe,workers=3)
    assert len(got)==len(tasks)*3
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
