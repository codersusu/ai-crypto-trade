"""Resolve all flagged spot Kline days with the individual trade tape. No P&L filters."""
from raw_check import *
def verify(pair):
    day,sym=pair
    path=CACHE/'spot_check'/(sym+'_'+day+'.json')
    if path.exists():return [json.loads(path.read_text())]
    record=one((day,sym),'spot',minute_profile={})[0]
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(record,default=lambda v:v.item(),allow_nan=False))
    tmp.replace(path)
    return [record]
def main():
    c=pd.read_csv(IN/'checks.csv.gz',na_filter=False).query('side=="spot"')
    tasks=sorted(set((pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d'),x) for x,t in c[['symbol','time']].values))
    print('spot files',len(tasks),flush=True)
    z=jobs(tasks,verify,workers=3)
    assert len(z)==len(tasks)
    z.sort(key=lambda t:t[0]['url'])
    write(HERE/'spot_fills_sources.csv',[r[0] for r in z])
    df=pd.DataFrame([r[1] for r in z if r[1] is not None])
    print('files',len(df),'fills',df.n.sum(),'gaps',df.errors.sum(),'unordered',df.unordered.sum())
    store(df,'spot_raw')
if __name__=='__main__':main()
