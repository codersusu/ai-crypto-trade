"""Resolve disagreement between 1h and wider mark windows with a third mark interval.
This is the historical build step. The small, signed adjudication table is the offline input.
"""
from gap_marks import *
def main():
    firstpass=Path(sys.argv[1]) if len(sys.argv)>1 else LAB/'cache/round7/fund.csv'
    f=pd.read_csv(firstpass,na_filter=False)
    ids,labels=pd.factorize(f.symbol)
    with np.load(IN/'event_hours.npz') as data:
        np.testing.assert_array_equal(data['symbols'],np.array(list(labels)))
        np.testing.assert_array_equal(data['keys'],ids*1000000+f.time.values//HOUR)
        f['hour_price']=data['price']
    flags=(f.estimate==1)&(f.hour_price>0)&((f.hour_price/f.mark-1).abs()>.0001)
    g=f[flags].copy()
    g['day']=g.time//DAY*DAY
    jobs0=set(map(tuple,g[['symbol','day']].to_numpy()))
    print('disputed proxies',len(g),'files',len(jobs0),flush=True)
    records=jobs(jobs0,sample,workers=4)
    assert len(records)==len(jobs0)
    records.sort(key=lambda t:t[0]['url'])
    write(HERE/'disputed_mark_sources.csv',[r[0] for r in records])
    d=pd.DataFrame([v for t in records for v in t[1] if v[1]%HOUR==0],columns='symbol time minute h l c'.split())
    d=d.drop_duplicates()
    g=g.merge(d[['symbol','time','minute']],on=['symbol','time'],how='left',validate='one_to_one')
    g['vote']=np.select([np.isclose(g.minute,g.hour_price,rtol=1.e-6,atol=1.e-12),
                        np.isclose(g.minute,g.mark,rtol=1.e-6,atol=1.e-12)],['hour','original'],default='uncertain')
    print(g.vote.value_counts().to_string(),flush=True)
    store(g[['symbol','time','mark','hour_price','minute','vote']],'disputed_marks')
if __name__=='__main__':main()
