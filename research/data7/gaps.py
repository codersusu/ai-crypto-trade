"""Cross-check ten interior gaps in the recovered episodes plus one extra bad daily VWAP."""
from intraday import *
def main():
    d=pd.read_csv(IN/'recovery_perp_klines_1d.csv.gz',na_filter=False)
    d=d[d.quote>0].copy()
    pairs=set()
    for x in ['BNX','LIT']:
        z=d.loc[d.symbol==x]
        holes=set(range(int(z.time.min()),int(z.time.max()+1),DAY))-set(z.time)
        pairs.update((x,t) for t in holes)
    invalid=d.loc[vwap_bad(d),['symbol','time']]
    pairs.update(tuple(r) for r in invalid.values)
    work=[('perp',x,t,k) for x,t in pairs for k in ['minute','trades']]
    rows=jobs(work,check,workers=3)
    rows.sort(key=lambda t:t[0]['url'])
    assert len(rows)==len(work)
    write(HERE/'gap_sources.csv',[r[0] for r in rows])
    z=pd.DataFrame([r[1] for r in rows if r[1] is not None])
    store(z,'gap_checks')
    print(z[['symbol','time','kind','quote','taker','n','errors']])
if __name__=='__main__':main()
