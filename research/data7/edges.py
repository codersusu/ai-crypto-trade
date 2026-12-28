"""Look for historical settlement-days without an active candle, including partial relisting months."""
from archive import *
from histories import store
def read7(name):
    return pd.read_csv(IN/(name+'.csv.gz'),keep_default_na=False,na_values=[''])
def earlier():
    f=raw('fundingRate')
    r=raw('klines')
    z=pd.concat([r,read7('perp_klines'),read7('recovery_perp_klines_1d')],ignore_index=True)
    lo=z.loc[:,['symbol','time']].drop_duplicates()
    full=pd.concat([f,read7('perp_fundingRate'),read7('recovery_perp_fundingRate_na')],ignore_index=True)
    settlements=full.assign(time=(full.time//DAY)*DAY)[['symbol','time']].drop_duplicates()
    missing=settlements.merge(lo,how='left',indicator=True).query("_merge=='left_only'").copy()
    missing['month']=pd.to_datetime(missing.time,unit='ms').dt.strftime('%Y-%m')
    return missing
def req(holes):
    grabs=[];cal=available()
    for x,m in set(zip(holes.symbol,holes.month)):
        if m not in cal.get(('perp',x),[]):continue
        for k,i in [('klines','1d'),('klines','1h'),('markPriceKlines','8h'),('fundingRate','na')]:
            grabs.append(('perp',x,k,i,m))
    # First active day with a missing daily mark in the original REST snapshot.
    grabs.append(('perp','MAVIA','markPriceKlines','8h','2025-03'))
    return sorted(set(grabs))
if __name__=='__main__':
    holes=earlier();want=req(holes)
    print('settlement days lacking trade',len(holes),holes.symbol.nunique(),len(want))
    print(holes.groupby('symbol').month.agg(['min','max','size']).nlargest(20,'size'))
    if len(sys.argv)>1:
        records=jobs(want,archive,workers=6)
        records.sort(key=lambda t:t['url'])
        write(HERE/'edges_sources.csv',records)
        extract([r for r in records if r['step']!='1h'],'edges')
        from aggregate import reduce_file,FIELDS
        x=pd.DataFrame([v for s in records if s['step']=='1h' and s['sha256'] for v in reduce_file(s)],columns=FIELDS).sort_values(['symbol','time'])
        store(x,'edge_hours')
        assert len(want)==len(records)
