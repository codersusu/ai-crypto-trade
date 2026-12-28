"""Audit venue 2, benchmark open-interest units and consolidate the sources for round 7."""
from edges import *
from urllib.parse import urlparse
OUT=LAB/'results/round7'
def frame(p,**kwargs):return pd.read_csv(p,keep_default_na=False,na_values=[''],**kwargs)
def venue2():
    p=LAB/'research/venue6/inputs/frozen'
    bar,mark,spot,fund=[frame(p/(k+'.csv.gz')) for k in ('price','mark','spot','fund')]
    out=[]
    spot['time']=pd.to_datetime(spot.date).astype('int64')//1000000
    for name,d in [('perp',bar),('marks',mark),('spot',spot),('rates',fund)]:
        assert not d.duplicated(['symbol','time']).any()
        assert (d.time%(HOUR if name=='rates' else DAY)==0).all() and (d.time<END).all()
        delta=d.sort_values(['symbol','time']).groupby('symbol').time.diff()
        facts=dict(panel=name,records=len(d),symbols=d.symbol.nunique(),gaps_gt_1day=int((delta>DAY).sum()))
        if name!='rates':
            assert ((d.h>=d[['o','c']].max(axis=1))&(d.l<=d[['o','c']].min(axis=1))&(d.l>0)).all()
            if name!='marks':
                assert (d.quote>=0).all()
                facts.update(zero_removed=int((d.quote==0).sum()))
        if name=='perp':
            compare=d.merge(mark,on=['symbol','time'],how='left',validate='one_to_one',suffixes=['','_mark'])
            facts.update(no_mark=int(compare.c_mark.isna().sum()),basis_gt10=int(((compare.c/compare.c_mark-1).abs()>.1).sum()))
        if name=='rates':
            assert d.rate.abs().max()<=.10
            active=d.assign(time=d.time//DAY*DAY).merge(bar[['time','symbol']],on=['time','symbol'],validate='many_to_one')
            z=active.merge(mark[['time','symbol','h','l']],on=['time','symbol'],validate='many_to_one')
            under=(z.mark>z.h*1.001)|(z.mark<z.l*.999)
            facts.update(inactive=len(d)-len(active),mark_missing=int(active.mark.isna().sum()),
                      gap_gt8h=int((delta>HOUR*8).sum()),outside=int(under.sum()),max_fee=d.rate.abs().max())
        out.append(facts)
    pd.DataFrame(out).to_csv(OUT/'venue_quality.csv',index=False)
def position_check():
    a=frame(IN/'open_interest.csv',parse_dates=['date'])
    assert not a.duplicated(['date','symbol']).any()
    ts=pd.to_datetime(a['last'])
    usable=(a.valid>=240)&(ts.dt.hour==23)&(ts.dt.normalize()==a.date)&(a.oi>0)
    assert (a.valid<=288).all()
    z=frame(LAB/'cache/round7/perp.csv',usecols=['symbol','time','c'])
    sel=z[z.symbol.isin(['BTC','ETH'])].copy()
    sel['date']=pd.to_datetime(sel.time,unit='ms')
    v=a.assign(good=usable).merge(sel,on=['symbol','date'],how='left',validate='one_to_one')
    v['unitcheck']=((v.usd/v.oi)/v.c-1.).abs().where(v.good)
    v['deviation']=v.unitcheck>.05
    line=v.groupby('symbol').agg(dates=('date','size'),first=('date','min'),last_date=('date','max'),
        original=('rows','sum'),valid=('valid','sum'),dup=('duplicate','sum'),bad=('invalid','sum'),
        wrong_day=('wrongday','sum'),disordered=('unordered','sum'),usable=('good','sum'),
        median_gap=('unitcheck','median'),max_gap=('unitcheck','max'),over5pct=('deviation','sum'))
    line.to_csv(OUT/'interest_check.csv')
def identity():
    # Compare observed trading dates to the venue catalogue, rather than backfilling pre-listing prices.
    import re
    bars=[]
    for name in ['spot','perp']:
        x=frame(LAB/('cache/round7/'+name+'.csv'),usecols=['symbol','time','c','restored'])
        bars.append(x[x.restored==0].copy())
    s,p=bars
    a=frame(IN/'rules.csv').query('side=="perp"')
    names=frame(LAB/'inputs/data/contracts.csv').symbol
    d=p.groupby('symbol').time.agg(first='min',last='max',days='size').reindex(names).join(a.set_index('symbol'))
    assert len(d)==647 and d.onboard.notna().all() and d.delivery.notna().all()
    assert set(d[d.days.isna()].index)=={'GAIB'} and d.loc['GAIB','status']=='PENDING_TRADING'
    d['days']=d.days.fillna(0).astype(int)
    d['before_listing']=d['first']<d.onboard//DAY*DAY
    d['after_expiry']=d['last']>d.delivery
    d['stale_at_end']=(d.status=='TRADING')&(d['last']<END-DAY)
    d['missing_inside']=(d['last']-d['first'])//DAY+1-d.days
    assert not d[['before_listing','after_expiry','stale_at_end']].any().any()
    for f in ['first','last','onboard','delivery']:
        d[f]=pd.to_datetime(d[f],unit='ms')
    d[['first','last','days','onboard','delivery','status','before_listing','after_expiry','stale_at_end','missing_inside']].to_csv(OUT/'listing_checks.csv')
    names=set(s.symbol)
    # Generate candidate unit translations from the two separate catalogues.
    units={}
    for x in d.index:
        if x in names:continue
        prefix=re.match('10{1,6}',x)
        if prefix and x[prefix.end():] in names:units[x]=int(prefix.group())
    assert units=={x:1000 for x in ('1000SHIB','1000XEC','1000LUNC','1000PEPE','1000BONK','1000FLOKI')}
    p['spot']=p.symbol.map({x:x[len(str(v)):] for x,v in units.items()}).fillna(p.symbol)
    p['multiplier']=p.symbol.map(units).fillna(1.)
    j=p.merge(s.rename(columns={'symbol':'spot','c':'spot_close'}),on=['time','spot'],how='left',validate='many_to_one')
    j['ratio']=j.c/(j.multiplier*j.spot_close)
    j['dev']=abs(j.ratio-1.)
    j['over10']=j.dev>.10
    a=j.groupby(['symbol','spot','multiplier']).agg(days=('time','size'),matched=('ratio','count'),
        median_ratio=('ratio','median'),worst_gap=('dev','max'),over10pct=('over10','sum'))
    a.to_csv(OUT/'unit_pairs.csv')
    assert a.query('multiplier==1000').median_ratio.between(.90,1.10).all()
    print('paired markets',int((a.matched>0).sum()),'common close diverged over 10%',int(j.over10.sum()),'interior gaps',int(d.missing_inside.sum()))
def sources():
    pieces=[]
    for src in [HERE/'discovery.csv',IN/'calendar.csv',IN/'fund_archives.csv']+sorted(HERE.glob('*_sources.csv'))+sorted(IN.glob('*_sources.csv')):
        f=pd.read_csv(src,na_filter=False,usecols=['sha256','url'])
        f['source']=src.stem
        assert f.url.str.startswith(('https://data.binance.vision/','https://fapi.binance.com/','https://data-api.binance.vision/',
                    'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision')).all()
        assert f.sha256.str.fullmatch('[a-f0-9]{64}|').all()
        pieces.append(f)
    allsrc=pd.concat(pieces,ignore_index=True)
    by=allsrc.groupby('url').sha256.nunique()
    if (by>1).any():
        print('changing URLs',by[by>1].index[:4])
    a=allsrc[['source','url','sha256']].drop_duplicates().sort_values(['source','url'])
    a.to_csv(HERE/'download_index.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':6})
    a.assign(found=a.sha256!='').groupby('source').agg(attempts=('url','size'),found=('found','sum')).to_csv(OUT/'source_counts.csv')
    print('unique URLs',len(by),'usable',a[a.sha256!=''].url.nunique(),flush=True)
def freeze():
    names=sorted(f for f in IN.rglob('*') if f.is_file() and not f.name.startswith('.'))
    rows=[]
    for f in names:
        h=hashlib.sha256()
        with f.open('rb') as src:
            for b in iter(lambda:src.read(1048576),b''):h.update(b)
        rows.append(h.hexdigest()+'  '+str(f.relative_to(HERE)))
    (HERE/'inputs.sha256').write_text('\n'.join(rows)+'\n')
    print('frozen supplemental inputs',len(names),flush=True)
if __name__=='__main__':
    for action in sys.argv[1:] or ['venue','position','identity','sources']:
        {'venue':venue2,'position':position_check,'identity':identity,'freeze':freeze,'sources':sources}[action]()
