"""Reconcile three different layers. The published original input bundle stays unchanged.
- source sample vs REST (audit only)
- bar repair from trade or lower-period records
- delisted/earlier contract histories as a separate universe
"""
from intraday import inputs,material,vwap_bad
from edges import *
from consensus import select
from reconcile7 import gaps,recheck_mark_days,reconcile_fees
import gc
KEY=['symbol','time']
OUT=LAB/'results/round7'
OUT.mkdir(exist_ok=True,parents=True)
CATS=('perp','spot')
def save(x,stem):
    to=LAB/'cache/round7';to.mkdir(exist_ok=True,parents=True)
    # A disposable working table, never loaded as an executable object.
    x.to_csv(to/(stem+'.csv'),index=False)
def test_price(d):
    assert not d.duplicated(KEY).any() and not d.empty
    assert (d.time%DAY==0).all() and (d.time<END).all()
    assert ((d[['o','h','l','c']].min(axis=1)>0)&(d.h>=d[['o','c']].max(axis=1))&(d.l<=d[['o','c']].min(axis=1))).all()
def make_extra(side,original):
    absent=read7(side+'_klines')
    bulk=read7('recovery_'+side+'_klines_1d')
    all_parts=[absent,bulk]
    if side=='perp':all_parts.extend([read7('edges_perp_klines_1d'),gaps()])
    added=pd.concat(all_parts,ignore_index=True)
    added=added[added.quote>0].drop_duplicates(KEY)
    extra=added[~pd.MultiIndex.from_frame(added[KEY]).isin(pd.MultiIndex.from_frame(original[KEY]))].copy()
    test_price(extra)
    extra['restored']=1
    original=original.copy();original['restored']=0
    df=pd.concat([original,extra],ignore_index=True).sort_values(KEY,ignore_index=True)
    test_price(df)
    total=extra.groupby('symbol').agg(first=('time','min'),last=('time','max'),days=('time','size'))
    total['first_original']=original.groupby('symbol').time.min()
    total['gap_after']=(total.first_original-total['last'])/DAY-1
    for k in ['first','last','first_original']:total[k]=pd.to_datetime(total[k],unit='ms')
    print(side,'restored',len(extra),'rows for',len(total),'symbols, gap',total.gap_after.min(),flush=True)
    total.to_csv(OUT/('restored_'+side+'.csv'))
    return df
def combined_marks():
    frames=[raw('markPriceKlines'),read7('perp_markPriceKlines')]
    extra=pd.concat([read7(tag+'_perp_markPriceKlines_8h') for tag in ('recovery','edges')]).drop_duplicates(KEY)
    extra=extra.sort_values(KEY)
    extra['day']=extra.time//DAY*DAY
    combined=extra.groupby(['symbol','day'],as_index=False).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last')).rename(columns={'day':'time'})
    minute=read7('minute_marks')
    minute=minute.sort_values(KEY)
    assert not minute.duplicated(KEY).any() and (minute.time%60000==0).all()
    minute['day']=minute.time//DAY*DAY
    ready=minute.groupby(['symbol','day']).time.transform('size')==1440
    byday=minute[ready].groupby(['symbol','day'],as_index=False).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last')).rename(columns={'day':'time'})
    z=pd.concat(frames+[combined,byday],ignore_index=True)
    z=z[z.l>0].drop_duplicates(KEY)
    test_price(z)
    extra=pd.concat([extra,minute[minute.time%HOUR==0]],ignore_index=True).drop_duplicates(KEY)
    return z[KEY+['o','h','l','c']],extra
def combined_funding(a,roll,preview=False):
    # Unit of time is milliseconds, even on spot files where new ZIPs used microseconds.
    raw_f=raw('fundingRate');added=read7('perp_fundingRate')
    bulk=pd.concat([read7(tag+'_perp_fundingRate_na') for tag in ('recovery','edges')],ignore_index=True)
    raw_f['origin']='base';added['origin']='added';bulk['origin']='archive'
    z=pd.concat([raw_f,added,bulk],ignore_index=True)
    assert np.isfinite(z.rate).all() and (z.rate.abs()<=.10).all()
    assert (z.time%HOUR<60000).all()
    z['time']=z.time//HOUR*HOUR
    assert not z[z.origin=='base'].duplicated(KEY).any()
    duplicates=z[z.duplicated(KEY,keep=False)]
    assert duplicates.groupby(KEY).rate.nunique().max()==1
    z=z.drop_duplicates(KEY)
    z['day']=z.time//DAY*DAY
    base=a[['symbol','time','o','restored','lo','hi']].rename(columns={'time':'day'})
    nraw=len(raw_f);nm=int((raw_f.mark.fillna(0)<=0).sum());del raw_f,added,bulk,duplicates
    observed=z.merge(base,on=['symbol','day'],how='inner',validate='many_to_one')
    report=dict(original=nraw,original_missing=nm,unique=len(z),active_records=len(observed),inactive=len(z)-len(observed))
    del z
    bad=observed.mark.fillna(0)<=0
    marks=pd.concat([read7('marks'),read7('more_marks'),roll],ignore_index=True,sort=False)[KEY+['o']].drop_duplicates(KEY)
    candidates=observed.loc[bad,KEY].merge(marks,on=KEY,how='left',validate='one_to_one')
    observed['estimate']=np.int8(0)
    observed.loc[bad,'mark']=candidates.o.to_numpy()
    observed.loc[bad,'estimate']=1
    missing=observed.mark.fillna(0)<=0
    observed.loc[missing,'mark']=observed.loc[missing,'o']
    observed.loc[missing,'estimate']=2
    # First-pass proxy disagreements. Preserve direct prices under all circumstances.
    # A 1h replacement needs agreement with the 1m mark at the exact same timestamp.
    if not preview and (IN/'disputed_marks.csv.gz').exists():
        adjudicate=read7('disputed_marks')
        left=observed.loc[observed.estimate==1,KEY+['mark']].reset_index(names='row_id')
        trial=adjudicate.merge(left,on=KEY,validate='one_to_one',suffixes=['','_first'])
        assert len(trial)==len(adjudicate)
        np.testing.assert_allclose(trial.mark,trial.mark_first,rtol=1.e-10,atol=1.e-10)
        use=trial.vote=='hour'
        np.testing.assert_allclose(trial.loc[use,'hour_price'],trial.loc[use,'minute'],rtol=1.e-6,atol=1.e-12)
        observed.loc[trial.loc[use,'row_id'].values,'mark']=trial.loc[use,'hour_price'].values
        trial['utc']=pd.to_datetime(trial.time,unit='ms')
        trial['disparity']=trial.hour_price/trial.mark-1
        trial[['symbol','utc','disparity','vote']].to_csv(OUT/'proxy_decisions.csv',index=False)
        report['disputed_prices']=len(trial)
        report['corrected_prices']=int(use.sum())
        report['unresolved_prices']=int((trial.vote=='uncertain').sum())
    proxy=observed.loc[missing,['symbol','time','rate','restored']].copy()
    proxy['utc']=pd.to_datetime(proxy.time,unit='ms')
    proxy.to_csv(OUT/'daily_mark_fallback.csv',index=False)
    eligible=observed.loc[bad&~missing,KEY]
    already=read7('minute_marks')[KEY]
    report['minute_proxy_available']=len(eligible.merge(already,on=KEY,validate='one_to_one'))
    # Compare estimates with the day's mark bounds. Early marks may refer to a closing auction,
    # so retain genuine exchange records and report any discrepancy instead of silently resizing it.
    observed['outside']=(observed.mark>observed.hi*1.001)|(observed.mark<observed.lo*.999)
    observed['diff']=(observed.mark/observed.o-1).abs()
    observed['direct']=observed.estimate==0
    observed['hour_proxy']=observed.estimate==1
    observed['day_proxy']=observed.estimate==2
    observed['inactive_prior']=~observed.symbol.isin(a[a.restored==0].symbol.unique())
    report.update(exact=int(observed.direct.sum()),proxy_hour=int(observed.hour_proxy.sum()),proxy_day=int(missing.sum()),
                  outside=int(observed.outside.sum()),smallest=float(observed.rate.min()),largest=float(observed.rate.max()),
                  archive_only=int((observed.origin=='archive').sum()))
    assert not observed.duplicated(KEY).any() and (observed.mark>0).all()
    observed['year']=pd.to_datetime(observed.day,unit='ms').dt.year
    agg=observed.groupby(['restored','year']).agg(records=('mark','size'),direct=('direct','sum'),proxy_hour=('hour_proxy','sum'),proxy_day=('day_proxy','sum'),outside=('outside','sum'))
    agg.to_csv(OUT/'settlement_quality.csv')
    near=observed[(observed.estimate>0)&(observed.restored==0)]
    report.update(original_active_missing=len(near),original_active_recovered=int(near.hour_proxy.sum()),
            proxy_change_median=float(near['diff'].median()),proxy_change_p99=float(near['diff'].quantile(.99)))
    prior=observed.groupby(['symbol','day']).size().rename('n').reset_index().rename(columns={'day':'time'})
    report.update(active_without_funding=len(a)-len(prior))
    if not preview:report['archive_test']=reconcile_fees(observed,a)
    print(report,flush=True)
    f=observed[['symbol','time','rate','mark','estimate','restored']].sort_values(KEY)
    save(f,'fund')
    return report
def compare_sample(d,side):
    archived=read7('sample_'+side+'_klines_1d')
    ref=archived[archived.quote>0]
    x=ref.merge(d,on=KEY,how='left',suffixes=['_zip',''],validate='one_to_one')
    ok=x.c.notna();f=x[ok];rows=[]
    for field in ('o','h','l','c','quote','taker','trades'):
        diff=abs(f[field+'_zip']-f[field])
        rows.append(dict(side=side,field=field,archive_rows=len(x),both=len(f),only_zip=len(x)-len(f),
                  differing=int((diff>np.maximum(1.e-6,abs(f[field])*1.e-7)).sum()),
                  worst_fraction=float((diff/np.maximum(abs(f[field]),1.e-8)).max())))
    return rows
def compare_terms():
    f=raw('fundingRate')
    a=read7('sample_perp_fundingRate_na')
    for d in (f,a):d['time']=d.time//HOUR*HOUR
    t=a.merge(f,on=KEY,validate='one_to_one')
    x=raw('markPriceKlines')
    z=read7('sample_perp_markPriceKlines_1d')
    g=z.merge(x,on=KEY,validate='one_to_one')
    rows=[]
    for col,d,n in [('rate',t,len(a)),('mark_close',g,len(z))]:
        field='rate' if col=='rate' else 'c'
        diff=abs(d[field+'_x']-d[field+'_y'])
        rows.append(dict(side='perp',field=col,archive_rows=n,both=len(d),only_zip=n-len(d),
             differing=int((diff>1.e-10).sum()),worst_fraction=(diff/np.maximum(abs(d[field+'_y']),1.e-8)).max()))
    return rows
def reconcile(d,side,preview):
    checks=pd.concat([read7('checks'),read7('gap_checks')],ignore_index=True).drop_duplicates(['side','symbol','time','kind'])
    if not preview:
        raw_fills=read7('raw_checks')
        extra=read7('extension')
        checks=pd.concat([checks,raw_fills,read7('spot_raw')]+([extra] if len(extra) else []),ignore_index=True)
        # A manually preselected verification can also enter the later daily audit.
        duplicate=checks[checks.duplicated(['side',*KEY,'kind'],keep=False)]
        if len(duplicate):
            for col in ['o','h','l','c','quote','taker','volume','n']:
                assert duplicate.groupby(['side',*KEY,'kind'])[col].nunique().max()==1
            checks=checks.drop_duplicates(['side',*KEY,'kind'])
        paths=pd.read_csv(HERE/'raw_sources.csv',na_filter=False)
        f=checks[checks.side=='perp']
        present=set(zip(paths.symbol,paths.time))
        asked=set(zip(f.symbol,f.time))
        for src in ['gap_sources.csv','extension_sources.csv']:
            v=pd.read_csv(HERE/src,na_filter=False)
            present.update(zip(v.symbol,v.time))
        assert asked<=present
        witness=read7('minute_witness')
        w=witness.merge(f[f.kind=='raw'],on=KEY,validate='one_to_one')
        assert len(w)==len(witness)
        for field,target in [('raw_count','n'),('total','quote'),('buy','taker')]:
            np.testing.assert_allclose(w[field],w[target],rtol=1.e-8,atol=1.e-7)
        assert ((w.bad_sequence==0)&(w.bad_minutes==0)&(w.empty_with_fills>0)).equals(w.supports_fills)
        witness.to_csv(OUT/'minute_evidence.csv',index=False)
        checks=checks.merge(witness[KEY+['supports_fills']].assign(side='perp',kind='raw'),on=['side',*KEY,'kind'],how='left',validate='one_to_one')
    cases=checks[checks.side==side]
    if preview and side=='spot':return d,dict(rows=len(d))
    hour=pd.read_csv(CACHE/'part_perp.csv.gz',na_filter=False) if preview else read7('hours_'+side)
    if side=='perp':
        hour=pd.concat([hour,read7('edge_hours')],ignore_index=True).drop_duplicates(KEY)
    test_price(hour)
    if 'shortened' not in hour:hour['shortened']=0
    hour['shortened']=hour.shortened.fillna(0)
    extra_fields=['volume'] if side=='perp' else []
    fields=['o','h','l','c','quote','taker','trades']+extra_fields
    paired=d.merge(hour,on=KEY,suffixes=['','_hr'],validate='one_to_one')
    bad=material(paired,side)
    flaws=(paired.n==24)&bad
    report=dict(records=len(d),hours=int(hour.n.sum()),day_pairs=len(paired),full_days=int((paired.n==24).sum()),conflicts=int(flaws.sum()),
              invalid_hour_days=int((paired.errors>0).sum()),quote_disagreements=int((abs(paired.quote_hr/paired.quote-1)>.0001).sum()),
              flow_disagreements=int((abs(paired.taker_hr/paired.quote_hr-paired.taker/paired.quote)>.0001).sum()))
    report.update(malformed_empty=int(hour['empty_malformed'].sum()) if 'empty_malformed' in hour else 0,
                  overrun_nonzero=int(hour['extended'].sum()) if 'extended' in hour else 0,
                  shortened_hours=int(hour.shortened.sum()),fully_timed=int(((paired.n==24)&(paired.shortened==0)).sum()),
                  no_hour_match=int(len(d)-len(paired)),missing_bars=int((24-paired.n).sum()))
    test=paired.loc[flaws].copy()
    report.update(invalid_ratio=int(((d.taker>d.quote+1.e-6)|(d.taker<0)).sum()))
    if side=='perp':report.update(invalid_vwap=int(vwap_bad(d).sum()))
    # Trade records have priority when complete. Otherwise two lower time scales must agree.
    changes=[];proof=[];tape=[];prices=[]
    daily=d.set_index(KEY)
    observed=paired.set_index(KEY)
    confirmed=0
    for (x,t),r in cases.groupby(KEY):
        if (x,t) not in daily.index:continue
        row=daily.loc[x,t];source=None
        intraday=observed.loc[x,t] if (x,t) in observed.index else None
        high=r[r.kind=='trades']
        value,source,info=select(r,row,intraday,extra_fields)
        if source is not None and info['price_mismatch']:
            prices.append(dict(side=side,symbol=x,time=t,source=source,**{k:value[k] for k in ('o','h','l','c')}))
        if source in ('trades','trades_contiguous','trades_minute_cover','aggTrades') and pd.notna(value.get('px2')):
            hourly={k:value[k] for k in ('px1','px2','v0','v1','v2')}
            if intraday is None or any(not np.isclose(v,intraday[k],rtol=1.e-6,atol=1.e-10) for k,v in hourly.items()):
                tape.append(dict(symbol=x,time=t,slots=7,**hourly))
        # No price replacement: price conflicts are reported separately for sensitivity.
        if source is not None:
            confirmed+=1
            old=row.taker/row.quote
            new=value.taker/value.quote
            assert -1e-8<=new<=1+1e-8
            if any(not np.isclose(value[q],row[q],rtol=1.e-7,atol=1.e-8) for q in ['quote','taker']+extra_fields):
                changes.append(dict(side=side,symbol=x,time=t,source=source,old_ratio=old,new_ratio=new,relative_quote=value.quote/row.quote-1))
                for q in ['quote','taker','trades']+extra_fields:daily.loc[(x,t),q]=value[q]
        proof.append(dict(side=side,symbol=x,date=pd.Timestamp(t,unit='ms').date(),source=source or 'uncertain',trade_rows=int(high.n.sum()),
            minute_rows=int(r.loc[r.kind=='minute','n'].sum()),**info))
    if not preview:
        work=LAB/'cache/round7'
        pd.DataFrame(tape,columns='symbol time slots px1 px2 v0 v1 v2'.split()).to_csv(work/('tape_'+side+'.csv'),index=False)
        pd.DataFrame(prices,columns='side symbol time source o h l c'.split()).to_csv(work/('prices_'+side+'.csv'),index=False)
        report.update(tape_repairs=len(tape),alternate_prices=len(prices))
    clean=daily.reset_index()
    invalid=(clean.taker>clean.quote+1.e-6)|(clean.taker<0)
    if side=='perp':invalid|=vwap_bad(clean)
    clean.loc[invalid,'taker']=np.nan
    if proof:
        proof_table=pd.DataFrame(proof)
        report.update(raw_fills=int(proof_table.raw_rows.sum()),aggregate_records=int(proof_table.trade_rows.sum()),
                      minute_records=int(proof_table.minute_rows.sum()),unresolved=int((proof_table.source=='uncertain').sum()))
    report.update(confirmed=confirmed,changed=len(changes),excluded_flow=int(invalid.sum()))
    if proof:pd.DataFrame(proof).to_csv(OUT/f'{side}_resolution.csv',index=False)
    if changes or not preview:pd.DataFrame(changes,columns='side symbol time source old_ratio new_ratio relative_quote'.split()).to_csv(OUT/f'{side}_changes.csv',index=False)
    if len(test):
        test['ratio_gap']=abs(test.taker/test.quote-test.taker_hr/test.quote_hr)
        test['quote_diff']=abs(test.quote/test.quote_hr-1)
        test['price_diff']=abs(test.c/test.c_hr-1)
        test[KEY+['ratio_gap','quote_diff','price_diff','errors']].to_csv(OUT/f'{side}_conflicts.csv',index=False)
    print(side,report,flush=True)
    return clean,report
def audit_rules():
    available=read7file('rules.csv')
    rows=[]
    for side in ['spot','perp']:
        a=pd.read_csv(LAB/('inputs/spot/bn_symbols.csv' if side=='spot' else 'inputs/data/contracts.csv'),na_filter=False)
        if side=='spot':a=a.query("pool=='include'")
        b=available[available.side==side]
        c=a.merge(b,on='symbol',validate='one_to_one',suffixes=['','_next'])
        assert len(c)==len(a)
        rows.append(dict(side=side,original=len(a),observed=len(b),new_minimum=sum(c.minimum!=c.minimum_next),
                    new_step=sum(c.step!=c.step_next),new_maximum=sum(c.max_market_qty!=c.max_market_qty_next),min_larger_than_step=sum(c.qtymin>c.step)))
    pd.DataFrame(rows).to_csv(OUT/'rule_changes.csv',index=False)
def read7file(name):return pd.read_csv(IN/name,na_filter=False)
def run(preview=False):
    # Reconciliation writes tape overrides before save() writes the first daily panel.
    (LAB/'cache/round7').mkdir(exist_ok=True,parents=True)
    audit_rules()
    summary={};samples=[]
    for side in ['spot','perp']:
        d=inputs(side)
        assert not d.duplicated(KEY).any()
        assert (d.time%DAY==0).all()
        zeros=int((d.quote<=0).sum())
        d=d[(d.quote>0)&(d.time>=1546300800000)].copy()
        test_price(d)
        if side=='spot':
            # Verify the separate table used for long-side confirmation in round 6.
            z=pd.read_csv(LAB/'inputs/spot/agg.csv.gz',na_filter=False)
            check=d.merge(z,on=['date','symbol'],how='left',validate='one_to_one',suffixes=['','_agg'])
            for k in ('quote','taker'):np.testing.assert_allclose(check[k],check[k+'_agg'],rtol=1.e-10,atol=1.e-6)
            d=d.drop(columns='date')
        else:
            assert d[['volume','taker']].notna().all().all()
            flow0=pd.read_csv(LAB/'inputs/flow.csv.gz',na_filter=False)
            align=d.merge(flow0[KEY+['c','quote']],on=KEY,validate='one_to_one',suffixes=['','_other'])
            assert len(align)==len(d)
            for k in ['c','quote']:np.testing.assert_allclose(align[k],align[k+'_other'],rtol=1.e-9,atol=1.e-8)
            del align,flow0
        if not preview:samples+=compare_sample(d,side)
        a=make_extra(side,d)
        a,check=reconcile(a,side,preview)
        summary[side]={**check,'original':len(d),'zero_quote_removed':zeros,'restored':len(a)-len(d)}
        delta=a.groupby('symbol').time.diff()
        jump=a.o/a.groupby('symbol').c.shift()
        z=a.loc[(delta>DAY)|((jump-1).abs()>.50),KEY+['restored']].assign(gap_days=delta/DAY,open_ratio=jump)
        z['date']=pd.to_datetime(z.time,unit='ms')
        z.drop(columns='time').to_csv(OUT/(side+'_breaks.csv'),index=False)
        if side=='perp':
            mark,roll=combined_marks()
            a=a.merge(mark,on=KEY,how='left',validate='one_to_one',suffixes=['','_m'])
            a=a.rename(columns=dict(o_m='opening',h_m='hi',l_m='lo',c_m='closing'))
            summary[side]['mark_missing']=int(a.closing.isna().sum())
            if not preview:a,summary['hourly_marks']=recheck_mark_days(a)
            summary[side]['proxy_trade_mark']=int(a.closing.isna().sum())
            for q,v in [('opening','o'),('hi','h'),('lo','l'),('closing','c')]:a[q]=a[q].fillna(a[v])
            gap=(a.c/a.closing-1).abs().gt(.10)
            summary[side].update(large_basis=int(gap.sum()),large_basis_last=int((gap&~a.duplicated('symbol',keep='last')).sum()))
            del d,mark;gc.collect()
            summary['funding']=combined_funding(a,roll,preview)
            save(a,side)
        else:save(a,side)
        del a;gc.collect()
    if not preview:
        samples+=compare_terms()
        pd.DataFrame(samples).to_csv(OUT/'zip_vs_daily.csv',index=False)
    (OUT/'quality.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print('quality checks complete',flush=True)
if __name__=='__main__':run('--preview' in sys.argv)
