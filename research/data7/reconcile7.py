"""Cross-feed diagnostics. Price extremes are used for risk only, never for same-day decisions."""
from edges import *
KEY=['symbol','time']
OUT=LAB/'results/round7'
def gaps():
    v=read7('gap_checks')
    fine=v[v.kind=='minute'].set_index(KEY)
    trades=v[v.kind=='trades'].set_index(KEY)
    assert (fine.n==1440).all() and (fine.errors==0).all()
    assert fine.index.equals(trades.index)
    fields=['o','h','l','c','quote','taker','volume']
    np.testing.assert_allclose(fine[fields],trades[fields],rtol=1.e-7,atol=1.e-8)
    # Restore a day only across interior gaps. The extra LIT VWAP error is handled by reconcile().
    before=read7('recovery_perp_klines_1d')
    dates=before.loc[before.quote>0].groupby('symbol').time.agg(['min','max'])
    recovered=trades[~trades.index.isin(pd.MultiIndex.from_frame(before[KEY]))].reset_index()
    for x,t in recovered[KEY].values:assert dates.loc[x,'min']<t<dates.loc[x,'max']
    assert len(recovered)==10
    recovered.assign(date=pd.to_datetime(recovered.time,unit='ms'))[['symbol','date','n','quote','taker']].to_csv(OUT/'interior_gaps.csv',index=False)
    return recovered[KEY+fields+['trades']]
def recheck_mark_days(a):
    x=read7('hour_marks')
    assert (x.n<=24).all() and not x.duplicated(KEY).any()
    z=a.merge(x[KEY+['o','h','l','c','n']].rename(columns=dict(o='ho',h='hh',l='hl',c='hc')),on=KEY,how='left',validate='one_to_one')
    full=z.n==24
    miss=z.closing.isna()
    report=dict(covered=int(z.n.notna().sum()),complete=int(full.sum()),hourly_bars=int(x.n.sum()),missing_daily=int(miss.sum()),
                missing_recovered=int((miss&full).sum()))
    assert ((x.h>=x[['o','c']].max(axis=1))&(x.l<=x[['o','c']].min(axis=1))&(x.l>0)).all()
    diffs=z.loc[:,KEY+['restored']].copy()
    diffs['date']=pd.to_datetime(z.time,unit='ms')
    for prior,fresh in [('opening','ho'),('hi','hh'),('lo','hl'),('closing','hc')]:
        diff=(z[prior]/z[fresh]-1).abs()
        use=full&~miss
        diffs[prior+'_day_vs_hour']=(z[prior]/z[fresh]-1).where(use)
        report[prior+'_over1bp']=int(((diff>.0001)&use).sum())
        report[prior+'_over1pct']=int(((diff>.01)&use).sum())
        report[prior+'_max']=float(diff[use].max())
        z.loc[full&miss,prior]=z.loc[full&miss,fresh]
    low=full&(z.lo>z.hl*1.0001)
    high=full&(z.hi<z.hh*.9999)
    z.loc[full,'hi']=z.loc[full,['hh','hi']].max(axis=1)
    z.loc[full,'lo']=z.loc[full,['hl','lo']].min(axis=1)
    report.update(wider_hi=int(high.sum()),wider_lo=int(low.sum()))
    diffs['expanded_hi']=high
    diffs['expanded_lo']=low
    diffs['filled']=miss&full
    fields=[c for c in diffs.columns if c.endswith('_day_vs_hour')]
    fail=(diffs[fields].abs().max(axis=1)>.0001)|high|low|diffs.filled
    diffs[fail].to_csv(OUT/'mark_differences.csv',index=False)
    return z.drop(columns=['ho','hh','hl','hc','n']),report
def check_archive(observed,active):
    # Compare one archive entry with at most one REST event per contract hour. Keep the raw event time diagnostic.
    x=read7('archive_rates')
    assert (x.time%HOUR<60000).all()
    x.time=x.time//HOUR*HOUR
    dups=x.duplicated(KEY,keep=False)
    if dups.any():assert x.loc[dups].groupby(KEY).rate.nunique().max()==1
    x=x.drop_duplicates(KEY)
    y=observed[observed.time<1796083200000][KEY+['rate','origin','restored']].sort_values(KEY,ignore_index=True) # through Nov
    assert (pd.to_datetime(y.time.max(),unit='ms').strftime('%Y-%m')=='2026-11')
    j=y.merge(x.rename(columns={'rate':'published'}),on=KEY,how='left',validate='one_to_one')
    j['difference']=(j.rate-j.published).abs()
    j['conflict']=j.difference>1.e-10
    j['absent']=j.published.isna()
    j['gap']=j.groupby('symbol').time.diff()/HOUR
    j['jump']=j.gap>8
    j['irregular']=j.interval.notna()&j.gap.notna()&(j.interval!=j.gap)
    j['previous']=j.groupby('symbol').interval.shift()
    j['next_elapsed']=j.groupby('symbol').gap.shift(-1)
    j['utc']=pd.to_datetime(j.time,unit='ms')
    periods=active.sort_values(KEY)[KEY].copy()
    periods['gap_days']=periods.groupby('symbol').time.diff()/DAY
    reopening=periods[periods.gap_days>1]
    same_day=pd.MultiIndex.from_frame(j.assign(time=j.time//DAY*DAY)[KEY]).isin(pd.MultiIndex.from_frame(reopening[KEY]))
    j['resumed']=j.jump&same_day
    j['year']=pd.to_datetime(j.time,unit='ms').dt.year
    j['extreme']=j.rate.abs()>.005
    j['extreme_confirmed']=j.extreme&~j.absent&~j.conflict
    j.groupby(['origin','restored','year']).agg(events=('time','size'),missing=('absent','sum'),differences=('conflict','sum'),
          intervals_not_matching=('irregular','sum'),gap_gt8h=('jump','sum'),large=('extreme','sum'),large_confirmed=('extreme_confirmed','sum')).to_csv(OUT/'rate_crosscheck.csv')
    fault=j[j.conflict|j.jump|j.irregular]
    fault.to_csv(OUT/'rate_anomalies.csv',index=False)
    d=dict(raw_archive=len(x),duplicates=int(dups.sum()),active_comparable=len(y),overlap=int((~j.absent).sum()),
            different=int(j.conflict.sum()),large_confirmed=int(j.extreme_confirmed.sum()),large=int(j.extreme.sum()),
            gap_gt8=int(j.jump.sum()),gap_on_reopening=int(j.resumed.sum()),elapsed_mismatch=int(j.irregular.sum()),
            ordinary_mismatch=int((j.irregular&~j.resumed).sum()),
            with_next_agreement=int((j.irregular&~j.resumed&(j.next_elapsed==j.interval)).sum()))
    primary=(j.restored==0)&j.year.ge(2021)
    d.update(primary_events=int(primary.sum()),primary_overlap=int((primary&~j.absent).sum()),
             primary_different=int((primary&j.conflict).sum()),primary_extreme=int((primary&j.extreme).sum()),
             primary_extreme_confirmed=int((primary&j.extreme_confirmed).sum()))
    # Detect published archive events on active days that the REST cross-check never observed.
    days=active.loc[active.time<1796083200000,KEY].rename(columns={'time':'day'})
    assert not days.duplicated().any()
    zero=days.merge(observed[['symbol','day']].drop_duplicates(),on=['symbol','day'],how='left',indicator=True)
    zero=zero[zero._merge=='left_only'].copy()
    zero['date']=pd.to_datetime(zero.day,unit='ms')
    zero[['symbol','day','date']].to_csv(OUT/'days_without_rate.csv',index=False)
    archive=x.assign(day=x.time//DAY*DAY).merge(days,on=['symbol','day'],how='inner',validate='many_to_one')
    missing=archive.loc[~pd.MultiIndex.from_frame(archive[KEY]).isin(pd.MultiIndex.from_frame(y[KEY]))]
    missing.to_csv(OUT/'funding_missing.csv',index=False)
    d['archive_not_in_panel']=len(missing)
    return d
def reconcile_fees(observed,a):
    q=check_archive(observed,a)
    bounds=observed.groupby(['symbol','day']).mark.agg(['max','min']).reset_index().rename(columns=dict(day='time'))
    w=a[KEY+['hi','lo']].merge(bounds,on=KEY,how='left',validate='one_to_one')
    assert w[KEY].equals(a[KEY])
    q['mark_bound_high_days']=int((w['max']>w.hi*1.001).sum())
    q['mark_bound_low_days']=int((w['min']<w.lo*.999).sum())
    a['hi']=w[['hi','max']].max(axis=1).to_numpy()
    a['lo']=w[['lo','min']].min(axis=1).to_numpy()
    return q
