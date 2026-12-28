"""Paired diagnostics. These decompose test results and never set a target."""
from decision10 import read,put,MAIN,STARTS,PERIODS,FLAGS,AB,np,pd,compare,CAP,product


def allocation():
    d=read('daily.csv.gz')
    d['gross']=(d.perp_long+d.perp_short)/d.nav
    d['year']=d.date.str[:4]
    d['severe_liquidity']=d.exit>1
    d['amber']=d.tier==1
    d['red']=d.tier==2
    d['green']=d.tier==0
    d['warn']=d.severity>0
    g=d.groupby(['name','period','year'],as_index=False)
    z=g.agg(days=('date','size'),green=('green','sum'),amber=('amber','sum'),red=('red','sum'),
        eta_red=('severe_liquidity','sum'),warnings=('warn','sum'),mean_open=('equity_before','mean'),
        eta90=('eta',lambda s:s.quantile(.9)),avg_gross=('gross','mean'),min_buffer=('buffer','min'),
        mean_order_budget=('target','mean'))
    put('usage_by_year.csv',z)
    gap=[];shift=[]
    for p in PERIODS:
        frame=d[d.period==p]
        actual=frame[frame.name=='replace_switch'].set_index('date')
        def variables(a):
            start=np.r_[CAP,a.nav.to_numpy()[:-1]]
            r=a.nav.to_numpy()/start-1.
            log=np.log1p(r)
            norm=np.divide(log,r,out=np.ones_like(r),where=r!=0.)/start
            return dict(net=log,settlement=a.funding.to_numpy()*norm,fees=a.fee.to_numpy()*norm,
                ex_funding=log-a.funding.to_numpy()*norm)
        calc=variables(actual)
        for ref in ('replace_limit','replace_open','replace_flat'):
            other=frame[frame.name==ref].set_index('date')
            if other.empty:continue
            assert np.array_equal(actual.index,other.index)
            baseline=variables(other)
            for k in range(3):
                mask=actual.tier.to_numpy()==k
                info={f:float((v[mask]-baseline[f][mask]).sum()*365/len(actual)) for f,v in calc.items()}
                gap.append(dict(name='replace_switch',period=p,reference=ref,tier=k,days=mask.sum(),
                   gross=actual.gross[mask].mean(),other_gross=other.gross[mask].mean(),**info))
        if p in ('late','whole','forward'):
            sub=actual[actual.index>='2025-01-01']
            shift.append(dict(period=p,since='2025-01-01',days=len(sub),mean_nav=sub.nav.mean(),
                 opening=sub.equity_before.mean(),gross=sub.gross.mean(),normal=(sub.tier==0.).sum(),
                 amber=sub.amber.sum(),red=sub.red.sum(),liquidity_red=sub.severe_liquidity.sum(),
                 days_trapped=(sub.eta>7.).sum(),eta_p90=sub.eta.quantile(.9)))
    put('tier_difference.csv',gap)
    put('same_market.csv',shift)


def contributions():
    names=read('by_asset.csv.gz')
    runs=read('runs.csv.gz')
    totals=read('attribution.csv.gz')
    totals=totals[totals.fund=='base'].set_index(['name','period'])
    rows=[];legs=[];splits=[]
    contrasts=[('sticky_limit','replace_limit'),('sticky_open','replace_open'),
        ('replace_limit','core_limit'),('replace_limit','paired_limit'),('replace_limit','duration_limit'),
        ('replace_switch','replace_limit'),('replace_switch','replace_open'),('elastic_limit','depth_limit')]
    fields=['log_net','log_price_after','log_income','log_long','log_short']
    for (a,b),period in product(contrasts,STARTS):
        tag=dict(left=a,right=b,period=period)
        def roots(x):
            return names[(names.name==x)&(names.period==period)].set_index('symbol')[fields]
        z=roots(a).subtract(roots(b),fill_value=0.).sort_values('log_net',ascending=False,kind='stable')
        net=z.log_net.sum()
        for f in ('log_net','log_price_after','log_income'):
            compare(z[f].sum(),totals.at[(a,period),f]-totals.at[(b,period),f],f,1.e-9)
        legs.append(z.reset_index().assign(**tag))
        if a!='replace_flat':
            def origins(x):
                q=runs[(runs.name==x)&(runs.period==period)]
                return q.groupby(['side','tier'])[['log_net','log_price_after','log_fund','runs','orders']].sum()
            delta=origins(a).subtract(origins(b),fill_value=0.)
            compare(delta.log_net.sum(),net,'entry-tier differences')
            splits.append(delta.reset_index().assign(**tag))
        rows.append(dict(**tag,net=net,price_after=z.log_price_after.sum(),income=z.log_income.sum(),
                  long=z.log_long.sum(),short=z.log_short.sum(),best=z.index[0],value=z.log_net.iloc[0],
                  positive_fraction=z.log_net.iloc[0]/z.log_net.clip(lower=0.).sum(),
                  net_fraction=z.log_net.iloc[0]/net if net>0. else np.nan,
                  worst=z.index[-1],loss=z.log_net.iloc[-1]))
    put('delta.csv',rows)
    put('delta_names.csv.gz',pd.concat(legs,ignore_index=True))
    put('delta_origins.csv',pd.concat(splits,ignore_index=True))


def stress_days():
    df=read('margin_paths.csv.gz')
    daily=read('daily.csv.gz')
    out=[]
    for period in STARTS:
        manager=daily[(daily.name=='replace_switch')&(daily.period==period)].set_index('date')
        for label in ('hitpair','hitall','hit1131'):
            def marks(name):
                return df[(df.name==name)&(df.period==period)].set_index('date').loc[manager.index,label].to_numpy()>0
            b,c,d=map(marks,('replace_open','replace_limit','replace_switch'))
            out.append(dict(period=period,stress=label,days=len(manager),open_events=b.sum(),limit_events=c.sum(),
                 manager_events=d.sum(),common=(b&d).sum(),manager_only=(~b&d).sum(),
                 open_when_green=(b&(manager.tier==0.)).sum(),open_when_amber=(b&(manager.tier==1.)).sum(),
                 open_when_red=(b&(manager.tier==2.)).sum(),own_green=(d&(manager.tier==0.)).sum(),
                 own_amber=(d&(manager.tier==1.)).sum(),own_red=(d&(manager.tier==2.)).sum()))
    put('manager_stress.csv',out)


if __name__=='__main__':
    allocation()
    contributions()
    stress_days()
    print('Calendar drift, marked stress days, tier and name attribution verified')
