"""Did pre-observable funding conditions anticipate receipts? Report both sides and concentration.
Also test shifting the cutoff around midnight without ever changing the observed signal.
"""
from ledger import *
TOOLS=('core','core_broad','flow','flow_broad','focus','fixed','positioning','funding','funding_relative','momentum')
def audit_outcomes(m,p):
    weekly=m.fr.rolling(7).mean().to_numpy()
    price_check=csv(OUT7/'extreme_differences.csv',parse_dates=['utc'])
    disputed=price_check[(price_check.unknown|(price_check.outside&~price_check.prior_backs))&(price_check.restored==0)]
    stamps=m.idx.get_indexer(disputed.utc.dt.normalize())*24+disputed.utc.dt.hour.to_numpy()
    names=m.fc.columns.get_indexer(disputed.symbol)
    dubious=stamps*m.n+names
    assert (names>=0).all() and (stamps>=0).all() and len(set(dubious))==len(disputed)
    all_fees=(m.dates.astype('i8')*24+m.hours)*m.n+m.contracts
    assert np.isin(all_fees,dubious).sum()==len(disputed)
    bins=[];totals=[];outliers=[]
    for k in TOOLS:
        for period in SAMPLE:
            for cap in (CAPS if k in BASIC else (100,)):
                tag=dict(name=k,cap=cap,period=period)
                s,y,j=simulate(m,p[k],period,cap,mode='full')
                if s['ruin'] or not len(j):continue
                _,coins,e,days=reconcile(m,p[k],period,cap,y,j)
                h=e.copy()
                if not len(h):continue
                # The midnight owner was determined by the previous day's D-2 signal.
                signal=m.idx.get_indexer(h.date)-2-(h.hour.to_numpy()==0)
                c=m.fc.columns.get_indexer(h.symbol.str[2:])
                assert c.min()>=0 and signal.min()>=0
                key=(m.idx.get_indexer(h.date)*24+h.hour.to_numpy())*m.n+c
                suspect=np.isin(key,dubious)
                sign=np.sign(h.quantity.to_numpy())
                known=-sign*weekly[signal,c]
                h['prior_daily']=known
                h['leg']=np.where(sign>0,'long','short')
                h['forecast']=np.select([~np.isfinite(known),known>0,known<0],['unknown','receive','pay'],default='flat')
                h['rare']=h.rate.abs()>=.001
                h['income']=h.amount.clip(lower=0.)
                h['charge']=(-h.amount).clip(lower=0.)
                h['value']=(h.price*h.quantity).abs()
                h['positive']=h.income>0
                h['fund_day']=h.date.dt.to_period('W').astype(str)
                for (leg,fcast,rare),g in h.groupby(['leg','forecast','rare']):
                    bins.append(dict(**tag,leg=leg,forecast=fcast,rare=rare,n=len(g),positive=g.positive.sum(),
                        receive=g.income.sum(),pay=g.charge.sum(),notional=g.value.sum(),net=g.amount.sum()))
                cash=h.income.sum()
                week=h.groupby('fund_day').income.sum().sort_values(ascending=False)
                day=h.groupby('date').income.sum().sort_values(ascending=False)
                symbol=h.groupby('symbol').income.sum().sort_values(ascending=False)
                expected=h[h.forecast=='receive']
                totals.append(dict(**tag,total=cash,debited=h.charge.sum(),n=len(h),n_credits=h.positive.sum(),
                           disputed_settlements=int(suspect.sum()),disputed_credit=h.income[suspect].sum(),
                           disputed_charge=h.charge[suspect].sum(),
                           expected_receipts=expected.income.sum(),unexpected_charges=expected.charge.sum(),
                           expected_n=len(expected),expected_positive=expected.positive.sum(),
                           big_receipts=h.loc[h.rare,'income'].sum(),big_charges=h.loc[h.rare,'charge'].sum(),
                           largest_symbol=symbol.index[0],top1=symbol.iloc[0],top2=symbol.head(2).sum(),top4=symbol.head(4).sum(),
                           single_day=day.iloc[0],five_days=day.head(5).sum(),single_week=week.iloc[0],five_weeks=week.head(5).sum(),
                           midnight_net=h.loc[h.hour==0,'amount'].sum(),
                           hhi=((symbol/cash)**2).sum() if cash>0 else np.nan))
                h['month']=h.date.dt.strftime('%Y-%m')
                by=h.groupby(['month','leg']).agg(receive=('income','sum'),pay=('charge','sum'),net=('amount','sum'),positions=('date','size')).reset_index()
                outliers.append(by.assign(**tag))
    export('rate_signs.csv',bins)
    export('rate_concentration.csv',totals)
    export('rate_months.csv.gz',pd.concat(outliers,ignore_index=True))
def cutoff(m,p):
    # Sensitivity, not a forecast. Price and the target stay unchanged.
    src=m.buf[5:9].copy();out=[]
    try:
        for k,mask in [('midnight_next',m.hours<0),('through_02',m.hours<=2),('all_previous',m.hours>=0)]:
            v=m.fee*m.settle
            early=m.sum_event(np.where(mask,v,0.));late=m.sum_event(np.where(mask,0.,v))
            for i in [5,7]:
                m.buf[i,:,m.s:]=early;m.buf[i+1,:,m.s:]=late
            out.append(scenarios(m,p,TOOLS).assign(case=k))
    finally:m.buf[5:9]=src
    export('rate_boundary.csv',pd.concat(out,ignore_index=True))
def residuals(m,r,p):
    # Additional diagnostics after the primary lock. Delete one sign, do not reinvest or fit thresholds.
    fees=m.fr.rolling(7).mean().values
    cases=[]
    for rule in ['skip_paying','skip_receiving']:
        plans={}
        for name in ('core','core_broad','flow','flow_broad','focus','fixed'):
            i,w=p[name]
            forecast=-np.sign(w)*col(fees,(i-m.s).clip(min=0))
            exclude=((forecast<0) if rule=='skip_paying' else (forecast>0))&(i>=m.s)
            plans[name]=entry_cap(m,(i,np.where(exclude,0.,w)))
        cases.append(scenarios(m,plans,plans.keys()).assign(condition=rule))
    export('rate_exclusion.csv',pd.concat(cases,ignore_index=True))
def main():
    m,r,a,p=setup()
    audit_outcomes(m,p);print('funding cohort check complete',flush=True)
    cutoff(m,p);residuals(m,r,p)
if __name__=='__main__':main()
