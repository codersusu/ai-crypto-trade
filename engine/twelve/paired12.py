"""Descriptive follow-up on the same realised paths. Not used in pass/fail.
Circular-block comparison of drawdowns and same-day exposure to BTC market tails.
"""
from plan12 import *

SPEC=[
    ('F_base','L_base'),('F_x150','L_x150'),('F_x200','L_x200'),('F_guard','L_guard'),
    ('CF_base','CL_base'),('CF_guard','CL_guard'),('CF_guard','C_guard'),('CL_guard','C_guard'),
    ('C_guard','C_base'),('E_guard','E_base'),('E_long150','E_base'),('E_long150','C_guard'),
    ('C_guard','C_guard2'),('C_guard','C_x150'),('C_strong','C_x150'),('C_guard','C_strong')
]


def measures(log,x,down,up,draws):
    metrics=[]
    for i in range(0,len(draws),160):
        pick=draws[i:i+160]
        path=np.cumsum(log[pick],axis=1)
        high=np.maximum(0.,np.maximum.accumulate(path,axis=1))
        dd=-np.expm1((path-high).min(axis=1))
        tail=[]
        for mask in (down,up):
            treatment=mask[pick]
            y=(x[pick]*treatment).sum(axis=1)
            tail.append(np.divide(y,treatment.sum(1),out=np.full(len(y),np.nan),where=treatment.any(axis=1)))
        metrics.append(np.column_stack([dd,*tail]))
    return np.vstack(metrics)


def derive():
    nav=read(DEST/'nav.csv.gz')
    data=read(DEST/'switches.csv.gz').set_index('day')
    keys=sorted(set(sum(SPEC,())))
    out=[]
    for p in ('whole','late'):
        d=nav[nav.period==p].pivot(index='day',columns='name',values='nav').sort_index()[keys]
        btc=data.loc[d.index,'btc_return_observed_after_trading'].values
        assert d.notna().all().all() and np.isfinite(btc).all()
        down=btc<=np.quantile(btc,.05)
        up=btc>=np.quantile(btc,.95)
        n=len(btc)
        daily=d/d.shift().fillna(CAP)-1.
        for block in (30,90):
            rng=np.random.default_rng(SEED12+block)
            # Same 5,000 circular date sequences as stats12. Row 0 is the actual sample.
            draws=np.empty((5001,n),dtype='i4')
            draws[0]=np.arange(n)
            for off in range(0,n,block):
                u=rng.integers(0,n,5000)
                count=min(n-off,block)
                draws[1:,off:off+count]=(u[:,None]+np.arange(count))%n
            values={k:measures(np.log1p(daily[k].values),daily[k].values,down,up,draws) for k in keys}
            for name,reference in SPEC:
                x,y=values[name],values[reference]
                for j,metric in enumerate(['dd','btc_bottom5','btc_top5']):
                    v=(x-y)[1:,j]
                    lo,hi=np.nanquantile(v,[.025,.975])
                    out.append(dict(period=p,block=block,name=name,reference=reference,measure=metric,
                        count=[n,down.sum(),up.sum()][j],value=x[0,j],comparison=y[0,j],
                        difference=x[0,j]-y[0,j],low=lo,high=hi,draws=int(np.isfinite(v).sum())))
    return pd.DataFrame(out)


if __name__=='__main__':
    rows=derive()
    put('paired.csv',rows,DEST)
    print('Descriptive paired differences',len(rows))
