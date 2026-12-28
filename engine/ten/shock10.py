"""Rebuild hourly stress breaches a second way on the flagged dates.
Start each day with equity minus yesterday's marked inventory. Model either
endpoint of each order separately, before deducting the hypothetical shock.
"""
from audit10 import *


def explain(l,h,v,prices,day):
    m=l.m
    rows=np.flatnonzero(h.t==day)
    t=h.g[rows[0]]
    j=h.j[rows]
    active=(h.pre[rows]!=0.)|(h.cut[rows]!=0.)|(h.post[rows]!=0.)
    keys,lo,hi=prices
    ix=np.searchsorted(keys,h.keys[rows[active]])
    assert np.array_equal(keys[ix],h.keys[rows[active]])
    lower=np.zeros((len(rows),24))
    upper=np.zeros_like(lower)
    lower[active]=lo[ix]
    upper[active]=hi[ix]
    e=h.ev
    which=np.flatnonzero(h.t[e.cell]==day)
    cell=np.searchsorted(rows,e.cell[which])
    np.minimum.at(lower,(cell,e.hour[which]),e.px[which])
    np.maximum.at(upper,(cell,e.hour[which]),e.px[which])
    # Old units still include terminal settlements for which there is no
    # contemporaneous mark. The booked exit at hour 00 clears them.
    cash=h.prev[day]-sum(h.before[rows]*m.buf[1,t-1,j])
    session_fills=np.flatnonzero(h.tx==day)
    results=[]
    for hour in range(24):
        paid=e.amount[which[e.hour[which]==hour]]
        fills=session_fills[h.session[session_fills]==hour]
        delta=np.zeros(len(rows))
        np.add.at(delta,np.searchsorted(rows,h.cell[fills]),h.flow[fills])
        cash+=paid.sum()
        start=(h.pre if hour<2 else h.cut if hour==2 else h.post)[rows]
        stop=(h.pre if hour==0 else h.cut if hour==1 else h.post)[rows]
        def mtm(q):
            return np.where(q>=0.,q*lower[:,hour]*.95,q*upper[:,hour]*1.05)
        if hour==0:
            floor=cash+delta.sum()+mtm(stop).sum()
        else:
            floor=cash+np.minimum(mtm(start),mtm(stop)+delta).sum()
        floor-=np.maximum(0.,paid).sum()
        cash+=delta.sum()
        shorts=np.maximum(0.,-np.minimum(start,stop))*upper[:,hour]
        rank=np.argsort(-shorts,kind='stable')
        top=shorts[rank]
        pair=top[:2].sum()
        both=pair>0. and floor<=1.05*5*pair
        broad=top.sum()>0. and floor<=1.05*2*top.sum()
        if not (both or broad):continue
        x=v.state.iloc[day]
        results.append(dict(date=str(m.idx[t].date()),hour=hour,hitpair=both,hitall=broad,
            first=m.symbol[j[rank[0]]],second=m.symbol[j[rank[1]]] if len(rank)>1 else '',
            pair=pair/h.prev[day],short=top.sum()/h.prev[day],floor=floor/h.prev[day],
            remaining_pair=(floor-1.05*5*pair)/h.prev[day],
            remaining_all=(floor-1.05*2*top.sum())/h.prev[day],
            pre_margin=x.buffer,before=x.gross_before,signal=x.severity,decision=x.tier,
            forecast=x.eta,margin=x.margin,exit=x.exit,jump=x.jump,rate=x.fund,crowd=x.crowd,
            aim=v.y.target.iloc[day],actual_return=h.nav[day]/h.prev[day]-1.))
    compare(cash+h.asset[rows].sum(),h.nav[day],'end of flagged day')
    return results


def main():
    l=lab10()
    setup(l)
    prepare(l.m)
    prices=marks(l.m)
    df=csv(OUT/'margin_paths.csv.gz')
    rows=[]
    with scenario(l.m,l.tape,'base'):
        for (name,period),x in df.groupby(['name','period']):
            dates=x[(x.hitpair+x.hitall)>0]
            if dates.empty:continue
            v=l.run(name,period,mode='full')
            h=independent(l,v,'base','ordinary')
            for d in dates.itertuples():
                day=v.y.index.get_loc(d.date)
                events=explain(l,h,v,prices,day)
                assert sum(r['hitpair'] for r in events)==d.hitpair
                assert sum(r['hitall'] for r in events)==d.hitall
                rows.extend(dict(name=name,period=period,**r) for r in events)
    put('shock_hours.csv.gz',rows)
    x=pd.DataFrame(rows)
    first=x.groupby(['name','period','date'],sort=False).head(1)
    put('shock_first.csv',first)
    print('independently verified',len(x),'hours on',len(first),'account-days')
    print(first[(first.name=='replace_switch')&(first.period=='whole')].to_string(index=False))


if __name__=='__main__':main()
