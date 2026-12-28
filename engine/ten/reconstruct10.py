"""One-pass reconstruction of listings, flags, independent pool membership and targets.
The Python procedures below never inspect the compiled output or any P&L.
"""
from collections import defaultdict,deque
from selectors10 import independently
from trials10 import *
from reconstruct9 import daily_pool,tranche,portfolio


def flags(m):
    paid=np.zeros_like(m.fc,dtype=bool)
    hot=np.zeros_like(paid)
    neg=np.zeros_like(paid)
    previous={}
    for i in np.argsort(m.dates.astype('i8')*24+m.hours,kind='stable'):
        d,j=int(m.dates[i]),int(m.contracts[i])
        period=24*d+int(m.hours[i])
        gap=period-previous.get(j,period-1)
        assert gap>0
        paid[d,j]=True
        if abs(m.fee[i])>=.001*min(8,gap)/8.:
            hot[d,j]=True
            if m.fee[i]<0.:neg[d:d+7,j]=True
        previous[j]=period
    return paid,hot,neg


def reconstruct():
    m,r,g,raw,days=load()
    ids=duration(m,r,g)
    g['duration']=ids
    raw['duration']=r.plan('duration',ids)
    paid,hot,neg=flags(m)
    np.testing.assert_array_equal(neg,r.neg)
    prior=defaultdict(set)
    sleeves=defaultdict(lambda:deque(maxlen=7))
    checked=legs=0
    worst=0.
    close,quote,taker=m.fc.to_numpy(),m.fq.to_numpy(),m.taker.to_numpy()
    start,stop=span(m,'whole')
    for d in range(29,stop-1):
        ids,_,_,flow,sigma=daily_pool(close,quote,taker,paid,d)
        assert ids==r.ids[d,r.ids[d]>=0].tolist()
        seen=hot[d-6:d+1].sum(axis=0)
        np.testing.assert_array_equal(seen,days[d])
        turn=dict(zip(ids,np.median(quote[d-29:d+1,ids],axis=0)))
        groups=independently(ids,seen,hot[d],turn,m.idx[d].weekday()==0,prior)
        for key,basket in groups.items():
            assert basket==g[key][d,g[key][d]>=0].tolist(),(key,d,basket,g[key][d])
            prior[key]=set(basket)
            q=sleeves[key]
            q.append(tranche(basket,flow,sigma))
            if d<start-2:continue
            longs,shorts=portfolio(q,basket)
            wanted=longs|{j:-.06 for j in shorts}
            stocks,w=raw[key]
            actual={int(j)-m.s:v for j,v in zip(stocks[d],w[d]) if abs(v)>1.e-12}
            assert actual.keys()==wanted.keys(),(key,d,actual,wanted)
            error=max([abs(v-actual[j]) for j,v in wanted.items()]+[0.])
            assert error<1.e-9
            worst=max(worst,error)
            legs+=len(actual)
            checked+=1
    assert checked==len(g)*(stop-start+1)
    summary=dict(books=checked,legs=legs,days=stop-start+1,pools=len(g),worst=float(worst))
    print(summary)
    record('reconstruction.json',summary)


if __name__=='__main__':reconstruct()
