"""Falsification only. Shift switch days within a window, never the positions themselves.
All circular offsets, including the observed offset 0. Shifted paths can see the future.
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from margin12 import *

TIMED=('strong','calm','guard')
PANELS=('whole','late')


def prepare_clock(e,name,period):
    c=CASES[name]
    a,b=e.m.span(period)
    low=e.plans[c.book+'_base']
    high=e.plans[c.book+'_x200']
    i,_=low
    key='calm' if c.rule=='calm' else gate(c.book)
    flags=e.info[key].to_numpy()[a-2:b-1]
    if c.rule=='guard':
        low=build(c,low,e.info.assign(**{key:False}))
        high=e.plans[c.book+'_guard2']
    lo,hi=low[1][a:b+1],high[1][a:b+1]
    assert np.array_equal(low[0],high[0]) and np.array_equal(low[0],e.plans[name][0])
    assert np.array_equal(np.where(flags[:,None],hi,lo),e.plans[name][1][a:b+1])
    return i,lo,hi,flags,a,b


def job(j):
    name,p,start,stop=j
    i,lo,hi,flags,a,b=prepare_clock(e,name,p)
    w=e.plans[name][1].copy()
    out=[]
    for n in range(start,stop):
        w[a:b+1]=np.where(np.roll(flags,n)[:,None],hi,lo)
        r=e.run(name,p,override=(i,w))
        item=dict(name=name,period=p,shift=n,active=int(flags.sum()),failed=bool(r.stop))
        if not r.stop:
            nav=r.series('nav')
            gross=r.series('exposure')
            item.update(cagr=np.expm1(np.log(nav[-1]/CAP)*365./len(nav)),
                   dd=np.max(1.-nav/np.maximum.accumulate(np.r_[CAP,nav])[1:]),
                   intraday=gross.mean(),pair=r.total('pair'),broad=r.total('all'),
                   hours_over=r.total('over'),turnover=(r.series('turn')/np.r_[CAP,nav[:-1]]).mean()*365.)
        out.append(item)
    return out


def run():
    global e
    e=Engine()
    jobs=[]
    for n,c in CASES.items():
        if c.rule in TIMED:
            for p in PANELS:
                a,b=e.m.span(p)
                count=b-a+1
                jobs.extend([(n,p,i,min(count,i+50)) for i in range(0,count,50)])
    data=[]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as pool:
        for idx,r in enumerate(pool.map(job,jobs)):
            data.extend(r)
            if idx+1==len(jobs) or jobs[idx][:2]!=jobs[idx+1][:2]:
                print(*jobs[idx][:2],len(data),flush=True)
    t=pd.DataFrame(data)
    assert len(t)==(2186+725)*len(BOOKS)*len(TIMED)
    assert not t.duplicated(['name','period','shift']).any()
    put('rotations.csv.gz',t,DEST)


if __name__=='__main__':run()
