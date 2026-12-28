"""Frozen opportunity set and calendar-time variations of the round 9 basket."""
from pathlib import Path
import sys
import hashlib
import json
from itertools import product
from collections import Counter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'engine/nine'))
from lab9 import (Market,Research,indices,SPANS,export,csv,col,elapsed,dense_select,
                  fingerprint,plan_hash,protect,CAP,DAY,HOUR,fhash)
from tape9 import hours as old_hours, bounds as old_bounds
from extra8 import assign
from execution8 import scenario
OUT=ROOT/'results/round10'
OLD=ROOT/'results/round9'
SOURCE=ROOT/'research/data10'
IN=SOURCE/'inputs'
CACHE=ROOT/'cache/round10'
for p in (CACHE,OUT):
    p.mkdir(parents=True,exist_ok=True)
PREREG='4485308b7921f6ea08b1c0f25c3bdef2e414af82'
ANCHOR='5df311abdaa201045a5952ae4be6586142604fd5'
POOLS=('core','replace','persistent','once','fresh','sticky','weekly','elastic','depth','slots','paired')
CHALLENGE=('persistent','sticky','weekly','elastic','slots')
BASIC=('open','limit','switch')
FLAGS=('margin','exit','crowd','fund','jump')
OTHER=tuple(a+b for a in ('only','omit') for b in FLAGS)+('two','defense','long','short')
MAIN=('core_limit','replace_open','replace_limit','replace_switch')
FOCUS=MAIN+tuple(k+'_limit' for k in ('paired',)+CHALLENGE)
ALL=tuple(k+'_'+s for k,s in product(POOLS,BASIC))+tuple('replace_'+s for s in OTHER)
FUNDS=('base','none','cap')
STARTS=('whole','late')
SPANS={**SPANS,'forward':('2023-01-01','2026-12-26')}
PERIODS=STARTS+('pair1','pair2','forward')
SEEDS=199
HALTS=['2021-05-19','2022-05-12','2022-11-09','2024-08-05','2025-10-10']


def put(filename,table):
    export(filename,table,folder=OUT)


def record(filename,details):
    (OUT/filename).write_text(json.dumps(details,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+'\n')


def span(m,period):
    a,b=SPANS[period] if isinstance(period,str) else period
    return tuple(int(k) if isinstance(k,(np.integer,int)) else m.idx.get_loc(k) for k in (a,b))


def counts(m):
    # A single calendar day counts at most once despite changes in frequency.
    large=abs(m.fee)>=.001*elapsed(m)/8.
    state=m.sum_event(large)>0
    return pd.DataFrame(state).rolling(7,min_periods=1).sum().to_numpy(dtype='i'),state


def nearest(tail,desired,flag,liq):
    # Replace each outer member with an unflagged member when possible.
    # Among the remainder prefer unused flagged peers before reusing a true pick.
    chosen=[]
    for j in desired:
        candidates=[k for k in tail if k not in chosen]
        v=min(candidates,key=lambda k:(flag[k],k in desired,abs(np.log(liq[k])-np.log(liq[j]))))
        chosen.append(v)
    return chosen


def groups(m,r):
    r.opportunity()
    days,today=counts(m)
    assert np.array_equal(days>0,r.hot)
    groups={k:np.full((m.t,42 if k in ('elastic','depth') else 36),-1,dtype='i') for k in POOLS}
    previous={'sticky':set(),'weekly':set()}
    for d,ranked in enumerate(r.ids):
        ranked=ranked[ranked>=0].tolist()
        if not ranked:
            previous={'sticky':set(),'weekly':set()}
            continue
        def put_row(k,names):
            assert len(set(names))==len(names)
            groups[k][d,:len(names)]=names
        head,tail=ranked[:30],ranked[30:]
        outer=ranked[36:]
        hot=r.hot[d]
        def fill(flag):
            return head+sorted(tail,key=lambda j:not flag[j])[:6]
        put_row('core',ranked[:36])
        selected=fill(hot)
        put_row('replace',selected)
        put_row('persistent',fill(days[d]>=2))
        put_row('once',fill(days[d]==1))
        put_row('fresh',fill(today[d]))
        keep=previous['sticky']
        sticky=head+sorted(tail,key=lambda j:(not hot[j],j not in keep))[:6]
        put_row('sticky',sticky)
        keep=previous['weekly']
        reset=m.idx[d].weekday()==0 or not keep
        weekly=selected if reset else head+sorted(tail,key=lambda j:(j not in keep,not hot[j]))[:6]
        put_row('weekly',weekly)
        previous={'sticky':set(sticky),'weekly':set(weekly)}
        variable=head+[j for j in tail if hot[j]][:12]
        put_row('elastic',variable)
        put_row('depth',ranked[:len(variable)])
        slots=min(9,(sum(int(hot[j]) for j in outer)+1)//2)
        put_row('slots',ranked[:36-slots]+sorted(ranked[36-slots:],key=lambda j:not hot[j])[:slots])
        desired=[j for j in selected if j in outer]
        alt=nearest(outer,desired,hot,r.turn[d])
        mapping=dict(zip(desired,alt))
        put_row('paired',[mapping.get(j,j) for j in selected])
    return groups,days


def load(verify=True,through=None):
    m=Market() if through is None else Market(through=through)
    r=Research(m)
    g,days=groups(m,r)
    raw={k:r.plan(k,v) for k,v in g.items()}
    for k in ('core','replace'):
        if through is not None: continue
        last=json.loads((OLD/'lock.json').read_text())
        assert fingerprint(g[k])==last['pools'][k]
        assert plan_hash(m,raw[k])==last['target'][k+'_open']
    if verify:
        lock=json.loads((OUT/'lock.json').read_text())
        assert lock['protocol']==PREREG
        for k in POOLS:
            assert lock['members'][k]==fingerprint(g[k])
            assert lock['raw'][k]==plan_hash(m,raw[k])
    return m,r,g,raw,days


def hours(m):
    tape=old_hours(m)
    if (IN/'extra.csv.gz').is_file():
        f=csv(IN/'extra.csv.gz')
        for suffix in ('','@'):
            assign(tape,m,f,suffix)
    return tape


def needs(m,r,tape):
    # Execution sessions and capacity history. Include all outer placebo possibilities.
    use=dense_select(m.n-m.s,r.ids)
    session=pd.DataFrame(use).shift(2).rolling(36,min_periods=1).max().fillna(0.).to_numpy()>0.
    prior=pd.DataFrame(use[::-1]).rolling(7,min_periods=1).max().to_numpy()[::-1]>0.
    ok=m.buf[0,:,m.s:]>0.
    a=tape[0,:,m.s:]<0.
    b=tape[2,:,m.s:]<0.
    bad=(((session|prior)&a)|(session&b))&ok
    bad[:m.idx.get_loc('2020-12-17')]=False
    d,j=np.nonzero(bad)
    frame=pd.DataFrame(dict(symbol='p.'+m.fc.columns[j],date=m.idx[d],prior=prior[d,j],one=a[d,j],two=b[d,j]))
    frame.to_csv(CACHE/'needs.csv',index=False)
    print('missing usable trading windows',len(frame),'prior',frame.prior.sum(),'names',frame.symbol.nunique())
    print(frame.head(5).to_string(index=False))
    np.save(CACHE/'symbols.npy',np.array(m.symbol))


if __name__=='__main__':
    m=Market()
    r=Research(m)
    r.opportunity()
    needs(m,r,hours(m))
