"""Second, Python order generator. Inputs are the chosen IDs, original rates, bars and rules.
No order, bankroll, position, or proposed size from the shared-account kernel is used for decisions.
"""
from engine11 import *
from concurrent.futures import ProcessPoolExecutor
from math import floor,sqrt,copysign
import multiprocessing as mp

VERIFY=['C','E','cash80',*PRIMARY,'outside_B','early_L','fast1_L','fast1_S','fast1_B',
        'slow1_B','mix_slow1_B','mix_fast1_B_slots','mix_outside_B_slots','earlyNow_L']

def replay(m,h,c,book,period):
    isday=book is None or book.daily
    assert c.risk in ('normal','slots')
    core,wc=m.core[c.core]
    begin,end=m.span(period)
    cash=CAP
    size={};main={};lots={};weights={}
    residual=set();next_buy=set();session_retry=set()
    out=[];curve=[]
    cursor=0 if book is None else int(book.times.searchsorted(begin*24))
    for d in range(begin,end+1):
        addr=m.addr[d]
        # Prior marked loss and a separate delisting cost on the first day off the tape.
        for j in sorted(list(size)):
            if addr[j]>=0:continue
            u=size.pop(j)
            last=m.mark[d-1,j]
            fee=.05*abs(u*last)
            cash+=u*last-fee
            out.append((d*24,j,u,-u,0.,last,fee,2,-u,last,cash))
            residual.discard(j);next_buy.discard(j);session_retry.discard(j)
        limit={}
        for hh in range(24):
            t=d*24+hh
            for j in sorted(size):cash-=size[j]*h.per_unit[addr[j],hh]
            if not hh:
                start=cash
                for j in sorted(size):start+=m.open[d,j]*size[j]
            if isday and hh not in [1,2]:continue
            def reference(j):
                if addr[j]<0:return 0.
                if hh==0:return m.open[d,j]
                z=h.last[addr[j],hh-1]
                if z>0:return z
                if j not in size:return 0.
                # This fallback is only for a missing previous trade price in a carried position.
                for k in range(hh-1,-1,-1):
                    q=h.mc[addr[j],k]
                    if q>0:return q
                return m.mark[d-1,j] if d else 0.
            if hh==1:
                previous=set(main)
                main={}
                if c.weight:
                    for j,u in zip(core[d-2],wc[d-2],strict=True):
                        if j>=0 and addr[j]>=0:
                            main[j]=main.get(j,0.)+start*c.weight*u/m.open[d,j]
                session=previous|set(main)|session_retry
                session_retry=set()
            cycle=session if hh in (1,2) else set()
            due=next_buy|residual|cycle
            next_buy=set()
            changed=set()
            if book is not None and cursor<len(book.times) and t==book.times[cursor]+1:
                wishes={}
                for side,ids,first,unit in [('L',book.long,0,.30),('S',book.short,book.long.shape[1],-.30)]:
                    if c.side not in ('B',side):continue
                    for k,j in enumerate(ids[cursor]):
                        if j<0 or (book.ttl and book.starts[cursor,first+k]<begin*24):continue
                        wishes[j]=(1-c.weight)*(unit/ids.shape[1])
                target=start
                if not isday:
                    target=cash
                    for j in sorted(size):target+=size[j]*reference(j)
                for j in sorted(set(wishes)|set(weights)):
                    w=wishes.get(j,0.)
                    if (not isday or book.ttl) and weights.get(j,0.)==w:continue
                    changed.add(j)
                    r=m.open[d,j] if isday else reference(j)
                    if w and r>0:
                        weights[j]=w
                        lots[j]=target*w/r
                        residual.discard(j)
                    else:
                        weights.pop(j,None)
                        lots.pop(j,None)
                cursor+=1
                due|=changed
            if isday:due=set(size)|set(main)|set(lots)
            if not due:continue
            def basis(j):return m.open[d,j] if isday or j in cycle else reference(j)
            eq=cash
            gross=0.
            for j in sorted(size):
                value=size[j]*basis(j)
                gross+=abs(value)
                eq+=value
            wishes={}
            amount=0.
            for j in sorted(due):
                r=basis(j)
                u=size.get(j,0.)
                goal=main.get(j,0.)+lots.get(j,0.)
                reducing=(goal-u)*u<0
                stepwise=isday or j in cycle
                if reducing and stepwise and hh!=1:
                    if not isday and j in changed:residual.add(j)
                    continue
                if not reducing and stepwise and hh!=2:continue
                if not reducing and j in residual:
                    residual.discard(j)
                    continue
                target=0. if reducing and u*goal<=0 else goal
                wishes[j]=u,target,goal,reducing
                if not reducing:amount+=abs(target-u)*r
            scale=min(1.,max(0.,eq-gross)/max(1.e-9,amount)/(1.+.0036+.021))
            for j,(u,target,goal,reduce) in wishes.items():
                ref=basis(j)
                minval,step,maxqty=m.rule[j]
                def fill():
                    nonlocal cash
                    diff=target-u
                    if not ref>0 or abs(diff)<1.e-15 or abs(diff*ref)<1.e-9:return u
                    if j not in limit:limit[j]=min(.0002*m.adv[d,j],maxqty*m.open[d,j])
                    budget=min(abs(diff*ref)*(1. if reduce else scale),limit[j],maxqty*ref)
                    if budget<=0:return u
                    units=copysign(floor(budget/ref/step+1.e-8)*step,diff)
                    if reduce and (abs(units)>abs(u) or (not target and budget>=abs(diff*ref))):units=-u
                    if not units or (not reduce and abs(units)*ref<max(minval,5.)-1.e-8):return u
                    price=h.px[addr[j],hh]
                    if not price>0:return u
                    cap=.0001*h.cap[addr[j],hh]
                    if cap<abs(units):units=copysign(floor(cap/step+1.e-8)*step,units)
                    if not units or (not reduce and abs(units)*price<max(minval,5.)-1.e-8):return u
                    decay=45.*sqrt(budget/max(1.,m.adv[d,j]))
                    fee=abs(units)*price*(.0012*(1.+min(1.,decay)))
                    limit[j]=max(0.,limit[j]-abs(units)*ref)
                    v=u+units
                    if abs(v)<step*1.e-6:v=0.
                    cash+=-units*price-fee
                    out.append((t,j,u,units,v,price,fee,int(not reduce),diff,ref,cash))
                    return v
                v=fill()
                if v:size[j]=v
                else:size.pop(j,None)
                if reduce and not isday:
                    if abs(v-target)>step*.99999:
                        if j in cycle and j not in changed and j not in residual:session_retry.add(j)
                        else:residual.add(j)
                    else:
                        residual.discard(j)
                        if u*goal<0 and not v:next_buy.add(j)
        nav=cash
        for j in sorted(size):nav+=size[j]*m.mark[d,j]
        curve.append(nav)
    return np.array(curve),np.asarray(out,dtype=float).reshape(-1,len(X))

def compare(name):
    c=CASES_BY_ID[name]
    rows=[]
    for period in ('whole','late'):
        book=books.get(name_for(c))
        assert not c.satellite() or book is not None
        a,log=replay(m,h,c,book,period)
        ref=g.run(c,period,trace=True,attr=False)
        b=ref.series('nav')
        n=min(len(log),len(ref.trades))
        fail=np.flatnonzero(~np.isclose(log[:n],ref.trades[:n],rtol=1.e-9,atol=2.e-6).all(1))
        if len(fail):
            t=int(fail[0])
            raise AssertionError((name,period,t,log[t],ref.trades[t]))
        np.testing.assert_array_equal(log[:,[0,1,7]],ref.trades[:,[0,1,7]])
        np.testing.assert_allclose(a,b,rtol=1.e-10,atol=2.e-6)
        gap=abs(log-ref.trades)
        rows.append(dict(name=name,period=period,days=len(a),entries=len(log),
                  nav_error=abs(a-b).max(),cash_error=gap[:,-1].max(initial=0.),
                  unit_error=gap[:,3].max(initial=0.),fee_error=gap[:,6].max(initial=0.)))
    print('oracle',name,flush=True)
    return rows

def main():
    global m,h,g,books
    m=Day();h=Hours(m)
    e=m.pay
    h.per_unit=np.zeros_like(h.px)
    h.per_unit[e.row,e.hour]=e.settle*e.rate
    meta=json.loads((OUT/'signal_lock.json').read_text())
    books={k:fetch_book(CACHE/(k+'.npz')) for k in meta['books']}
    g=Engine(m,Signals(m),bars(m,h),books)
    names=sys.argv[1:] or VERIFY
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as pool:
        rows=[r for section in pool.map(compare,names) for r in section]
    if names==VERIFY:put('oracle.csv',rows)
if __name__=='__main__':
    import sys
    main()
