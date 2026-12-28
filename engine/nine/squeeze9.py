"""Audit only. After each observed short, request full reduction at the next UTC 01 session.

Unwind one name in isolation from the account. No return of this counterfactual
is spliced back into the strategy. Partial and censored cases stay visible.
"""
from lab9 import *
from tape9 import hours
from ledger8 import prepare,audit
from itertools import product


def drain(m,r,h,y,tape):
    used=np.flatnonzero(h.pre<0.)
    g=h.g[used];j=h.j[used]
    size=-h.pre[used]
    step=m.rules[j,1]
    units=size.copy()
    # Do not assume the account can double the participation limit to escape.
    missing=np.zeros(len(j),bool)
    gone=np.zeros(len(j),bool)
    done=np.zeros(len(j),dtype=int)
    max_delay=7
    value=m.buf[0,g,j]*size
    exposure=value/h.prev[h.t[used]]
    evt=r.neg[g-1,j-m.s]
    for k in range(max_delay):
        t=np.minimum(g+k,m.t-1)
        active=(units>0.)&~gone&~missing&(g+k<m.t)
        op=m.buf[0,t,j]
        gone|=active&(op<=0.)
        missing|=active&~gone&(tape[0,t,j]<0.)
        limit=np.minimum(m.rules[j,2],.0002*m.buf[2,t,j]/np.maximum(op,1.e-12))
        capacity=np.where((tape[0,t,j]>0.)&active&~gone&~missing,
                          np.minimum(limit,.0001*tape[1,t,j]),0.)
        close=np.minimum(units,np.floor(capacity/step+1.e-8)*step)
        units-=close
        units[units<step*1.e-5]=0.
        done[(done==0)&(units==0.)]=k+1
        if not k:
            first=units.copy()
    covered=(g<=m.t-max_delay)&~gone&~missing
    return pd.DataFrame(dict(time=m.idx[g],symbol=m.fc.columns[j-m.s],alert=evt,pre=value,
               pre_ratio=exposure,after_one=first/size,uncovered_ratio=first/size*exposure,
               after_seven=units/size,complete=covered,days=done,delisted=gone,missing=missing,
               carried=(-np.minimum(h.post[used],0.)/size)))


def main():
    m,r,pools,plans=load_locked()
    tape=hours(m)
    prepare(m)
    report=[];tails=[];flags=[]
    with scenario(m,tape,'base'):
        for name,period in product(ALL,['whole','late']):
            s,y,j=run(m,plans,name,period,tape=tape,gate=False,mode='full')
            h=audit(m,plans[name],CAP,y,j,tape,'base',gate=False)
            tests=drain(m,r,h,y,tape)
            for alert,v in [('all',tests),('negative',tests[tests.alert])]:
                if not len(v):
                    continue
                q=v[v.complete]
                largest=v.loc[v.uncovered_ratio.idxmax()]
                report.append(dict(name=name,period=period,condition=alert,short_cells=len(v),
                  days=v.time.nunique(),can_exit=(v.after_one==0).sum(),partial=(v.after_one>0).sum(),
                  cannot_trade=(v.after_one>=1.).sum(),max_left=largest.uncovered_ratio,
                  when=largest.time,symbol=largest.symbol,complete=len(q),still_held=(q.after_seven>0.).sum(),
                  never_exited=(q.after_seven==1.).sum(),delisted=v.delisted.sum(),
                  missing=v.missing.sum(),max_initial=v.pre_ratio.max(),p99=v.pre_ratio.quantile(.99)))
            z=tests.nlargest(10,'uncovered_ratio')
            if name.endswith(('_veto','_guard')):
                v=tests[tests.alert]
                compare(v.carried,v.after_one,'actual full withdrawal upon negative flag',1.e-5)
                z=pd.concat([z,v[v.after_one>0.]]).drop_duplicates()
            tails.append(z.assign(name=name,period=period))
            if period=='whole' and name in ('hot_guard','replace_limit','replace_open','young_open'):
                for label in ('pre','post'):
                    side=getattr(h,label)
                    mark=m.buf[4,h.g,h.j]
                    ratio=-side*mark/h.prev[h.t]
                    focus=np.argsort(ratio)[-15:][::-1]
                    for i in focus:
                        day=h.g[i]
                        flags.append(dict(name=name,stage=label,date=m.idx[day],symbol=m.symbol[h.j[i]],
                                quantity=side[i],high=mark[i],ratio=ratio[i],prior=h.prev[h.t[i]],
                                negative_before=r.neg[day-1,h.j[i]-m.s],
                                negative_after=r.neg[day,h.j[i]-m.s]))
    data=pd.DataFrame(report)
    print('single-name inventory',len(data),'missing future cells',data.missing.sum(),flush=True)
    write('single_exit.csv',data)
    write('exit_tails.csv.gz',pd.concat(tails,ignore_index=True))
    write('short_highs.csv',flags)


if __name__=='__main__':
    main()
