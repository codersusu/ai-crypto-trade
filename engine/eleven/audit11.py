"""Reconstruct hourly inventory, settlement cash, P&L and adverse corners from fills.
No calls to the portfolio kernel in reconcile(). Uses the independent historical hour export.
"""
from engine11 import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from accounts11 import FAMILY
import sys
def close(x,y,tol=2.e-6):
    np.testing.assert_allclose(x,y,atol=tol,rtol=5.e-10)
    return np.max(np.abs(np.asarray(x)-np.asarray(y)),initial=0.)

def reconcile(m,h,r,test="base"):
    stress=TESTS[test]; capacity=stress.get("capacity",1.); multiple=stress.get("mult",1.)
    a=r.trades
    n=len(r.y);begin=r.start*24;stop=(r.end+1)*24
    if not len(a):
        close(r.series('nav'),CAP)
        return dict(fills=0,hours=0,settlements=0,nav_err=0.,gap=0,slack_error=0.,mismatch=0,fees_err=0.)
    assert (np.diff(a[:,0])>=0).all()
    hr,j=a[:,:2].T.astype('i')
    old,change,after,px,fee,kind,ask,ref,cash=a[:,2:].T
    assert (hr.min()>=begin) and (hr.max()<stop)
    assert np.unique(hr.astype('i8')*m.n+j).size==len(hr)
    assert (np.abs(change)>0).all() and (px>0).all() and (fee>=0).all()
    d,u=np.divmod(hr,24)
    row=m.addr[d,j]
    cut=kind==0;add=kind==1;gone=kind==2;deal=~gone
    assert (row[deal]>=0).all() and (row[gone]<0).all() and (u[gone]==0).all()
    assert (m.addr[d[gone]-1,j[gone]]>=0).all()
    close(px[gone],m.mark[d[gone]-1,j[gone]],1.e-12)
    close(px[deal],h.px[row[deal],u[deal]],1.e-12)
    if test=='halt':
        begin_pause=m.date.get_loc('2025-10-10')
        assert not ((d>=begin_pause)&(d<begin_pause+3)&deal).any()
    assert (np.abs(change[deal])<=.0001*capacity*h.cap[row[deal],u[deal]]+1.e-7).all()
    close(old+change,after,1.e-7)
    assert not (old*after<0.).any()
    assert (np.abs(after[cut])<np.abs(old[cut])).all()
    assert (np.abs(after[add])>np.abs(old[add])).all()
    close(after[gone],0.,1.e-7)
    units=change/m.rule[j,1]
    close(change,np.rint(units)*m.rule[j,1],1.e-7)
    assert (np.abs(change[add])*px[add]>=np.maximum(stress.get("minimum",5),m.rule[j[add],0])-1.e-7).all()
    assert (np.abs(change[deal])<=m.rule[j[deal],2]+1.e-6).all()
    # Try no more than both the previous daily notional and the common 30-day capacity.
    k=d*m.n+j
    keys,inv=np.unique(k[deal],return_inverse=True)
    total=np.bincount(inv,weights=np.abs(change[deal])*ref[deal])
    assert (total<=m.adv.ravel()[keys]*.0002*capacity+1.e-5).all()
    rate=fee/np.abs(change)/px
    assert (rate[deal]>=.0012*multiple-1.e-10).all() and (rate[deal]<=.0024*multiple+1.e-10).all()
    close(rate[gone],stress.get("penalty",.05))
    # Position runs keyed by contract and fill. A fill's new quantity begins *after* funding.
    order=np.lexsort((hr,j))
    starts=np.r_[True,np.diff(j[order])!=0]
    prev=np.r_[0.,after[order][:-1]]
    close(old[order],np.where(starts,0.,prev),1.e-7)
    finish=np.where(np.r_[starts[1:],True],stop,np.r_[hr[order][1:],stop])
    count=np.where(after[order]!=0.,finish-hr[order],0)
    chunks=np.repeat(order,count)
    t=hr[chunks]+np.arange(len(chunks))-np.repeat(count.cumsum()-count,count)
    coin=j[chunks]
    size=after[chunks]
    ix=m.addr[t//24,coin]
    assert (ix>=0).all()
    # Union of hours held after fills and hours held before closing fills.
    before_exit=(after==0.)&deal
    tt=np.r_[t,hr[before_exit]]
    jj=np.r_[coin,j[before_exit]]
    current=np.r_[size,np.zeros(before_exit.sum())]
    key=tt*m.n+jj
    ranking=np.argsort(key,kind='stable')
    assert (np.diff(key[ranking])>0).all()
    loc=ranking[np.searchsorted(key[ranking],(hr*m.n+j)[deal])]
    assert np.array_equal(key[loc],(hr*m.n+j)[deal])
    start_units=current.copy()
    start_units[loc]=old[deal]
    rel=tt-begin
    dd,hh=divmod(tt,24)
    addr=m.addr[dd,jj]
    amount=-change*px-fee
    f=np.zeros(len(tt))
    perunit=h.funding[addr,hh]
    f=-perunit*start_units
    if test=='none':f*=0.
    if test=='cap':
        f=np.where(f>0.,np.minimum(f,h.receipt[addr,hh]*abs(start_units)),f)
    if test=='direct':f[(f>0)&h.est[addr,hh]]=0.
    if test=='cashstress':f-=abs(f)*.50
    def sums(idx,values):return np.bincount(idx,weights=values,minlength=24*n)
    def days(amount):return amount.reshape(n,24).sum(1)
    cashflow=sums(hr-begin,amount)
    paid=sums(rel,f)
    delayed=sums(rel,np.maximum(f,0.))
    funds_err=close(r.series('income'),days(paid))
    cash_at=CAP+np.cumsum(paid+cashflow)
    actual=CAP+np.cumsum(paid)[hr-begin]+np.cumsum(amount)
    # Forced listing losses are posted just before new-day settlements, unlike ordinary fills.
    actual[gone]-=paid[hr[gone]-begin]
    cash_err=close(cash,actual,tol=1.e-5)
    closing=np.where(hh==23,current*m.mark[dd,jj],0.)
    end_value=days(sums(rel,closing))
    nav_err=close(r.series('nav'),cash_at[23::24]+end_value,tol=1.e-5)
    fees_err=close(r.series('fees'),days(sums(hr-begin,fee*deal)))
    close(r.series('damage'),days(sums(hr-begin,fee*gone)))
    close(r.series('turn'),days(sums(hr-begin,np.abs(change)*px*deal)))
    # Pointwise 5% margin reserve. No algebra from the transaction code is used.
    bottom=h.lo[addr,hh]
    top=h.hi[addr,hh]
    known=(bottom>0.)&(top>=bottom)
    bottom=np.where(known,bottom,m.low[dd,jj])
    top=np.where(known,top,m.high[dd,jj])
    p=h.settle[addr,hh]
    mark=h.mc[addr,hh]
    mark[hh==23]=m.mark[dd[hh==23],jj[hh==23]]
    # Sparse for suspended hours; carry only an observed value from the same open position.
    missing=~(mark>0.)
    if missing.any():
        for i in np.flatnonzero(missing)[np.argsort(tt[missing])]:
            u=tt[i]-1
            prev_key=u*m.n+jj[i]
            offset=np.searchsorted(key[ranking],prev_key)
            pos=ranking[min(offset,len(ranking)-1)]
            mark[i]=mark[pos] if key[pos]==prev_key and start_units[i]!=0. else m.open[dd[i],jj[i]]
    bottom=np.minimum(np.minimum(bottom,mark),np.where(p>0,p,np.inf))
    top=np.maximum(np.maximum(top,mark),p)
    def haircut(weight):
        mv=weight*np.where(weight>0,bottom,top)
        return mv-.05*np.abs(mv)
    pre,post=haircut(start_units),haircut(current)
    adjustment=post-pre
    adjustment[loc]+=amount[deal]
    # Cash after all non-forced fills, remove favorable fill changes and positive receipts.
    worst=cash_at+sums(rel,post)-sums(rel,np.maximum(0.,adjustment))-delayed
    prior=np.r_[CAP,r.series('nav')[:-1]]
    present=np.bincount(rel,minlength=n*24)>0
    slack=np.where(present,worst/np.repeat(prior,24),1.).reshape(n,24).min(1).clip(max=1.)
    slack_error=close(slack,r.series('minslack'))
    short=np.maximum(0.,-np.minimum(start_units,current)*1.05*top)
    large=np.zeros(n*24)
    np.maximum.at(large,rel,short)
    positive=short>0.
    idx=np.lexsort((-short[positive],rel[positive]))
    sort=rel[positive][idx]
    values=short[positive][idx]
    pair=large.copy()
    if len(idx):
        first=np.flatnonzero(np.r_[True,sort[1:]!=sort[:-1]])
        second=first[np.diff(np.r_[first,len(sort)])>1]+1
        pair[sort[second]]+=values[second]
    trigger=lambda stress:((stress>0)&(worst<=stress)).reshape(n,24).any(1)
    for mult,line,k in [(5.,large,'shock'),(5.,pair,'pair'),(2.,sums(rel,short),'all'),(11.31,large,'danger')]:
        close(trigger(mult*line).astype(float),r.series(k))
    close(days((worst<=0.)&present),r.series('breach'))
    reserve=np.maximum(np.abs(start_units)*np.where(start_units>0,bottom,top),
                       np.abs(current)*np.where(current>0,bottom,top))
    close(days((worst<=.05*sums(rel,reserve))&present),r.series('breach10'))
    close(days(sums(rel,(~known).astype(float))),r.series('boundgap'))
    return dict(fills=len(a),hours=int(len(tt)),settlements=int(((p>0)&(start_units!=0.)).sum()),
            nav_err=nav_err,fees_err=fees_err,cash_err=cash_err,funding_err=funds_err,slack_error=slack_error,
            gap=int((~known).sum()),mismatch=int(missing.sum()))

def job(name):
    data=[]
    for period in ('whole','late'):
        r=engine.run(name,period,trace=True)
        stats=reconcile(engine.m,h,r)
        data.append(dict(name=name,period=period,**stats))
    return data

def main():
    global h,engine
    engine=load_engine()
    m=engine.m;h=Hours(m)
    e=m.pay
    h.funding=np.zeros_like(h.px)
    h.settle=np.zeros_like(h.px)
    h.funding[e.row,e.hour]=e.rate*e.settle
    h.settle[e.row,e.hour]=e.settle
    rows=[]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as workers:
        for i,x in enumerate(workers.map(job,list(CASES_BY_ID))):
            if i%10==0:print('reconciliation',i+1,flush=True)
            rows.extend(x)
    put('audit.csv',rows)
    print(pd.DataFrame(rows).drop(columns=['name','period']).max())
if __name__=='__main__':main()
