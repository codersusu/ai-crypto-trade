"""Independent order path and collateral checks, based only on locked weights, raw bars and rules."""
from math import floor, sqrt, copysign
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

from margin12 import *
import audit11


def orders(e,name,period,test,r,probe=None):
    """Second implementation. Generate orders without reading the first ledger's sizes, prices or NAV."""
    m,h=e.m,e.h
    case=CASES[name]
    ids,wt=e.plans[name]
    a,b=m.span(period)
    assert test in ('base','joint','latest','thin')
    delayed=int(test=='joint')
    part=.1 if test=='thin' else 1.
    mult=1.+delayed
    rate=1./case.ceiling
    cash=CAP
    size={}
    trades=[];curve=[]
    # r.stop is used only to delimit the comparison if a collateral bound ended a run.
    end=r.stop if r.stop else b*24+23
    for d in range(a,end//24+1):
        where=m.addr[d]
        for j in sorted(list(size)):
            if where[j]>=0:continue
            u=size.pop(j)
            px=m.mark[d-1,j]
            fee=.05*abs(u*px)
            cash+=u*px-fee
            trades.append((24*d,j,u,-u,0.,px,fee,2,-u,px,cash))
        room={}
        for hh in range(24):
            t=24*d+hh
            if t>end:break
            for j in sorted(size):
                cash-=size[j]*h.funding[where[j],hh]
            if hh==0:
                opening=cash
                for j in sorted(size):opening+=size[j]*m.open[d,j]
                desired={}
                if d-delayed>=a:
                    for j,v in zip(ids[d-delayed],wt[d-delayed],strict=True):
                        if j>=0 and where[j]>=0:
                            desired[j]=desired.get(j,0.)+opening*v/m.open[d,j]
            if hh not in (1,2):continue
            wishes={}
            for j in sorted(size.keys()|desired.keys()):
                u=size.get(j,0.)
                v=desired.get(j,0.)
                if (v-u)*u<0:
                    if hh==1:wishes[j]=v if v*u>0 else 0.
                elif hh==2:wishes[j]=v
            def factor(latest):
                eq=cash
                gross=want=0.
                for j in sorted(size.keys()|wishes.keys()):
                    px=h.mc[where[j],hh-1] if latest else m.open[d,j]
                    if not px>0.:px=m.open[d,j]
                    units=size.get(j,0.)
                    value=units*px
                    eq+=value
                    gross+=abs(value)
                    if j in wishes:want+=abs(wishes[j]-units)*px
                if probe is not None and want>1.e-8 and eq>0.:
                    # Report only. Would financing ALL increase requests at K=1
                    # (before any quantity clipping) fit the existing collateral?
                    probe.append((d,latest,(gross+want*(1.+.0036*mult+.021))/eq))
                return min(1.,max(0.,eq-gross/case.ceiling)/max(1.e-9,want)/(rate+.0036*mult+.021))
            scale=1. if hh==1 else factor(False)
            if hh==2 and test=='latest':scale=min(scale,factor(True))
            elif hh==2 and probe is not None:factor(True)
            for j,goal in wishes.items():
                ref=m.open[d,j]
                u=size.get(j,0.)
                diff=goal-u
                if abs(diff)<1.e-15 or abs(diff*ref)<1.e-9:continue
                minimum,lot,maximum=m.rule[j]
                if j not in room:room[j]=min(.0002*part*m.adv[d,j],maximum*ref)
                ask=abs(diff*ref)
                budget=min(ask*scale,room[j],maximum*ref)
                if budget<=0:continue
                steps=floor(budget/ref/lot+1.e-8)
                delta=copysign(steps*lot,diff)
                if hh==1 and (abs(delta)>abs(u) or (not goal and budget>=ask)):delta=-u
                if not delta or (hh==2 and abs(delta)*ref<max(minimum,5.)-1.e-8):continue
                price=h.px[where[j],hh]
                if not price>0:continue
                cap=.0001*part*h.cap[where[j],hh]
                if cap<abs(delta):delta=copysign(floor(cap/lot+1.e-8)*lot,delta)
                if not delta or (hh==2 and abs(delta)*price<max(minimum,5.)-1.e-8):continue
                friction=.0012*mult*(1.+min(1.,45.*sqrt(budget/max(1.,m.adv[d,j]))))
                fee=abs(delta)*price*friction
                v=u+delta
                if abs(v)<lot*1.e-6:v=0.
                if v:size[j]=v
                else:size.pop(j,None)
                room[j]=max(0.,room[j]-abs(delta)*ref)
                cash+=-delta*price-fee
                trades.append((t,j,u,delta,v,price,fee,hh-1,diff,ref,cash))
        if not r.stop or d<r.stop//24:
            nav=cash
            for j in sorted(size):nav+=size[j]*m.mark[d,j]
            curve.append(nav)
    expected=np.asarray(trades,dtype=float).reshape(-1,len(X))
    delta=audit11.close(r.trades,expected)
    error=audit11.close(curve,r.series('nav')[:len(curve)])
    return dict(order_error=delta,nav_oracle=error,oracle_count=len(expected))


def expand(e,r):
    # Each non-flat post-fill interval owns hours [fill,next). Include next in its
    # adverse excursion directly BEFORE the next order, unless settlement by delisting.
    a=r.trades
    hr,j=a[:,:2].T.astype(int)
    finish=r.stop+1 if r.stop else (r.end+1)*24
    order=np.lexsort((hr,j))
    follow=np.full(len(a),-1,dtype=int)
    matched=j[order][1:]==j[order][:-1]
    follow[order[:-1][matched]]=order[1:][matched]
    terminal=np.where(follow<0,finish,hr[follow])
    assert (terminal>hr).all()
    after=a[:,4]
    limit=(follow>=0)&(a[follow,7]!=2)
    length=np.where(after!=0,terminal+limit-hr,0)
    owner=np.repeat(np.arange(len(a)),length)
    t=hr[owner]+np.arange(len(owner))-np.repeat(length.cumsum()-length,length)
    days,hours=np.divmod(t,24)
    jj=j[owner]
    at=e.m.addr[days,jj]
    assert (at>=0).all()
    qty=after[owner]
    full=t<terminal[owner]
    before=t>hr[owner]
    post=~before
    signed=np.where(before,-qty*e.h.funding[at,hours],0.)
    p=e.h.settle[at,hours]
    close=np.where(hours==23,e.m.mark[days,jj],e.h.mc[at,hours])
    assert (close>0).all() and (e.h.lo[at,hours]>0).all()
    bottom=np.minimum(np.minimum(e.h.lo[at,hours],close),np.where(p>0,p,np.inf))
    top=np.maximum(np.maximum(e.h.hi[at,hours],close),p)
    mark=np.where(qty>0,bottom,top)
    return (hr,j,owner,t,qty,signed,full,before,post,mark,close)


def isolated(e,r,trace):
    """Financing thought experiment only. Position reductions withdraw realized equity.
    The leg has no transfers except margin for newly added units. It is not a new account curve.
    """
    hr,j,owner,t,qty,f,full,before,post,mark,close=trace
    a=r.trades
    # Funding since a fill belongs to that segment up to and including the next order hour.
    segment_income=np.bincount(owner,weights=f,minlength=len(a))
    acct=np.zeros(e.m.n)
    cost=np.zeros(e.m.n)
    episode=np.full(e.m.n,-1,dtype=int)
    basis=np.zeros(len(a));carry=np.zeros(len(a));key=np.zeros(len(a),int)
    for k in range(len(a)):
        z=j[k]
        u,delta,v,px,fee=a[k,2:7]
        if u==0:
            assert v!=0 and acct[z]==cost[z]==0.
            episode[z]=k
        if not v:
            acct[z]=cost[z]=0.
            episode[z]=-1
            continue
        if abs(v)>abs(u):cost[z]+=abs(delta)*px
        else:
            assert u*v>0
            cost[z]*=v/u
            acct[z]*=v/u
        acct[z]-=fee
        basis[k]=cost[z]
        carry[k]=acct[z]
        key[k]=episode[z]
        acct[z]+=segment_income[k]
    running=np.cumsum(f)
    # First hour after each new fill has no additional funding on the post-fill units.
    cum=running-np.repeat(running[post],np.diff(np.r_[np.flatnonzero(post),len(f)]))
    mv=qty*mark
    assert (basis[owner]>0).all()
    im_needed=(.05*abs(mv)-mv+np.sign(qty)*basis[owner]-carry[owner]-cum)/basis[owner]
    # The sample for a returning instrument never shares collateral with its prior episode.
    firsts=np.flatnonzero((a[:,2]==0)&(a[:,4]!=0))
    info=dict(episodes=len(firsts),longs=int((a[firsts,4]>0).sum()),shorts=int((a[firsts,4]<0).sum()))
    assert np.array_equal(np.unique(key[owner]),firsts)
    for mode in (1,2,3,5):
        fail=im_needed>=1./mode
        u=np.unique(key[owner[fail]])
        info[f'hits{mode}']=len(u)
        info[f'long{mode}']=int((a[u,4]>0).sum())
        info[f'short{mode}']=int((a[u,4]<0).sum())
        if len(u):
            event=np.flatnonzero(fail)[t[fail].argmin()]
            info[f'first{mode}']=str(e.m.datehour(t[event]))
            info[f'coin{mode}']=e.m.symbols[j[owner[event]]]
    return info


def bounds(e,r,tr,case):
    """Expand intervals into inventories and reconstruct stress cash, including fatal hours."""
    hr,j,owner,t,qty,signed,full,before,post,mark,close=tr
    a=r.trades
    n=len(r.y)*24
    start=r.start*24
    def sums(idx,vals):
        return np.bincount(idx-start,weights=vals,minlength=n)
    def by_day(x):return x.reshape(-1,24)
    def first(x):
        return start+np.flatnonzero(x)[0] if np.any(x) else 0
    flow=-a[:,3]*a[:,5]-a[:,6]
    cash=r.initial+np.cumsum(sums(hr,flow)+sums(t,signed))
    # Map the final hour of a changed lot to its next fill, including flats.
    keys=hr*e.m.n+j
    index=np.argsort(keys)
    nxt=index[np.searchsorted(keys[index],t[~full]*e.m.n+j[owner[~full]])]
    assert np.array_equal(keys[nxt],t[~full]*e.m.n+j[owner[~full]])
    per=np.zeros(len(a))
    per[owner[post]]=mark[post]
    per[nxt]=mark[~full]
    assert ((per>0)==(a[:,7]!=2)).all()
    q=qty*mark
    gain=per*(a[:,3]-.05*(abs(a[:,4])-abs(a[:,2])))+flow
    gain[a[:,7]==2]=0.
    worst=cash-sums(t,np.maximum(signed,0.))+sums(t[full],(q-.05*abs(q))[full])-sums(hr,np.maximum(gain,0.))
    # Pre-trade extra units must still be stressed on a partial or complete exit.
    def side(sign):
        extra=per*np.maximum(0.,np.maximum(sign*a[:,2],0.)-np.maximum(sign*a[:,4],0.))
        return sums(t[full],np.maximum(sign*q[full],0.))+sums(hr,extra)
    L,S0=side(1),side(-1)
    prev=np.repeat(np.r_[r.initial,r.series('nav')[:-1]],24)
    present=(L+S0)>0.
    def room(x):
        return np.minimum(1.,by_day(np.where(present,x/prev,1.)).min(1))
    # Top-two short stress reconstructed from expanded intervals. Before/after may
    # refer to the same asset, so retain just the larger exposure for that hour.
    one=np.zeros(n);two=np.zeros(n)
    sell=q<0
    tt=t[sell]-start
    risk=-1.05*q[sell]
    coin=j[owner[sell]]
    order=np.lexsort((-risk,tt))
    times=tt[order]
    if len(order):
        loc=np.flatnonzero(np.r_[True,times[1:]!=times[:-1]])
        firstidx=order[loc]
        one[tt[firstidx]]=risk[firstidx]
        lead=np.full(n,-1)
        lead[tt[firstidx]]=coin[firstidx]
        second=coin!=lead[tt]
        np.maximum.at(two,tt[second],risk[second])
    checks=[audit11.close(room(worst),r.series('minslack'))]
    long=.95*L;short=1.05*S0
    levels=dict(room10=worst-.05*(L+S0),combined_room=worst-.50*long-short,
        long_room=worst-.50*long,broad_room=worst-2.*short,pair_room=worst-5.*(one+two))
    for k,v in levels.items():checks.append(audit11.close(room(v),r.custom(k)))
    for k,v in [('long50',(long>0)&(levels['long_room']<=0.)),
                ('joint100',present&(levels['combined_room']<=0.))]:
        audit11.close(by_day(v).any(1)*1.,r.custom(k))
    for k,mult,unit in [('shock',5.,one),('pair',5.,one+two),('all',2.,short),('danger',11.31,one)]:
        audit11.close(by_day((unit>0.)&(worst<=unit*mult)).any(1)*1.,r.series(k))
    fail=present&(worst<=0.)
    strict=present&(levels['room10']<=0.)
    assert first(fail)==r.stop
    assert np.sum(fail)==int(bool(r.stop))
    audit11.close(by_day(fail).sum(1),r.series('breach'))
    audit11.close(by_day(strict).sum(1),r.series('breach10'))
    hours=start+np.arange(n)
    for k,flag in [('first10',strict),('first5',fail)]:
        ts=np.where(flag,hours,np.inf).reshape(-1,24).min(1)
        audit11.close(np.where(np.isfinite(ts),ts,0.),r.custom(k))
    active=(hours<r.stop) if r.stop else np.ones(n,bool)
    gross=sums(t[full],abs(qty[full])*close[full])
    nav=cash+sums(t[full],qty[full]*close[full])
    valid=np.where(active,nav,1.)
    assert valid.min()>0.
    lev=np.where(active,gross/valid,0.)
    err=audit11.close(by_day(lev).mean(1),r.series('exposure'))
    audit11.close(by_day(lev).max(1),r.series('grosspeak'))
    audit11.close(by_day(active&(gross>nav+1.e-6)).sum(1),r.series('over'))
    over=active&(gross>case.ceiling*nav+1.e-6)
    adding=sums(hr,(a[:,7]==1)*1.)>0
    audit11.close(by_day(over).sum(1),r.custom('over_k'))
    audit11.close(by_day(over&adding).sum(1),r.custom('add_over_k'))
    # Descriptive thresholds for a single jump, two simultaneous jumps, or a broad squeeze.
    out=dict(bound_error=max(checks),gross_error=err,first_bound=first(fail),first_strict=first(strict),
             peak_hour=str(e.m.datehour(start+lev.argmax())),squeeze_hour='',single_margin=np.nan,
             pair_margin=np.nan,broad_margin=np.nan)
    for key,unit in [('single',one),('pair',one+two),('broad',short)]:
        if np.any(unit):
            x=np.divide(worst,unit,out=np.full(n,np.inf),where=unit>0)
            out[key+'_margin']=x.min()
            if key=='single':
                out['squeeze_hour']=str(e.m.datehour(start+x.argmin()))
                out['squeeze_symbol']=e.m.symbols[int(lead[x.argmin()])]
    return out


def check(case):
    name,p,test=case
    r=e.run(name,p,test,trace=True)
    tr=expand(e,r)
    q=dict(name=name,period=p,test=test,stopped=r.stop)
    q.update(bounds(e,r,tr,CASES[name]))
    q.update(orders(e,name,p,test,r))
    if not r.stop:q.update(audit11.reconcile(e.m,e.h,r,test))
    if test=='base':q.update(isolated(e,r,tr))
    return q


def main():
    global e
    e=Engine()
    audit11.TESTS.setdefault('latest',{'latest':True})
    if '--smoke' in sys.argv:
        for name,p,test in [('C_base','whole','base'),('CF_guard','whole','base'),
                ('F_x500','whole','latest'),('L_x500','whole','base'),('CF_u200','whole','joint'),
                ('E_strong','late','thin'),('F_base','late','base')]:
            q=check((name,p,test))
            print(name,p,test,q['order_error'],q['bound_error'],q.get('hits2'),flush=True)
        return
    jobs=[(n,p,t) for n in CASES for p,t in [
          ('whole','base'),('late','base'),('whole','latest'),('whole','joint'),('whole','thin')]]
    items=[]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as pool:
        for i,k in enumerate(pool.map(check,jobs),1):
            items.append(k)
            if i%20==0 or i==len(jobs):print(i,len(jobs),k['name'],flush=True)
    put('audit.csv.gz',items,DEST)


if __name__=='__main__':main()
