"""Independent event-time replay for audit. Simulate funds and P&L without synthetic cash.

Uses only frozen inputs and target weights until comparison with the C++ ledger.
This verifier is optional, requires the complete offline package and prepared cache.
"""
import sys
from math import copysign,floor,sqrt
from itertools import product
from flow8 import np,Book,Lab,locked,SPANS,CAPS,PRIMARY,NAMES
from execution8 import sessions,run,scenario
from compare8 import SOURCES


def signed_rates(m, fund):
    # Four snapshots. Long/short income caps are separate and determined
    # from the real time since the preceding settlement of that instrument.
    t = m.dates.astype('i8')*24 + m.hours
    order = np.lexsort((t,m.contracts))
    current = m.contracts[order]
    hours = np.ones(len(order),dtype='i8')
    same = current[1:]==current[:-1]
    hours[order[1:][same]] = np.diff(t[order])[same]
    assert hours.min()>=1
    ceiling = .001*np.minimum(hours,8)/8.
    key = m.dates*m.n + m.s+m.contracts
    z = np.zeros((2,4,m.t,m.n))
    if fund=='none':
        return z
    assert fund in ('base','cap')
    for i,side in enumerate((1,-1)):
        rate = -side*m.fee
        if fund=='cap':
            rate = np.minimum(rate,ceiling)
        for u in range(4):
            pick = m.hours==u if u<3 else m.hours>=3
            value = rate[pick]*m.settle[pick]
            z[i,u] = np.bincount(key[pick],weights=value,minlength=m.n*m.t).reshape(m.t,m.n)
    return z


def reference(m, tape, pay, plan, gate, start, end, cap, lag=2, mult=1.):
    idx, weights = plan
    minimum = np.maximum(5.,m.rules[:,0])
    step = m.rules[:,1]
    maximum = m.rules[:,2]
    first = m.idx.get_loc(start)
    last = m.idx.get_loc(end)
    holding = {}
    nav = float(cap)
    paths,orders = [], []
    for day in range(first,last+1):
        p = m.buf[0,day]
        mark = m.buf[1,day]
        last_mark = m.buf[1,day-1]
        adv = m.buf[2,day]
        sig = day-lag
        # Treat positions like linear futures marked daily. Revaluation,
        # signed cash settlements and fill slippage are explicit P&L terms.
        forced = 0.
        for j,q in list(holding.items()):
            if p[j]>0.:
                nav += q*(p[j]-last_mark[j])
            else:
                fee = .05*abs(q)*last_mark[j]
                forced += fee
                nav -= fee
                del holding[j]
                orders.append((day,0,j,-q,last_mark[j],fee))
        def rate(hour):
            return sum(abs(q)*pay[int(q<0.),hour,day,j] for j,q in holding.items())
        settled = rate(0)
        nav += settled
        opening = nav
        targets = {int(j):nav*v for j,v in zip(idx[sig],weights[sig]) if j>=0 and abs(v)>=1.e-10}
        if day<first+lag-2:
            targets.clear()
        counts = {1:0,-1:0}
        for j,value in targets.items():
            if p[j]>0:
                u = floor(abs(value)/p[j]/step[j]+1.e-8)
                if u>0 and u*step[j]*p[j] >= minimum[j]-1.e-8:
                    counts[1 if value>0 else -1] += 1
        blocked = int(gate and targets and min(counts.values())==0) if targets else 0
        if blocked:
            targets.clear()
        universe = sorted(set(holding)|set(targets))
        remaining = {j:min(.0002*adv[j],maximum[j]*p[j]) for j in universe}
        cost = 0.
        trades = 0
        for period in (1,2):
            flow = rate(period)
            settled += flow
            nav += flow
            change = {}
            for j in universe:
                value = p[j]*holding.get(j,0.)
                aim = targets.get(j,0.)
                # Reversal must finish closing before the other side can enter.
                if period==1 and value and (aim-value)*value<0.:
                    change[j] = (aim if value*aim>0. else 0.)-value
                if period==2 and aim and (not value or (aim-value)*value>0.):
                    change[j] = aim-value
            if period==2:
                gross = sum(abs(q)*p[j] for j,q in holding.items())
                demand = sum(abs(a) for a in change.values())
                scale = min(1.,max(0.,nav-gross)/(1.+.021+.0036*mult)/max(1.e-9,demand))
            else:
                scale = 1.
            for j,a in change.items():
                request = abs(a)*scale
                if request<1.e-9 or p[j]<=0. or remaining[j]<=0.:
                    continue
                amount = min(request,remaining[j])
                px = tape[(period-1)*2,day,j]
                if px<=0.:
                    continue
                quantity = min(amount/p[j],tape[2*period-1,day,j]*.0001)
                q = floor(quantity/step[j]+1.e-8)*step[j]
                if period==1:
                    q = min(abs(holding[j]),q)
                if q==0. or (period==2 and q*min(px,p[j])<minimum[j]-1.e-8):
                    continue
                delta = copysign(q,a)
                rate_paid = .0012*mult*(1.+min(1.,45.*sqrt(amount/max(adv[j],1.))))
                fee = rate_paid*q*px
                holding[j] = holding.get(j,0.)+delta
                if abs(holding[j])<step[j]*1.e-6:
                    del holding[j]
                nav += delta*(p[j]-px)-fee
                remaining[j] -= q*p[j]
                trades += 1
                cost += fee
                orders.append((day,period,j,delta,px,fee))
        flow = rate(3)
        settled += flow
        nav += flow
        for j,q in holding.items():
            nav += q*(mark[j]-p[j])
        paths.append((nav,opening,settled,cost,forced,trades,blocked))
    return np.array(paths), np.array(orders).reshape(-1,6)


def check():
    m = Book()
    primary, alternate, _, _ = locked(Lab(m))
    tape = sessions(m)
    worst = np.zeros(7)
    count = fills = days = 0
    selected = [PRIMARY,'day_all_old','volume_all_old','clock_all_old','core7',
                'clock_quiet_full','clock_quiet_flat','day_all_full']
    if '--all' in sys.argv:
        selected = list(primary)
    print('Running',len(selected)*48,'reference accounts',flush=True)
    for pool,fund,mode in SOURCES:
        books = primary if pool=='base' else alternate
        rates = signed_rates(m,fund)
        with scenario(m,tape,fund):
            for name,cap,period in product(selected,CAPS,['whole','late']):
                for lag,mult in [(2,1.),(3,2.)]:
                    target,order = reference(m,tape,rates,books[name],name in NAMES,*SPANS[period],cap,lag,mult)
                    s,d,j = run(m,books,name,period,cap,tape=tape,lag=lag,mult=mult,mode='full')
                    assert not s['ruin']
                    observed = d[['nav','equity_before','funding','fee','damage','fills','blocked']].to_numpy()
                    delta = np.abs(observed-target)
                    if delta.max()>1.e-6:
                        row = np.where(delta.max(axis=1)>1.e-6)[0][0]
                        print(mode,name,cap,period,lag,d.index[row],row,observed[row],target[row])
                    np.testing.assert_allclose(observed,target,atol=1.e-6,rtol=0.)
                    worst = np.maximum(worst,delta.max(0))
                    matched = np.column_stack([m.idx.get_indexer(j.time),j[['session','id','units','price','cost']].to_numpy()])
                    def arrange(a):
                        return a[np.lexsort((a[:,2],a[:,1],a[:,0]))]
                    left,right = [arrange(a) for a in (matched,order)]
                    np.testing.assert_array_equal(left[:,:3],right[:,:3])
                    step = m.rules[left[:,2].astype(int),1]
                    np.testing.assert_allclose((left[:,3]-right[:,3])/step,0.,atol=.0001)
                    np.testing.assert_allclose(left[:,4:],right[:,4:],atol=1.e-7,rtol=1.e-10)
                    count += 1
                    fills += len(j)
                    days += len(d)
        print(mode,count,fills,days,worst,flush=True)
    print('Independent reference passed. Maximum NAV error',worst[0])


if __name__=='__main__':
    check()
