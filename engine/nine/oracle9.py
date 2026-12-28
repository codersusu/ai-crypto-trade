"""P&L-first Python account, based on the published round 8 verifier.

Preflight checks the submitted day's order. A smaller fill after the hourly
volume cap must itself pass the execution-price minimum. Requiring that
smaller fill to pass the earlier open again is a different assumption.
"""
from math import copysign,floor,sqrt
import numpy as np


def reference(m, tape, pay, plan, gate, start, end, cap, lag=2, mult=1., strict=False):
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
                preview = floor(amount/p[j]/step[j]+1.e-8)*step[j]
                if not preview or (period==2 and preview*p[j]<minimum[j]-1.e-8):
                    continue
                quantity = min(preview,tape[2*period-1,day,j]*.0001)
                q = floor(quantity/step[j]+1.e-8)*step[j]
                if period==1:
                    q = min(abs(holding[j]),q)
                if q==0. or (period==2 and q*(min(px,p[j]) if strict else px)<minimum[j]-1.e-8):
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
