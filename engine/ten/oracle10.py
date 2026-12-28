"""Independent P&L-first Python account based on oracle9, with its own risk policy.
The input plan is unscaled. No production balances, signals to switch, positions or
fills are read by this file. The small public replay also uses this implementation.
"""
from math import copysign,floor,sqrt
import numpy as np


def decide(day,holding,p,nav,raw,rule,features,corr,flat,scheduled,status):
    gross=sum(abs(q)*p[j] for j,q in holding.items())
    old={j:-q*p[j] for j,q in holding.items() if q<0.}
    amounts=sorted(old.values(),reverse=True)+[0.,0.]
    a,b=amounts[:2]
    total=sum(amounts)
    room=nav-.05*gross-1.05*max(5.*(a+b),2.*total)
    proposed={j:-v*nav for j,v in raw.items() if v<0.}
    eta=0.
    funding=jump=0
    for j in set(old)|set(proposed):
        value=max(old.get(j,0.),proposed.get(j,0.))
        capacity=features[0,day,j]
        eta=max(eta,min(1.e6,value/capacity) if capacity>0. else 1.e6)
        funding=max(funding,features[1,day,j])
        jump=max(jump,features[2,day,j])
    alert=dict(margin=2 if room<.1*nav or a>.1*nav else int(room<.2*nav or a>.075*nav),
               exit=int(eta>1.)+int(eta>3.),crowd=int(bool(proposed) and corr[day]>=.7),
               fund=funding,jump=jump)
    use=[k for k in alert if not rule.startswith('only') or rule[4:]==k]
    severity=max(alert[k] for k in use if rule!='omit'+k)
    tier=dict(open=0,limit=1,short=1,long=1,flat=-1,two=int(severity>0),defense=max(1,severity),
              calendar=scheduled).get(rule,severity)
    def weight(x):
        reduced=min(.1,x*5./6.)
        if rule=='flat':return flat[0]*x+flat[1]*reduced
        if rule=='short' and x>0. or rule=='long' and x<0.:return x
        return (x,reduced,.5*reduced)[int(tier)]
    goal={j:nav*weight(w) for j,w in raw.items()}
    snapshot=(gross/nav,a/nav,(a+b)/nav,total/nav,room/nav,eta,corr[day],*alert.values(),
              severity,tier,sum(abs(z) for z in raw.values()),status)
    return goal,snapshot


def reference(m,tape,pay,plan,start,end,cap,rule,features,corr,*,lag=2,mult=1.,strict=False,
              flat=None,calendar=None,outage=None,minimum=5.,part=.0002,participation=.0001,penalty=.05):
    idx, weights = plan
    minimum = np.maximum(minimum,m.rules[:,0])
    step = m.rules[:,1]
    maximum = m.rules[:,2]
    first = m.idx.get_loc(start)
    last = m.idx.get_loc(end)
    holding = {}
    nav = float(cap)
    paths,orders,trace = [], [], []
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
                fee = penalty*abs(q)*last_mark[j]
                forced += fee
                nav -= fee
                del holding[j]
                orders.append((day,0,j,-q,last_mark[j],fee))
        def rate(hour):
            return sum(abs(q)*pay[int(q<0.),hour,day,j] for j,q in holding.items())
        settled = rate(0)
        nav += settled
        opening = nav
        status=outage[day] if outage is not None else 0
        enabled=status!=1 and day>=first+lag-2
        raw={int(j):v for j,v in zip(idx[sig],weights[sig]) if j>=0 and abs(v)>=1.e-10}
        if status or not enabled:raw.clear()
        targets,state=decide(day,holding,p,nav,raw,rule,features,corr,flat,
                             0 if calendar is None else calendar[day],status)
        trace.append(state)
        universe = sorted(set(holding)|set(targets))
        remaining = {j:min(part*adv[j],maximum[j]*p[j]) for j in universe}
        cost = 0.
        trades = 0
        for period in (1,2):
            flow = rate(period)
            settled += flow
            nav += flow
            if not enabled:continue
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
                quantity = min(preview,tape[2*period-1,day,j]*participation)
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
        paths.append((nav,opening,settled,cost,forced,trades,0))
    return np.array(paths), np.array(orders).reshape(-1,6),np.array(trace)
