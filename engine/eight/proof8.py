"""Audit only. Trace the largest signed price and funding contributions back to tape dates.

Selection uses realized outcomes and cannot enter any signal or fund-manager rule.
"""
from collections import defaultdict
from itertools import product
import sys
from flow8 import (np,pd,ROOT,IN,OUT7,CACHE,OUT,DAY,Book,Lab,locked,write,csv,PRIMARY,MAIN)
from ledger8 import audit,prepare
from execution8 import run,scenario,sessions

INSPECT = (PRIMARY, 'day_all_old','volume_all_old','core7')
FOLDER = ROOT/'research/data8'


def targets():
    m = Book()
    base,drop,_,_ = locked(Lab(m))
    tape = sessions(m)
    prepare(m)
    abnormal = csv(OUT7/'extreme_differences.csv',parse_dates=['utc'])
    bad = abnormal[abnormal.restored==0]
    flag = np.zeros(len(m.fee),dtype=bool)
    # Address each original record by contract and settlement hour, not by day.
    lookup = (m.contracts.astype('i8')*m.t+m.dates)*24+m.hours
    high = m.fc.columns.get_indexer(bad.symbol)
    low = m.idx.get_indexer(bad.utc.dt.normalize())
    mask = (high*m.t+low)*24+bad.utc.dt.hour.to_numpy()
    flag[np.isin(lookup,mask)] = True
    assert flag.sum()==len(bad)
    rows, records = [], []
    needed = defaultdict(set)
    for pool,fund,plans in [('base','base',base),('exclude4','cap',drop)]:
        with scenario(m,tape,fund):
            for name,period in product(INSPECT,MAIN):
                s,y,j = run(m,plans,name,period,tape=tape,mode='full')
                h = audit(m,plans[name],1000,y,j,tape,fund,gate=name==PRIMARY)
                ev = h.ev
                info = dict(name=name,pool=pool,fund=fund,period=period)
                exceptional = flag[ev.src]
                credit = np.maximum(0.,ev.amount)
                debit = np.maximum(0.,-ev.amount)
                entry = dict(**info,payments=len(credit),flagged=int(exceptional.sum()),
                       flagged_income=credit[exceptional].sum(),flagged_payment=debit[exceptional].sum(),
                       credits=credit.sum(),debits=debit.sum())
                for label,test in [('official',ev.estimated==0),('hour',ev.estimated==1),('day',ev.estimated==2)]:
                    entry[label+'_count'] = int(test.sum())
                    entry[label+'_income'] = credit[test].sum()
                    entry[label+'_payment'] = debit[test].sum()
                assert sum(entry[label+'_count'] for label in ('official','hour','day'))==len(credit)
                records.append(entry)
                if period not in ('whole','late'):
                    continue
                names = np.asarray(m.symbol)[h.j]
                adds = j[j.session==2.]
                for effect, amount in [('gain',h.value),('loss',-h.value),('income',h.credit),('debit',h.debit)]:
                    # Rank per opening equity to avoid a simple late-period selection.
                    normalized = amount/h.prev[h.t]
                    choose = np.argsort(-normalized,kind='stable')[:4]
                    for rank,z in enumerate(choose,1):
                        assert normalized[z]>0.
                        symbol = names[z][2:]
                        day = m.idx[h.g[z]]
                        needed[symbol,day].add('event')
                        # Inspect entry/increase days and the preceding twenty signal
                        # dates. Include prior inventory if there was a reversal.
                        actuated = adds[(adds.id==h.j[z]) & (adds.time<=day)]
                        assert not actuated.empty
                        anchors = {actuated.time.max()}
                        if h.before[z]:
                            prior = actuated[actuated.time<day]
                            assert not prior.empty
                            anchors.add(prior.time.max())
                        for t in anchors:
                            needed[symbol,t].add('fill')
                            for lag in range(2,22):
                                needed[symbol,t-pd.Timedelta(days=lag)].add('history')
                        rows.append(dict(**info,effect=effect,rank=rank,symbol=symbol,date=day,
                                   value=amount[z],share=normalized[z],first_anchor=min(anchors),last_anchor=max(anchors)))
    write('event_audit.csv',records)
    write('tail_dates.csv',rows)
    tests = [dict(symbol=x,date=d,history='history' in labels,fill='fill' in labels,event='event' in labels)
             for (x,d),labels in sorted(needed.items())]
    print('needed',len(tests),'contract dates',sum(r['event'] for r in tests),'contributions',
          sum(r['fill'] for r in tests),'entries',flush=True)
    return pd.DataFrame(tests)


def confirm(probe):
    raw = csv(FOLDER/'minute_checks.csv.gz',parse_dates=['date'])
    z = probe.merge(raw,on=['symbol','date'],validate='one_to_one')
    assert len(z)==len(raw)==len(probe)
    m = Book()
    hours = sessions(m)
    t = m.idx.get_indexer(z.date)
    col = m.fc.columns.get_indexer(z.symbol)
    j = col+m.s
    for name,panel in [('quote',m.fq),('taker',m.taker),('o',m.fo),('c',m.fc),('h',m.h),('l',m.l)]:
        y = panel.to_numpy()[t,col]
        z['gap_'+name] = np.abs(z[name]/y-1.)
    for hr in (1,2):
        price = hours[2*hr-2,t,j]
        vol = hours[2*hr-1,t,j]
        a = z['px'+str(hr)]
        b = np.minimum(z['v'+str(hr-1)],z['v'+str(hr)])
        z['fill_gap_'+str(hr)] = np.where(price>0.,np.abs(a/np.maximum(price,1.e-30)-1.),np.nan)
        z['size_gap_'+str(hr)] = np.where(vol>0.,np.abs(b/np.maximum(vol,1.e-30)-1.),np.nan)
    from flow8 import hourly_imbalance
    avg, flags, _ = hourly_imbalance(m)
    z['clock_gap'] = np.abs(avg.to_numpy()[t,col]-z.avg)
    z['fallback'] = flags[t,col]!=4
    z['day_quote'] = m.fq.to_numpy()[t,col]
    z['day_buy'] = m.taker.to_numpy()[t,col]
    metrics = [k for k in z if k.startswith(('gap_','fill_gap_','size_gap_'))]+['clock_gap']
    write('tape_review.csv.gz',z)
    details = []
    for sel in ('all','history','fill','event'):
        a = z if sel=='all' else z[z[sel]]
        for k in metrics:
            x = a[k]
            details.append(dict(selection=sel,measure=k,n=len(a),observed=x.count(),over1bp=(x>.0001).sum(),
                           largest=x.max(),incomplete=(a.minutes!=1440).sum(),fallback=a.fallback.sum()))
    write('minute_review.csv',details)


if __name__ == '__main__':
    probe = targets()
    if '--request' in sys.argv:
        probe.to_csv(CACHE/'minute_probe.csv',index=False)
    else:
        confirm(probe)
