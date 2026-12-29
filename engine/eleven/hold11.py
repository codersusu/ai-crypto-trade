"""Paired one versus seven days, all still-cold pulse signals. No post-entry filtering."""
import coreclock11 as check
from holdplan11 import *
from study11 import Label,intervals
from accounts11 import *
from trace11 import seen

def event_check(m,s,h,alerts):
    forward=Label(m,s,h)
    roll=seen(m,h)
    # Use original same-hour nearest peers; putting the same prior cold filters on both is essential.
    public=read(OUT/'pulse_events.csv.gz')
    alerts=alerts.assign(symbol=m.symbols[alerts.id])
    q=alerts.merge(public,on=['symbol','hour','sign'],how='left',validate='one_to_one')
    assert q.cold.all()
    np.testing.assert_array_equal(q.imbalance_x,q.imbalance_y)
    results=[];uncertainty=[]
    for side in ['L','S']:
        a=q[q.sign==side].copy()
        t=a.hour.to_numpy()
        d=t//24-1
        j=a.id.to_numpy()
        ix=pd.Index(m.symbols).get_indexer(a.peer.fillna(''))
        ok=(ix>=0)&s.cases['flow'][0][d,ix]&(roll[t,ix]>72)
        assert s.cases['flow'][0][d,j].all() and (roll[t,j]>72).all()
        sign=1 if side=='L' else -1
        for period in ['whole','late']:
            lo,hi=m.span(period)
            mask=(t>=24*lo)&(t+169<24*(hi+1))
            peer=mask&ok
            n=t[mask]
            p=t[peer]
            pp=ok[mask]
            values=[];joint=[]
            for length in (24,168):
                z=forward.path(n,j[mask],n+1,n+1+length,sign)
                u=forward.path(p,ix[peer],p+1,p+1+length,sign)
                if length==24:
                    np.testing.assert_allclose(z['net'],a.net24.to_numpy()[mask],atol=1.e-10)
                    np.testing.assert_allclose(u['price'],a.peer_price24.to_numpy()[peer],atol=1.e-10)
                values.append(z);joint.append(u)
            for k,leg in enumerate(['24h','168h','change']):
                rec=dict(period=period,side=side,horizon=leg,n=len(n),matched=len(p))
                def val(z,field):
                    return z[k][field] if k<2 else z[1][field]-z[0][field]
                r=val(values,'net')
                rec.update(median=float(np.median(r)),positive=float((r>0).mean()))
                if k<2:
                    rec.update(unsold=values[k]['unresolved'].sum(),unavailable=values[k]['unavailable'].sum(),
                               delisted=values[k]['delist'].sum())
                for field in ('raw','price','fund','fee','net'):
                    v=val(values,field)
                    u=val(joint,field)
                    rec[field]=v.mean()
                    rec[field+'_signal']=v[pp].mean()
                    rec[field+'_peer']=u.mean()
                    rec[field+'_delta']=(v[pp]-u).mean()
                    if field in ('net','price'):
                        for metric,arr,date in [(field,v,n),(field+'_delta',v[pp]-u,p)]:
                            for ci in intervals(date//24,lo,hi,arr):
                                ci.pop('index')
                                uncertainty.append(dict(period=period,side=side,horizon=leg,metric=metric,**ci))
                results.append(rec)
    put('hold_events.csv',results)
    put('hold_intervals.csv',uncertainty)

def summarize(a):
    old=read(OUT/'restarts.csv.gz')
    anchors=old[old.name.isin(['C','cash80'])].pivot(index='start',columns='name',values='cagr')
    reset=a[a.test=='restart'].pivot(index='period',columns='name',values='cagr')
    assert (anchors.index==reset.index).all()
    results=[]
    for c in CASES_HOLD:
        iso=a[a.name==c.name]
        u=iso[iso.test=='restart']
        v=iso.set_index(['test','period'])
        names=c.name.replace('168','24')
        counts=dict(roll=u.cagr.median(),over50=int((u.cagr>=.5).sum()),
            below0=int((u.cagr<0).sum()),higher_C=(reset[c.name]>anchors.C).sum(),
            higher_cash=(reset[c.name]>anchors.cash80).sum(),higher24=(reset[c.name]>reset[names]).sum(),
            stress_starts=int((u[['partial','shock','pair','all_short']].max(1)>0).sum()),
            gaps_starts=int((u[['miss','gaps','stale']].max(1)>0).sum()))
        for period in ['whole','late']:
            z=v.loc[('base',period)]
            fields={k:z[k] for k in ('cagr','dd','fund','price','cost','long_net','short_net','turnover','trades','hourdd',
                         'slack','intraday','pair','shock','all_short','outsize','miss','gaps','stale','forced','breach10',
                         'leader','leader_positive','leader_net','partial','ratio','max_short','exit_one_rate','exit_seven_rate')}
            for test in TESTS:
                if test!='base':fields[test]=v.loc[(test,period),'cagr']
            results.append(dict(name=c.name,period=period,**counts,**fields))
    return pd.DataFrame(results)

def main():
    alarms,books=retrieve()
    check.plans={}
    m=Day()
    h=Hours(m)
    event_check(m,Signals(m),h,alarms)
    check.e=check.configure(m,h)
    check.e.books=books
    check.h=h
    check.ledger.root_names,check.ledger.array_codes=np.unique(m.roots,return_inverse=True)
    records=[]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as workers:
        for c,r in zip(CASES_HOLD,workers.map(check.analyze,CASES_HOLD)):
            records.append(r)
            print(c.name,len(r[0]),flush=True)
    audits,rows,histories,year=map(section,zip(*records))
    a=pd.DataFrame(rows)
    summary=summarize(a)
    put('hold_audit.csv.gz',audits)
    put('hold_accounts.csv.gz',a)
    put('hold_nav.csv.gz',pd.concat(histories,ignore_index=True))
    put('hold_years.csv',year)
    put('hold_clock.csv',summary)
    print(summary.query("period=='whole'")[['name','cagr','dd','roll','turnover','fund','cost','stress_starts']].round(5).to_string(index=False))
if __name__=='__main__':main()
