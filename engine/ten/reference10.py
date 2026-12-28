"""Audit individual orders, risk inputs, chosen tiers and daily equity using oracle10."""
from trials10 import *
from reference8 import signed_rates
from oracle10 import reference
from placebos10 import schedule


def cases(fund):
    # All variants on the base path. The four proposed roles and the
    # sticky/elastic contrasts get additional fee and timing checks.
    watch=AB+('sticky_open','sticky_limit','sticky_switch','elastic_open','elastic_limit')
    for test in (ALLTESTS if fund=='base' else ('ordinary','joint')):
        for name in NAMES+('replace_flat',):
            if test=='ordinary' and fund=='base' or name in watch:
                if test not in ('ordinary','joint','thin','double','late1','floor10','heavy') and name not in MON+('replace_flat',):
                    continue
                periods=PAIR if name=='replace_flat' and test=='ordinary' else (('late',) if name=='replace_flat' else
                    PERIODS if name in MAIN and test=='ordinary' else STARTS if name in watch else ('whole',))
                for period in periods:yield test,name,period
    yield 'ordinary','replace_calendar','forward'


def main():
    lab=lab10()
    setup(lab)
    schedule(lab,347)
    m=lab.m
    rows=[];exceptions=[]
    for fund in FUNDS:
        rates=signed_rates(m,fund)
        with scenario(m,lab.tape,fund):
            for test,name,period in cases(fund):
                tag=dict(name=name,test=test,period=period,fund=fund)
                conf=TESTS[test].copy()
                v=lab.run(name,period,mode='full',**conf)
                pool,rule=name.split('_')
                lag=conf.get('lag',2)
                conf['outage']=lab.schedule[conf.pop('halt',0)]
                def run_account(strict):
                    return reference(m,lab.tape,rates,lab.raw[pool],*SPANS[period],CAP,rule,lab.feat,
                        lab.corr[pool,lag],strict=strict,flat=lab.flat,calendar=lab.calendar,**conf)
                path,orders,state=run_account(False)
                actual=v.y[['nav','equity_before','funding','fee','damage','fills','blocked']].to_numpy()
                np.testing.assert_allclose(actual,path,atol=1.e-6,rtol=0.,err_msg=str(tag))
                np.testing.assert_allclose(v.state.to_numpy(),state,atol=1.e-7,rtol=1.e-9,err_msg=str(tag))
                j=v.trades
                match=np.column_stack([m.idx.get_indexer(j.time),j[['session','id','units','price','cost']].to_numpy()])
                def arrange(a):return a[np.lexsort((a[:,2],a[:,1],a[:,0]))]
                left,right=map(arrange,(match,orders))
                np.testing.assert_array_equal(left[:,:3],right[:,:3],err_msg=str(tag))
                t=left[:,0].astype(int)
                col=left[:,2].astype(int)
                lot=m.rules[col,1]
                err_lots=(left[:,3]-right[:,3])/lot
                np.testing.assert_allclose(err_lots,0.,atol=.0001,err_msg=str(tag))
                np.testing.assert_allclose(left[:,4:],right[:,4:],atol=1.e-7,rtol=1.e-10,err_msg=str(tag))
                p=m.buf[0,t,col]
                minimum=np.maximum(conf.get('minimum',5.),m.rules[col,0])
                border=(left[:,1]==2)&(abs(left[:,3])*p<minimum-1.e-8)
                gap=0.
                if border.any():
                    alt,_,_=run_account(True)
                    gap=v.stats['cagr']-((alt[-1,0]/CAP)**(365./len(alt))-1.)
                    for i in np.flatnonzero(border):
                        exceptions.append(dict(**tag,date=m.idx[t[i]],symbol=m.symbol[col[i]],
                          units=left[i,3],open=p[i],fill=left[i,4],required=minimum[i],gap=gap))
                rows.append(dict(**tag,orders=len(j),days=len(path),error=abs(actual-path).max(),
                    nav_error=abs(actual[:,0]-path[:,0]).max(),state_error=np.max(abs(v.state.to_numpy()-state)),
                    decisions_diff=(v.state.tier.to_numpy()!=state[:,13]).sum(),lots_error=np.max(abs(err_lots)),
                    border=border.sum(),gap=gap))
                if len(rows)%25==0:print('verified',fund,len(rows),sum(x['orders'] for x in rows))
    assert not lab.missing.any()
    put('reference.csv',rows)
    put('boundary.csv',pd.DataFrame(exceptions,columns=['name','test','period','fund','date','symbol','units','open','fill','required','gap']))
    print('independent accounts',len(rows),'orders',sum(x['orders'] for x in rows),'days',sum(x['days'] for x in rows))


if __name__=='__main__':main()
