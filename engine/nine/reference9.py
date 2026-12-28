"""Rerun the main contrasts with the independent Python futures accountant."""
from lab9 import *
from tape9 import hours
from accounts9 import product,MAIN_FUNDS,checked_delay
from reference8 import signed_rates
from oracle9 import reference


def main():
    m,r,pools,plans=load_locked()
    later=checked_delay(r,plans)
    tape=hours(m)
    worst=np.zeros(7)
    count=fills=days=0
    # Secondary comparisons receive the same independent verification.
    selected=TRACK+('core_limit','replace_open','replace_limit','replace_guard','middle_open','young_open')
    rows=[];exceptions=[]
    for fund in MAIN_FUNDS:
        rates=signed_rates(m,fund)
        with scenario(m,tape,fund):
            for name,period in product(selected,['whole','late']):
                cap=CAP
                for lag,mult in [(2,1.),(3,2.)]:
                    books=later if lag==3 else plans
                    target,order = reference(m,tape,rates,books[name],False,*SPANS[period],cap,lag,mult)
                    s,d,j = run(m,books,name,period,cap,tape=tape,lag=lag,mult=mult,mode='full')
                    assert not s['ruin']
                    observed = d[['nav','equity_before','funding','fee','damage','fills','blocked']].to_numpy()
                    delta = np.abs(observed-target)
                    if delta.max()>1.e-6:
                        row = np.where(delta.max(axis=1)>1.e-6)[0][0]
                        print(fund,name,cap,period,lag,d.index[row],row,observed[row],target[row])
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
                    t=left[:,0].astype(int)
                    col=left[:,2].astype(int)
                    p=m.buf[0,t,col]
                    order_min=np.maximum(5.,m.rules[col,0])
                    border=(left[:,1]==2)&(abs(left[:,3])*p<order_min-1.e-8)
                    if border.any():
                        alt,_=reference(m,tape,rates,books[name],False,*SPANS[period],cap,lag,mult,strict=True)
                        for pos in np.flatnonzero(border):
                            exceptions.append(dict(name=name,fund=fund,period=period,lag=lag,mult=mult,
                                date=m.idx[t[pos]].date(),symbol=m.symbol[col[pos]],quantity=left[pos,3],
                                minimum=order_min[pos],open_price=p[pos],fill_price=left[pos,4],
                                final=observed[-1,0],strict_final=alt[-1,0],
                                gap=s['cagr']-((alt[-1,0]/cap)**(365./len(alt))-1.)))
                    count += 1
                    fills += len(j)
                    days += len(d)
                    rows.append(dict(name=name,fund=fund,period=period,lag=lag,mult=mult,
                                fills=len(j),days=len(d),nav_error=delta[:,0].max(),max_error=delta.max(),
                                max_lots=np.max(abs(left[:,3]-right[:,3])/step)))
        print(fund,count,fills,days,worst,flush=True)
    write('reference.csv',rows)
    write('boundary.csv',exceptions)


if __name__=='__main__':
    main()
