"""Lightweight tests of information timing, withdrawals and name identity. No market files."""
from lab9 import *
from types import SimpleNamespace
from placebo9 import shuffled
from test8 import fixtures


def synthetic(n=430):
    m=object.__new__(Book)
    m.t=n;m.s=2;m.n=87
    m.idx=pd.date_range('2000-01-01',periods=n)
    m.root_codes=np.array(['S'+str(i) for i in range(85)])
    m.fc=pd.DataFrame(np.ones((n,85)),index=m.idx,columns=m.root_codes)
    m.fo=m.fc.copy();m.mark=m.fc.copy()
    # Deterministic rank. The last instrument has no prior history until day 360.
    m.fq=m.fc*np.arange(95,10,-1)*1.e6
    m.fq.iloc[:,84]=1.e9
    m.taker=m.fq*np.linspace(.05,.95,85)
    for v in (m.fc,m.fq,m.fo,m.mark,m.taker):
        v.iloc[:360,84]=np.nan
    m.rules=np.tile([5.,1.,100000.,1.],(87,1))
    m.original=np.ones(85,bool);m.extra_start=85
    m.contracts=np.repeat(np.arange(85),n)
    m.dates=np.tile(np.arange(n),85)
    m.hours=np.zeros(n*85,dtype=int)
    m.legs=m.dates*85+m.contracts
    m.fee=np.zeros(n*85)
    m.fr=m.fc*0.
    m.fee[38*n+300]=-.001
    m.fee[42*n+300]=.001
    m.fee[43*n+299]=-.00099999
    m.fee[84*n+410]=.001
    return m


def fill_boundary():
    from oracle9 import reference
    m=object.__new__(Book)
    m.t=3;m.n=1;m.s=0;m.insession=True
    m.idx=pd.date_range('2026-01-01',periods=m.t)
    m.rules=np.array([[5.,1.,3.e5,1.]])
    m.buf=np.zeros((9,m.t,1))
    m.buf[:5]=.3763
    m.buf[2]=3.e6
    m.symbol=['p.X']
    pay=np.zeros((2,4,3,1))
    tape=np.zeros((8,3,1))
    tape[3]=130783.
    plan=np.zeros((m.t,1),dtype='i'),np.full((m.t,1),-.06)
    period=(m.idx[-1],m.idx[-1])
    for px,expected in [(.38533,1),(.38,0)]:
        tape[2]=px
        target,order=reference(m,tape,pay,plan,False,*period,1000)
        strict,_=reference(m,tape,pay,plan,False,*period,1000,strict=True)
        actual=replay(m,plan,period,1000,tape=tape,gate=False,mode='array')
        assert target[0,5]==actual[0,6]==expected and strict[0,5]==0
        np.testing.assert_allclose(target[:,0],actual[:,0],atol=1.e-10,rtol=0.)
        if expected:
            assert order[0,3]==-13.
    # An unqualified small order may not use future execution prices to pass.
    plan[1][:]=-.00496
    tape[2]=.39
    v=reference(m,tape,pay,plan,False,*period,1000)[0]
    assert v[0,5]==0 and replay(m,plan,period,1000,tape=tape,gate=False,mode='array')[0,6]==0


def test():
    m=synthetic()
    r=Research(m)
    pools=r.choose()
    assert np.array_equal(pools['core'][300],np.arange(36))
    assert np.array_equal(pools['hot'][300,36:],[38,42,-1,-1,-1,-1])
    assert np.array_equal(pools['matched'][300,36:],[36,37,-1,-1,-1,-1])
    assert np.array_equal(pools['hot'][306,36:],pools['hot'][300,36:])
    assert np.array_equal(pools['replace'][300,30:],[38,42,30,31,32,33])
    assert (pools['hot'][299,36:]==-1).all() and (pools['hot'][307,36:]==-1).all()
    assert pools['young'][410,36]==84 and not np.isin(84,pools['core'][410])
    assert np.isin(84,pools['young'][416]) and not np.isin(84,pools['young'][417])
    assert np.isfinite(r.prior[300,:72]).all()
    assert r.hot[300,38] and r.neg[300,38] and not r.pos[300,38]
    assert not r.hot[300,43]
    # The D+3 open is unobservable through D+2. No future membership or payment shifts a pool.
    m.fo.iloc[303,49]=2.
    m.fee[45*m.t+302]=.005
    m.rules[m.s:,0]=25.
    new=Research(m)
    changed=new.choose()
    np.testing.assert_array_equal(new.prior[:303],r.prior[:303])
    assert new.prior[303,49]!=r.prior[303,49]
    assert changed['hot'][302,38]==45 and pools['hot'][302,38]<0
    for name in POOL:
        assert np.array_equal(changed[name][:302],pools[name][:302])
    # Trading constraints never determine new eligibility. Bridge simulations still use them.
    assert not new.sizes[300].any()
    assert np.any(new.plan('core',changed['core'])[1][300])
    assert not np.any(new.plan('r8',changed['r8'])[1][300])
    assert new.choose(include=np.arange(85)!=0)['core'][300,35]==36
    a=np.array([[8.,8.,np.nan,2.,5.]])
    assert np.array_equal(ordered(a,5),[[0,1,4,3,-1]])
    raw=np.array([[2,40,44]]*m.t,dtype='i'),np.array([[.2,-.06,-.06]]*m.t)
    w=protect(m,raw,r.neg,'guard')[1]
    np.testing.assert_allclose(w[298],[.10,-.05,-.05])
    np.testing.assert_allclose(w[299],[.05,0.,-.05])
    np.testing.assert_allclose(w[306],[.10,-.05,-.05])
    delayed=protect(m,raw,r.neg,'guard',lag=3)[1]
    np.testing.assert_allclose(delayed[298],[.05,0.,-.05])
    both=r.neg.copy()
    both[300,42]=True
    assert (protect(m,raw,both,'veto')[1][299]==0.).all()
    a=shuffled(m,r,pools,1)
    assert np.array_equal(a>=0,pools['hot']>=0)
    assert np.array_equal(a,shuffled(m,r,pools,1))
    # Gap after an entry. Use its last mark and charge the fixed terminal penalty.
    m=synthetic()
    m.fo.iloc[303,60]=np.nan
    r=Research(m)
    r.choose()
    np.testing.assert_allclose(r.returns[303,60],-.05,atol=1.e-12)
    q=SimpleNamespace(dates=np.array([0,0,0,0,4]),hours=np.array([0,1,3,7,0]),contracts=np.zeros(5))
    np.testing.assert_array_equal(elapsed(q),[1,1,2,4,8])
    print('Round 9 fixtures passed.')


if __name__=='__main__':
    fixtures()
    fill_boundary()
    test()
