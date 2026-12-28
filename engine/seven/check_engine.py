"""Small independent fixtures for accounting and execution. Requires no historical files."""
from simulate import *
def market():
    m=object.__new__(Book)
    m.idx=pd.date_range('2020-01-01',periods=7)
    m.s=1;m.n=3;m.t=len(m.idx)
    m.rules=np.array([[5.,1,1.e6,0],[5.,1,1.e6,1],[5.,1,1.e6,1]])
    m.buf=np.zeros((9,m.t,m.n))
    m.buf[:5]=1.;m.buf[2]=1.e9
    return m
def fixture():
    m=market()
    def replay(weights,days=None,**opts):
        p=np.zeros((m.t,m.n))
        offset=opts.get('lag',2)-2
        p[offset:offset+len(weights)]=weights
        return simulate(m,prep(p),(2+offset,(days or len(weights))+1+offset),100,mult=0,mode='array',**opts)
    close=lambda x,y:np.testing.assert_allclose(x,y,atol=1.e-9,rtol=0.)
    # Small orders are rejected individually, while reduce-only futures can close below minimum.
    z=replay([[.04,-.04,.04],[.06,-.06,.06],[.04,-.04,.04],[0,0,0]])
    close(z[:,0],100.)
    close(z[:,1:4],[[0,0,0],[6,6,6],[6,4,4],[0,0,0]])
    # Midday receipts and charges use the new side, midnight those held from yesterday.
    m.buf[5,2:,1]=.02;m.buf[6,2:,1]=.04
    m.buf[7,2:,1]=.01;m.buf[8,2:,1]=.03
    z=replay([[0,-.10,0],[0,.10,0],[0,0,0]])
    close(z[:,5],[.30,.10-.40,-.20]);close(z[:,0],[100.3,100.,99.8])
    # Delaying the first trade one day does not assign that day's midnight receipt to a fresh position.
    z=replay([[0,-.10,0],[0,0,0]],days=3,lag=3)
    close(z[:,5],[0,.30,.10])
    m=market()
    # Resting, reduced and enlarged books at 01:00, 02:00 and later, respectively.
    tape=np.ones((6,m.t,m.n));tape[[1,3]]=1.e7
    tape[4]=.01;tape[5]=.02
    m.buf[6,2:,1]=.03;m.buf[8,2:,1]=.03
    z=replay([[0,-.10,0],[0,-.06,0],[0,.10,0]],tape=tape)
    # Equity 100.30 targets 6.018 units. Rounding the reduction down to 3 leaves 7.
    close(z[:,3],[10.,7.,0.])
    close(z[:,5],[.30,.10+.14+.21,.07-.30])
    # The flip also consumes both partial-fill budgets.
    close(z[:,6],[1,1,2])
    tape[2,2,1]=-1.
    z=replay([[0,-.10,0]],tape=tape)
    close([z[0,0],z[0,6],z[0,23]],[100,0,1])
    tape[2,2,1]=1.;tape[3,2,1]=60000
    z=replay([[0,-.10,0]],tape=tape)
    close([z[0,3],z[0,24]],[6,1])
    # First uncertain day. Spots lose the entire mark, contracts close at prior mark plus 5%.
    m=market();m.buf[0,3,[0,1]]=0.
    z=replay([[.1,-.1,0],[0,0,0]])
    close([z[1,0],z[1,9],z[1,22]],[89.5,10.5,2.])
    # Mark spike intraday while trade price and close are flat; zero day stays absorbing.
    m=market();m.buf[4,3,1]=11.
    z=replay([[0.,-.1,0.]]*3)
    close(z[:,0],[100,0,0]);close(z[:,11],[0,1,0])
    # Same futures position fails with spot cash unavailable for cross-margin.
    m=market();m.buf[4,2,1]=6.
    close(replay([[0,-.1,0]])[0,0],100)
    close(replay([[.50,-.1,0]])[0,11],1)
    # Sensitivity of 5x return shocks must include the 5% increase in maintenance.
    m=market()
    y=replay([[0.,-.19,0.],[0.,-.18,0.]])
    assert risk(y,100)['hit500']==1
    # Funding counterfactuals haircut gross receipts only, never erase a charge.
    m.fee=np.array([.02,-.03]);m.settle=np.array([100.,10.])
    lo,sh=m.amounts('half')
    close(lo,[2.,-.15]);close(sh,[1.,-.30])
    lo,sh=m.amounts('debit')
    close(lo,[2.,0]);close(sh,[0.,-.30])
    # A spot lot below its minimum has no immediate sale value. A small contract
    # can close reduce-only. The short and long closing costs both count.
    from ledger import close_estimate
    mark=close_estimate(np.array([100.,110.]),np.array([[5.,0.,0.,0.],[4.,5.,-2.,3.]]),
                 np.array([True,True,False,False]),np.full(4,5.),100.,1.)
    close([mark['dust_days'],mark['last_dust'],mark['last_exit_cost'],mark['exit_value']],[1,4.,.03,105.97])
    # Exact liquidation of an existing quantity must not lose one lot when
    # notional is converted back to units. Both legs of the reversal must trade.
    m=market();m.rules[1,1:3]=[1.e-8,1.e8]
    m.buf[[0,1,3,4],:,1]=1.e-5
    test=[[0,.0886,0.],[0,-.08,0.],[0,0.,0.]]
    for opts in ({},{'fractional':True}):
        v=replay(test,**opts)
        close(v[:,6],[1.,2.,1.])
        close(v[:,2],[8.86,0.,0.])
        close(v[:,3],[0.,8.,0.])
    assert replay(test,legacy_close=True)[1,6]<2
    # A capacity-limited reduction still cannot flip, even with no lot floor.
    m=market();m.buf[2,3,1]=20000
    for opts in ({},{'fractional':True}):
        v=replay([[0.,.10,0.],[0.,-.10,0.]],**opts)
        close([v[1,2],v[1,3],v[1,6]],[6.,0.,1.])
    print('hand-calculated timing, collateral, trading and funding fixtures passed')
if __name__=='__main__':fixture()
