"""Synthetic fixtures with known order, cash, risk and timing. No archive required."""
from engine11 import *
from types import SimpleNamespace

class Tiny:
    def __init__(self):
        self.t=12;self.n=3;self.start=2
        self.date=pd.date_range('2020-12-30',periods=self.t)
        self.addr=np.arange(self.t*self.n,dtype='i').reshape(self.t,self.n)
        self.rule=np.array([[5.,1.,1.e5],[5.,.1,1.e5],[5.,.001,1.e5]])
    def span(self,k):return (2,11) if isinstance(k,str) else k

def setup(daily=False,short=False):
    m=Tiny()
    g=Engine.__new__(Engine)
    g.m=m
    g.day=np.tile([1.,1.,1.e7,.5,2.,4.,0.],(m.t*m.n,1))
    g.bars=np.tile([1.,1.e7,1.,1.,1.,1.,0.,0.,0.],(m.t*m.n,24,1))
    h=24*m.start
    step=24 if daily else 1
    times=np.arange(h,24*m.t,step)
    long=np.full((len(times),6),-1,dtype='i2')
    neg=np.full((len(times),12),-1,dtype='i2')
    (neg if short else long)[0,0]=0
    schedule=ListBook(times,long,neg,daily,np.full((len(times),18),h),0)
    g.books={'test':schedule}
    g.core={'C':(np.full((m.t,1),-1,dtype='i'),np.zeros((m.t,1)))}
    c=Case('test','test')
    return c,g,h

def main():
    c,g,h=setup()
    # Geometry: first signal at 00, buy hour 01. Settlement at 01 is too early and 02 precedes the sale.
    a=g.m.addr[2,0]
    g.bars[a,1:3,H.index('fund')]=[.10,.01]
    g.bars[a,2,H.index('price')]=1.10
    z=g.run(c,trace=True)
    np.testing.assert_array_equal(z.trades[:,X.index('ts')],[h+1,h+2])
    np.testing.assert_array_equal(z.trades[:,X.index('change')],[50.,-50.])
    f=.0012*(1.+45.*np.sqrt(50./1.e7))
    np.testing.assert_allclose(z.y[-1,0],1000+5-.5-105*f,rtol=0,atol=1.e-10)
    assert z.total('income')==-.5
    # Delayed execution includes no settlement under the new chronological path.
    t=g.run(c,test='delay',trace=True)
    np.testing.assert_array_equal(t.trades[:,0],[h+2,h+3])
    assert t.total('income')==0.
    # Editing the unknown volume must change the fill, never the requested size.
    g.bars[a,1:3,H.index('capacity')]=[123456.,36000.]
    z=g.run(c,trace=True)
    np.testing.assert_array_equal(z.trades[:,X.index('change')],[12.,-3.,-9.])
    assert np.isclose(z.trades[0,X.index('request')],50.) and z.total('stuck')==1
    g.bars[a,1,H.index('price')]=-1.
    z=g.run(c,trace=True)
    assert not len(z.trades) and z.total('missing')==1
    c,g,h=setup(daily=True)
    z=g.run(c,trace=True)
    np.testing.assert_array_equal(z.trades[:,0],[h+2,h+25])
    # Can't coast on missing capacity in a fresh account.
    assert g.run(Case('test','test',risk='capacity')).total('fills')==0
    g.m.rule[0,0]=60.
    assert g.run(c).total('small')==1
    g.m.rule[0,0]=5.
    g.m.addr[3:,0]=-1
    z=g.run(c,trace=True)
    assert z.total('forced')==1 and z.total('damage')==2.5
    np.testing.assert_allclose(z.y[-1,0],1000-2.5-50*f)
    c,g,h=setup(short=True)
    # A short squeeze within the closing hour counts, even when the close is benign.
    g.bars[a,2,H.index('top')]=10.
    g.bars[a,2,H.index('fund')]=-.01
    z=g.run(c,trace=True)
    assert z.total('income')==-.25 and z.total('shock')==1. and z.total('breach')==0
    g.bars[a,2,H.index('top')]=45.
    assert g.run(c).total('breach')>0.
    # Test same-symbol netting across sleeves and a single capacity limit.
    c,g,h=setup(daily=True,short=True)
    c=Case('test','test',weight=.80)
    g.core['C'][0][2]=0
    g.core['C'][1][2]=.05
    z=g.run(c,trace=True)
    np.testing.assert_allclose(z.trades[:,X.index('change')],[35.,-35.])
    # A fully closed anchor must not orphan the balance after a partial fill.
    c,g,h=setup()
    g.books['test'].long.fill(-1)
    c=Case('test','test',weight=.80)
    g.core['C'][0][2]=0
    g.core['C'][1][2]=.05
    g.bars[g.m.addr[3,0],1,H.index('capacity')]=1.e5
    z=g.run(c,trace=True)
    np.testing.assert_array_equal(z.trades[:,0],[h+2,h+25,h+49])
    np.testing.assert_allclose(z.trades[:,X.index('change')],[40.,-10.,-30.])
    # Opposite target on an adjacent bar can only be opened one hour after the close.
    c,g,h=setup()
    g.books['test'].short[1:4,0]=0
    z=g.run(c,trace=True)
    np.testing.assert_array_equal(z.trades[:,0],[h+1,h+2,h+3,h+5])
    np.testing.assert_array_equal(np.sign(z.trades[:,X.index('change')]),[1,-1,-1,1])
    # A partial exit delays a reversal for another hour.
    g.bars[a,2,H.index('capacity')]=2.e5
    z=g.run(c,trace=True)
    np.testing.assert_array_equal(z.trades[:,0],[h+1,h+2,h+3,h+4,h+5])
    np.testing.assert_array_equal(np.sign(z.trades[:,X.index('change')]),[1,-1,-1,-1,1])
    # An intraday signal can arrive precisely when an old anchor leaves.
    c,g,h=setup()
    g.books['test'].long.fill(-1)
    g.books['test'].long[24:27,0]=0
    c=Case('test','test',weight=.8)
    g.core['C'][0][2]=0
    g.core['C'][1][2]=-.05
    z=g.run(c,trace=True)
    np.testing.assert_array_equal(z.trades[:,0],[h+2,h+25,h+26,h+28])
    np.testing.assert_array_equal(np.sign(z.trades[:,X.index('change')]),[-1,1,1,-1])
    # A falling price cannot expand a fixed maximum order quantity.
    c,g,h=setup()
    g.bars[a,0,H.index('last')]=.5
    g.m.rule[0,2]=60.
    z=g.run(c,trace=True)
    assert z.trades[0,X.index('change')]==60. and abs(z.trades[0,X.index('request')]-100.)<1.e-12
    # An asset that reappears months after leaving the core must use the new hour's reference.
    c,g,h=setup()
    g.books['test'].long.fill(-1)
    g.books['test'].long[49:51,0]=0
    c=Case('test','test',weight=.80)
    g.core['C'][0][2]=0
    g.core['C'][1][2]=.05
    g.bars[g.m.addr[4,0],1,H.index('last')]=.75
    z=g.run(c,trace=True)
    assert z.trades[2,0]==h+50 and z.trades[2,X.index('unit_ref')]==.75
    print('Timing, receipts, capacity, missing bars, margin, forced close and shared budget passed.')
if __name__=='__main__':main()
