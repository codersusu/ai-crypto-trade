"""Small constructed examples for the exact compiled kernel. No history or network needed."""
from types import SimpleNamespace
from margin12 import *
from audit12 import expand, bounds, isolated


def toy():
    # 3 days, unit prices. Margin cash = 1000 USDT, fine step, abundant capacity.
    t,n=4,2
    obj=Engine.__new__(Engine)
    m=obj.m=SimpleNamespace(n=n,t=t,addr=np.arange(t*n,dtype='i').reshape(t,n),
        span=lambda p:(1,3),rule=np.array([[5.,.01,1.e6]]*2),mark=np.ones((t,n)),
        symbols=np.array(['U','V']),datehour=lambda ts:ts)
    e=obj.e=SimpleNamespace(day=np.ones((t*n,len(raw.D))),bars=np.ones((t*n,24,len(raw.H))))
    e.day[:,raw.D.index('adv')]=1.e9
    for k,v in {'capacity':1.e9,'fund':0.,'est':0.,'limited':0.}.items():e.bars[:,:,raw.H.index(k)]=v
    f=lambda k:e.bars[:,:,raw.H.index(k)]
    obj.h=SimpleNamespace(funding=f('fund'),settle=np.zeros((t*n,24)),lo=f('bottom'),hi=f('top'),mc=f('close'))
    obj.request=(np.full((1,1),-1,dtype='i'),np.zeros((1,1)),np.full((24*t,),-1,dtype='i'),True,False)
    def run(w=(.30,-.30),name='C_base',test='base'):
        targets=np.zeros((t,2));targets[1]=w
        plan=np.tile(np.arange(2,dtype='i'),(t,1)),targets
        r=obj.run(name,test=test,trace=True,override=plan)
        tr=expand(obj,r)
        bounds(obj,r,tr,CASES[name])
        return r
    return obj,run


def check():
    e,run=toy()
    x=run()
    assert x.trades.shape==(4,11) and x.trades[1,3]==-300. and not x.stop
    y=run(name='C_dial')
    np.testing.assert_array_equal(x.trades,y.trades)
    np.testing.assert_array_equal(x.y,y.y)
    assert x.total('pair')==2 and x.total('shock')==2 and x.total('all')==0
    assert x.total('breach')==x.total('breach10')==0
    # More margin headroom changes only entries actually constrained.
    v=run((.6,-.6))
    u=run((.6,-.6),'C_dial')
    expected=floor_tick(500/1.0246)
    np.testing.assert_allclose(v.trades[:2,3],[expected,-expected])
    np.testing.assert_allclose(u.trades[:2,3],[600.,-600.])
    assert v.custom('im_days').sum()==1 and u.custom('im_days').sum()==0
    assert not v.total('over') and u.total('over')==23
    e.h.mc[2:4,1]=1.4
    q=run((.4,-.4),test='latest')
    assert q.custom('mark_days').sum()==1 and abs(q.trades[1,3])==floor_tick(500/1.0246/1.4)
    # A mark observed only AFTER entry cannot resize that entry.
    e.h.mc[2:4,8]=2.
    late=run((.4,-.4),test='latest')
    np.testing.assert_array_equal(q.trades[:2],late.trades[:2])
    e,run=toy()
    e.h.hi[3,5]=4.
    y=run()
    assert y.total('breach10')==1 and not y.stop and y.custom('first10')[0]==29
    # A 310% rise in one short breaches only intrahour. Even a positive funding
    # receipt of 300 in this same hour cannot rescue delayed collateral.
    e.h.hi[3,5]=4.10
    e.h.funding[3,5]=1.
    z=run()
    assert z.stop==29 and z.total('breach')==1 and z.total('income')==300.
    assert len(z.trades)==2 and z.series('nav')[0]==0.
    np.testing.assert_array_equal(z.trades,x.trades[:2])
    e,run=toy()
    e.h.lo[2,5]=.5
    z=run((2.,0.),'L_x500')
    assert z.stop==29 and z.custom('long50')[0]==1
    e,run=toy()
    # Isolated with no transfer. 40% increases cannot break 2x at 5% maintenance
    # but can break 3x. A 50% dip on a long can break 2x.
    e.h.hi[3,5]=1.40
    e.h.lo[2,7]=.5
    z=run()
    k=isolated(e,z,expand(e,z))
    assert k['hits1']==0 and k['hits2']==k['long2']==1 and k['hits3']==2 and k['short3']==1
    assert not z.stop
    # Partial buyback on an empty target must stay open for the next day.
    e,run=toy()
    e.e.bars[5,1,raw.H.index('capacity')]=1.e6
    z=run()
    np.testing.assert_allclose(z.trades[:,3],[300.,-300.,-300.,100.,200.])
    assert z.custom('flat_s').sum()==1 and z.custom('incomplete_s').sum()==1
    assert z.custom('flat_l').sum()==1 and not z.custom('incomplete_l').sum()
    print('Synthetic collateral, time, size, partial exit, isolation and terminal-hour checks passed.')


def floor_tick(x):
    return np.floor(x/.01+1.e-8)*.01


if __name__=='__main__':check()
