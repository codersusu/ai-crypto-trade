"""Synthetic rule and execution tests. No archive, API keys or services required."""
from types import SimpleNamespace
from engine10 import *


def tiny():
    lab=object.__new__(Lab)
    n=2; t=12
    m=SimpleNamespace(t=t,n=n,s=0,idx=pd.date_range('2021-01-01',periods=t),
          insession=True,buf=np.zeros((9,t,n)),symbol=['p.A','p.B'],
          rules=np.array([[5.,.01,1.e9,1.]]*2),
          names='nav spot perp_long perp_short fee funding fills skips limited damage adverse liquidated turnover decision state retries target'.split())
    m.buf[:5]=1.;m.buf[2]=1.e9
    lab.m=m
    lab.missing=np.zeros((t,n),dtype='u1')
    lab.tape=np.zeros((8,t,n))
    lab.tape[:4:2]=1.;lab.tape[1:4:2]=1.e9
    lab.feat=np.zeros((3,t,n))
    lab.feat[0]=1.e6
    lab.corr={('replace',lag):np.zeros(t) for lag in (2,3)}
    lab.schedule={0:np.zeros(t,'u1'),1:np.zeros(t,'u1'),-1:np.zeros(t,'u1')}
    lab.schedule[1][3]=1
    lab.schedule[-1][3]=2
    lab.calendar=np.zeros(t)
    lab.flat=(0.,1.)
    lab.raw={'replace':(np.tile(np.arange(2,dtype='i'),(t,1)),np.tile([.15,-.06],(t,1)))}
    return lab


def cases():
    lab=tiny()
    key='replace_switch'
    def path(name=key,**kwargs):
        return lab.run(name,(2,6),mode='full',**kwargs)
    x=path()
    np.testing.assert_array_equal(x.state.tier,0)
    assert np.isclose(x.y.target.iloc[0],.21)
    # A hypothetical large print in the trade hour must not change this morning's risk.
    lab.tape[2,2,1]=1.01
    assert path().state.tier.iloc[0]==0.
    lab.tape[2,2,1]=1.
    lab.feat[1,2,1]=1.
    assert path('replace_omitfund').state.tier.iloc[0]==0.
    assert path('replace_onlyfund').state.tier.iloc[0]==1.
    assert np.isclose(path().y.target.iloc[0],.15)
    lab.feat[2,2,1]=2.
    assert np.isclose(path().y.target.iloc[0],.075)
    assert np.isclose(path('replace_two').y.target.iloc[0],.15)
    lab.feat[1:,2,1]=0.
    for amount,want in [(60.,0),(59.9,1),(20.,1),(19.9,2),(0.,2)]:
        lab.feat[0,2,1]=amount
        assert path().state.tier.iloc[0]==want
    lab=tiny()
    lab.corr['replace',2][2]=.70
    assert path().state.tier.iloc[0]==1.
    assert path('replace_omitcrowd').state.tier.iloc[0]==0.
    # One prior short doubles. Its drift is visible at the NEXT open.
    lab=tiny()
    lab.m.buf[0,3,1]=2.
    lab.m.buf[4,3,1]=2.
    normal=path()
    assert normal.state.tier.iloc[0]==0 and normal.state.margin.iloc[1]==2
    assert path('replace_omitmargin').state.tier.iloc[1]==0
    assert path().state.largest.iloc[1]>.10
    # A halted venue must preserve risk and continue to book real payments.
    lab=tiny()
    lab.m.buf[7,3,1]=-.01
    halted=path(halt=1)
    assert halted.y.fills.iloc[1]==0. and np.isclose(halted.y.funding.iloc[1],-.6)
    assert halted.y.perp_short.iloc[1]==60.
    stale=path(halt=-1)
    assert stale.y.perp_short.iloc[1]==0. and stale.y.perp_long.iloc[1]==0.
    lab.tape[1,3,1]=10000.
    assert np.isclose(path(halt=-1).y.perp_short.iloc[1],59.)
    print('Synthetic tier boundaries, actual opening inventory, partial reductions, stale signals and venue halts passed.')


if __name__=='__main__':
    cases()
