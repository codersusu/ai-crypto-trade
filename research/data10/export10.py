"""Derived data for the small public Python replay. No account output or position
targets are included. Actual holdings are used only to ensure execution coverage.
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'engine/ten'))
from trials10 import *
from reference8 import signed_rates


def build():
    l=lab10()
    m=l.m
    setup(l)
    days=indices(m,'whole')
    offset=days[0]-8
    signal=np.arange(offset,days[-1]-1)
    ids=l.r.ids[signal]
    d,k=np.nonzero(ids>=0)
    j=ids[d,k]
    t=signal[d]
    warm=ids[:6]
    _,today=counts(m)
    code=list(l.raw)
    data=dict(symbol=m.fc.columns.to_numpy(dtype=str),rules=m.rules[m.s:],
        pools=np.array(code),warm=warm,warm_flow=l.r.flow[signal[:6,None],warm],
        warm_turn=l.r.turn[signal[:6,None],warm],warm_days=l.days[signal[:6,None],warm],
        warm_today=today[signal[:6,None],warm],vol=np.maximum(.015,l.r.vol[t,j]),
        corr=np.stack([l.corr[key,2][offset:] for key in code]))
    for key in ('weekly','sticky','replace','duration'):
        data[key+'_initial']=l.g[key][offset-1]
    assert np.isfinite(data['vol']).all()
    # Sparse keys cover every target (even if it cannot be traded), every
    # period of inventory and the day of any terminal close.
    keys=np.zeros(m.n*m.t,bool)
    for ii,w in l.raw.values():
        u,v=np.nonzero(w[days-2])
        keys[days[u]*m.n+ii[days[u]-2,v]]=True
    restarts=[(i,i+719) for i in starts(m,'monthly')]
    for fund in FUNDS:
        with scenario(m,l.tape,fund):
            for name in NAMES+('replace_flat',):
                periods=PAIR if name=='replace_flat' else list(PERIODS if name in MAIN else STARTS)+restarts
                for period in periods:
                    v=l.run(name,period,mode='full')
                    assert v.stats['miss']==0 and not v.stats['ruin']
                    end=m.idx.get_loc(v.y.index[-1])
                    keys[relevant(m,v.trades,end)]=True
                    keys[m.idx.get_indexer(v.trades.time)*m.n+v.trades.id.to_numpy()]=True
        print(fund,int(keys.sum()))
    day,symbol=np.divmod(np.flatnonzero(keys),m.n)
    assert day.min()>=offset+8 and symbol.min()>=m.s
    data.update(day=(day-offset).astype('i2'),asset=(symbol-m.s).astype('i2'),
                daily=m.buf[:3,day,symbol],windows=l.tape[:4,day,symbol],features=l.feat[:,day,symbol])
    base=signed_rates(m,'base')[:,:,day,symbol]
    assert np.array_equal(base[0],-base[1])
    data['flow_pay']=base[0]
    data['cap_delta']=signed_rates(m,'cap')[:,:,day,symbol]-base
    dest=HERE/'public10.npz'
    if '--check' in sys.argv:
        with np.load(dest) as f:
            assert set(f.files)==set(data)
            for k,v in data.items():np.testing.assert_array_equal(v,f[k],err_msg=k)
    else:np.savez_compressed(dest,**data)
    print(len(day),'execution keys',len(t),'candidate states',dest.stat().st_size,fhash(dest))


if __name__=='__main__':build()
