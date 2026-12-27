"""Small-account friction diagnostic. Hold total modeled spot buy cost constant.
Switch 10 basis points of each spot buy's modeled cost from cash to purchased units.
This is a convention stress, not a reconstruction of any account's fee schedule.
"""
import tempfile,sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BASE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1]
sys.path.insert(0,str(BASE/'engine'))
import core
from risk import pf
from evaluate import CAPS,TEST,WINDOWS,Exchange
import numpy as np,pandas as pd
def partial_base_fee():
    original=Path(core.ROOT)
    code=(original/'sim.cpp').read_text()
    after='rem[j]=max(0.,rem[j]-fabs(units)*p);'
    assert code.count(after)==1
    # Keep gross deal cost, reduce received base by the in-kind fee.
    # Older 'cash -= units*deal + fee' then deducts gross purchase + remaining cash cost only.
    cpp=code.replace(after,after+'\n    if(!fut(j) && units>0.)units*=.999;')
    with tempfile.TemporaryDirectory() as d:
        try:
            core.ROOT=Path(d)
            (core.ROOT/'sim.cpp').write_text(cpp)
            eng,_=core.lib()
        finally:core.ROOT=original
    return eng
def run():
    m=Exchange('union')
    plans=pf(m)
    modified=partial_base_fee()
    rows=[]
    initial=core.engine
    try:
        for name,plan in plans.items():
            for cap in CAPS:
                for period in TEST:
                    core.engine=initial
                    s=m.run(plan,1,WINDOWS[period],cap=cap)
                    core.engine=modified
                    z,y,j=m.run(plan,1,WINDOWS[period],cap=cap,detail=True)
                    # Verify every normal spot purchase, inferred gross quantity and minimum.
                    buy=j[(j.kind==1)&(j.units>0)&j.symbol.str.startswith('s.')]
                    if len(buy):
                        ids=[m.symbol.index(t) for t in buy.symbol]
                        units=buy.units.values/.999
                        px=buy.price.values
                        step=m.rules[ids,1]
                        np.testing.assert_allclose(units/step,np.round(units/step),atol=1.e-6,rtol=1.e-12)
                        assert ((units*px+1.e-8)>=np.maximum(5.,m.rules[ids,0])).all()
                        assert (buy.cost.values>=units*px*.001).all()
                    else:np.testing.assert_allclose(s['cagr'],z['cagr'],rtol=1.e-12)
                    rows.append(dict(name=name,period=period,cap=cap,cagr=z['cagr'],base=s['cagr'],lift=z['cagr']-s['cagr'],dd=z['dd'],base_dd=s['dd'],skips=z['skip'],base_skips=s['skip'],spot_buys=len(buy),ruin=z['ruin']))
    finally:core.engine=initial
    d=pd.DataFrame(rows)
    d.to_csv(HERE/'spot_fees.csv',index=False)
    print(d.query("cap==100").pivot(index='name',columns='period',values='lift').round(3))
if __name__=='__main__':run()
