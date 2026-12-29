"""One-time export of the R10 universe. No new account or outcome is computed."""
import sys
from pathlib import Path
src=Path(__file__).resolve().parent
root=src.parents[1]
sys.path.insert(0,str(root/'engine/ten'))
import pools10 as p
from coverage10 import marks
import numpy as np
import pandas as pd

def snapshot():
    m,r,g,raw,days=p.load()
    # Do not let a borrow, lot rule or the final listing date select historical members.
    tape=p.hours(m)
    tail=p.csv(p.IN/'tail.csv.gz')
    p.assign(tape,m,tail,'')
    ok=m.fo.notna().to_numpy()
    idx=np.flatnonzero(ok)
    d,j=np.unravel_index(idx,ok.shape)
    valid=np.isfinite(m.fc.to_numpy())
    assert (valid==ok).all()
    np.testing.assert_array_equal(np.isfinite(m.fq.to_numpy()),ok)
    # Store separate contract segments and all original price and funding fields.
    a=dict(days=m.idx.values, symbols=m.fc.columns.to_numpy(dtype=str), rule=m.rules[m.s:,:3],
           cells=idx.astype('i'), day=m.dates, hour=m.hours, asset=m.contracts, rate=m.fee, settle=m.settle,
           estimate=m.est, interval=p.elapsed(m).astype('i1'), open=m.buf[0,d,m.s+j],
           mark=m.buf[1,d,m.s+j], adv=m.buf[2,d,m.s+j], low=m.buf[3,d,m.s+j],high=m.buf[4,d,m.s+j],
           close=m.fc.to_numpy()[d,j],quote=m.fq.to_numpy()[d,j],taker=m.taker.to_numpy()[d,j],
           f14=r.flow[d,j],age=r.old[d,j],qualified=r.eligible[d,j],
           universe=r.ids.astype('i2'), tape=tape[:4,d,m.s+j].T.copy())
    for k,z in [('replace','C'),('sticky','E')]:
        ids,w=raw[k]
        a['ids'+z]=np.where(abs(w)>1.e-10,ids-m.s,-1).astype('i2')
        a['weight'+z]=np.where(abs(w)>1.e-10,np.minimum(.1,w*(5/6)),0.)
        assert ((a['ids'+z]<0)==(a['weight'+z]==0.)).all()
    # Cash settlement eligibility is checked again on import.
    assert len(np.unique((m.dates*24+m.hours)*m.n+m.contracts))==len(m.dates)
    np.savez_compressed(src/'inputs'/'calendar.npz',**a)
    print('days,cells,events',len(m.idx),len(idx),len(m.dates),flush=True)
    ids,lo,hi=marks(m)
    d,j=divmod(ids,m.n)
    active=j>=m.s
    code=(d*(m.n-m.s)+j-m.s)[active]
    np.savez_compressed(root/'cache/round11/envelope.npz',cells=code.astype('i'),low=lo[active],high=hi[active])
    print('R10 independently checked ranges',len(code),flush=True)

if __name__=='__main__':snapshot()
