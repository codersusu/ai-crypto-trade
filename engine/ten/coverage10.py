"""Only request previously unseen hours spent in a position, including partial fills."""
from pools10 import *
from tape9 import listing

NINE=ROOT/'research/data9/inputs'


def marks(m,additional=True):
    raw=[old_bounds(m)]
    for path in [NINE/'cohorts.npz']+([IN/'marks.npz'] if additional else []):
        with np.load(path) as a:
            assert a['symbols'].tolist()==m.symbol
            raw.append(tuple(a[k] for k in ('keys','lo','hi')))
    ids,lo,hi=[np.concatenate(v) for v in zip(*raw)]
    order=np.argsort(ids)
    ids,lo,hi=ids[order],lo[order],hi[order]
    assert np.all(np.diff(ids)>0) and lo.shape==hi.shape==(len(ids),24)
    assert np.all((hi>=lo)&(lo>0.))
    # Preserve the wider minute bounds on the 214 previously checked sessions.
    bars=csv(NINE/'envelope.csv.gz')
    t=m.idx.get_indexer(pd.to_datetime(bars.date))
    j=m.fc.columns.get_indexer(bars.symbol)+m.s
    j2=m.fc.columns.get_indexer(bars.symbol+'@')+m.s
    bad=(j<m.s)|(m.buf[0,t,j]<=0.)
    j[bad]=j2[bad]
    assert (t>=0).all() and (j>=m.s).all() and (m.buf[0,t,j]>0).all()
    ix=np.searchsorted(ids,t*m.n+j)
    assert np.array_equal(ids[ix],t*m.n+j)
    h=bars.hour.to_numpy()
    a,b=lo[ix,h],hi[ix,h]
    lo[ix,h]=np.minimum(bars.low,a)
    hi[ix,h]=np.maximum(bars.high,b)
    assert ((lo[ix,h]<a*.999)|(hi[ix,h]>b*1.001)).sum()==35
    return ids,lo,hi


def main():
    m=Market()
    old=marks(m,False)[0]
    h=np.load(CACHE/'held.npy')
    b=np.load(CACHE/'months.npy')
    all_keys=np.union1d(h,b)
    new=np.setdiff1d(all_keys,old)
    np.save(CACHE/'symbols.npy',np.array(m.symbol))
    listing(m,new).to_csv(CACHE/'required_marks.csv',index=False)
    print('held',len(h),'months',len(b),'union',len(all_keys),'new',len(new),flush=True)
    if '--needs' in sys.argv:return
    with np.load(IN/'marks.npz') as data:
        np.testing.assert_array_equal(new,data['keys'])
    keys,lo,hi=marks(m)
    ix=np.searchsorted(keys,all_keys)
    np.testing.assert_array_equal(keys[ix],all_keys)
    report=dict(held=len(h),monthly=len(b),contracts=len(np.unique(all_keys%m.n)),
        keys=len(all_keys),new=len(new),hours=24*len(all_keys),missing=0,
        signed={p.name:fhash(p) for p in (IN/'extra.csv.gz',IN/'tail.csv.gz',IN/'marks.npz')},
        observed=dict(low=fingerprint(lo[ix]),high=fingerprint(hi[ix])))
    record('coverage.json',report)


if __name__=='__main__':main()
