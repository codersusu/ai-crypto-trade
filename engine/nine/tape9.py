"""Only fill previously unavailable hours. The signal builder never reads the tape."""
from lab9 import *
from extra8 import assign
from margin8 import frozen


def extra_hours():
    h=csv(IN/'new_hours.csv.gz')
    h=h[h.complete & (h.time%DAY < 3*HOUR)].copy()
    h['hour']=(h.time%DAY//HOUR).astype(int)
    h.time=h.time//DAY*DAY
    assert (h.volume>=0.).all()
    h['px']=np.divide(h.quote,h.volume,out=np.zeros(len(h)),where=h.volume>0.)
    def wide(key):
        return h.pivot(index=['symbol','time'],columns='hour',values=key).reindex(columns=[0,1,2])
    vol,px=wide('volume'),wide('px')
    u=vol.fillna(0.).rename(columns=lambda k:'v'+str(k))
    u['slots']=vol.notna().to_numpy() @ np.array([1,2,4])
    for i in [1,2]:
        u['px'+str(i)]=px[i].fillna(0.)
    for v in csv(IN.parent/'trade_review.csv').itertuples():
        if v.confirmed:
            for field in ['v0','v1','v2','px1','px2']:
                u.loc[(v.symbol,v.time),field]=getattr(v,field)
    return u.reset_index()


def hours(m):
    tape=wide_sessions(m)
    add=extra_hours()
    day=m.idx.get_indexer(pd.to_datetime(add.time,unit='ms'))
    j=pd.Index(m.symbol).get_indexer('p.'+add.symbol)
    # New names are not in the base execution pack.
    assert (j>=m.s+m.extra_start).all()
    tape[:4,day,j]=np.array([-1.,0.,-1.,0.])[:,None]
    assign(tape,m,add,'')
    for s in ('additional','pairs'):
        f=IN/(s+'.csv.gz')
        if f.exists():
            u=csv(f)
            assert not u.duplicated(['symbol','time']).any()
            for suffix in ('','@'):
                assign(tape,m,u,suffix)
    assert np.isfinite(tape).all() and (tape[[1,3]]>=0.).all()
    return tape


def listing(m,keys):
    return pd.DataFrame(dict(code=keys,symbol=np.asarray(m.symbol)[keys%m.n],date=m.idx[keys//m.n]))


def needs(m,r,pools,tape):
    ok=np.zeros(m.fc.shape,bool)
    for k in pools:
        ok|=dense_select(m.n-m.s,pools[k])
    liquid=pd.DataFrame(ok).shift(2).rolling(33,min_periods=1).max().fillna(0).to_numpy()>0.
    missing=((tape[0]<0.)|(tape[2]<0.))&(m.buf[0]>0.)&(m.buf[2]>0.)
    missing[:m.idx.get_loc(SPANS['whole'][0])]=False
    missing[:,:m.s]=False
    missing[:,m.s:]&=liquid
    f=listing(m,np.flatnonzero(missing))
    f.to_csv(CACHE/'potential_gaps.csv',index=False)
    print('potential',len(f),'contracts',f.symbol.nunique(),'contract-months',
          len(f.assign(month=f.date.dt.strftime('%Y-%m')).drop_duplicates(['month','symbol'])))
    print(f.head(),f.tail(),sep='\n')


def bounds(m,more=True):
    ref=Book()
    idx,lo,hi=frozen(ref)
    ids=pd.Index(m.symbol).get_indexer(ref.symbol)
    assert (ids>=0).all()
    new=idx//ref.n*m.n+ids[idx%ref.n]
    keep=(new%m.n>=m.s)&(m.buf[0,new//m.n,new%m.n]>0.)
    arrays=[(new[keep],lo[keep],hi[keep])]
    b=csv(IN/'new_bounds.csv.gz')
    b=b[b.complete].copy()
    j=m.fc.columns.get_indexer(b.symbol)+m.s
    t=m.idx.get_indexer(pd.to_datetime(b.time//DAY,unit='D'))
    assert (j>=m.s+m.extra_start).all() and (t>=0).all()
    b['k']=t*m.n+j
    b['hour']=b.time//HOUR%24
    b=b[b.groupby('k').hour.transform('size')==24]
    def pivot(field):
        return b.pivot(index='k',columns='hour',values=field).sort_index()
    arrays.append((pivot('l').index.to_numpy(),pivot('l').to_numpy(),pivot('h').to_numpy()))
    if more and (IN/'marks.npz').exists():
        with np.load(IN/'marks.npz') as f:
            assert f['symbols'].tolist()==m.symbol
            arrays.append((f['keys'],f['lo'],f['hi']))
    keys,lo,hi=[np.concatenate(v) for v in zip(*arrays)]
    order=np.argsort(keys)
    assert np.all(np.diff(keys[order])>0) and np.all(lo>0.) and np.all(hi>=lo)
    return keys[order],lo[order],hi[order]


if __name__=='__main__':
    m=Market()
    r=Research(m)
    pools=r.choose()
    d=hours(m)
    needs(m,r,pools,d)
    print('hourly marks',len(bounds(m)[0]))
