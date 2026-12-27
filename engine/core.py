from pathlib import Path
import os,subprocess,tempfile,ctypes as ct,hashlib,sys,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
IN=ROOT.parent/'inputs'
OUT=ROOT.parent/'results';OUT.mkdir(exist_ok=True)
DATES=[('2021-01-01','2023-12-31'),('2024-01-01','2024-12-31'),('2025-01-01','2026-12-26')]
def digest(v):
    return hashlib.sha256(np.round(np.nan_to_num(v),9).tobytes()).hexdigest()
def lib():
    with tempfile.TemporaryDirectory() as t:
        path=t+'/sim.so'
        subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O3',str(ROOT/'sim.cpp'),'-o',path],check=True)
        handle=ct.CDLL(path)
        s=handle.sim
    P,I,D=ct.c_void_p,ct.c_int,ct.c_double
    s.argtypes=[P,P,I,I,P,P]+[I]*6+[D]*5+[P]*4+[I,I,P,D]
    s.restype=I
    smooth=handle.smooth
    smooth.argtypes=[I]*4+[P]*4
    smooth.restype=I
    return s,smooth
engine,roll=lib()
def net(plan,span,N):
    i,w=plan
    i=np.ascontiguousarray(i,dtype='i')
    w=np.ascontiguousarray(w,dtype='d')
    T,K=i.shape
    assert span>=1 and w.shape==i.shape and i.min()>=-1 and i.max()<N and np.isfinite(w).all()
    ids=np.full((T,K*span),-1,dtype='i');wt=np.zeros(ids.shape)
    k=roll(T,N,K,span,i.ctypes.data,w.ctypes.data,ids.ctypes.data,wt.ctypes.data)
    return np.ascontiguousarray(ids[:,:k]),np.ascontiguousarray(wt[:,:k])

def prep(w):
    ids=np.argsort(-abs(w),axis=1,kind='stable')[:,:max(1,np.count_nonzero(w,axis=1).max())].copy()
    x=np.take_along_axis(w,ids,axis=1);ids[x==0]=-1
    assert np.isfinite(x).all() and abs(x).sum(axis=1).max()<=1.00001
    return np.ascontiguousarray(ids,dtype='i'),np.ascontiguousarray(x,dtype='d')
def measure(nav,cap):
    x=nav[:,0];allx=np.r_[cap,x]
    r=x/np.maximum(allx[:-1],1e-8)-1;r[allx[:-1]<=0]=0
    peak=np.maximum.accumulate(allx)
    return dict(final=x[-1],cagr=(x[-1]/cap)**(365/len(x))-1,dd=(1-allx/peak).max(),stress=min(1.,(1-nav[:,10]/peak[:-1]).max()),sharpe=r.mean()*np.sqrt(365)/max(1e-9,r.std()),cost=nav[:,4].sum(),fund=nav[:,5].sum(),trades=int(nav[:,6].sum()),skip=int(nav[:,7].sum()),cap_hits=int(nav[:,8].sum()),lost=nav[:,9].sum(),ruin=int(nav[:,11].sum()),turn=(nav[:,12]/np.maximum(allx[:-1],1e-7)).sum(),gross=np.mean(nav[:,1:4].sum(axis=1)/np.maximum(x,1e-7)),retries=int(nav[:,15].sum()),worst=r.min())
class Exchange:
    def __init__(self,src='base',through=DATES[-1][1]):
        self.src=src;self.idx=idx=pd.date_range('2019-01-01',through);t=len(idx)
        self.t=t
        spot=pd.read_csv(IN/'spot/bn_symbols.csv',index_col=0,na_filter=False);spot=spot[spot.pool=='include'].sort_index()
        sources=[src] if src in ['third','fourth','fresh','transfer'] else (['data','extra','third','fourth','fresh'] if src=='union' else ['data','extra'])
        def perp(name):
            parts=[]
            for i,s in enumerate(sources):
                f=pd.read_csv(IN/s/(name+'.csv.gz'),keep_default_na=False,na_values=[''])
                if i:f=f[~f.symbol.isin(['BTC','ETH'])]
                f['date']=pd.to_datetime(f.time//86400000,unit='D')
                f=f[f.date<=through]
                parts.append(f)
            u=pd.concat(parts)
            assert not u.duplicated(['symbol','time']).any()
            return u
        rules=pd.concat([pd.read_csv(IN/s/'contracts.csv',na_filter=False,index_col=0).query('sample') for s in sources])
        rules=rules[~rules.index.duplicated()].sort_index()
        assert len(spot)==588,'Full spot universe required for rotation and basis'
        self.s,self.n=len(spot),len(spot)+len(rules);self.symbol=list('s.'+spot.index)+list('p.'+rules.index)
        def spec(s,kind):
            a=s[['minimum','step','max_market_qty']].copy()
            a['step']=a.step.where(a.step>0,1e-9);a['max_market_qty']=a.max_market_qty.where(a.max_market_qty>0,1e18)
            a['kind']=kind
            return a.fillna(5).values
        def valid(b):return b[(b.quote>0)&(b.l>0)&(b.h>=b[['o','l','c']].max(axis=1))&(b.l<=b[['o','c']].min(axis=1))].copy()
        def S(b,k):return b.pivot(index='date',columns='symbol',values=k).reindex(index=idx,columns=spot.index)
        def F(b,k):return b.pivot(index='date',columns='symbol',values=k).reindex(index=idx,columns=rules.index)
        def load(tag):
            d=pd.read_csv(IN/f'spot/{tag}.csv.gz',na_filter=False,parse_dates=['date'])
            return valid(d[d.date<=through])
        d=load('bn')
        assert d.symbol.nunique() > (550 if through >= '2026-12-26' else 200)
        self.so,self.sc,self.sq=[S(d,k) for k in ['o','c','quote']]
        self.flow=S(d,'taker')/self.sq
        if src=='by':
            spot=pd.read_csv(IN/'spot/by_symbols.csv',na_filter=False,index_col=0).reindex(spot.index)
            d=load('by')
        self.rules=np.ascontiguousarray(np.vstack([spec(spot,0),spec(rules,1)]),dtype='d')
        a=valid(perp('klines'));b=perp('markPriceKlines');c=perp('fundingRate')
        self.fo,self.fc,self.fq=[F(a,k) for k in ('o','c','quote')]
        self.h,self.l=F(a,'h'),F(a,'l')
        self.mark=F(b,'c')
        c=c.merge(a[['date','symbol','o']],on=['date','symbol'],how='left')
        missing=c.mark.isna()|(c.mark<=0)
        flow=c.rate*c.mark.where(~missing,c.o);zero=(c.time%86400000<3600000)
        c['early']=flow.where(zero,0);c['late']=flow.where(~zero,0);c['fallback']=missing.astype(int)
        sums=c.groupby(['date','symbol'],as_index=False)[['rate','early','late','fallback']].sum()
        self.ft=F(sums,'early')+F(sums,'late');self.fr=F(sums,'rate');self.fallback=F(sums,'fallback')
        self.stats=dict(spot_days=len(d),contracts=len(rules),price_days=len(a),settlements=len(c),missing=int(missing.sum()))
        self.buf=np.zeros((7,t,self.n))
        for k,key in enumerate(['o','c','quote','l','h']):
            ss=S(d,key);ff=F(a,key)
            if k in (1,3,4):ff=F(b,key).fillna(ff).where(self.fo>0)
            if k==2:
                ss=ss.rolling(30,min_periods=15).median().clip(upper=ss,axis=None).shift()
                ff=ff.rolling(30,min_periods=15).median().clip(upper=ff,axis=None).shift()
            self.buf[k,:,:self.s]=ss.fillna(0);self.buf[k,:,self.s:]=ff.fillna(0)
        for k,key in [(5,'early'),(6,'late')]:self.buf[k,:,self.s:]=F(sums,key).fillna(0)
        assert np.isfinite(self.buf).all() and np.isfinite(self.rules).all()
        self.names='nav spot perp_long perp_short fee funding fills skips limited damage adverse liquidated turnover decision state retries target'.split()
        print(self.src,through,self.stats,flush=True)
    def run(self,plan,period,window,phase=0,lag=2,cap=100.,mult=1.,part=.0002,minorder=5.,brake=0.,state=None,detail=False,train=False,raw=False,tape=None,participation=.001):
        a,b=[self.idx.get_loc(v) if not isinstance(v,(int,np.integer)) else int(v) for v in window]
        ids,w=plan
        v=np.zeros((b-a+1,17),float);o=np.zeros((60000 if detail else 0,10),float)
        assert a>=lag and b<self.t and len(ids)==self.t and ids.dtype==np.int32 and ids.flags.c_contiguous and w.flags.c_contiguous
        if state is not None:assert state.dtype==np.int32 and state.flags.c_contiguous and len(state)==self.t
        n=engine(self.buf.ctypes.data,self.rules.ctypes.data,self.t,self.n,ids.ctypes.data,w.ctypes.data,ids.shape[1],a,b,a+phase+lag-2,period,lag,cap,mult,part,minorder,brake,None,state.ctypes.data if state is not None else None,v.ctypes.data,o.ctypes.data,len(o),train,None if tape is None else tape.ctypes.data,participation)
        assert n>=0
        if train:return v[-1,0]/cap-1
        if raw:return v[:,0]
        if not detail:return measure(v,cap)
        assert n<=len(o)
        df=pd.DataFrame(o[:n],columns='time id units price cost position kind cash signal budget'.split())
        for col in ['time','signal']:df[col]=self.idx[df[col].astype(int)]
        df['symbol']=np.array(self.symbol)[df.id.astype(int)]
        df.loc[df.kind!=1,'signal']=pd.NaT
        return measure(v,cap),pd.DataFrame(v,index=self.idx[a:b+1],columns=self.names).rename_axis('date'),df.drop(columns=['id'])
