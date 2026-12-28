"""Tradable daily panels for round 7. A book contains one venue's specification and portfolio."""
from pathlib import Path
import sys
ROOT7=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT7/'engine'))
from core import Exchange,net,prep,measure,digest,np,pd,engine
from factors import Plan,Universe,flow,rank,col,WINDOWS
import contextlib,subprocess,tempfile,ctypes as ct,hashlib
CACHE=ROOT7/'cache/round7'
OUT7=ROOT7/'results/round7'
DATA=ROOT7/'research/data7/inputs'
CUTOFF='2026-12-26'
OUT7.mkdir(parents=True,exist_ok=True)
DAY=86400000
HOUR=3600000
CAPS=(100,1000,10000)
SPANS={**WINDOWS,'post':('2024-01-01',CUTOFF),'pair1':('2021-01-01','2022-12-31'),'pair2':('2023-01-01','2024-12-31')}
def csv(path,**kwargs):return pd.read_csv(path,keep_default_na=False,na_values=[''],**kwargs)
def export(name,d,folder=OUT7):
    frame=d if isinstance(d,pd.DataFrame) else pd.DataFrame(d)
    if name.endswith('.gz'):frame.to_csv(folder/name,index=False,compression={'method':'gzip','mtime':0,'compresslevel':4})
    else:frame.to_csv(folder/name,index=False)
def pin(plan,n):
    i,w=plan
    k=max(1,(i[:n]>=0).sum(axis=1).max())
    return digest(np.column_stack([i[:n,:k],w[:n,:k]]))
def segments(df,idx,cols,fields):
    # All market computations are made only after physical truncation.
    return [df.pivot(index='date',columns='symbol',values=k).reindex(index=idx,columns=cols) for k in fields]
def legacy_specs():
    cash=csv(ROOT7/'inputs/spot/bn_symbols.csv').query("pool=='include'").set_index('symbol')
    perp=csv(ROOT7/'inputs/data/contracts.csv').set_index('symbol')
    return cash,perp
def core_venue(through,expanded):
    data=[]
    for side in ['spot','perp','fund']:
        d=csv(CACHE/(side+'.csv'))
        d['date']=pd.to_datetime(d.time//DAY,unit='D')
        d=d[d.date<=through].copy()
        if not expanded:d=d[d.restored==0].copy()
        else:
            # Unknown historical terms never overwrite a later listing of the same symbol.
            old=d.restored==1
            d.loc[old,'symbol']=d.loc[old,'symbol']+'@'
        data.append(d)
    a,b=legacy_specs()
    if expanded:
        for i,spec in enumerate([a,b]):
            for x in sorted(data[i].symbol.unique()):
                if x.endswith('@'):
                    spec.loc[x,['minimum','step','max_market_qty']]=[5.,.001,1.e8]
    return a,b,*data
def bybit_venue(through):
    root=ROOT7/'research/venue6/inputs/frozen'
    a=csv(root/'spot_rules.csv').set_index('symbol')
    b=csv(root/'perp_rules.csv').set_index('symbol')
    ss=csv(root/'spot.csv.gz',parse_dates=['date']);ss=ss[ss.date<=through].copy()
    ss['taker']=np.nan
    p,v,f=[csv(root/(k+'.csv.gz')) for k in ('price','mark','fund')]
    def clip(x):
        x['date']=pd.to_datetime(x.time//DAY,unit='D')
        return x[x.date<=through].copy()
    p=clip(p);v=clip(v);f=clip(f)
    perps=p[p.quote>0].copy()
    perps=perps.merge(v[['symbol','time','o','h','l','c']].rename(columns=dict(o='opening',h='hi',l='lo',c='closing')),on=['symbol','time'],how='left',validate='one_to_one')
    perps['taker']=np.nan
    for q,r in [('opening','o'),('hi','h'),('lo','l'),('closing','c')]:perps[q]=perps[q].fillna(perps[r])
    f=f.merge(perps[['symbol','date','o']],on=['symbol','date'],how='inner',validate='many_to_one')
    f['estimate']=np.where(f.mark.fillna(0)>0,0,2);f['mark']=f.mark.where(f.mark>0,f.o)
    return a,b,ss[ss.quote>0].copy(),perps,f
class Book(Exchange):
    def __init__(self,through=CUTOFF,expanded=False,venue='binance'):
        self.src=venue
        self.expanded=expanded
        assert venue in ('binance','bybit') and not (expanded and venue=='bybit')
        s,p,d,a,f=core_venue(through,expanded) if venue=='binance' else bybit_venue(through)
        self.idx=idx=pd.date_range('2019-01-01',through)
        self.t=len(idx)
        s=s.sort_index();p=p.sort_index()
        self.s,self.n=len(s),len(s)+len(p)
        self.symbol=list('s.'+s.index)+list('p.'+p.index)
        def spec(z,kind):
            u=z[['minimum','step','max_market_qty']].copy()
            u['kind']=kind
            u['max_market_qty']=u.max_market_qty.where(u.max_market_qty>0,1e18)
            assert np.isfinite(u.values).all() and (u.step>0).all() and (u.minimum>=0).all()
            return u
        self.rules=np.ascontiguousarray(pd.concat([spec(s,0),spec(p,1)]).values,dtype='d')
        self.so,self.sc,self.sq,self.st,sl,sh=segments(d,idx,s.index,['o','c','quote','taker','l','h'])
        self.fo,self.fc,self.fq,self.taker,self.l,self.h,self.mark,self.open_mark,ml,mh=segments(a,idx,p.index,['o','c','quote','taker','l','h','closing','opening','lo','hi'])
        self.flow=self.st/self.sq
        assert set(d.symbol)<=set(s.index) and set(a.symbol)<=set(p.index)
        self.buf=np.zeros((9,self.t,self.n))
        def liquidity(q):return q.rolling(30,min_periods=15).median().clip(upper=q,axis=None).shift()
        for k,(ss,ff) in enumerate([(self.so,self.fo),(self.sc,self.mark),(liquidity(self.sq),liquidity(self.fq)),(sl,ml),(sh,mh)]):
            self.buf[k,:,:self.s]=ss.fillna(0.).to_numpy()
            self.buf[k,:,self.s:]=ff.fillna(0.).to_numpy()
        assert self.buf[1][self.buf[0]>0].min()>0
        # Store settlement events, not daily net amounts, to support asymmetric haircuts.
        ts=f.time.to_numpy()
        self.dates=((ts//DAY)-(idx[0].value//10**6//DAY)).astype('i')
        self.hours=(ts//HOUR%24).astype('b')
        self.contracts=p.index.get_indexer(f.symbol).astype('i')
        assert (self.contracts>=0).all() and self.dates.min()>=0 and self.dates.max()<len(idx)
        self.est=f.estimate.to_numpy(dtype='b')
        self.settle=f.mark.to_numpy(dtype='d')
        self.fee=f.rate.to_numpy(dtype='d')
        self.legs=self.dates.astype('i8')*len(p)+self.contracts
        self.opening=self.fo.values[self.dates,self.contracts]
        assert np.isfinite(self.opening).all()
        def daily(data):return pd.DataFrame(self.sum_event(data),index=self.idx,columns=p.index)
        self.fr=daily(self.fee).where(daily(np.ones(len(ts)))>0)
        self.fallback=daily(self.est>0)
        self.ft=daily(self.fee*self.settle)
        self.names='nav spot perp_long perp_short fee funding fills skips limited damage adverse liquidated turnover decision state retries target'.split()
        self.set_funding()
        assert np.isfinite(self.buf).all()
        self.phase='base'
    def sum_event(self,v):
        return np.bincount(self.legs,weights=v,minlength=self.t*(self.n-self.s)).reshape(self.t,-1)
    def amounts(self,case='base'):
        # Positive rate = long pays, short receives. Return two price-per-unit vectors.
        value=self.fee*self.settle
        credit=value
        if case=='old':value=credit=self.fee*np.where(self.est>0,self.opening,self.settle)
        elif case=='none':value=credit=np.zeros_like(value)
        elif case=='debit':credit=np.zeros_like(value)
        elif case=='half':credit=value*.5
        elif case=='direct':credit=value*(self.est==0)
        elif case=='cap':
            # 10 bp per eight hours using the *elapsed* settlement interval, capped at eight.
            t=self.dates*24+self.hours
            prev=pd.Series(t).groupby(self.contracts).diff().fillna(1).to_numpy().clip(1,8)
            credit=np.clip(self.fee,-.001*prev/8,.001*prev/8)*self.settle
        elif case=='minus4':
            ids=self.fc.columns.str.rstrip('@').isin(['BTW','EVAA','LAB','SIREN'])
            credit=value*(~ids[self.contracts])
        elif case=='stress':credit=value*.50;value=value*1.50
        else:assert case=='base'
        return np.where(self.fee<0,credit,value),np.where(self.fee>0,credit,value)
    def set_funding(self,case='base'):
        lo,sh=self.amounts(case)
        self.phase=case
        for k,v in [(5,lo),(7,sh)]:
            for j,test in enumerate([self.hours==0,self.hours!=0]):
                self.buf[k+j,:,self.s:]=self.sum_event(v*test)
    @contextlib.contextmanager
    def changes(self,fund='base',minimum=None,leq=None,spotcap=False):
        prior=self.phase;spec=self.rules.copy()
        try:
            if fund!=prior:self.set_funding(fund)
            if minimum is not None:self.rules[self.s:,0]=minimum
            if leq is not None:
                for i,s in enumerate(self.symbol):
                    if s.endswith('@'):self.rules[i,0]=leq
            if spotcap:
                ref=csv(DATA/'rules.csv').query("side=='spot'").set_index('symbol').max_market_qty
                self.rules[:self.s,2]=ref.reindex(self.sc.columns).fillna(1e8).to_numpy()
            yield
        finally:
            self.rules[:]=spec
            if fund!=prior:self.set_funding(prior)
