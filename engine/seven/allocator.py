"""Interpretable pre-specified opportunity scores and weekly budgets. No return fitting."""
from strategies import *
KEYS=SLEEVES+('cash',)
DYNAMIC=('focus','spread','switch','positioning','timing_only','cash_only')
def oi_features(idx):
    """Only high-coverage files with a usable last hour and both assets. Units are coin, not USD."""
    d=csv(DATA/'open_interest.csv',parse_dates=['date'])
    d=d[d.date<=idx[-1]].copy()
    t=pd.to_datetime(d['last'])
    ok=(d.valid>=240)&(t.dt.hour==23)&(t.dt.normalize()==d.date)&(d.oi>0)
    tab=d[ok].pivot(index='date',columns='symbol',values='oi').reindex(index=idx,columns=['BTC','ETH'])
    r=tab.pct_change(3,fill_method=None).mean(axis=1,skipna=False)
    trailing=r.shift().rolling(180,min_periods=90)
    return pd.DataFrame(dict(delta3=r,oi_low=r<trailing.quantile(.10),oi_high=r>trailing.quantile(.90),
                    oi_window=trailing.count()),index=idx)
def rate(a):
    """All eight scores are bounded. The manager sees market aggregates, never asset identifiers."""
    def avg(*s):return sum(s)/len(s)
    up=a.btc100.astype(float)
    rise=(a.btc30>0).astype(float)
    broad=a.breadth
    direction=a.trend_fraction.abs()
    disperse=a.r_dispersion
    stable=1-a.r_abs_vol
    x=pd.DataFrame(index=a.index)
    x['core']=avg(a.r_flow_gap,disperse,a.r_volume_ratio)
    x['trend']=avg(a.r_efficiency,direction,2*(broad-.5).abs())
    x['momentum']=avg(a.r_persistence,disperse,a.r_efficiency)
    x['reversal']=avg(1-a.r_persistence,disperse,1-a.r_efficiency)
    x['funding']=avg(a.r_fee_gap,a.r_fee_persist,1-direction)
    x['lowvol']=avg(up,broad,stable)
    x['bitcoin']=avg(up,rise,1-broad)
    x['bear']=avg(1-up,1-broad,(-a.trend_fraction).clip(0,1))
    assert tuple(x.columns)==SLEEVES
    return x.fillna(.5).clip(0,1)
def combine(r,weights,base='core'):
    """Net before order size tests. Each derivative sleeve has <=6% per short per unit of budget."""
    if isinstance(weights,pd.DataFrame):
        assert weights.index.equals(r.idx)
        weights=weights[list(SLEEVES)].values
    weights=np.broadcast_to(np.array(weights,dtype='d')[:,:len(SLEEVES)] if np.ndim(weights)==2
                  else np.asarray(weights)[:len(SLEEVES)],(r.m.t,len(SLEEVES)))
    assert np.isfinite(weights).all() and weights.min()>=-1.e-10 and weights.sum(axis=1).max()<=1.0000001
    ids=[];wt=[]
    for j,(i,w) in enumerate(r.legs(base)):
        if not weights[:,j].any():continue
        ids.append(i);wt.append(w*weights[:,[j]])
    if not ids:return r.plans['cash']
    i,w=net((np.column_stack(ids),np.column_stack(wt)),1,r.m.n)
    spot=np.where(i<r.m.s,w,0).sum(axis=1)
    assert ((-w).max(axis=1)<=.06*(1-spot)+1e-8).all()
    return entry_cap(r.m,(i,w))
def mix(frac,other=None):
    v=np.zeros(len(KEYS))
    v[0]=1.-frac;v[KEYS.index(other or 'cash')]=frac
    return v
def dev_mean(w):
    # Average the signals actually used for development fills. End two days before 31 December.
    return w.shift(2).loc[slice(*SPANS['dev']),list(KEYS)].mean(axis=0).values
def fixed_table():
    x=csv(OUT7/'budgets.csv')
    return {row['rule']:np.array([row[k] for k in KEYS]) for row in x.to_dict('records')}
class Allocator:
    def __init__(self,r,use_oi=False):
        self.r=r;self.idx=r.idx
        self.raw=rate(r.indicators)
        self.scores=self.raw.rolling(7,min_periods=1).mean()
        self.avail=pd.DataFrame({k:np.abs(r.plans[k][1]).sum(axis=1)>1.e-8 for k in SLEEVES},index=r.idx)
        a=r.indicators
        # Reserve cash if the whole opportunity set is weak, or on joint volatility and liquidity stress.
        self.danger=(a.alert&(a.r_volume_ratio<.25))|(a.btc3<-.10)
        self.oi=oi_features(r.idx) if use_oi else None
    def allocate(self,rule='focus',weekday=0):
        assert rule in DYNAMIC
        x=self.scores
        b=x.core.to_numpy()
        v=x[list(OTHER)].where(self.avail[list(OTHER)],0.).to_numpy()
        top=v.max(axis=1)
        win=v.argmax(axis=1)
        act=(top>=.60)&(top>=b+.05)
        low=np.maximum(b,top)<.50
        if self.r.stable_ties:
            # Avoid 0.5999999999999999 and 0.6 leading to different decisions.
            win=v.round(12).argmax(axis=1)
            act=(top.round(12)>=.60)&((top-b).round(12)>=.05)
            low=np.maximum(b,top).round(12)<.50
        reserve=np.where(self.danger,.30,np.where(low,.15,0.))
        if rule=='positioning':
            assert self.oi is not None
            a=self.r.indicators
            block=(self.oi.oi_low&(a.btc3<0))|(self.oi.oi_high&(a.r_fee_gap>.75))
            reserve=np.where(block,.30,reserve)
        if rule=='timing_only':reserve[:]=0.
        w=np.zeros((len(x),len(KEYS)))
        if rule=='spread':
            z=np.maximum(v-.50,0.)
            w[:,1:-1]=.40*z/np.maximum(z.sum(axis=1,keepdims=True),1.e-9)
        elif rule!='cash_only':
            w[np.arange(len(x)),win+1]=act*(1. if rule=='switch' else .40)
        w[:,0]=np.maximum(0.,1-w.sum(axis=1))
        w*=1.-reserve[:,None];w[:,-1]=reserve
        # Read information at the chosen weekly close. Keep its budget for the following six signals.
        d=np.arange(len(x));w=w[np.maximum(0,d-(self.idx.dayofweek.to_numpy()-weekday)%7)]
        assert np.allclose(w.sum(axis=1),1) and w.min()>=0.
        return pd.DataFrame(w,index=self.idx,columns=KEYS)
    def plans(self,fixed=None,styles=DYNAMIC):
        r=self.r;f=fixed_table() if fixed is None else fixed
        p={'equal':combine(r,[1./8]*8),'fixed60':combine(r,mix(.4,'lowvol'))}
        for k in styles:
            p[k]=combine(r,self.allocate(k))
            p['fixed_'+k]=combine(r,f[k])
        p['fixed']=p['fixed_focus']
        del p['fixed_focus']
        p['focus_flow']=combine(r,self.allocate(),base='flow')
        p['fixed_flow']=combine(r,f['focus'],base='flow')
        return p
