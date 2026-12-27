"""Round 5 fallback. Rebuild the main comparison from the v2 and v4 archives."""
from pathlib import Path
import sys, shutil, subprocess

def create(v2, v4, dst):
    # Both archives must have been extracted locally. Never overwrite an existing tree.
    assert (v2/'spot/data/bn_symbols.csv').is_file(), 'Expected the crypto2 root'
    assert (v4/'inputs/flow.csv.gz').is_file(), 'Expected the crypto4 root'
    dst.mkdir(exist_ok=False)
    (dst/'engine').mkdir()
    for f in ('core.py', 'sim.cpp'):
        shutil.copyfile(v4/'engine'/f, dst/'engine'/f)
    for group in ('data','extra','third','fourth','fresh'):
        for f in ('contracts.csv','klines.csv.gz','fundingRate.csv.gz','markPriceKlines.csv.gz'):
            target=dst/'inputs'/group/f
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(v4/'inputs'/group/f,target)
    shutil.copyfile(v4/'inputs/flow.csv.gz',dst/'inputs/flow.csv.gz')
    (dst/'inputs/spot').mkdir()
    for f in ('bn.csv.gz','bn_symbols.csv'):
        shutil.copyfile(v2/'spot/data'/f,dst/'inputs/spot'/f)
    shutil.copyfile(v4/'inputs/spot/agg.csv.gz',dst/'inputs/spot/agg.csv.gz')
    shutil.copyfile(Path(__file__),dst/'replay5.py')
    (dst/'README.md').write_text('# Round 5 reference replay\n\nPython 3.12 and g++ with C++17. Run python3 replay5.py from this directory. The offline inputs are local only. Do not trade on this reconstruction.\n')
    (dst/'requirements.txt').write_text('numpy==2.3.5\npandas==2.2.3\nscipy==1.17.0\n')
    (dst/'.gitignore').write_text('inputs/\nresults/\n*.so\n__pycache__/\n')
    git=lambda *a:subprocess.run(['git',*a],cwd=dst,check=True)
    git('init','-b','main')
    git('add','.gitignore','engine/core.py','engine/sim.cpp','README.md','requirements.txt','replay5.py')
    git('-c','user.name=AI Trade Lab','-c','user.email=research@ai-trade-lab.invalid','commit','-m','Rebuild principal round 5 comparison using archived inputs')
    git('bundle','create','replay5.bundle','--all')
    git('bundle','verify','replay5.bundle')
    print('The portable bundle holds code only. Inputs remain in',dst/'inputs')

def replay(root):
    sys.path.insert(0,str(root/'engine'))
    from core import Exchange,prep
    import numpy as np
    import pandas as pd
    m=Exchange('union')
    assert m.s==588 and len(m.fc.columns)==647
    assert str(m.idx[-1].date())=='2026-12-26'
    p=m.fc
    q=m.fq
    med=q.rolling(30).median()
    ok=(p.rolling(90).count()==90)&(med>=5e6)&(q>=1.25e6)&(m.fr.rolling(7).count()==7)
    liq=med.where(ok)
    ids=np.argsort(-liq.values,axis=1,kind='stable')[:,:36]
    def pick(x,i=ids):
        return np.take_along_axis(np.asarray(x),i,axis=1)
    feasible=(m.rules[m.s:,0]<=12)&(p.values*m.rules[m.s:,1]<=12)
    valid=np.isfinite(pick(liq))&pick(feasible)
    def wide(data,k):
        return data.pivot(index='date',columns='symbol',values=k).reindex_like(p)
    def flow(buy,volume):
        buy=buy.where((buy>=0)&(buy<=volume+1e-6))
        return (2*buy-volume).rolling(14).sum()/volume.rolling(14).sum()
    a=pd.read_csv(root/'inputs/flow.csv.gz',na_filter=False)
    a['date']=pd.to_datetime(a.time//86400000,unit='D')
    f=pick(flow(wide(a,'taker'),q))
    b=pd.read_csv(root/'inputs/spot/agg.csv.gz',na_filter=False,parse_dates=['date'])
    sf=pick(flow(wide(b,'taker'),wide(b,'quote')))
    basis=pick(p/m.sc.reindex_like(p)-1)
    def rank(x):
        d=pd.DataFrame(np.where(valid,x,np.nan))
        r=d.rank(axis=1).sub(.5).div(d.count(axis=1).clip(lower=1),axis=0)*2-1
        return r.fillna(0.).values
    mixed=rank(f)+.35*rank(sf)-.2*rank(basis)
    ok=valid&np.isfinite(f)
    vol=pick(p.pct_change(fill_method=None).rolling(21).std().clip(lower=.015))
    def smooth(w):
        return pd.DataFrame(w).rolling(7,min_periods=1).mean().values
    def perp(use_mix,limit):
        buy=np.argsort(np.where(ok,mixed if use_mix else f,-np.inf),axis=1,kind='stable')[:,-3:]
        left=ok.copy()
        np.put_along_axis(left,buy,False,axis=1)
        sell=np.argsort(np.where(left,f,np.inf),axis=1,kind='stable')[:,:3]
        w=np.zeros(p.shape)
        for i,sign,cap in [(buy,1,.22),(sell,-1,limit)]:
            v=1/np.nan_to_num(pick(vol,i),nan=1.)
            z=np.minimum(cap,.4*v/v.sum(axis=1,keepdims=True))*sign
            np.put_along_axis(w,pick(ids,i),np.where((ok.sum(axis=1)>=10)[:,None],z,0.),axis=1)
        return smooth(w)
    c=m.sc
    r=c.pct_change(fill_method=None)
    v=r.rolling(21).std().clip(lower=.009)
    med=m.sq.rolling(30).median()
    eligible=(c.rolling(90).count()==90)&(med>=2e6)&(m.sq>=5e5)
    top=med.where(eligible).rank(axis=1,ascending=False,method='first')<=40
    assert top.sum(axis=1)[m.idx>='2021-01-01'].min()>=30
    breadth=((c>c.rolling(50).mean())&top).sum(axis=1)/top.sum(axis=1).clip(lower=1)
    broad=((c.BTC>c.BTC.rolling(100).mean())&(breadth>=.5)).to_numpy()
    low=np.argsort(v.where(top).values,axis=1,kind='stable')[:,:3]
    enough=np.isfinite(pick(v.where(top),low)).all(axis=1)
    w=np.zeros(c.shape)
    np.put_along_axis(w,low,enough[:,None]/3.,axis=1)
    w=smooth(w)
    hist=np.zeros((len(w),21))
    for j in range(21):
        hist[j:,j]=(np.nan_to_num(r.values[:len(w)-j])*w[j:]).sum(axis=1)
    scale=np.minimum(1.,.25/np.maximum(np.std(hist,axis=1,ddof=1)*np.sqrt(365),.12))
    w*= (scale*broad)[:,None]
    periods={'whole':'2021-01-01','late':'2025-01-01','skip21':'2022-01-01'}
    expected={'pure':1100.80,'pure_fixed':874.84,'pure_dynamic':1166.38,
              'split':1663.36,'split_fixed':1266.16,'split_dynamic':1826.32}
    rows=[]
    for name,mix,limit,fixed in [('pure',False,.14,.5),('split',True,.10,.4),('wide',True,.14,.4)]:
        sleeve=perp(mix,limit)
        for suffix,spot in [('',np.zeros(len(w))),('_fixed',np.full(len(w),fixed)),('_dynamic',.40*broad)]:
            weights=np.column_stack([w*spot[:,None],sleeve*(1-spot[:,None])])
            assert np.isfinite(weights).all() and abs(weights).sum(axis=1).max()<=1.00001
            plan=prep(weights)
            for cap in (100,1000,10000):
                for period,start in periods.items():
                    z=m.run(plan,1,(start,'2026-12-26'),cap=cap)
                    rows.append(dict(name=name+suffix,period=period,cap=cap,**z))
    df=pd.DataFrame(rows)
    dest=root/'results'
    dest.mkdir(exist_ok=True)
    df.to_csv(dest/'replay5.csv',index=False)
    check=df[(df.cap==100)&(df.period=='whole')].set_index('name').final
    diff=check.reindex(list(expected))-pd.Series(expected)
    print(pd.DataFrame({'replayed':check,'reference':pd.Series(expected),'difference':diff}))
    if not (diff.abs()<.02).all():
        raise ValueError('Mismatch. Verify input paths, engine version and rounding before using the results.')

if __name__=='__main__':
    if len(sys.argv)==4:
        create(*[Path(t).resolve() for t in sys.argv[1:]])
    elif len(sys.argv)==1:
        replay(Path(__file__).resolve().parent)
    else:
        raise SystemExit('python3 replay5.py crypto2 crypto4 new_folder')
