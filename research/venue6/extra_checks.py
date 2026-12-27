"""Integrity checks for the same instruments, no strategy rewrites."""
from copy import copy
from replay import *
def narrow(m,end):
    v=copy(m)
    v.idx=m.idx[:m.idx.get_loc(end)+1];v.t=len(v.idx)
    for k,item in vars(m).items():
        if isinstance(item,pd.DataFrame) and item.index.equals(m.idx):
            setattr(v,k,item.loc[:end].copy())
    return v
def check_prefix(b,x,modules):
    short,stats=select(narrow(b,CUT),narrow(x,CUT))
    answers=[]
    for venue,(m,plans) in short.items():
        for k,(i,w) in plans.items():
            src=modules[venue][1][k]
            j,v=src[0][:m.t],src[1][:m.t]
            a=np.zeros((m.t,m.n+1));z=a.copy()
            np.add.at(a,(np.arange(m.t)[:,None],i),w)
            np.add.at(z,(np.arange(m.t)[:,None],j),v)
            np.testing.assert_allclose(a,z,rtol=0.,atol=1.e-10)
            answers.append(dict(venue=venue,rule=k,n_days=m.t,max_error=np.abs(a-z).max()))
    return answers
def cross_stats(b,x):
    pb,bsize=perp_gate(b);px,xsize=perp_gate(x)
    sb,sx=spot_gate(b),spot_gate(x)
    match=(x.fc/align(b.fc,x.fc)-1).abs()<=.10
    fix=(x.fallback.fillna(0)>0)
    out=[]
    for label,mask in [('240',x.original),('492',np.ones(len(x.original),dtype=bool))]:
        for tag,price,valid,ratio in [('futures',x.fc,px.notna()&xsize,match),('spot',x.sc,sx.notna(),(x.sc/align(b.sc,x.sc)-1).abs()<=.10)]:
            active=valid.copy()
            if tag=='futures':active=active&mask[None,:]
            act=active.loc[PERIOD[0]:PERIOD[1]]
            source=b.fc if tag=='futures' else b.sc
            avail=align(source,price).notna().loc[act.index]
            ready=ratio.loc[act.index]
            no=act & ~avail
            err=act & avail & ~ready
            out.append(dict(sample=label,market=tag,listed=mask.sum() if tag=='futures' else x.sc.shape[1],
                        eligible_days=act.values.sum(),symbols=act.any().sum(),unmatched_days=no.values.sum(),divergence_days=err.values.sum(),
                        mapped_days=(act&ready).values.sum(),mapped_symbols=(act&ready).any().sum(),funding_proxy_missing_days=(act&fix.loc[act.index]).values.sum() if tag=='futures' else 0))
    return out
def main():
    b=Exchange('union');x=Bybit(b.idx)
    modules,_=select(b,x)
    checks=check_prefix(b,x,modules)
    pd.DataFrame(checks).to_csv(HERE/'prefix.csv',index=False)
    print('Prefix matches:',len(checks))
    out=pd.DataFrame(cross_stats(b,x))
    out.to_csv(HERE/'matching.csv',index=False)
    print(out.to_string(index=False))
    result=pd.read_csv(HERE/'results.csv')
    actual=result.query("venue=='reference' and case=='normal' and rule in ['flow_ref','mix_ref','mix10_ref','flow_ls','mix_ls','mix10_ls']").copy()
    old=pd.read_csv(ROOT/'results'/'scenarios.csv').query("case=='normal' and period=='late'").copy()
    actual['name']=actual.rule.map(dict(flow_ref='baseline_dynamic',mix10_ref='winner_dynamic',flow_ls='baseline',mix_ls='spotMix_long',mix10_ls='winner'))
    j=actual[actual.name.notna()].merge(old,on=['name','cap'],validate='one_to_one')
    assert len(j)==15
    for k in ['final','cagr','dd','stress','fund','trades','gross']:np.testing.assert_allclose(j[k+'_x'],j[k+'_y'],atol=1.e-6,rtol=1.e-9)
    print('All 15 Binance controls match the prior round.')
if __name__=='__main__':main()
