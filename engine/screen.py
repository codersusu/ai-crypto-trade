from factors import *
def score(a,b):
    g,h=sorted([np.log(max(1.e-9,1+d['cagr'])) for d in (a,b)])
    dd=max(a['dd'],b['dd'])
    return min(a['cagr'],b['cagr'])>0 and not (a['ruin']+b['ruin']),g+h*.25-.6*dd-1.5*max(dd-.5,0.)
def fingerprint(plan,n):
    i,w=plan
    k=np.count_nonzero(i[:n]>=0,axis=1).max()
    return digest(np.column_stack([i[:n,:k],w[:n,:k]]))
def study():
    m=Exchange('union',WINDOWS['val'][1]);d=common(m)
    specs={p.key:p for p in grid()}
    out=[];u=None
    for p in specs.values():
        if u!=p.pool:
            u=p.pool;b=Universe(m,d,u);print('screen',u,flush=True)
        a=b.plan(p)
        dev,val=[m.run(a,1,WINDOWS[k]) for k in ['dev','val']]
        ok,sc=score(dev,val)
        out.append(dict(id=p.key,kind=p.kind,pool=p.pool,eligible=ok,score=sc,dev=dev['cagr'],val=val['cagr'],
                        dev_dd=dev['dd'],val_dd=val['dd'],ruin=dev['ruin']+val['ruin'],prefix=fingerprint(a,m.t)))
    df=pd.DataFrame(out).sort_values(['eligible','score','id'],ascending=[False,False,True])
    df.to_csv(OUT/'screen.csv',index=False)
    choices={'baseline':Plan(),'winner':specs[df.id.iloc[0]]}
    for k in ['flow','multi','split']:
        choices[k]=specs[df[df.kind==k].id.iloc[0]]
    choices.update(ten=Plan(limit=.10),shortGuard=Plan(limit=.10,guard='panic'))
    for k in POOLS:choices[k]=Plan(k)
    with open(OUT/'lock.json','w') as f:json.dump({k:asdict(p) for k,p in choices.items()},f,indent=2)
    print(df.groupby('kind').eligible.agg(['size','sum']),df.drop_duplicates('kind').iloc[:,:9].to_string(index=False),flush=True)
if __name__=='__main__':study()
