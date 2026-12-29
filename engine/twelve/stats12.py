"""Paired calendar blocks, restart summaries, binding constraints and prespecified decisions.
No market data required. All decisions use only accounts created in the original programme.
"""
from run12 import (CASES, FOCUS, EVERY, LEVELS, RISKS, PANEL, TESTS, DEST,
                   STAGES, CAP, SEED12, BOOKS, read, put, pd, np)

MARGIN=RISKS[:5]
DATA=RISKS[5:]


def pairs():
    def match(rule,ref,books=BOOKS):
        return [(b+'_'+rule,b+'_'+ref) for b in books]
    def side(b1,b2):
        return [(b1+'_'+r,b2+'_'+r) for r in list(LEVELS)+['strong','guard','guard2']]
    return {
        'primary':sum((match(r,'base') for r in FOCUS),[]),
        'margin':sum((match('x'+r,'u'+r) for r in ['150','200','300']),[]),
        'switch':sum((match(r,u) for r,u in [('strong','x150'),('strong','weak'),('calm','x150'),
                                                     ('guard','guard2'),('guard','x150'),('guard','strong')]),[]),
        'small':side('F','L')+side('CF','CL'),
        'mix':sum((side(b,'C') for b in ['CF','CL','E']),[]),
        'oneside':sum((match(r,'base',[b for b in BOOKS if b!='L'])
                      for r in ['long150','short150']),[]),
        'dial':match('dial','base')
    }


def comparisons(nav):
    # All pairs within each column family use identical draws. An incomplete path
    # never enters CAGR estimation or a band. The 24 primary pairs must all exist.
    rows=[]
    for p in PANEL:
        d=nav[nav.period==p].pivot(index='day',columns='name',values='nav').sort_index()
        assert len(d)==(2186 if p=='whole' else 725) and (np.diff(d.index)==1).all()
        d=d.dropna(axis=1)
        assert (d>0).all().all()
        x=np.log((d/d.shift().fillna(CAP)).to_numpy())
        n=len(x)
        prefix=np.vstack([np.zeros((1,x.shape[1])),np.tile(x,(2,1)).cumsum(0)])
        r=np.expm1(x.sum(0)*(365./n))
        for block in (30,90):
            rng=np.random.default_rng(SEED12+block)
            total=np.zeros((5000,len(d.columns)))
            for off in range(0,n,block):
                u=rng.integers(0,n,len(total))
                total+=prefix[u+min(n-off,block)]-prefix[u]
            sim=np.expm1(total*(365./n))
            for family,book in pairs().items():
                ok=[(i,j) for i,j in book if i in d and j in d]
                if family=='primary':assert len(ok)==len(book)==24
                i,j=[d.columns.get_indexer(cols) for cols in zip(*ok)]
                effect=r[i]-r[j]
                delta=sim[:,i]-sim[:,j]
                band=np.quantile(np.abs(delta-effect).max(axis=1),.95)
                for k,(a,b) in enumerate(ok):
                    low,high=np.quantile(delta[:,k],[.025,.975])
                    rows.append(dict(period=p,block=block,family=family,comparisons=len(ok),
                        name=a,reference=b,delta=effect[k],low=low,high=high,
                        lower_family=effect[k]-band,upper_family=effect[k]+band,share=(delta[:,k]>0).mean()))
    return pd.DataFrame(rows)


def restarts(x,reference,core,prefix):
    # Keep a separate failure flag. -100% is used only as the bottom rank of the
    # distribution, never to estimate a return or difference on a failed path.
    s=x.cagr.fillna(-1.)
    assert (x.cagr.isna()==x.failed).all()
    def quantile(q):
        # A bottom-rank placeholder is never reported as an observed return.
        lo=int(np.floor((len(x)-1)*q))
        return s.quantile(q) if lo>=x.failed.sum() else np.nan
    q=dict(count=len(x),median=quantile(.5),low=quantile(0.),p10=quantile(.1),p90=quantile(.9),
        positive=(s>0).sum(),over50=(s>=.5).sum(),over100=(s>=1.).sum(),maxdd=np.nan if x.failed.any() else x.dd.max(),
        stopped=x.failed.sum(),winner=(s>reference).sum(),beats_C=(s>core).sum(),
        diff=(x.cagr-reference).median(),restart_slack=x.slack.min())
    for k in [*RISKS,'outsize','long50','joint100']:q[k]=int((x[k]>0).sum())
    q['margin_flags']=int((x[MARGIN].max(axis=1)>0).sum())
    return {prefix+'_'+k:v for k,v in q.items()}


def scores(a,d,iv):
    assert set(a.name)==set(CASES)
    assert not a.duplicated(['name','period','test','capital']).any()
    cash=a[a.capital==CAP]
    m=cash[cash.test=='restart'].set_index(['name','period']).sort_index()
    allstarts=d.set_index(['name','day']).sort_index()
    assert len(m)==49*len(CASES) and (m.days==720).all()
    reg=a[a.test!='restart'].set_index(['name','period','test','capital']).sort_index()
    records=[]
    for name,c in CASES.items():
        row=dict(name=name,book=c.book,rule=c.rule,K=c.ceiling,primary=c.rule in FOCUS)
        for tag in STAGES:
            p=reg.loc[name,tag,'base',CAP]
            row[tag]=p.cagr
            row[tag+'_dd']=p.dd
            if tag not in PANEL:continue
            for t in TESTS:
                if t!='base':row[tag+'_'+t]=reg.loc[(name,tag,t,CAP),'cagr']
            for bal in (100,10000):row[tag+'_'+str(bal)]=reg.loc[(name,tag,'base',bal),'cagr']
            for k in ['failed',*RISKS,'outsize','long50','joint100','slack','room10','pair_room','broad_room',
                      'combined_room','jump','max_short','intraday','peak_gross','hours_over','im_days','over_k',
                      'add_over_k','turnover','signed','ratio','hourdd','worst','leader','leader_positive','leader_net',
                      'opt_base','opt_fund','vol','sharpe','calmar','cost','price','fund','final','trades','forced',
                      'flat_l','flat_s','incomplete_l','incomplete_s']:
                row[tag+'_'+k]=p[k]
        ref=c.book+'_base'
        row.update(restarts(m.loc[name],m.loc[ref].cagr,m.loc['C_base'].cagr,'monthly'))
        row['daily_preregistered']=c.rule in EVERY
        row.update(restarts(allstarts.loc[name],allstarts.loc[ref].cagr,allstarts.loc['C_base'].cagr,'daily'))
        def clean(keys):
            return all(row[p+'_'+k]==0 for p in ('whole','late','monthly') for k in keys)
        row.update(pass_return=all(row[k]>=.5 for k in ['whole','late','monthly_median']),
            pass_dd=all(row[k+'_dd']<=.35 for k in PANEL),
            pass_stress=all(row[k+'_joint']>0. for k in PANEL),
            pass_leader=all(row[k+'_leader_positive']<=.25 and row[k+'_leader_net']<=.5 for k in PANEL),
            pass_margin=clean(MARGIN),pass_data=clean(DATA))
        joint=all(v for k,v in row.items() if k.startswith('pass_') and k!='pass_dd')
        row['pass35']=joint and row['pass_dd']
        row['pass50']=joint and all(row[k+'_dd']<=.5 for k in PANEL)
        if c.rule in FOCUS:
            s=iv[(iv.family=='primary')&(iv.name==name)]
            assert len(s)==4 and (s.reference==ref).all()
            row['individual_support']=(s.low>0).all()
            row['joint_support']=(s.lower_family>0).all()
            row['supported_pass']=row['pass35'] and row['joint_support']
        records.append(row)
    return pd.DataFrame(records)


def decomposition(a,nav):
    # Equalities in annual log units. Difference of arithmetic mean and log
    # growth captures compounding drag at actual varying risk, with no Taylor step.
    q=a[(a.capital==CAP)&(a.test=='base')&a.period.isin(PANEL)].set_index(['name','period'])
    rows=[]
    for (name,p),s in nav.groupby(['name','period'],sort=False):
        b=q.loc[name,p]
        if b.failed:continue
        v=s.sort_values('day').nav.values
        change=v/np.r_[CAP,v[:-1]]-1.
        logret=np.log1p(change).mean()*365.
        assert abs(b.opt_base+b.opt_fund-logret)<2e-8
        gross=b.opt_base+b.fee_log
        absorbed=change.mean()*365.-logret
        assert absorbed>=0.
        row=dict(name=name,period=p,cagr=b.cagr,arithmetic=change.mean()*365.,drag=absorbed,lognet=logret,
              market_after_delist=gross,friction=-b.fee_log,funding=b.opt_fund,
              # Snapshot mean of (absolute +/- signed) exposure/2 at each hourly close.
              long=(b.intraday+b.signed)/2.,short=(b.intraday-b.signed)/2.,
              avg=b.intraday,peak=b.peak_gross,ratio_over=b.hours_over/(len(v)*24),
              day_underwater=np.mean(v<np.maximum.accumulate(np.r_[CAP,v])[1:]),
              tail5=change[change<=np.quantile(change,.05)].mean(),
              cost_bp=b.weighted_bps,turnover=b.turnover,ratio=b.ratio)
        seen=np.maximum.accumulate(np.r_[CAP,v])[1:]
        high=np.maximum.accumulate(np.where(v>=seen,np.arange(1,len(v)+1),0))
        row['max_days_underwater']=(np.arange(1,len(v)+1)-high).max()
        rows.append(row)
    return pd.DataFrame(rows)


def clock_scores(a,clock):
    r=a[(a.capital==CAP)&(a.test=='base')].set_index(['name','period'])
    rows=[]
    for (name,p),z in clock.groupby(['name','period'],sort=False):
        s=z.set_index('shift').sort_index()
        obs=s.loc[0]
        u=s.iloc[1:]
        assert np.array_equal(s.index,np.arange(2186 if p=='whole' else 725))
        assert not obs.failed and s.active.nunique()==1
        for k in ('cagr','dd','intraday','hours_over','turnover'):
            np.testing.assert_allclose(obs[k],r.loc[(name,p),k],atol=2e-10,rtol=1.e-10)
        values=u.cagr.fillna(-1.)
        # Include the observed schedule when reporting an upper-tail rank.
        rows.append(dict(name=name,period=p,n=len(s),active=int(obs.active),stops=int(u.failed.sum()),
            cagr=obs.cagr,median=values.median(),q05=values.quantile(.05),q95=values.quantile(.95),
            rank=int((s.cagr>=obs.cagr).sum()),fraction=(s.cagr>=obs.cagr).mean(),
            dd=obs.dd,median_dd=u.dd.fillna(1.).median(),turnover=obs.turnover,median_turn=u.turnover.median(),
            intraday=obs.intraday,median_intraday=u.intraday.median(),
            dominates=int(((u.cagr>=obs.cagr)&(u.dd<=obs.dd)).sum())))
    return pd.DataFrame(rows)


def derive(include_clock=True):
    a=read(DEST/'accounts.csv.gz',low_memory=False)
    d=pd.concat([read(DEST/f) for f in ('starts.csv.gz','other_starts.csv.gz')],ignore_index=True)
    nav=read(DEST/'nav.csv.gz')
    iv=comparisons(nav)
    out={'intervals.csv':iv,'decision.csv':scores(a,d,iv),'components.csv':decomposition(a,nav)}
    if include_clock:out['clock.csv']=clock_scores(a,read(DEST/'rotations.csv.gz'))
    return out


if __name__=='__main__':
    for k,v in derive().items():
        put(k,v,DEST)
        print(k,len(v),flush=True)
