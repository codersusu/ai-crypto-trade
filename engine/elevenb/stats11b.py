"""Paired calendars and predeclared decisions. Reads only published account tables."""
from plan11b import *
from base11 import CAP,SEED,STAGES
from engine11 import TESTS

MARGIN=['partial','breach10','shock','pair','all_short']
DATA=['miss','gaps','stale']
KEYS=['whole','late','restart','whole_none','late_none']
PRIMARY=[k+'_outside_B' for k in CODES]
MIX=['mix_'+k for k in PRIMARY]


def comparisons(nav):
    # Each family uses the same dates for all 11 pairs, with circular blocks.
    families=dict(liquidity=(PRIMARY,[k+'_front_B' for k in CODES]),
                  vs_C=(MIX,['C']*11),vs_cash80=(MIX,['cash80']*11),
                  width=([k+'_equal36_B' for k in CODES],[k+'_front_B' for k in CODES]),
                  matched=([k+'_sameoutside_B' for k in CODES],[k+'_samefront_B' for k in CODES]))
    records=[]
    for p in ('whole','late'):
        d=nav[nav.period==p].pivot(index='day',columns='name',values='nav').sort_index()
        assert d.notna().all().all() and (d>0).all().all() and (np.diff(d.index)==1).all()
        assert len(d)==(2186 if p=='whole' else 725)
        x=np.log((d/d.shift().fillna(CAP)).to_numpy())
        n=len(x)
        prefix=np.vstack([np.zeros((1,x.shape[1])),np.tile(x,(2,1)).cumsum(0)])
        r=np.expm1(x.sum(0)*(365./n))
        for block in (30,90):
            rng=np.random.default_rng(SEED+block)
            total=np.zeros((5000,x.shape[1]))
            for off in range(0,n,block):
                u=rng.integers(0,n,len(total))
                total+=prefix[u+min(n-off,block)]-prefix[u]
            sim=np.expm1(total*(365./n))
            for family,(a,b) in families.items():
                i,j=d.columns.get_indexer(a),d.columns.get_indexer(b)
                assert min(i.min(),j.min())>=0
                effect=r[i]-r[j]
                delta=sim[:,i]-sim[:,j]
                band=np.quantile(np.abs(delta-effect).max(axis=1),.95)
                for k,code in enumerate(CODES):
                    low,high=np.quantile(delta[:,k],[.025,.975])
                    records.append(dict(period=p,block=block,family=family,code=code,
                        name=a[k],reference=b[k],delta=effect[k],low=low,high=high,
                        lower_family=effect[k]-band,upper_family=effect[k]+band,share=(delta[:,k]>0).mean()))
    return pd.DataFrame(records)


def scores(accounts,intervals):
    assert not accounts.duplicated(['name','test','period']).any()
    assert set(accounts.name)==set(json.loads(FROZEN.read_text())['plans']).union(CONTROLS)
    monthly=accounts[accounts.test=='restart']
    a=accounts[accounts.test!='restart'].set_index(['name','period','test']).sort_index()
    months=monthly.pivot(index='period',columns='name',values='cagr').sort_index()
    assert months.shape==(49,153) and months.notna().all().all()
    assert (monthly.days==720).all()
    records=[]
    for name in accounts.name.unique():
        x=months[name]
        m=monthly[monthly.name==name]
        mix=name.startswith('mix_')
        code,pool,side=('base',name,'B') if name in CONTROLS else name.removeprefix('mix_').split('_')
        row=dict(name=name,code=code,pool=pool,side=side,mix=mix)
        for tag in STAGES:
            p=a.loc[(name,tag,'base')]
            row[tag]=p.cagr
            row[tag+'_dd']=p.dd
            if tag in ('whole','late'):
                row.update({tag+'_'+t:a.loc[(name,tag,t),'cagr'] for t in TESTS if t!='base'})
                for key in [*MARGIN,*DATA,'outsize','slack','jump','peak_gross','hourdd','worst','leader',
                            'leader_positive','leader_net','cost','price','fund','ratio','gross','intraday',
                            'trades','forced','turnover','exit_one_rate','exit_seven_rate','final','signed']:
                    row[tag+'_'+key]=p[key]
        for k in [*MARGIN,*DATA,'outsize']:row['restart_'+k]=int((m[k]>0).sum())
        row.update(restart=x.median(),low=x.min(),positive=(x>0).sum(),over50=(x>=.5).sum(),
                   over100=(x>=1.).sum(),maxdd=m.dd.max(),restart_slack=m.slack.min())
        for ref in CONTROLS:
            row['wins_'+ref]=(x>months[ref]).sum()
            row['paired_'+ref]=(x-months[ref]).median()
        def zero(keys):return all(row[p+'_'+k]==0 for p in ('whole','late','restart') for k in keys)
        row.update(pass_return=min(row[k] for k in KEYS[:3])>=.50,
                   pass_dd=max(row['whole_dd'],row['late_dd'])<=.35,
                   pass_stress=min(row['whole_joint'],row['late_joint'])>0.,
                   pass_leader=all(row[k+'_leader_positive']<=.25 and row[k+'_leader_net']<=.5 for k in ('whole','late')),
                   pass_margin=zero(MARGIN),pass_data=zero(DATA))
        row['pass_all']=all(v for k,v in row.items() if k.startswith('pass_'))
        records.append(row)
    result=pd.DataFrame(records).set_index('name')
    for key in KEYS:result['edge_'+key]=result[key]-result.loc['C',key]
    result['improves']=(result.filter(regex='^edge_')>0).all(axis=1)
    band=intervals[intervals.family=='vs_C'].groupby('name').lower_family
    assert (band.size()==4).all() and set(band.groups)==set(MIX)
    result['supported']=result.index.isin(band.min().loc[lambda x:x>0].index)
    result['candidate']=result.pass_all & result.improves & result.supported
    return result.reset_index()


def derive():
    a=read(DEST/'accounts.csv.gz')
    nav=read(DEST/'nav.csv.gz')
    iv=comparisons(nav)
    return {'intervals.csv':iv,'decision.csv':scores(a,iv)}


if __name__=='__main__':
    for file,frame in derive().items():
        put(file,frame,DEST)
        print(file,len(frame))
