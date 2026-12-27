"""Secondary rerun after discovering 1000-unit contract aliases. Do not rank on this panel."""
from study6 import *
sys.path.insert(0,str(ROOT.parent/'research'/'audit6'))
from mapping import aliases
NAMES=('mix_ref','mix10_ref','mix_cap','mix_spread','mix_fast','mix_cash','mix_fixed','mix_alone','mix_long')
def corrected(m):
    d=common(m)
    sp,market=spot_model(m)
    updated,_=aliases(m,d)
    return target_plans(m,updated,sp,market)
def early():
    m=Exchange('union',through='2024-12-31')
    return {k:fingerprint(pl,m.t) for k,pl in corrected(m).items()}
def run():
    prefixes=early()
    m=Exchange('union')
    plans=corrected(m)
    truth=pd.read_csv(R6/'frozen.csv').set_index('name')
    for k,pl in plans.items():
        assert fingerprint(pl,m.idx.get_loc('2025-01-01'))==prefixes[k]
        if k not in NAMES:
            assert truth.loc[k,'prefix'].eq(prefixes[k]).all(),k
    sc=[];rolling=[];stress=[]
    for name in NAMES:
        pl=plans[name]
        for cap in CAPITALS:
            for period in ['whole','late','skip21','dev','val']:
                info=dict(name=name,period=period,cap=cap)
                z,y,j=m.run(pl,1,WINDOWS[period],cap=cap,detail=True)
                sc.append(dict(**info,scenario='base',**z))
                if period not in ['whole','late']:continue
                if not z['ruin']:
                    meta,bycoin,legs=replay(m,cap,y,j)
                    stress.append(dict(**info,**meta,**shock(m,y,j)))
                for k,kwargs in [('joint',dict(lag=3,mult=2)),('extraDay',dict(lag=3)),('double',dict(mult=2)),('min10',dict(minorder=10))]:
                    sc.append(dict(**info,scenario=k,**m.run(pl,1,WINDOWS[period],cap=cap,**kwargs)))
            for date in pd.date_range('2021-01-01','2025-01-01',freq='MS'):
                end=date+pd.Timedelta(days=719)
                z=m.run(pl,1,(date,end),cap=cap)
                rolling.append(dict(name=name,cap=cap,start=date.date(),**z))
        print('checked',name,flush=True)
    for k,frac in [('halfFund',.5),('noFund',0.)]:
        backup=m.buf[5:].copy()
        try:
            m.buf[5:]*=frac
            for name in NAMES:
                for cap in CAPITALS:
                    for period in ('whole','late'):
                        sc.append(dict(name=name,period=period,cap=cap,scenario=k,**m.run(plans[name],1,WINDOWS[period],cap=cap)))
        finally:
            m.buf[5:]=backup
    pd.DataFrame(sc).to_csv(R6/'units_scenarios.csv',index=False)
    pd.DataFrame(stress).to_csv(R6/'units_risk.csv',index=False)
    r=pd.DataFrame(rolling)
    r.to_csv(R6/'units_windows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    r.groupby(['name','cap']).agg(med=('cagr','median'),low=('cagr','min'),pass50=('cagr',lambda v:sum(v>=.5)),
              positive=('cagr',lambda v:sum(v>0.)),worstdd=('dd','max'),dead=('ruin','sum')).to_csv(R6/'units_window_summary.csv')
if __name__=='__main__':run()
