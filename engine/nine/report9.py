"""Generate the standalone Chinese comparison from public result tables. No data downloads."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'results/round9'
MODES={'base':'原始资金费','none':'取消收付','cap':'收款封顶'}
PERIODS={'whole':'2021 年起','late':'2025 年起'}
RULES={'open':'原仓位','limit':'仅限仓','veto':'仅撤空','guard':'限仓并撤空'}
POOLS={'core':'核心 36','matched':'等数量扩池','hot':'高费率扩池','replace':'固定 36 换席',
       'positive':'只扩高正费率','negative':'只扩高负费率','liquid42':'流动性前 42','wide72':'流动性前 72',
       'middle':'流动性第 7–42','fast':'七日成交额排名','young':'新合约扩池',
       'history':'历史订单流有效','both':'历史有效且高费率'}


def read(name):
    return pd.read_csv(OUT/name,keep_default_na=False,na_values=[''],float_precision='round_trip')


def micro(x):
    return round(float(x)*1.e5)


def daily():
    # Keep the original ranks 31–36 and the first six qualifying names outside.
    # This union reconstructs all six eligible replacements by construction.
    d=read('admissions.csv.gz')
    take=d[(d['rank']>30)&((d['rank']<=36)|d.in_hot)].copy()
    assert d[(d['rank']>36)&d.in_replace&~d.in_hot].empty
    symbols=sorted(take.symbol.unique().tolist())
    assert len(symbols)<1024
    asset=pd.Index(symbols).get_indexer(take.symbol)
    code=asset+1024*(take['rank']+128*(take.positive*1+take.negative*2+take.in_replace*4))
    days=[v.tolist() for _,v in code.groupby(take.signal,sort=True)]
    assert len(days)==2186 and all(6<=len(d)<=12 for d in days)
    return dict(symbols=symbols,rows=days,begin=take.signal.min(),end=take.signal.max())


def build():
    tag=['name','fund','period']
    paths=read('nav.csv.gz')
    accounts=read('accounts.csv.gz')
    totals=accounts[(accounts.path=='hourly')&(accounts.test=='ordinary')].set_index(tag)
    risk=read('risk.csv.gz')
    risk=risk[risk.test=='ordinary'].set_index(tag)
    starts=read('restarts.csv.gz')
    dates=sorted(starts.loc[starts.monthly,'start'].unique().tolist())
    starts=starts[starts.monthly].sort_values('start').groupby(['name','fund'])
    band=read('contrasts.csv.gz')
    band=band[band.block==30].set_index(['left','right','fund','period'])
    coins=read('attribution.csv.gz')
    coins=coins[coins.test=='ordinary'].set_index(tag)
    chart_dates={}
    curves={}
    for (name,fund,period),x in paths.groupby(tag,sort=False):
        if period not in PERIODS or name.rsplit('_',1)[0] not in POOLS:
            continue
        account=x.loc[~x.date.str[:7].duplicated(keep='last')]
        axis=account.date.tolist()
        assert chart_dates.setdefault(period,axis)==axis
        curves[name,fund,period]=np.rint(account.nav).astype(int).tolist()
    values={}
    for pool in POOLS:
        for rule in RULES:
            name=pool+'_'+rule
            ref='core_'+rule
            for fund in MODES:
                k=name+'/'+fund
                trial=starts.get_group((name,fund))
                assert trial.start.tolist()==dates
                result=dict(s=[micro(t) for t in trial.cagr],median=micro(trial.cagr.median()),
                     wins=int(trial.cagr.ge(.5).sum()))
                for period in PERIODS:
                    key=name,fund,period
                    s=totals.loc[key]
                    h=risk.loc[key]
                    c=coins.loc[key]
                    delta=band.loc[(name,ref,fund,period)] if name!=ref else None
                    result[period]=dict(nav=curves[key],cagr=micro(s.cagr),dd=micro(s.dd),
                         final=round(s.final,2),cost=round(s.cost),paid=round(s.net_funding),
                         limit=micro(h.jump_limit),shock=[int(h[q]) for q in (
                            'shock_days500','shock_pair_days','shock_all_days','shock_days1131')],
                         leader=c.leader,positive=micro(c.leader_positive),share=micro(c.leader_net) if c.log_net>0 else None,
                         changes=[0,0,0] if delta is None else [micro(delta[q]) for q in ['delta','lo','hi']])
                    assert result[period]['nav'][-1]==round(s.final)
                values[k]=result
    return dict(pools=POOLS,rules=RULES,funds=MODES,periods=PERIODS,month=chart_dates,
                starts=dates,curves=values,listing=daily())


def main():
    data=json.dumps(build(),separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    template=(HERE/'report9.html.in').read_text()
    assert template.count('@@PAYLOAD@@')==1
    page=template.replace('@@PAYLOAD@@',data)
    (OUT/'pools.html').write_text(page)
    print('52 pools and protection combinations, 3 funding cases, 2 periods, bytes',len(page.encode()))


if __name__=='__main__':
    main()
