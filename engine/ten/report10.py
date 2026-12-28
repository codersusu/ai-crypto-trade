"""Build the standalone, offline Chinese research report from the committed tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'results/round10'
POOLS={'core':'核心 36','replace':'固定六席换入','sticky':'同类优先留任','persistent':'七天内至少两天高费率',
       'once':'仅一天高费率','fresh':'只看最近一天','weekly':'周一重选','slots':'动态竞争席位','elastic':'30 至 42 席',
       'depth':'同数量流动性','paired':'匹配流动性','duration':'匹配流动性和留任数'}
STYLES={'open':'原仓','limit':'限仓','switch':'动态风控','two':'风控两档','defense':'限仓或半档',
        'long':'只限多','short':'只限空'}
for k,tag in [('margin','持仓压力'),('exit','退出容量'),('crowd','相关性'),('fund','负费率'),('jump','跳涨')]:
    STYLES['only'+k]='只看'+tag
    STYLES['omit'+k]='去掉'+tag
PRIMARY=['sticky_limit','replace_limit','core_limit','replace_open','replace_switch','sticky_open','elastic_limit']


def read(file):
    return pd.read_csv(OUT/file,keep_default_na=False,na_values=[''],float_precision='round_trip')


def compact(q):
    return int(round(float(q)*1000000000))


def main():
    report=read('decision.csv').set_index('name')
    accounts=read('accounts.csv.gz').set_index(['name','test','fund','period'])
    risks=read('risk.csv.gz').set_index(['name','test','fund','period'])
    starts=read('restarts.csv.gz')
    monthly=starts[starts.monthly].set_index(['name','fund']).sort_index()
    labels=PRIMARY+sorted(set(report.index)-set(PRIMARY))
    nav=read('nav.csv.gz')
    nav=nav[nav.period.isin(['whole','late'])]
    curves=nav.set_index(['name','period','fund']).sort_index()
    periods={}
    data={}
    for name in labels:
        pool,rule=name.split('_')
        meta=report.loc[name]
        obj=dict(label=POOLS[pool]+' · '+STYLES[rule],safety=bool(meta.safety),performance=bool(meta.performance))
        for fund in ('base','none','cap'):
            q=monthly.loc[(name,fund)].sort_values('start')
            assert len(q)==49
            assert np.array_equal(q.start,pd.date_range('2021-01-01','2025-01-01',freq='MS').strftime('%Y-%m-%d'))
            obj[fund]={'roll':[compact(v) for v in q.cagr],'dd':[compact(v) for v in q.dd],
                'median':compact(q.cagr.median()),'pass':int((q.cagr>=.5).sum())}
            for p in ('whole','late'):
                k=name,'ordinary',fund,p
                v=accounts.loc[k]
                h=risks.loc[k]
                series=curves.loc[(name,p,fund)].sort_values('date')
                assert len(series)==v.days and np.isclose(series.nav.iloc[-1],v.final)
                take=np.unique(np.r_[np.arange(0,len(series),7),len(series)-1])
                periods[p]=series.date.iloc[take].tolist()
                rate=series.nav.to_numpy()
                water=1.-rate/np.maximum.accumulate(np.r_[1000.,rate])[1:]
                assert abs(water.max()-v.dd)<1.e-10
                obj[fund][p]=dict(cagr=compact(v.cagr),maxdd=compact(v.dd),gross=compact(v.mean_used),
                     end=round(v.final,2),turnover=round(v.turn_year,2),
                     pair=int(h.shock_pair_days),all=int(h.shock_all_days),single=int(h.shock_days500),
                     tail=int(h.shock_days1131),joint=compact(accounts.at[(name,'joint',fund,p),'cagr']),
                     nav=np.rint(rate[take]).astype(int).tolist(),
                     dd=np.rint(water[take]*10000).astype(int).tolist())
        data[name]=obj
    comp=read('contrasts.csv.gz')
    comp=comp[(comp.right=='replace_limit')&comp.period.isin(['whole','late'])&(comp.block==90)]
    for row in comp.itertuples():
        if row.left in data:
            data[row.left][row.fund][row.period]['interval']=[compact(row.lo),compact(row.hi)]
    manager={}
    for p in ('pair2','late','forward'):
        manager[p]=[]
        for n in ['replace_limit','replace_flat','replace_switch','replace_open']:
            v=accounts.loc[(n,'ordinary','base',p)]
            manager[p].append([compact(v.cagr),compact(v.dd),compact(v.mean_used),round(v.turn_year,2)])
    payload=json.dumps(dict(series=data,dates=periods,manager=manager),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    template=(HERE/'report10.html.in').read_text()
    assert template.count('@@REPORT@@')==1 and '<' not in payload and len(data)==48
    output=OUT/'portfolio.html'
    output.write_text(template.replace('@@REPORT@@',payload))
    print(len(labels),'versions',len(nav),'observations',output.stat().st_size,'bytes')


if __name__=='__main__':main()
