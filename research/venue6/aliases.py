"""Sensitivity to exact matching of 1000-unit perpetual contracts."""
from replay import *
NAMES=['1000SHIB','1000XEC','1000LUNC','1000PEPE','1000BONK','1000FLOKI']
def patch(alias_spot):
    def make(m,liq,allowed,cv,st,spot_liq,tag,diagnostics):
        p=m.fc
        basis=p/m.sc.reindex_like(p)-1.
        if tag.startswith('local'):basis=basis.where(basis.abs()<=.10)
        st=st.copy()
        for code in NAMES:
            if code not in p:continue
            base=code[4:]
            st[code]=alias_spot[base]
            if base in m.sc:
                z=p[code]/(m.sc[base]*1000)-1
                basis[code]=z
        d=dict(f14=cv.values,spot=st.values,basis=basis.values,vol=p.pct_change(fill_method=None).rolling(21).std().values)
        data={'regular':liq.values},allowed.values,d
        u=Universe(m,data,'top36')
        lo,gate,_,market=low(m,spot_liq)
        plans=target_plans(m,data,[lo],market,extended=False)
        fast=book(m,u,weak_order(m,u),u.plan(Plan(long='spotMix')),lo,1.-.4*gate,.40*gate,buffer=False)
        return {'mix_ref':plans['mix_ref'],'mix10_ref':plans['mix10_ref'],'mix_fast':fast}
    return make
def run():
    b=Exchange('union');x=Bybit(b.idx)
    quote,taker=index_frame('spot/agg.csv.gz',['quote','taker'],b.idx,[k[4:] for k in NAMES])
    signal=flow(taker.where((taker<=quote+1.e-6)&(taker>=0)),quote,14)
    modules,_=select(b,x,builder=patch(signal))
    rows=[]
    for venue,(m,plans) in modules.items():
        for k,pl in plans.items():
            for cap in CAPITAL:
                rows.append(dict(venue=venue,rule=k,cap=cap,**m.run(pl,1,PERIOD,cap=cap)))
    v=pd.DataFrame(rows)
    previous=pd.read_csv(HERE/'results.csv').query("case=='normal'")
    w=v.merge(previous[['rule','venue','cap','cagr','dd']],on=['rule','venue','cap'],validate='one_to_one',suffixes=['','_unmapped'])
    assert len(w)==63
    w['delta']=w.cagr-w.cagr_unmapped
    w.to_csv(HERE/'aliases.csv',index=False)
    print(w.query("cap==100").pivot(index='rule',columns='venue',values='cagr').round(3))
if __name__=='__main__':run()
