"""Hash all evaluation paths through the end of 2024 using a physically truncated input panel."""
from round6 import *
R6=OUT/'round6'
R6.mkdir(exist_ok=True)
def freeze():
    m=Exchange('union',through='2024-12-31')
    d=common(m)
    sp,market=spot_model(m)
    plans=target_plans(m,d,sp,market)
    rows=[]
    for k,pl in plans.items():
        out=dict(name=k,prefix=fingerprint(pl,m.t))
        for cap in [100,1000,10000]:
            for group in ['dev','val']:
                s=m.run(pl,1,WINDOWS[group],cap=cap)
                rows.append(dict(**out,cap=cap,period=group,**s))
    pd.DataFrame(rows).to_csv(R6/'frozen.csv',index=False)
    print('Truncated through 2024-12-31:',len(plans))
if __name__=='__main__':freeze()
