"""Diagnostic counterfactual costs. These re-trade locked signals without selecting a new rule."""
from accounts11 import *
def main():
    e=load_engine()
    rows=[]
    ref=read(OUT/'accounts.csv.gz').set_index(['name','period','test'])
    for name in ['C','E','cash80',*PRIMARY,'outside_B','early_L']+[
                     c.name for c in CASES if c.family in ['fast','slow']]:
        for period in ('whole','late'):
            for multiple in (0.,.25,.5,1.,2.):
                r=e.run(name,period,attr=False,mult=multiple)
                metrics=qstats(r,False)
                if multiple in (1.,2.):
                    row=ref.loc[(name,period,'base' if multiple==1 else 'double')]
                    assert abs(row.final-metrics['final'])<1.e-6
                bps=1.e4*r.total('fees')/r.total('turn')
                rows.append(dict(name=name,period=period,multiple=multiple,average_bps=bps,
                        **{k:metrics[k] for k in ('cagr','dd','price','fund','cost','trades','turnover','intraday',
                                'shock','pair','all_short','partial','breach10','miss')}))
    put('friction.csv',rows)
if __name__=='__main__':main()
