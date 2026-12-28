"""Execution counterfactuals only. None of the relaxed constraints is a live recommendation."""
from ledger import *
@contextlib.contextmanager
def execution_floor(m,setting):
    prior=m.rules.copy()
    try:
        # Keep identical signals and instruments across all counterfactuals.
        if setting in ('no_minimum','frictional_fractional','one_dollar'):
            m.rules[:,0]=0
        if setting in ('frictional_fractional','no_lot'):
            # Preserve the measured market cap per order and all trading costs.
            m.rules[:,1]=np.minimum(m.rules[:,1],1.e-8)
        yield dict(minorder={'no_minimum':0.,'frictional_fractional':0.,'one_dollar':1.,'ten':10.}.get(setting,5.))
    finally:m.rules[:]=prior
def main():
    m,r,a,p=setup()
    keys=list(dict.fromkeys(SLEEVES+BASIC+('fixed60','spread','switch','positioning','fixed_positioning','equal','timing_only','cash_only')))
    vals=[]
    for setting in ['base','ten','one_dollar','no_minimum','no_lot','frictional_fractional']:
        with execution_floor(m,setting) as kw:
            for k in keys:
                for period in SAMPLE:
                    for cap in CAPS:
                        v=simulate(m,p[k],period,cap,mode='array',**kw)
                        z=remetrics(v,cap)
                        vals.append(dict(name=k,cap=cap,period=period,condition=setting,**z))
    export('order_limits.csv.gz',vals)
    # Budgets in units of equity remain exactly as locked. No return-based capital selection.
    grid=[]
    for k in ['core','core_broad','focus','fixed','timing_only','cash_only']:
        for period in SAMPLE:
            for cap in [100,150,200,300,500,750,1000,2000,5000,10000]:
                v=simulate(m,p[k],period,cap,mode='array')
                grid.append(dict(name=k,period=period,cap=cap,**remetrics(v,cap)))
    export('capital.csv',grid)
if __name__=='__main__':main()
