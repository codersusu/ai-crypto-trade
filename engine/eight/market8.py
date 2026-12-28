"""Descriptive audit. Price P&L relative to same-money, same-window uniform pool exposure.

Run from the prepared offline package. Writes CSV to stdout only. It never constructs
a trade or changes any ranking. Uses the price splits in ledger8.audit. A unit-beta
benchmark does not control for heterogeneous betas, industry or other systematic risks.
"""
import sys
from itertools import product
from flow8 import (np,pd,Book,Lab,locked,OUT,MAIN,SPANS,NAMES,LEGACY,csv)
from execution8 import run,scenario,sessions
from ledger8 import audit,compare,prepare
from compare8 import SOURCES
from inference8 import means,interval


def pool_returns(m, tape, panel, period):
    # The reference universe is observable at D. Keep missing price intervals
    # at zero and in the denominator rather than selecting survivors at D+2.
    a,b = [m.idx.get_loc(v) for v in SPANS[period]]
    t = np.arange(a,b+1)
    j = panel.ids[t-2]+m.s
    seen = np.isfinite(panel.raw[t-2])
    count = seen.sum(1)
    grid = t[:,None]
    before = m.buf[1,grid-1,j]
    end = m.buf[1,grid,j]
    reduced = tape[0,grid,j]
    added = tape[2,grid,j]
    out = {}
    for kind,lo,hi in [('exit',before,reduced),('held',before,end),('entry',added,end)]:
        ok = (lo>0.) & (hi>0.) & seen
        z = np.divide(hi,lo,out=np.ones_like(hi),where=ok)-1.
        out[kind] = z.sum(1)/np.maximum(1,count)
        out['missing_'+kind] = int((seen&~ok).sum())
    out['candidate_days'] = int(seen.sum())
    out['empty_days'] = int((count==0).sum())
    return out


def terms(m,h,tape,ref):
    # Quantities at the start of reductions, after reductions and after additions.
    # A forced delisting exits at the previous mark, with its loss in costs.
    t,g,j = h.t,h.g,h.j
    p = m.buf[1,g-1,j]
    c = m.buf[1,g,j]
    px1 = tape[0,g,j]
    px2 = tape[2,g,j]
    q_exit = h.pre-h.cut
    q_keep = h.cut
    q_add = h.post-h.cut
    assert (px1[np.abs(q_exit)>1.e-10]>0.).all()
    assert (px2[np.abs(q_add)>1.e-10]>0.).all()
    # Map every signed amount to the available basket, using each leg's
    # actual start price for the start-of-interval notional.
    r = h.nav/h.prev-1.
    scale = np.divide(np.log1p(r),r,out=np.ones_like(r),where=r!=0.) / h.prev * 365./len(r)
    result = {k:v for k,v in ref.items() if not isinstance(v,np.ndarray)}
    net = 0.
    relative = np.zeros(len(r))
    for side,sign in [('long',1.),('short',-1.)]:
        cash = lambda q,p0:np.where(sign*q>0.,q*p0,0.)
        direct = cash(q_exit,px1-p)+cash(q_keep,c-p)+cash(q_add,c-px2)
        compare(direct,getattr(h,side),side+' interval price decomposition')
        common = (cash(q_exit,p)*ref['exit'][t]+cash(q_keep,p)*ref['held'][t]
                  +cash(q_add,px2)*ref['entry'][t])
        funding = getattr(h,side+'_fund')
        cost = getattr(h,side+'_cost')
        differential = direct-cost-common
        path = np.bincount(t,weights=differential*scale[t],minlength=len(r))
        relative += path
        result.update(interval(means(path*len(r),90),side+'_relative_log_'))
        for key,x in [('value',direct),('ref',common),('cost',cost),('funding',funding),
                      ('relative',differential),('net',direct-cost+funding)]:
            label = side+'_'+key
            result[label] = x.sum()
            result['log_'+label] = np.dot(x,scale[t])
        net += (common+differential+funding).sum()
    compare(net,h.nav[-1]-h.prev[0],'summed intervals')
    result.update(interval(means(relative*len(r),90),'total_relative_log_'))
    result['log_total_relative'] = relative.sum()
    compare(relative.sum(),result['log_long_relative']+result['log_short_relative'],'combined relative')
    return result


def main():
    m = Book()
    primary,alt,main_grid,alt_grid = locked(Lab(m))
    tape = sessions(m)
    prepare(m)
    old = csv(OUT/'contribution.csv').set_index(['name','pool','fund','period'])
    cases = []
    means = {}
    for pool,fund,mode in SOURCES:
        books,grid = (primary,main_grid) if pool=='base' else (alt,alt_grid)
        with scenario(m,tape,fund):
            for name,period in product(NAMES+LEGACY,MAIN):
                if name=='core7':
                    continue  # The multi-source legacy reference has a different universe.
                key = (pool, name.rsplit('_',1)[0], period)
                if key not in means:
                    means[key] = pool_returns(m,tape,grid[key[1]],period)
                s,d,j = run(m,books,name,period,tape=tape,mode='full')
                h = audit(m,books[name],1000,d,j,tape,fund,gate=name in NAMES)
                values = terms(m,h,tape,means[key])
                check = old.loc[(name,pool,fund,period)]
                for side in ('long','short'):
                    for k in ('net','cost'):
                        field = 'log_'+side+'_'+k
                        compare(values[field],check[field],field)
                cases.append(dict(name=name,period=period,mode=mode,cagr=s['cagr'],**values))
        print('Reconciled',mode,len(cases),file=sys.stderr,flush=True)
    pd.DataFrame(cases).to_csv(sys.stdout,index=False)


if __name__ == '__main__':
    main()
