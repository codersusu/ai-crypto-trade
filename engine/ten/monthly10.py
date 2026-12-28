"""Audit intra-hour maintenance for each named monthly start and its own fills."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from trials10 import *
from coverage10 import marks
from ledger8 import prepare,audit
from margin8 import margin


def one(name):
    rows=[]
    for i in starts(m,'monthly'):
        v=lab.run(name,(i,i+719),mode='full')
        assert not v.stats['ruin'] and v.stats['miss']==0
        h=audit(m,v.plan,CAP,v.y,v.trades,lab.tape,'base',gate=False)
        details,_=margin(m,h,CAP,v.y,bounds)
        assert not details['uncovered']
        rows.append(dict(name=name,start=str(m.idx[i].date()),end=str(m.idx[i+719].date()),
            cagr=v.stats['cagr'],dd=v.stats['dd'],orders=h.info['orders'],rates=h.info['payments'],
            error=h.info['nav_error'],**details))
    return rows


def main():
    global lab,m,bounds
    lab=lab10()
    m=lab.m
    prepare(m)
    bounds=marks(m)
    out=[]
    with scenario(m,lab.tape,'base'):
        jobs=max(1,int(os.environ.get('LAB_JOBS','2')))
        with ProcessPoolExecutor(jobs,mp_context=mp.get_context('fork')) as workers:
            for n,rows in enumerate(workers.map(one,NAMES),1):
                out.extend(rows)
                if n%4==0:print('monthly hours',n,'names',len(out),'accounts')
    frame=pd.DataFrame(out)
    ref=csv(OUT/'restarts.csv.gz')
    check=frame.merge(ref[ref.monthly&(ref.fund=='base')],on=['name','start','end'],suffixes=['','_daily'],validate='one_to_one')
    assert len(frame)==len(check)==len(NAMES)*49
    compare(check.cagr,check.cagr_daily,'monthly CAGR')
    compare(check.dd,check.dd_daily,'monthly drawdown')
    put('monthly_risk.csv.gz',frame)
    z=frame.groupby('name').agg(covered=('bound_cells','sum'),missing=('uncovered','sum'),
        breaches=('partial_breach','sum'),floor=('min_partial','min'),tightest=('jump_limit','min'),
        single=('shock_days500',lambda s:(s>0).sum()),pair=('shock_pair_days',lambda s:(s>0).sum()),
        all_short=('shock_all_days',lambda s:(s>0).sum()),outsize=('shock_days1131',lambda s:(s>0).sum())).reset_index()
    put('monthly_risk_summary.csv',z)
    print('monthly collateral checks',len(out),'observations',frame.bound_cells.sum())


if __name__=='__main__':main()
