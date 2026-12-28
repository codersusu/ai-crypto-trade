"""Actual hourly inventory on all 49 fresh restarts for every primary pool and control."""
from lab9 import *
from tape9 import hours,bounds,listing
from audit9 import envelope
from margin8 import margin
from ledger8 import prepare,audit
from restarts8 import starts
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor


def one(name):
    rows=[];missing=set()
    for i in starts(m,'monthly'):
        s,y,j=run(m,plans,name,(i,i+719),CAP,mode='full',tape=tape,gate=False)
        assert not s['ruin'] and s['miss']==0
        h=audit(m,plans[name],CAP,y,j,tape,'base',gate=False)
        used=h.keys[(h.pre!=0.)|(h.cut!=0.)|(h.post!=0.)]
        ids=marks[0]
        bad=ids[np.searchsorted(ids,used).clip(0,len(ids)-1)]!=used
        missing.update(used[bad].tolist())
        v,_=margin(m,h,CAP,y,marks)
        assert v['uncovered']==24*bad.sum()
        rows.append(dict(name=name,start=str(m.idx[i].date()),end=str(m.idx[i+719].date()),cagr=s['cagr'],
                         dd=s['dd'],**v))
    return rows,missing


def main():
    global m,tape,marks,plans
    m,r,pools,plans=load_locked()
    tape=hours(m)
    prepare(m)
    marks=envelope(m,bounds(m))
    if (IN/'cohorts.npz').exists():
        with np.load(IN/'cohorts.npz') as data:
            assert data['symbols'].tolist()==m.symbol
            merged=[np.concatenate((a,data[k])) for a,k in zip(marks,('keys','lo','hi'))]
        order=np.argsort(merged[0])
        marks=tuple(v[order] for v in merged)
        assert (np.diff(marks[0])>0).all() and (marks[1]>0.).all() and (marks[2]>=marks[1]).all()
    kernel()
    out=[];gaps=set()
    with scenario(m,tape,'base'):
        with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as workers:
            for n,(rows,missing) in enumerate(workers.map(one,ALL),1):
                out.extend(rows)
                gaps.update(missing)
                if n%8==0:
                    print('monthly hours',n,'names, new gaps',len(gaps),flush=True)
    if gaps:
        listing(m,np.array(sorted(gaps))).to_csv(CACHE/'cohort_needs.csv',index=False)
    frame=pd.DataFrame(out)
    ref=csv(OUT/'restarts.csv.gz')
    check=frame.merge(ref[ref.monthly&(ref.fund=='base')],on=['name','start','end'],suffixes=['','_daily'],validate='one_to_one')
    assert len(frame)==len(check)==len(ALL)*49
    compare(check.cagr,check.cagr_daily,'monthly CAGR')
    compare(check.dd,check.dd_daily,'monthly drawdown')
    write('monthly_risk.csv.gz',frame)
    z=frame.groupby('name').agg(covered=('bound_cells','sum'),missing=('uncovered','sum'),
        breaches=('partial_breach','sum'),floor=('min_partial','min'),tightest=('jump_limit','min'),
        single=('shock_days500',lambda s:(s>0).sum()),pair=('shock_pair_days',lambda s:(s>0).sum()),
        all_short=('shock_all_days',lambda s:(s>0).sum()),outsize=('shock_days1131',lambda s:(s>0).sum())).reset_index()
    write('monthly_risk_summary.csv',z)
    print('monthly collateral checks',len(out),'missing keys',len(gaps),flush=True)


if __name__=='__main__':
    main()
