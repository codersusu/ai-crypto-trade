"""Only diagnostic replays. Updated whole-day trade totals must not determine primary orders."""
from accounts11 import *
import gc

def replays():
    m=Day()
    s=Signals(m)
    meta=json.loads((OUT/'signal_lock.json').read_text())
    base={k:fetch_book(CACHE/(k+'.npz')) for k in meta['books']}
    assert all(v.hash()==meta['books'][k] for k,v in base.items())
    h=Hours(m)
    results=read(OUT/'accounts.csv.gz').set_index(['name','period','test'])
    primary={n:base[n] for n in base}
    plans=[]
    paths=[]
    for mode in ('archive_execution','matched_tape'):
        if mode=='archive_execution':
            original=m.tape
            m.tape=np.full_like(original,-1.)
            h.deals(m)
            m.tape=original
            b=primary
        else:
            with np.load(IN/'alternate.npz') as v:
                idx=v['id']
                q=v['data']
            assert len(idx)==len(set(idx)) and q.shape==(len(idx),4)
            assert np.isfinite(q).all() and (q>=0).all() and (q[:,0]+.00001>=q[:,1]).all()
            for k,raw in enumerate([h.quote,h.buy,h.volume,h.last]):
                assert np.isfinite(raw.ravel()[idx]).all()
                raw.ravel()[idx]=q[:,k]
                np.testing.assert_array_equal(raw.ravel()[idx],q[:,k])
            h.deals(m)
            b=daily(m,s)
            b.update(schedules(m,obs(m,s,h,collect=False)))
            for name,p in b.items():
                ref=primary[name]
                np.testing.assert_array_equal(p.times,ref.times)
                laps=0;entry=0
                for left,right in [(p.long,ref.long),(p.short,ref.short)]:
                    laps+=np.any(np.sort(left,axis=1)!=np.sort(right,axis=1),axis=1).sum()
                entry=(p.starts!=ref.starts).any(1).sum()
                plans.append(dict(book=name,checks=len(p.times),side_changes=laps,changed_starts=entry,
                           same_hash=p.hash()==ref.hash()))
        g=Engine(m,s,bars(m,h),b)
        for name in FAMILY:
            for period in ('whole','late'):
                row=results.loc[(name,period,'base')]
                r=g.run(name,period,attr=False)
                q=qstats(r,False)
                paths.append(dict(name=name,period=period,source=mode,primary=row['cagr'],new=q['cagr'],
                       difference=q['cagr']-row['cagr'],dd=q['dd'],delta_dd=q['dd']-row['dd'],
                       price=q['price'],fund=q['fund'],over=q['hours_over'],trades=q['trades'],
                       change_trades=q['trades']-row['trades'],miss=q['miss'],stale=q['stale'],
                       partial=q['partial'],shock=q['shock'],pair=q['pair'],all_short=q['all_short']))
        del g
        gc.collect()
        print(mode,len(paths),flush=True)
    put('alternate_books.csv',plans)
    put('alternate_accounts.csv',paths)

if __name__=='__main__':replays()
