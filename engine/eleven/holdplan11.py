"""Final timing sensitivity. Use only past inputs and the originally registered pulse thresholds."""
from intraday11 import *
from trace11 import seen
import sys
PROOF='e91e50d39d30a4ef140394fb7742b679d9813133'
CASES_HOLD=[Case(('mix_' if mix else '')+'cold'+str(hold)+'_'+side,
                'fastCold'+str(hold),'C',.80 if mix else 0.,side) for hold in (24,168)
                 for side in 'LSB' for mix in (False,True)]

def make(m,s,pulses,rank):
    flag=s.cases['flow'][0]
    rows=pulses[pulses.imbalance.abs()>=.10].sort_values(['hour','id'])
    u=rows.hour.to_numpy()
    j=rows.id.to_numpy()
    direction=(rows.imbalance.to_numpy()<0.).astype(int)
    eligible=flag[u//24-1,j]&(rank[u,j]>72)
    last=np.full((2,m.n),-1000,dtype='i')
    use=np.zeros(len(rows),bool)
    for i,(t,k,d) in enumerate(zip(u,j,direction)):
        if t>=last[d,k]+24:
            last[d,k]=t
            use[i]=eligible[i]
    alerts=rows.loc[use,['hour','id','imbalance']].copy()
    alerts['sign']=np.where(alerts.imbalance>0,'L','S')
    assert not alerts.duplicated(['hour','id']).any()
    assert flag[u[use]//24-1,j[use]].all()
    return alerts.reset_index(drop=True)

def build(m,alerts):
    times=np.arange(m.start*24,m.t*24,dtype='i')
    # A repeat in the same direction cannot grow a held position or extend its original clock.
    hold={}
    for side in 'LSB':
        notes=[([],None,[],None) for _ in times]
        rows=alerts if side=='B' else alerts[alerts.sign==side]
        for t,j,v,_ in rows.sort_values('imbalance',key=lambda a:-abs(a),kind='stable').itertuples(index=False,name=None):
            notes[t-times[0]][0 if v>0 else 2].append(j)
        for live in (24,168):
            c=next(x for x in CASES_HOLD if x.book=='fastCold'+str(live) and x.side==side)
            p=select(times,notes,live,False)
            hold[name_for(c)]=p
    return hold

def main():
    m=Day()
    s=Signals(m)
    meta=json.loads((OUT/'signal_lock.json').read_text())
    assert sha(OUT/'pulses.csv.gz')==meta['pulses']
    rank=seen(m,Hours(m))
    a=make(m,s,read(OUT/'pulses.csv.gz'),rank)
    p=build(m,a)
    lock=dict(protocol=PROOF,names=[c.name for c in CASES_HOLD],alarms=len(a),
              long=int((a.sign=='L').sum()),short=int((a.sign=='S').sum()),
              obs=digest(a[['hour','id']].to_numpy(dtype='i'),a.imbalance.to_numpy()),plans={})
    for k,b in p.items():
        lock['plans'][k]=verify_book(m,k,b)
        store_book(CACHE/(k+'.npz'),b)
    put('cold_alarms.csv.gz',a,CACHE)
    if '--lock' in sys.argv:record('hold_lock.json',lock)
    else:assert lock==json.loads((OUT/'hold_lock.json').read_text())
    print('Horizon check',lock['long'],lock['short'],len(lock['plans']))
def retrieve():
    check=json.loads((OUT/'hold_lock.json').read_text())
    assert check['protocol']==PROOF
    a=read(CACHE/'cold_alarms.csv.gz')
    assert digest(a[['hour','id']].to_numpy(dtype='i'),a.imbalance.to_numpy())==check['obs']
    books={k:fetch_book(CACHE/(k+'.npz')) for k in check['plans']}
    assert all(b.hash()==check['plans'][k]['digest'] for k,b in books.items())
    return a,books
if __name__=='__main__':main()
