"""Single-name execution audit on actual veto residuals, not an alternative NAV path."""
from lab9 import *
from tape9 import hours
from ledger8 import compare


def main():
    m=Market()
    tape=hours(m)
    tails=csv(OUT/'exit_tails.csv.gz')
    alerts=tails[tails.alert&tails.name.str.endswith(('_guard','_veto'))].reset_index(drop=True)
    total=csv(OUT/'single_exit.csv')
    expected=total[total.name.str.endswith(('_guard','_veto'))&(total.condition=='negative')].partial.sum()
    assert len(alerts)==expected
    ticks=csv(IN/'unwind.csv.gz')
    ticks['date']=pd.to_datetime(ticks.time,unit='ms').dt.strftime('%Y-%m-%d')
    u=alerts[['symbol','time']].copy()
    u['symbol']=u.symbol.str.rstrip('@')
    idx=pd.MultiIndex.from_frame(u)
    z=ticks.pivot(index=['symbol','date'],columns='hour',values='volume').reindex(idx)
    assert z.shape==(len(alerts),24) and z.notna().all().all()
    g=m.idx.get_indexer(pd.to_datetime(alerts.time))
    j=m.fc.columns.get_indexer(alerts.symbol)+m.s
    assert (j>=m.s).all() and (g>=0).all()
    lot=m.rules[j,1]
    op=m.buf[0,g,j]
    units=alerts.pre.to_numpy()/op
    compare(units/lot,np.rint(units/lot),'initial short lots',.0001)
    limit=np.minimum(m.rules[j,2],.0002*m.buf[2,g,j]/op)
    capacity=.0001*np.minimum(z.to_numpy()[:,:-1],z.to_numpy()[:,1:])
    compare(capacity[:,0],tape[1,g,j]*.0001,'first-hour liquidity')
    vols=np.floor(capacity/lot[:,None]+1.e-8)*lot[:,None]
    allowed=(np.floor(limit/lot+1.e-8)*lot)[:,None]
    sold=np.minimum(units[:,None],np.minimum(allowed,np.cumsum(vols,axis=1)))
    left=units[:,None]-sold
    left[left<lot[:,None]*1.e-5]=0.
    compare(left[:,0]/units,alerts.after_one,'matching the first attempted reduction',1.e-5)
    assert (np.diff(left,axis=1)<=1.e-8).all()
    out=alerts.copy()
    for hour in (3,6,12,23):
        out['left_'+str(hour)]=left[:,hour-1]/units
    out['by_hour_end']=np.where(left[:,-1]==0.,np.argmax(left==0.,axis=1)+2,-1)
    out['end_exposure_at_open']=out.left_23*out.pre_ratio
    write('retry_hours.csv',out)
    result=out.groupby(['name','period']).agg(
       observations=('time','size'),closed_day=('by_hour_end',lambda s:(s>0).sum()),
       residual_at_03=('left_3',lambda s:(s>0).sum()),residual_at_06=('left_6',lambda s:(s>0).sum()),
       residual_at_12=('left_12',lambda s:(s>0).sum()),residual_at_23=('left_23',lambda s:(s>0).sum()),
       initial_max=('uncovered_ratio','max'),residual_max=('end_exposure_at_open','max')).reset_index()
    write('retry_summary.csv',result)
    print('veto residuals',len(alerts),'end of day',int((left[:,-1]>0.).sum()),flush=True)


if __name__=='__main__':
    main()
