"""Audit selected exchange aggregate files against raw fills by trade sequence and maker flag.
The selection comes from feed conflicts, never from P&L or held positions.
"""
from intraday import *
import os
GROUP={
 '2022-04-17':['BNX'],'2022-02-26':['LIT'],'2023-08-16':['INJ','KEY','OGN','YGG'],
 '2023-09-20':['QNT','LIT'],'2023-11-10':['MAV','AMB'],'2023-11-14':['BSV','ALGO'],
 '2024-03-27':['DOT','NTRN'],'2024-03-28':['ARK','KAS'],'2025-01-14':['PHA','HFT','SOL'],
 '2025-01-28':['ATA','ACE'],'2025-01-29':['DASH','ATA','ACE']}
def one(arg,side='perp',minute_profile=None):
    day,sym=arg
    if minute_profile is None and os.statvfs(CACHE).f_bavail*os.statvfs(CACHE).f_frsize < 8*1024**3:raise ValueError('space reserve')
    path='data/'+BASE[side]+'/daily/trades/'+sym+'USDT/'+sym+'USDT-trades-'+day+'.zip'
    uri=CDN+path;body=fetch(path,uri,allow404=True,retain=minute_profile is None)
    t=pd.Timestamp(day).value//1000000
    src=dict(symbol=sym,time=t,sha256=sha(body) if body else '',url=uri)
    if not body:return [(src,None)]
    z=zipfile.ZipFile(io.BytesIO(body))
    hdr=not z.open(z.namelist()[0]).readline().split(b',')[0].isdigit()
    data=pd.read_csv(z.open(z.namelist()[0]),header=None,skiprows=int(hdr),usecols=range(6),chunksize=100000)
    n=errors=mis=0;volume=quote_vol=printed=taker=high=0.;low=np.inf
    last=None;prev_stamp=None
    usd=np.zeros(3);base=np.zeros(3)
    if minute_profile is not None:
        minute_profile.update(n=np.zeros(1440,dtype=int),size=np.zeros(1440),amount=np.zeros(1440),buyers=np.zeros(1440),seq_error=0)
    for d in data:
        if d.empty:continue
        d.columns=['id','p','qty','usd','stamp','maker']
        if d.stamp.iloc[0]>=10**15:d.stamp=d.stamp//1000
        p=d.p.values;qty=d.qty.values;k=d.id.values
        assert (d.stamp//DAY==t//DAY).all()
        assert d.maker.dtype==np.dtype('bool') and (qty>0).all() and (p>0).all()
        taker_mask=~d.maker.to_numpy()
        if minute_profile is not None:
            z=(d.stamp.to_numpy()-t)//60000
            minute_profile['seq_error']+=int((np.diff(k)<=0).sum())+int(last is not None and k[0]<=last)
            minute_profile['n']+=np.bincount(z,minlength=1440)
            for label,w in [('size',qty),('amount',p*qty),('buyers',taker_mask*p*qty)]:
                minute_profile[label]+=np.bincount(z,weights=w,minlength=1440)
        hour=(d.stamp.to_numpy()-t)//HOUR
        usd+=np.bincount(hour,weights=p*qty,minlength=24)[:3]
        base+=np.bincount(hour,weights=qty,minlength=24)[:3]
        if not n:open_px=p[0]
        low=min(low,p.min());high=max(high,p.max());close=p[-1]
        errors+=int((np.diff(k)!=1).sum())+int(last is not None and k[0]!=last+1)
        last=k[-1]
        mis+=int((np.diff(d.stamp.values)<0).sum())+int(prev_stamp is not None and d.stamp.iloc[0]<prev_stamp)
        prev_stamp=d.stamp.iloc[-1]
        n+=len(d);volume+=qty.sum();quote_vol+=(p*qty).sum();printed+=d.usd.sum()
        taker+=(p*qty)[taker_mask].sum()
    if minute_profile is not None:minute_profile['seq_error']+=mis
    return [(src,dict(side=side,symbol=sym,time=t,kind='raw',o=open_px,h=high,l=low,c=close,volume=volume,quote=quote_vol,
                        taker=taker,trades=n,n=n,errors=errors,unordered=mis,reported=printed,
                        v0=base[0],v1=base[1],v2=base[2],px1=usd[1]/base[1] if base[1] else 0.,px2=usd[2]/base[2] if base[2] else 0.))]
def main():
    tasks=[(d,x) for d,names in GROUP.items() for x in names]
    if 'planned' in sys.argv:
        # Equivalent to "all" even before the parallel lower-frequency checks are complete.
        tasks.extend((pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d'),x) for s,x,t,k in work('all') if s=='perp')
    if 'all' in sys.argv:
        checks=pd.read_csv(IN/'checks.csv.gz',na_filter=False).query('side=="perp"')
        tasks.extend([(pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d'),x) for x,t in checks[['symbol','time']].values])
    tasks=sorted(set(tasks))
    print('raw contract days',len(tasks),flush=True)
    obs=jobs(tasks,one,workers=2 if 'planned' in sys.argv else 3)
    assert len(obs)==len(tasks)
    obs.sort(key=lambda t:t[0]['url'])
    write(HERE/'raw_sources.csv',[r[0] for r in obs])
    z=pd.DataFrame([r[1] for r in obs if r[1] is not None])
    store(z,'raw_checks')
    print(len(z),'files, noncontiguous IDs',sum(z.errors>0),'out of order',sum(z.unordered>0),flush=True)
    print('raw fills',z.n.sum(),flush=True)
if __name__=='__main__':main()
