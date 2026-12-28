"""Optional acquisition and integrity checks for the outcome-selected audit sample.

The full audit is public as compact tables. Never used to supply a fill or a signal.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB/'research/data7'))
from sessions import getday,jobs,load,write,HOUR,DAY
from archive import archive,archive_file,csvzip,CACHE,sha

FIELDS = 'o h l c quote taker volume trades v0 v1 v2 px1 px2 avg'.split()
TARGET = HERE/'minute_checks.csv.gz'


def one(item):
    sym,d = item
    src,z = getday('perp',sym,d,'klines','1m')
    sources = [dict(url=src['url'],sha256=src['sha256'])]
    t = pd.Timestamp(d).value//10**6
    if not len(z):
        key = ('perp',sym,'klines','1m',d[:7])
        r = archive(key)[0]
        sources.append(dict(url=r['url'],sha256=r['sha256']))
        if r['sha256']:
            body = (CACHE/archive_file(key)[0]).read_bytes()
            assert sha(body)==r['sha256']
            z = np.asarray([a[:11] for a in csvzip(body) if t<=int(a[0])<t+DAY],dtype='d')
    info = dict(symbol=sym,date=d,minutes=len(z),unique=0,invalid=0,empty=0)
    if len(z):
        a = z[:,0].astype('i8')
        b = z[:,6].astype('i8')
        assert (a//DAY==t//DAY).all() and (a%60000==0).all()
        info['unique'] = len(np.unique(a))
        valid = ((b-a==59999)&(z[:,2]>=z[:,[1,4]].max(1))&(z[:,3]<=z[:,[1,4]].min(1))&
                 (z[:,3]>0.)&(z[:,5]>=0.)&(z[:,7]>=0.)&(z[:,10]>=0.)&(z[:,10]<=z[:,7]+1.e-6)&
                 (z[:,7]<=z[:,5]*z[:,2]*(1.+1.e-6)+.01)&(z[:,7]>=z[:,5]*z[:,3]*(1.-1.e-6)-.01))
        info.update(invalid=int((~valid).sum()), empty=int((z[:,5]==0).sum()))
        if info['unique']==len(z) and np.all(np.diff(a)>0):
            bucket = ((a-t)//HOUR).astype(int)
            def group(k):
                return np.bincount(bucket,weights=z[:,k],minlength=24)
            volume,quote,buy = group(5),group(7),group(10)
            info.update(o=z[0,1],h=z[:,2].max(),l=z[:,3].min(),c=z[-1,4],
                        quote=quote.sum(),taker=buy.sum(),volume=volume.sum(),trades=z[:,8].sum(),
                        v0=volume[0],v1=volume[1],v2=volume[2])
            for hr in (1,2):
                info['px'+str(hr)] = quote[hr]/volume[hr] if volume[hr]>0 else np.nan
            if (quote>0.).all() and len(z)==1440 and valid.all():
                info['avg'] = (2.*buy/quote-1.).mean()
    return [(sources,info)]


def main(check=False):
    path = TARGET if check else LAB/'cache/round8/minute_probe.csv'
    sample = pd.read_csv(path,na_filter=False)
    work = list(zip(sample.symbol,sample.date))
    assert len(set(work))==len(work)
    print('checking',len(work),'contract days',flush=True)
    found = jobs(work,one,workers=4)
    assert len(found)==len(work)
    sources = {r['url']:r for items,_ in found for r in items}
    sources = [sources[k] for k in sorted(sources)]
    frame = pd.DataFrame([x[1] for x in found],columns=['symbol','date','minutes','unique','invalid','empty']+FIELDS)
    frame = frame.sort_values(['symbol','date']).reset_index(drop=True)
    if check:
        assert sources==load(HERE/'minute_sources.csv')
        pd.testing.assert_frame_equal(frame,pd.read_csv(TARGET,keep_default_na=False,na_values=[''],float_precision='round_trip'))
    else:
        write(HERE/'minute_sources.csv',sources)
        frame.to_csv(TARGET,index=False,compression=dict(method='gzip',mtime=0))
    print('minutes',frame.minutes.sum(),'full',(frame.minutes==1440).sum(),'bad',frame.invalid.sum(),flush=True)


if __name__ == '__main__':
    main('--check' in sys.argv)
