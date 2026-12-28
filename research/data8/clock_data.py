"""One statistic per exchange hour, before any asset selection or P&L.

The 7th round's URL lists and raw archives are the source. Extraction is
optional. The signed day summaries are sufficient to rerun all experiments.
"""
from pathlib import Path
import sys
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/data7'))
from hours import getbartape, IN, HOUR, DAY, END
HERE=ROOT/'research/data8'
TARGET=HERE/'inputs'/'clock.npz'
FIELDS='time rows valid quote taker avg peak_share'.split()


def sources():
    frames=[]
    for key in ['hours_core', 'hours_priority', 'hours_dec','add_hours']:
        frame=pd.read_csv(IN/(key+'_sources.csv'),na_filter=False)
        frames.append(frame[(frame.side=='perp') & (frame.kind=='klines') & (frame.step=='1h')])
    d=pd.concat(frames,ignore_index=True)
    d=d[d.sha256!=''].sort_values(['symbol','month'])
    assert not d.duplicated(['symbol','month']).any()
    return d.to_dict('records')


def parse(src):
    # getbartape verifies the SHA-256 of the response, including the REST tail.
    records=getbartape(src)
    if not records:
        return np.empty((0,len(FIELDS)))
    z=np.asarray([r[:11] for r in records],dtype='d')
    u=1000 if z[0,0]>=1.e15 else 1
    t=z[:,0].astype('i8')//u
    finish=z[:,6].astype('i8')//u
    assert np.all(t%HOUR==0) and t.max()<END
    assert (t.astype('datetime64[ms]').astype('datetime64[M]')==np.datetime64(src['month'])).all()
    q,b=z[:,7],z[:,10]
    vol=z[:,5]
    ok=((finish-t==HOUR-1)&(q>0)&(b>=0)&(b<=q)&(vol>0)&(z[:,3]>0)&
        (z[:,2]>=z[:,[1,4]].max(axis=1))&(z[:,3]<=z[:,[1,4]].min(axis=1))&
        (q>=vol*z[:,3]*(1.-1.e-6)-.01)&(q<=vol*z[:,2]*(1.+1.e-6)+.01))
    # Duplicate records never contribute to a complete day.
    _,code,counts=np.unique(t,return_inverse=True,return_counts=True)
    ok &= counts[code]==1
    x=t//DAY
    days,grp,N=np.unique(x,return_inverse=True,return_counts=True)
    add=lambda a: np.bincount(grp,weights=a)
    peak=np.zeros(len(days));np.maximum.at(peak,grp,q)
    hourly=np.divide(2.*b-q,q,out=np.zeros(len(q)),where=ok)
    return np.column_stack([days*DAY,N,add(ok),add(q),add(b),add(hourly)/24,peak/np.maximum(1.,add(q))])


def main():
    src=sources()
    print('monthly and tail tapes',len(src),flush=True)
    rows=[];names=[]
    with ProcessPoolExecutor(3) as pool:
        for i,(job,d) in enumerate(zip(src,pool.map(parse,src,chunksize=20))):
            if i%2500==0:print('parsed',i,job['symbol'],job['month'],flush=True)
            rows.append(d)
            names.extend([job['symbol']]*len(d))
    names,asset=np.unique(names,return_inverse=True)
    data={name:col for name,col in zip(FIELDS,np.vstack(rows).T)}
    for k in ('rows','valid'):data[k]=data[k].astype('i2')
    data['time']=data['time'].astype('i8')
    data['symbols']=names;data['asset']=asset.astype('i2')
    if '--check' in sys.argv:
        with np.load(TARGET) as ref:
            for k,v in data.items():np.testing.assert_array_equal(v,ref[k])
    else:
        TARGET.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(TARGET,**data)
    print('records',len(asset),'hours',data['rows'].sum(),'valid',data['valid'].sum(),
          'complete',int(((data['valid']==24)&(data['rows']==24)).sum()),
          'sha256',hashlib.sha256(TARGET.read_bytes()).hexdigest())


if __name__=='__main__': main()
