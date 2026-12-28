"""Additional non-ASCII symbols with known exchange terms, never folded into the locked baseline."""
from histories import *
def main():
    work=[]
    for a in load(IN/'assets.csv'):
        if a['symbol'].isascii() or not int(a['api']):continue
        side=a['side']
        for field in (['klines','markPriceKlines','fundingRate'] if side=='perp' else ['klines']):
            work.append((side,a['symbol'],field))
    result=jobs(work,data,workers=4)
    logs=[];frames={}
    for (side,x,k),s,obs in sorted(result):
        logs+=s
        frames.setdefault(side+'_'+k,[]).extend(obs)
    assert len(result)==len(work)
    write(HERE/'unicode_sources.csv',logs)
    for k,v in frames.items():
        fields='symbol time rate mark' if k.endswith('fundingRate') else 'symbol time o h l c quote taker volume trades'
        z=pd.DataFrame(v,columns=fields.split())
        assert not z.duplicated(['symbol','time']).any() and z.time.max()<END
        print(k,len(z),z.symbol.nunique(),int(z.isna().any(axis=1).sum()),flush=True)
        if k.endswith('fundingRate'):
            assert (z.mark>0).all() and (z.time%HOUR<60000).all()
        elif k.endswith('_klines'):
            z=z[z.quote>0].copy()
            assert (z.taker>=0).all() and (z.taker<=z.quote).all()
            assert (z.quote/z.volume<=z.h*1.00001).all() and (z.quote/z.volume>=z.l*.99999).all()
        store(z,'unicode_'+k)
if __name__=='__main__':main()
