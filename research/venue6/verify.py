"""Offline cross-checks for the Bybit transfer and all tabulated venue comparisons."""
from pathlib import Path
import pandas as pd
import numpy as np
from urllib.parse import urlsplit
HERE=Path(__file__).resolve().parent
def read(name):return pd.read_csv(HERE/(name+'.csv'))
def check():
    a=read('annual');z=read('results');r=read('risk');p=read('prefix');s=read('sample')
    assert len(z)==1890 and len(p)==126 and p.max_error.max()<=1.e-10
    assert z.groupby(['venue','rule','cap']).size().eq(5).all()
    assert z.groupby(['venue','rule','case']).size().eq(3).all()
    assert not z.duplicated(['venue','rule','case','cap']).any()
    assert not z.isna().any().any()
    good=z.query("case=='normal' and ruin==0")
    assert len(good)==len(r)==len(a)/2
    key=['venue','rule','cap']
    vals=good.set_index(key)
    np.testing.assert_allclose(vals.final.reindex(a.groupby(key).end.last().index),a.groupby(key).end.last(),atol=1.e-6)
    np.testing.assert_allclose(a.end-a.start,a.spot+a.long+a.short-a.allfees,atol=1.e-6)
    np.testing.assert_allclose((z.final/z.cap)**(365./725)-1,z.cagr,atol=1.e-9)
    assert r.max_error.max()<1.e-6
    assert s.query("kind=='price'").symbol.nunique()==492
    assert s.query("kind=='mark'").symbol.nunique()==492
    c=read('comparison').set_index(['rule','cap'])
    for n in ('240','492'):
        delta=c['pair_by_'+n]-c['pair_bn_'+n]
        np.testing.assert_allclose(delta,c['execution_'+n],atol=1.e-9)
        np.testing.assert_allclose(c['local_'+n]-c['pair_by_'+n],c['localized_'+n],atol=1.e-9)
    src=pd.read_csv(HERE/'inputs/frozen/sources.csv.gz')
    assert set(src.venue_sample)=={'spot','core','extra'}
    assert src.sha256.str.fullmatch('[a-f0-9]{64}').all()
    assert all(urlsplit(url).hostname=='api.bybit.com' for url in src.url)
    print('Bybit checks passed:',len(z),'paths,',len(r),'reconciliations,',len(src),'source pages')
if __name__=='__main__':check()
if __name__=='__main__':
    units=read('aliases')
    assert len(units)==63
    assert np.allclose(units.cagr-units.cagr_unmapped,units.delta)
    sig=read('gate_coverage')
    assert len(sig)==148 and sig.tradable.sum()==29
    assert sig.tradable.eq(sig.qualified.ge(10)).all()
    daily=read('gate_daily')
    assert daily.price.sum()==74134 and daily.stats.sum()==74128 and daily.zero.sum()==5610
    assert daily.valid.sum()==60954
    print('Gate coverage and post hoc unit diagnostics passed.')
