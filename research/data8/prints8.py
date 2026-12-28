"""Audit only. After tracing the event sample to minutes, follow conflicts to raw fills."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB/'research/data7'))
from raw_check import one
TARGET = HERE/'print_checks.csv'


def main(check):
    data = pd.read_csv(LAB/'results/round8/tape_review.csv.gz',keep_default_na=False,na_values=[''])
    bad = data.filter(regex='gap').gt(.0001).any(axis=1)
    records = []
    for r in data[bad].itertuples():
        profile = {}
        src,p = one((r.date,r.symbol),minute_profile=profile)[0]
        if p is None:
            raise RuntimeError(src['url'])
        q = profile['amount'].reshape(24,60).sum(1)
        b = profile['buyers'].reshape(24,60).sum(1)
        assert np.isclose(q.sum(),p['quote']) and np.isclose(b.sum(),p['taker'])
        assert p['n']==profile['n'].sum() and (q>0.).all()
        row = dict(symbol=r.symbol,date=r.date,url=src['url'],sha256=src['sha256'],
                   raw=p['n'],holes=p['errors'],reversals=profile['seq_error'],
                   **{k:p[k] for k in ('o','h','l','c','quote','taker','v0','v1','v2','px1','px2')},
                   avg=(2.*b/q-1.).mean())
        records.append(row)
        print(r.symbol,r.date,p['n'],p['errors'],profile['seq_error'],flush=True)
    found = pd.DataFrame(records)
    if check:
        pd.testing.assert_frame_equal(found,pd.read_csv(TARGET,na_filter=False,float_precision='round_trip'))
    else:
        found.to_csv(TARGET,index=False)


if __name__ == '__main__':
    main('--check' in sys.argv)
