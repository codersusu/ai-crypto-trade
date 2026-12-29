"""Round 12. Freeze the six order programmes and the complete treatment family before replay."""
from pathlib import Path
import sys
import json
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'engine/elevenb'))
import plan11b as old
from base11 import Day, Signals, sha, digest, read, put, IN, lag, STAGES, CAP, record, ymd

REG='0d2f70d669efec43b6319e1d15235f0338cc64ee'
ANCHOR='9a5616cc3bd33467616e340dc0eff401ba63b0a2'
DEST=ROOT/'results/round12'
DEST.mkdir(exist_ok=True,parents=True)
FROZEN=DEST/'plan.json'
PRIOR=ROOT/'results/round11b'
PREVIOUS={'C':'C','E':'E','F':'residual_outside_B','L':'residual_outside_L',
          'CF':'mix_residual_outside_B','CL':'mix_residual_outside_L'}
BOOKS=tuple(PREVIOUS)
LEVELS={'x075':.75,'base':1.,'x125':1.25,'x150':1.50,'x200':2.,'x300':3.,'x500':5.}
FOCUS=('x150','x200','strong','guard')
EVERY=('base','x150','x200','guard')
SEED12=120029


@dataclass(frozen=True)
class Case:
    book:str
    rule:str
    ceiling:float

    @property
    def name(self):
        return self.book+'_'+self.rule


def programmes():
    limits={k:max(v,1.) for k,v in LEVELS.items()}
    limits.update(dial=3.,u150=1.,u200=1.,u300=1.,long150=1.5,short150=1.5,
                  strong=2.,weak=2.,calm=2.,guard=1.,guard2=1.)
    return [Case(b,k,v) for b in BOOKS for k,v in limits.items()
            if b!='L' or k not in ('long150','short150')]


CASES={c.name:c for c in programmes()}
assert len(CASES)==106


def spread(mat,ids,w):
    # No imputation for an unobserved, delisted or unscored member.
    x=mat[np.arange(len(ids))[:,None],ids]
    assert (w[ids<0]==0.).all()
    def leg(side):
        z=np.maximum(w*side,0.)
        den=z.sum(1)
        return (np.where(z>0,x,0.)*z).sum(1)/np.where(den>0,den,np.nan)
    return leg(1)-leg(-1)


def prior_median(x):
    return pd.Series(x).shift().rolling(365,min_periods=90).median().to_numpy()


def observations(m):
    # Compute only the residual programme with the previous selection and batching functions.
    # Check its exact signed and positive-only targets against the previously published hashes.
    s=Signals(m)
    features=old.factors(m,s)
    raw=next(x for code,x,_,_ in old.signals(m,s,features,'outside') if code=='residual')
    f=old.batches(raw,7)
    core=np.zeros_like(f)
    i,w=m.core['C']
    np.add.at(core,(np.arange(m.t)[:,None],i),w)
    q={**m.core}
    for b,x in [('F',f),('L',np.maximum(f,0.))]:
        q[b]=old.compact(x)
        q['C'+b]=old.compact(.8*core+.2*x)
    if m.date[-1]==pd.Timestamp(STAGES['whole'][1]):
        saved=json.loads(old.FROZEN.read_text())
        for b in ('F','L','CF','CL'):
            assert saved['plans'][PREVIOUS[b]]==digest(*q[b]),b
    fields={}
    for b in ('C','E','F'):
        z=spread(features['residual'] if b=='F' else s.flow,*q[b])
        ref=prior_median(z)
        fields[b]=z
        fields[b+'_prior']=ref
        fields[b+'_strong']=(z>0.)&(z>ref)
    vol=s.vol[:,np.flatnonzero(m.symbols=='BTC').item()]
    fields.update(vol=vol,vol_prior=prior_median(vol))
    fields['calm']=vol<fields['vol_prior']
    return q,pd.DataFrame(fields,index=m.date)


def gate(b):
    return 'F_strong' if b in ('F','L') else 'E_strong' if b=='E' else 'C_strong'


def build(c,ix,decisions):
    ids,w=ix
    r=c.rule
    if r in LEVELS:z=w*LEVELS[r]
    elif r=='dial':z=w.copy()
    elif r in ('u150','u200','u300'):z=w*LEVELS['x'+r[1:]]
    elif r in ('long150','short150'):
        z=np.where((w>0 if r=='long150' else w<0),1.5*w,w)
    else:
        high=decisions['calm' if r=='calm' else gate(c.book)].to_numpy()
        if r=='weak':high=~high
        if r=='guard2':high=np.ones_like(high)
        assert r in ('strong','weak','calm','guard','guard2')
        z=w*(1.+high[:,None])
        if r in ('guard','guard2'):
            buy=np.clip(z,0.,.15)
            sell=np.clip(-z,0.,.05)
            z=buy-sell*(.30/np.maximum(sell.sum(1,keepdims=True),.30))
            assert np.maximum(-z,0.).sum(1).max()<=.30000001
    assert np.isfinite(z).all() and (z[ids<0]==0.).all() and (z*w>=0.).all()
    return ids,np.ascontiguousarray(z,dtype='d')


def inputs():
    files=(IN/'calendar.npz',IN/'hours.npz',old.BEAR,old.FROZEN,
           ROOT/'research/data10/simulation.json',ROOT/'engine/eleven/trader11.cpp',
           PRIOR/'accounts.csv.gz',PRIOR/'nav.csv.gz')
    data={str(f.relative_to(ROOT)):sha(f) for f in files}
    previous=json.loads(old.FROZEN.read_text())
    for k,f in zip(('calendar','hours','market'),files[:3]):
        assert data[str(f.relative_to(ROOT))]==previous[k]
    return data


def prepare(m,prefix=False):
    q,info=observations(m)
    roster={}
    plans={}
    for name,c in CASES.items():
        i,v=build(c,q[c.book],info)
        # Signal D first reaches the daily target two UTC dates later.
        plans[name]=(np.ascontiguousarray(lag(i,2,-1),dtype='i'),
                     np.ascontiguousarray(lag(v,2,0.),dtype='d'))
        slab=plans[name][1][m.start:]
        roster[name]=dict(**asdict(c),sha256=digest(i,v),gross=float(np.abs(slab).sum(1).mean()),
            long=float(np.maximum(slab,0.).sum(1).mean()),short=float(-np.minimum(slab,0.).sum(1).mean()))
    for b in BOOKS:
        assert np.array_equal(plans[b+'_base'][1],plans[b+'_dial'][1])
        for r in ('150','200','300'):
            assert np.array_equal(plans[b+'_x'+r][1],plans[b+'_u'+r][1])
    if prefix:
        part=Day('2024-12-31')
        small,partial=observations(part)
        pd.testing.assert_frame_equal(partial,info.iloc[:part.t],check_exact=True)
        for k,c in CASES.items():
            i,v=build(c,small[c.book],partial)
            for x,y in zip((i,v),build(c,q[c.book],info)):
                assert (y[:part.t,x.shape[1]:]==(-1 if x is i else 0)).all()
                np.testing.assert_array_equal(x,y[:part.t,:x.shape[1]])
        print('Truncated through 2024-12-31. All indicators and',len(CASES),'target paths matched.')
    manifest=dict(preregistration=REG,anchor=ANCHOR,inputs=inputs(),roster=roster,
                  decisions=digest(*(info[k].to_numpy() for k in info)),
                  gates={k:int(info[k].iloc[m.start-2:m.t-2].sum()) for k in info if info[k].dtype==bool})
    return plans,info,manifest


def load(m):
    plans,info,frozen=prepare(m)
    assert frozen==json.loads(FROZEN.read_text())
    return plans,info


if __name__=='__main__':
    m=Day()
    _,_,data=prepare(m,prefix=True)
    if '--freeze' in sys.argv and not FROZEN.exists():record('plan.json',data,DEST)
    assert data==json.loads(FROZEN.read_text())
    print('Locked',len(CASES),'programmes. Positive switch counts',data['gates'])
