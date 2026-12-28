"""Audit only. Would the locked 80% risk budget have flagged actually fragile days?

This script does not change any selection, size or cash entry. One reading is at
the signal close, the second is at execution-day open before ordinary reductions.
Stress dates are counterfactual vulnerabilities, never labels for retraining.
"""
from flow8 import np,pd,OUT,NAMES,Book,Lab,locked,write,csv
from execution8 import run,scenario,sessions
from accounts8 import FOLLOW
from compare8 import SOURCES
from ledger8 import inventory,compare


def measure(n, t, j, weight, low, high, at):
    """Same lower/upper bounds, two-short shock, maintenance and loss as flow8.budget."""
    assert np.all(at>=0) and np.all(j>=0)
    long = np.maximum(0.,weight)
    short = np.maximum(0.,-weight)
    l, h = low[at,j], high[at,j]
    missing = ~np.isfinite(l+h)
    bad = np.unique(t[missing])
    l = np.where(missing,1.,l)
    h = np.where(missing,1.,h)
    loss = long*(1.-.95*l)+short*(1.05*h-1.)
    total = np.bincount(t,weights=loss,minlength=n)
    stress = np.zeros((n,high.shape[1]))
    stress[t,j] = short*h
    top = np.partition(stress,-2,axis=1)[:,-2:]
    need = total + 5.25*top.sum(1)
    need[bad] = np.nan  # Legacy 7-day books can still target delisted symbols.
    return need, missing


def labels(item):
    result = []
    actual = {'two':item.hitpair.gt(0),'all':item.hitall.gt(0),'single1131':item.hit1131.gt(0)}
    signal = item.signal_need.gt(.80+1.e-10)
    inventory = item.open_need.gt(.80+1.e-10)
    a, b = item.signal_need.isna(), item.open_need.isna()
    for moment,pred,unknown in [('target',signal,a),('inventory',inventory,b),
                                ('either',signal|inventory,(a|b)&~(signal|inventory))]:
        for kind, danger in actual.items():
            result.append(dict(moment=moment,shock=kind,days=len(item),alerts=int(pred.sum()),
                   flagged=int((danger&pred).sum()),stress_days=int(danger.sum()),
                   unknown=int(unknown.sum()),unknown_stress=int((danger&unknown).sum()),
                   unflagged=int((danger&~pred&~unknown).sum()),other_alerts=int((~danger&pred).sum())))
    return result


def main():
    m = Book()
    lab = Lab(m)
    base, drop, grid, alt = locked(lab)
    low, high = lab.bounds
    tape = sessions(m)
    scores = csv(OUT/'margin_paths.csv.gz',parse_dates=['date'])
    paths, reports = [], []
    for pool,fund,mode in SOURCES:
        books,panels = (base,grid) if pool=='base' else (drop,alt)
        with scenario(m,tape,fund):
            for name in FOLLOW:
                s,y,j = run(m,books,name,'whole',tape=tape,mode='full')
                frame = scores[(scores.pool==pool)&(scores.fund==fund)&(scores.name==name)].copy()
                assert np.array_equal(frame.date,y.index)
                compare(frame.nav,y.nav,'monitor did not change account')
                n = len(y)
                d = m.idx.get_indexer(y.index)
                ids,w = books[name]
                t,k = np.nonzero(w[d-2])
                signal,bad = measure(n,t,ids[d[t]-2,k]-m.s,w[d[t]-2,k],low,high,d[t]-2)
                missing = np.full(n,'',dtype=object)
                for r,b in zip(t[bad],ids[d[t[bad]]-2,k[bad]]):
                    missing[r] += ('|' if missing[r] else '')+m.symbol[b]
                if name in NAMES:
                    key,r = name.rsplit('_',1)
                    x = panels[key]
                    scale = dict(full=1.,risk=x.scale,flat=x.fixed)[r]
                    compare(signal,(x.need*scale)[d-2],'target monitor vs original rule')
                # After the opening settlement and any forced exit. The current
                # opening quote and the last closed day's ranges are available.
                h = inventory(m,y,j)
                active = h.pre!=0.
                t,asset = h.t[active],h.j[active]
                value = h.pre[active]*m.buf[0,d[t],asset]/y.equity_before.to_numpy()[t]
                opening,unknown = measure(n,t,asset-m.s,value,low,high,d[t]-1)
                held = np.full(n,'',dtype=object)
                for r,b in zip(t[unknown],asset[unknown]):
                    held[r] += ('|' if held[r] else '')+m.symbol[b]
                item = frame[['name','pool','fund','date','hitpair','hitall','hit1131']].assign(
                    mode=mode,signal_need=signal,open_need=opening,missing_target=missing,missing_inventory=held,
                    signal_date=m.idx[d-2],last_complete=m.idx[d-1])
                paths.append(item)
                for period,subset in [('whole',item),('late',item[item.date>='2025-01-01'])]:
                    for v in labels(subset):
                        reports.append(dict(mode=mode,name=name,period=period,**v))
        print('Checked stress alerts',mode,flush=True)
    write('risk_monitor.csv.gz',pd.concat(paths,ignore_index=True))
    write('risk_alerts.csv',reports)


if __name__ == '__main__':
    main()
