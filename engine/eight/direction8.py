"""Forward prices only. No account data, no funding income, no strategy selection."""
from flow8 import np, pd, Book, Lab, locked, MAIN, SPANS, write
from inference8 import BLOCKS, means, interval
from scipy.stats import rankdata


def correlation(x, y, keep):
    def rank(a):
        u = rankdata(np.where(keep, a, np.nan), axis=1, nan_policy='omit')
        return np.nan_to_num(u - (keep.sum(1, keepdims=True) + 1)/2.)
    a, b = rank(x), rank(y)
    scale = np.sqrt((a*a).sum(1)*(b*b).sum(1))
    return np.divide((a*b).sum(1), scale, out=np.full(len(x),np.nan),
                     where=(scale>0)&(keep.sum(1)>=12))


def forward(m, panel, p, k):
    ids, _ = p
    # t indexes decision date. Trade window starts t+2, ends t+2+k.
    t = np.arange(m.idx.get_loc('2021-01-01')-2, m.t-2-k)
    u = panel.ids[t]
    score = panel.score[t]
    valid = np.isfinite(score)
    long = (u[:, :, None] == ids[t, None, :6]-m.s).any(2)
    short = (u[:, :, None] == ids[t, None, 6:]-m.s).any(2)
    on = panel.active[t]
    assert np.array_equal(long.sum(1), on*6) and np.array_equal(short.sum(1), on*6)
    assert not ((long|short)&~valid).any()
    ref = m.fo.to_numpy()[t[:, None]+2, u]
    entered = np.isfinite(ref) & valid
    alive = entered.copy()
    price = np.zeros_like(ref)
    damage = np.zeros_like(ref)
    for lag in range(1, k+1):
        next_open = m.fo.to_numpy()[t[:, None]+2+lag, u]
        prior_mark = m.mark.to_numpy()[t[:, None]+1+lag, u]
        gone = alive & ~np.isfinite(next_open)
        # Missing first open = no position. A later exit uses previous mark
        # and a separate 5% penalty, not a held-to-recovery return.
        price[gone] = prior_mark[gone] / ref[gone] - 1.
        damage[gone] = .05 * prior_mark[gone] / ref[gone]
        alive &= ~gone
    price[alive] = next_open[alive] / ref[alive] - 1.
    assert np.isfinite(price+damage).all()
    def avg(a, mask):
        return np.divide((a*mask).sum(1), mask.sum(1), out=np.full(len(t),np.nan), where=mask.sum(1)>0)
    market = avg(price, entered)
    l, s = avg(price, long & entered), avg(price, short & entered)
    clean = avg(price, long & alive) - avg(price, short & alive)
    realised = avg(price-damage, long) - avg(price+damage, short)
    # Missing or untradable days contribute zero to the unconditional spread.
    ic = correlation(score, price, alive & on[:, None])
    return pd.DataFrame(dict(signal_day=m.idx[t], start=m.idx[t+2], end=m.idx[t+2+k], active=on,
            contracts=valid.sum(1)*on, missing=(valid&~entered).sum(1)*on,
            delisted=(entered&~alive).sum(1)*on, missing_legs=((long|short)&~entered).sum(1),
            delisted_legs=((long|short)&entered&~alive).sum(1), ic=ic, market=np.where(on, market, np.nan),
            long=l, short=s, long_edge=l-market, short_edge=market-s, spread=l-s,
            observed=clean, penalized=realised, all_days=np.nan_to_num(realised)))


def analyze(frames):
    rows, ci, curves = [], [], []
    for (pool, signal, horizon), x in frames.items():
        key = dict(pool=pool, signal=signal, horizon=horizon)
        curves.append(x.assign(**key))
        spans = dict.fromkeys(('whole', 'dev', 'pair1', 'pair2', 'val', 'post', 'late'))
        spans.update({str(i): None for i in range(2021, 2027)})
        for period in spans:
            a, b = SPANS[period] if period in SPANS else (period+'-01-01', period+'-12-31')
            ix = (x.start >= a) & (x.end <= b)
            z = x.loc[ix]
            info = dict(**key, period=period)
            row = dict(**info, days=len(z), dates=int(z.active.sum()), pairs=int(z.ic.count()),
                       **{c:int(z[c].sum()) for c in ('contracts','missing','delisted','missing_legs','delisted_legs')})
            for col in ('ic','market','long','short','long_edge','short_edge','spread','observed','penalized','all_days'):
                row[col] = z[col].mean()
            row['median'] = z.penalized.median()
            row['positive'] = (z.penalized.dropna() > 0).mean()
            row['trimmed'] = z.penalized.clip(*z.penalized.quantile([.01, .99])).mean()
            rows.append(row)
            if period not in MAIN:
                continue
            scope = signal.split('_')[1]
            ref = frames[(pool, 'volume_' + scope, horizon)].loc[ix]
            relative = z.all_days.to_numpy() - ref.all_days.to_numpy()
            for block in BLOCKS:
                entry = dict(**info, block=block, diff=relative.mean())
                for field in ('ic','long_edge','short_edge','penalized'):
                    entry.update(interval(means(z[field], block), field+'_'))
                entry.update(interval(means(relative, block), 'diff_'))
                ci.append(entry)
    write('direction.csv', rows)
    write('direction_ci.csv', ci)
    write('direction_daily.csv.gz', pd.concat(curves, ignore_index=True))


def main():
    m = Book()
    regular, removed, base, drop = locked(Lab(m))
    frames = {}
    for pool, plans, grid in [('base',regular,base), ('exclude4',removed,drop)]:
        for name, panel in grid.items():
            for k in (1, 3, 7):
                frames[(pool,name,k)] = forward(m, panel, plans[name+'_full'], k)
            print(pool, name, flush=True)
    analyze(frames)


if __name__ == '__main__':
    main()
