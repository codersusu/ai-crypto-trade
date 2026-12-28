"""Worst hourly collateral on actual positions, including any subset of session fills."""
from flow8 import np, pd, DATA, IN
from hourly import recover_bounds
from ledger8 import compare


def frozen(m):
    arrays = []
    for where in (DATA/'bounds.npz', DATA/'risk_bounds.npz', IN/'marks.npz'):
        with np.load(where) as d:
            assert d['symbols'].tolist()==m.symbol
            arrays.append((d['keys'],d['lo'],d['hi']))
    recover_bounds(m, arrays[0])
    keys, lo, hi = [np.concatenate(v) for v in zip(*arrays)]
    order = np.argsort(keys)
    assert np.all(np.diff(keys[order])>0) and np.all(lo>0.) and np.all(hi>=lo)
    return keys[order], lo[order], hi[order]


def margin(m, h, cap, days, bounds, capture=False):
    """Conservative per-cell bound. A better fill path cannot make this bound worse."""
    index, low, high = bounds
    use = np.flatnonzero((h.pre!=0.) | (h.cut!=0.) | (h.post!=0.))
    keys = h.keys[use]
    rows = np.searchsorted(index, keys).clip(max=len(index)-1)
    ok = index[rows]==keys
    lo, hi = low[rows], high[rows]
    j, t = h.j[use], h.t[use]
    if not ok.all():
        # Missing hourly data are charged the full adverse daily range.
        lo[~ok] = m.buf[3,h.g[use[~ok]],j[~ok],None]
        hi[~ok] = m.buf[4,h.g[use[~ok]],j[~ok],None]
    assert (lo>0).all() and (hi>=lo).all()
    ev = h.ev
    matched = np.searchsorted(use, ev.cell)
    assert np.array_equal(use[matched], ev.cell)
    p = ev.px
    outside = (p>1.001*hi[matched,ev.hour]) | (p<.999*lo[matched,ev.hour])
    hi[matched,ev.hour] = np.maximum(hi[matched,ev.hour], p)
    lo[matched,ev.hour] = np.minimum(lo[matched,ev.hour], p)
    n = len(days)
    def hours(k, hr, v):
        return np.bincount(k*24+hr,weights=v,minlength=n*24).reshape(n,24)
    def total(v):
        return np.bincount(t,weights=v,minlength=n)
    funds = hours(t[matched], ev.hour, ev.amount)
    credit = hours(t[matched], ev.hour, np.maximum(ev.amount,0.))
    spent = hours(h.tx, h.session, h.flow)
    cash = cap+np.cumsum(funds+spent).reshape(n,24)
    compare(cash[:,-1]+np.bincount(h.t,weights=h.asset,minlength=n), days.nav, 'hourly cash')
    slack = np.full((n,24),np.nan)
    lower = np.full_like(slack,np.nan)
    leader = np.zeros_like(slack)
    pair = np.zeros_like(slack)
    total_short = np.zeros_like(slack)
    extra = np.zeros_like(slack)
    largest = np.full_like(slack,-1,dtype='i')
    ids = np.arange(len(use))
    for hour in range(24):
        def exposure(units):
            q = units[use]
            return q*np.where(q>0.,.95*lo[:,hour],1.05*hi[:,hour])
        def gross(v):
            return np.where(v>0,v/.95,-v/1.05)
        end = exposure(h.pre if hour==0 else h.cut if hour==1 else h.post)
        occupied = gross(end)
        risk = np.maximum(-end,0.)
        balance = cash[:,hour] + total(end)
        worst = balance - credit[:,hour]
        if hour in (1,2):
            start = exposure(h.pre if hour==1 else h.cut)
            previous = cash[:,hour] - spent[:,hour] + total(start)
            adjustment = end-start
            mask = h.session==hour
            k = np.searchsorted(use,h.cell[mask])
            assert np.array_equal(use[k],h.cell[mask])
            adjustment[k] += h.flow[mask]
            compare(previous+total(adjustment),balance,'session totals')
            # Each order is linear in quantity until it reaches its reported size.
            # Sum all adverse changes but none of the favorable changes.
            worst = previous+total(np.minimum(adjustment,0.))-credit[:,hour]
            balance = np.minimum(balance,previous)
            occupied = np.maximum(occupied,gross(start))
            risk = np.maximum(-start,risk)
        active = total(occupied)>0
        assert np.all(worst<=balance+1.e-6)
        slack[active,hour],lower[active,hour] = balance[active],worst[active]
        extra[:,hour] = .05*total(occupied)
        # Risk includes 1.05 times the high notional. Keep a second equal high.
        first = np.zeros(n)
        np.maximum.at(first,t,risk)
        top = np.full(n,len(t))
        candidates = ids[(first[t]==risk)&(risk>0.)]
        np.minimum.at(top,t[candidates],candidates)
        leader[:,hour] = first
        largest[:,hour] = np.r_[j,-1][top]
        total_short[:,hour] = total(risk)
        second = np.zeros(n)
        risk[top[top<len(t)]]=0.
        np.maximum.at(second,t,risk)
        pair[:,hour] = first+second
    assert (leader<=pair).all() and (pair<=total_short+1.e-7).all()
    active = np.isfinite(lower)
    breach = lower<=0.
    ten = lower<=extra
    ratio = np.divide(lower,leader,out=np.full_like(lower,np.inf),where=(leader>0.) & active)
    joint = (lower<=5.*pair)&(pair>0.)
    broad = (lower<=2.*total_short)&(total_short>0.)
    rel = lower/h.prev[:,None]
    tight = np.unravel_index(np.nanargmin(rel),rel.shape)
    at = np.unravel_index(np.argmin(ratio),ratio.shape)
    symbol = m.symbol[largest[at]] if largest[at]>=0 else ''
    result = dict(bound_cells=lo.size,uncovered=int((~ok).sum())*24,
                  outside=int(outside.sum()),active_hours=int(active.sum()),
                  breach_hours=int((slack<=0).sum()),partial_breach=int(breach.sum()),
                  breach10=int(ten.sum()),min_partial=float(rel[tight]),
                  partial_date=days.index[tight[0]].date(),partial_hour=int(tight[1]),
                  jump_limit=ratio[at] if np.isfinite(ratio[at]) else np.nan,
                  most_exposed=symbol,jump_date=days.index[at[0]].date() if symbol else '',
                  jump_hour=int(at[1]) if symbol else -1,shock500=int((ratio<=5.).sum()),
                  shock_days500=int((ratio<=5.).any(1).sum()),
                  shock_days1131=int((ratio<=11.31).any(1).sum()),
                  shock_pair_days=int(joint.any(1).sum()),shock_all_days=int(broad.any(1).sum()))
    frame = None
    if capture:
        minimum = np.where(active,rel,np.inf).min(1)
        jump = ratio.min(1)
        frame = pd.DataFrame(dict(date=days.index,nav=h.nav,net_return=h.nav/h.prev-1.,
            active_hours=active.sum(1),slack=np.where(minimum<np.inf,minimum,np.nan),
            jump_limit=np.where(jump<np.inf,jump,np.nan),breach=breach.sum(1),
            hit500=(ratio<=5.).sum(1),hit1131=(ratio<=11.31).sum(1),hitpair=joint.sum(1),
            hitall=broad.sum(1),hit10=ten.sum(1)))
    return result, frame
