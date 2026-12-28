"""Independent, fill-based reconstruction for perpetual accounts.

Uses trade units, event times and raw rates. Never reads the simulator's funding
or displayed P&L to construct an amount. All grouping is by UTC time and ID.
"""
from types import SimpleNamespace
from flow8 import np
from ledger import check_orders


def compare(actual, expected, label, tol=2.e-6):
    a, b = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(a, b, atol=tol, rtol=2.e-10, err_msg=label)
    return float(np.max(np.abs(a-b), initial=0.))


def prepare(m):
    """Sort by asset-time to derive hours until settlement, then index by day-asset."""
    if hasattr(m, 'event_map'):
        return
    times = m.dates.astype('i8')*24 + m.hours
    order = np.lexsort((times, m.contracts))
    current = m.contracts[order]
    gap = np.where(np.r_[False, current[1:]==current[:-1]],
                   np.diff(times[order], prepend=0), 1)
    assert gap.min() > 0
    m.length = np.empty(len(order), dtype='i1')
    m.length[order] = np.minimum(gap, 8)
    key = m.dates*m.n + m.s + m.contracts
    m.event_map = np.argsort(key, kind='stable').astype('i')
    m.boundary = np.r_[0,np.cumsum(np.bincount(key, minlength=m.n*m.t), dtype='i')].astype('i')


def settlements(m, keys, before, cut, post, fund):
    first, end = m.boundary[keys], m.boundary[keys+1]
    count = end-first
    cell = np.repeat(np.arange(len(keys)), count)
    rel = np.arange(len(cell)) - np.repeat(np.cumsum(count)-count, count)
    src = m.event_map[first[cell]+rel]
    h = m.hours[src]
    q = np.where(h<=1, before[cell], np.where(h==2,cut[cell],post[cell]))
    active = q != 0.
    cell, src, h, q = (x[active] for x in (cell,src,h,q))
    rate, px = m.fee[src], m.settle[src]
    limit = .001*m.length[src].astype(float)/8.
    raw = -q*rate*px
    if fund == 'base':
        amount = raw
    elif fund == 'cap':
        amount = np.minimum(raw, np.abs(q)*px*limit)
    elif fund == 'none':
        amount = raw*0.
    elif fund == 'debit':
        amount = np.minimum(0., raw)
    elif fund == 'half':
        amount = np.minimum(raw, raw*.5)
    elif fund == 'stress':
        amount = np.minimum(raw*1.5, raw*.5)
    elif fund == 'direct':
        amount = np.where(m.est[src]==0, raw, np.minimum(0.,raw))
    else:
        raise ValueError(fund)
    assert np.isfinite(amount).all()
    return SimpleNamespace(cell=cell, src=src, hour=h.astype('i'), units=q, raw=raw,
                           amount=amount, rate=rate, px=px, limit=limit, estimated=m.est[src])


def inventory(m, days, trades):
    n = len(days)
    offset = m.idx.get_loc(days.index[0])
    tx = m.idx.get_indexer(trades.time)-offset
    j, inv = np.unique(trades.id.to_numpy(), return_inverse=True)
    loc = tx*len(j)+inv
    delta = trades.units.to_numpy()
    step = m.rules[j, 1]
    session = trades.session.to_numpy(dtype='i')
    assert set(session) <= {0,1,2} and j.min()>=m.s
    assert np.array_equal(session==0, trades.kind.to_numpy()==2)
    assert not trades.duplicated(['time','session','id']).any()
    def flow(mask):
        return np.bincount(loc, weights=delta*mask, minlength=n*len(j)).reshape(n,-1)
    def snap(a):
        a[np.abs(a)<.0001*step[None,:]] = 0.
        return a
    pos = snap(flow(1.).cumsum(0))
    open_qty = np.vstack([np.zeros((1,len(j))),pos[:-1]])
    pre = snap(open_qty + flow(session==0))
    cut = snap(pre + flow(session==1))
    check = np.where(session==0, pre[tx,inv], np.where(session==1,cut[tx,inv],pos[tx,inv]))
    unit_err = compare((check-trades.position.to_numpy())/step[inv], 0., 'position after fill', .001)
    assert ((pre*cut>=0.) & (np.abs(cut)<=np.abs(pre)+step[None,:]*.0001)).all()
    assert ((cut*pos>=0.) & (np.abs(cut)<=np.abs(pos)+step[None,:]*.0001)).all()
    t, c = np.nonzero((open_qty!=0.) | (pos!=0.))
    keys = (t+offset)*m.n+j[c]
    address = (tx+offset)*m.n+j[inv]
    cell = np.searchsorted(keys,address)
    assert np.array_equal(keys[cell], address)
    return SimpleNamespace(t=t, j=j[c], g=t+offset, keys=keys, tx=tx, cell=cell, session=session,
          before=open_qty[t,c], pre=pre[t,c], cut=cut[t,c], post=pos[t,c], unit_err=unit_err)


def verify_targets(m, plan, days, ledger, eq, gate, lag, minimum=5., halt_days=None):
    a, b = plan
    slot = m.idx.get_indexer(days.index)
    sig = slot-lag
    active = slot>=slot[0]+lag-2
    if halt_days is not None:
        active &= ~halt_days[slot]
        assert not halt_days[slot[ledger.tx[ledger.session!=0]]].any()
    assert np.array_equal(active, days.decision.to_numpy()>0.)
    mask = (b[sig] != 0.) & active[:, None]
    chosen = a[sig][mask]
    t = np.nonzero(mask)[0]
    goal = b[sig][mask]
    open_px = m.fo.to_numpy()[slot[t],chosen-m.s]
    lots = m.rules[chosen,1]
    required = np.maximum(minimum, m.rules[chosen,0])
    with np.errstate(divide='ignore',invalid='ignore'):
        n = np.floor(np.abs(goal)*eq[t]/open_px/lots+1.e-8)
        worth = n*lots*open_px
    passed = (n>0)&(worth>=required-1.e-8)
    add = lambda v: np.bincount(t,weights=v,minlength=len(eq))
    target = add(np.abs(goal))
    compare(target, days.target, 'ex-ante gross target')
    valid_long = add((goal>0)&passed)
    valid_short = add((goal<0)&passed)
    compare(valid_long,days.valid_long,'long minimum')
    compare(valid_short,days.valid_short,'short minimum')
    withdraw = gate & (target>0)&((valid_long==0)|(valid_short==0))
    assert np.array_equal(withdraw,days.blocked.to_numpy()>0)
    assert not withdraw[ledger.tx[ledger.session==2]].any()
    if (ledger.session==2).any():
        k = ledger.keys[ledger.cell[ledger.session==2]]
        sign = ledger.post[ledger.cell[ledger.session==2]]>0
        allowed = (slot[t]*m.n+chosen)*2+(goal>0)
        assert np.isin(k*2+sign, allowed).all()
    return int(mask.sum()), int(passed.sum())


def audit(m, plan, cap, days, trades, tape, fund, *, gate, lag=2, mult=1., **options):
    assert len(trades) and days.nav.min()>0.
    prepare(m)
    h = inventory(m, days, trades)
    t, j, g, tx, cell, sess = h.t, h.j, h.g, h.tx, h.cell, h.session
    n, size = len(days), len(t)
    state = trades.kind.to_numpy()
    forced = state == 2
    units = trades.units.to_numpy()
    price = trades.price.to_numpy()
    costs = trades.cost.to_numpy()
    signed = units*price
    assert np.all((trades.time[~forced]-trades.signal[~forced]).dt.days==lag)
    step = m.rules[j[cell],1]
    assert np.max(np.abs(units/step-np.rint(units/step))) < .001
    minimum = options.get('minimum',5.)
    assert ((abs(signed)+1.e-7>=np.maximum(minimum,m.rules[j[cell],0]))|(sess<2)).all()
    execution = check_orders(m, trades, tape=tape, mult=mult)
    if options.get('participation'):
        assert execution['max_hour_ratio']<=options['participation']+1.e-10
    if options.get('part'):
        assert execution['max_participation']<=options['part']+1.e-10
    loc = j-m.s
    prior = np.nan_to_num(m.mark.to_numpy()[g-1,loc])
    mark = np.nan_to_num(m.mark.to_numpy()[g,loc])
    op = np.nan_to_num(m.fo.to_numpy()[g,loc])
    assert ((prior>0)|(h.before==0)).all() and ((mark>0)|(h.post==0)).all()
    compare(price[forced],prior[cell[forced]],'terminal price')
    compare(costs[forced],options.get('penalty',.05)*abs(signed[forced]),'terminal penalty')
    assert (op[cell[forced]]==0.).all()
    ev = settlements(m,h.keys,h.pre,h.cut,h.post,fund)
    h.ev = ev
    def group(ix, v, count=n):
        return np.bincount(ix, weights=v, minlength=count)
    def by_order(v):
        return group(cell,v,size)
    def by_event(v):
        return group(ev.cell,v,size)
    def daily(v):
        return group(t,v)
    h.credit = by_event(np.maximum(ev.amount, 0.))
    h.debit = by_event(np.maximum(-ev.amount, 0.))
    h.ext_credit = by_event(np.maximum(ev.amount,0.)*(abs(ev.rate)>=ev.limit))
    h.ext_debit = by_event(np.maximum(-ev.amount,0.)*(abs(ev.rate)>=ev.limit))
    h.long_fund = by_event(ev.amount*(ev.units>0.))
    h.short_fund = by_event(ev.amount*(ev.units<0.))
    h.est_credit = by_event(np.maximum(ev.amount,0.)*(ev.estimated>0))
    h.raw_credit = by_event(np.maximum(ev.raw,0.))
    h.raw_debit = by_event(np.maximum(-ev.raw,0.))
    h.income = h.credit-h.debit
    h.fee = by_order(costs*~forced)
    h.damage = by_order(costs*forced)
    h.long_cost = by_order(costs*np.where(sess<2,h.before[cell]>0,h.post[cell]>0))
    h.short_cost = h.fee+h.damage-h.long_cost
    h.asset = h.post*mark
    h.value = h.asset-h.before*prior-by_order(signed)
    exit_price = by_order(units*(prior[cell]-price)*(sess<2))
    entry_price = by_order(units*(mark[cell]-price)*(sess==2))
    stay = h.cut*(mark-prior)
    h.long = np.where(h.before>0.,exit_price+stay,0.) + np.where(h.post>0.,entry_price,0.)
    h.short = np.where(h.before<0.,exit_price+stay,0.) + np.where(h.post<0.,entry_price,0.)
    compare(h.long+h.short,h.value,'long and short decomposition')
    compare(h.long_fund+h.short_fund,h.income,'funding sides')
    h.net = h.value+h.income-h.fee-h.damage
    h.prev = np.r_[cap, cap+np.cumsum(daily(h.net))[:-1]]
    h.nav = h.prev + daily(h.net)
    nav_error = compare(h.nav,days.nav,'net equity')
    fund_error = compare(daily(h.income),days.funding,'settlements')
    compare(daily(h.fee),days.fee,'trading fees')
    compare(daily(h.damage),days.damage,'terminal charges')
    compare(group(tx,abs(signed)*~forced),days.turnover,'turnover')
    compare(daily(np.minimum(h.asset,0.)),-days.perp_short,'short inventory')
    compare(daily(np.maximum(h.asset,0.)),days.perp_long,'long inventory')
    flow = -(signed+costs)
    h.flow = flow
    cash = cap+np.cumsum(group(tx,flow)+daily(h.income))
    compare(cash+daily(h.asset),h.nav,'cash identity')
    f0,f1,f2 = [daily(by_event(ev.amount*(ev.hour==a))) for a in range(3)]
    before = np.r_[cap,cash[:-1]] + f0
    running = np.cumsum(flow)-np.r_[0.,np.cumsum(group(tx,flow))[:-1]][tx]+before[tx]
    running += f1[tx]+f2[tx]*(sess==2)
    cash_error = compare(running[~forced],trades.cash.values[~forced],'cash after order',1.e-5)
    opening = before + daily(h.pre*op)+group(tx,flow*forced)
    compare(opening, days.equity_before,'opening balance')
    wanted, possible = verify_targets(m,plan,days,h,opening,gate,lag,minimum,options.get('halt_days'))
    extreme = h.post*np.where(h.post>0,m.buf[3,g,j],m.buf[4,g,j])
    compare(cash+daily(extreme),days.adverse,'daily stress')
    compare(cash+daily(extreme-.05*abs(extreme)),days.slack,'maintenance')
    h.info = dict(**execution, nav_error=nav_error, cash_error=cash_error, rate_error=fund_error,
           units_error=h.unit_err, orders=len(units), forced=int(forced.sum()), payments=len(ev.amount),
           estimated=int((ev.estimated!=0).sum()), targets=wanted, valid_targets=possible,
           net_cash=h.nav[-1]-cap, gross_price=h.value.sum(), paid=h.debit.sum(),
           received=h.credit.sum(), fee_sum=h.fee.sum(), penalty=h.damage.sum())
    return h
