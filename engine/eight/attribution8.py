"""Cash, price, rates, name and date attribution. Never rank by a future profit for trading."""
from itertools import product
from flow8 import np, pd, NAMES, FOUR, MAIN, Book, Lab, locked, write
from execution8 import sessions, scenario, run
from ledger8 import audit, prepare, compare
from accounts8 import ALL, FOLLOW

FIELDS = ('long short credit debit fee damage long_cost short_cost long_fund short_fund '
          'value income net ext_credit ext_debit est_credit raw_credit raw_debit').split()


def decompose(m, days, h, tags):
    days_count = len(days)
    annual = 365./days_count
    time, contract = h.t, h.j
    symbols = np.array(m.symbol)
    ev = h.ev
    d = h.nav/h.prev-1.
    log = np.log1p(d)
    # Exact additive log contribution. Even when total P&L is near zero,
    # use the continuous limit log(1+r)/r -> 1.
    scale = np.divide(log, d, out=np.ones_like(d), where=d!=0.) / h.prev * annual
    def agg(v):
        return np.bincount(contract, weights=v, minlength=m.n)
    active = np.unique(contract)
    def by_symbol(v):
        return agg(v)[active]
    def by_day(v):
        return np.bincount(time,weights=v,minlength=days_count)
    cash = {k:getattr(h,k) for k in FIELDS}
    cash['price_after'] = h.value-h.fee-h.damage
    cash['long_net'] = h.long + h.long_fund - h.long_cost
    cash['short_net'] = h.short + h.short_fund - h.short_cost
    compare(cash['long_net']+cash['short_net'],h.net,'long & short contributions')
    logs = {'log_'+k:v*scale[time] for k,v in cash.items()}
    compare(logs['log_net'].sum(),np.log(h.nav[-1]/h.prev[0])*annual,'additive log growth')
    values = {**cash,**logs}
    info = {**tags, 'days':days_count, 'final':h.nav[-1],
            'cagr':(h.nav[-1]/h.prev[0])**annual-1., **{k:v.sum() for k,v in values.items()}}
    coins = pd.DataFrame(dict(symbol=np.char.replace(symbols[active],'p.',''),
               held=by_symbol(h.post!=0).astype(int),
               long_days=by_symbol(h.post>0).astype(int),short_days=by_symbol(h.post<0).astype(int),
               **{k:by_symbol(v) for k,v in values.items()}))
    coins = coins.sort_values(['log_net','symbol'], ascending=[False,True]).reset_index(drop=True)
    coins['rank'] = np.arange(1,len(coins)+1)
    group = coins.symbol.isin(FOUR)
    info.update(dict(names=len(coins), net_four=coins.loc[group,'net'].sum(),
             positive_names=int((coins.log_net>0).sum()), sum_wins=coins.log_net.clip(lower=0.).sum(),
             log_four=coins.loc[group,'log_net'].sum(),log_fee_four=coins.loc[group,'log_income'].sum(),
             log_price_four=coins.loc[group,'log_price_after'].sum(),
             long_mean=np.mean(days.perp_long.to_numpy()/h.prev),short_mean=np.mean(days.perp_short.to_numpy()/h.prev),
             long_count=int((h.post>0.).sum())/len(days),short_count=int((h.post<0.).sum())/len(days),
             mean_largest_long=mean_leader(time,h.asset/h.prev[time],days_count),
             mean_largest_short=mean_leader(time,-h.asset/h.prev[time],days_count),
             peak_largest_long=(h.asset/h.prev[time]).max(), peak_largest_short=(-h.asset/h.prev[time]).max()))
    for n in (1,4,10):
        info[f'best{n}_dates'] = np.sort(log)[-n:].sum()*annual
        info[f'worst{n}_dates'] = np.sort(log)[:n].sum()*annual
        info[f'best{n}_names'] = coins.log_net.iloc[:n].sum()
        info[f'best{n}_price'] = coins.log_price_after.nlargest(n).sum()
    pos = coins.log_net.clip(lower=0.).to_numpy()
    info['positive_hhi'] = (pos**2).sum()/max(1.e-30,pos.sum()**2)
    info['best_names'] = '|'.join(coins.symbol[:4])
    info['best_price'] = '|'.join(coins.nlargest(4,'log_price_after').symbol)
    info['best_fund'] = '|'.join(coins.nlargest(4,'log_income').symbol)
    p = int(np.argmax(d))
    info['best_date'], info['best_return'] = days.index[p].date(), d[p]
    p = int(np.argmin(d))
    info['worst_date'], info['worst_return'] = days.index[p].date(), d[p]
    high = np.sort(ev.amount[ev.amount>0.])[::-1]
    info['events'], info['paid_events'], info['received_events'] = len(ev.amount),int((ev.amount<0).sum()),len(high)
    for count in (1,10,100):
        info[f'top{count}_received'] = high[:count].sum()
    band = np.searchsorted([.0001,.001,.01],abs(ev.rate)/ev.limit*.001,side='right')
    rates = []
    for i, label in enumerate(('under1','1to10','10to100','over100')):
        for side, side_mask in [('long',ev.units>0),('short',ev.units<0)]:
            indices = np.flatnonzero((band==i)&side_mask)
            money = ev.amount[indices]
            norm = scale[time[ev.cell[indices]]]
            rates.append(dict(**tags, side=side, bps=label, events=len(indices),
                         credit=np.maximum(0.,money).sum(),debit=np.maximum(0.,-money).sum(),
                         net=money.sum(),log_income=(money*norm).sum(),estimated=(ev.estimated[indices]>0).sum()))
    assert np.isclose(sum(row['net'] for row in rates),h.income.sum())
    capture = tags['name'] in FOLLOW and tags['period'] in ('whole','late')
    daily = events = None
    if capture:
        daily = pd.DataFrame(dict(date=days.index, nav=h.nav, day_return=d, log_net=log*annual,
                  **{k:by_day(cash[k]) for k in ('long','short','credit','debit','fee','damage','long_fund',
                   'short_fund','long_cost','short_cost','ext_credit','ext_debit','net')})).assign(**tags)
        # Just the largest settlements on each side for review. The totals above
        # and the ledger reconciliation always use all events.
        ix = np.argsort(ev.amount,kind='stable')
        ix = np.unique(np.r_[ix[:20],ix[-20:]])
        ix = ix[ev.amount[ix]!=0.]
        events = pd.DataFrame(dict(date=days.index[time[ev.cell[ix]]], hour=ev.hour[ix],
                       symbol=symbols[contract[ev.cell[ix]]], quantity=ev.units[ix],mark=ev.px[ix],
                       rate=ev.rate[ix],hours=m.length[ev.src[ix]],estimated=ev.estimated[ix],
                       amount=ev.amount[ix])).assign(**tags)
    keep = ('symbol rank held long_days short_days net value credit debit fee damage '
            'log_net log_price_after log_income log_long_net log_short_net log_ext_credit').split()
    return info, coins[keep].assign(**tags), rates, daily, events


def mean_leader(t, values, n):
    largest = np.zeros(n)
    np.maximum.at(largest,t,values)
    return largest.mean()


def main():
    m = Book()
    base, drop, _, _ = locked(Lab(m))
    tape = sessions(m)
    prepare(m)
    stats, assets, bands, curves, events = [], [], [], [], []
    for fund in ('base','cap','none'):
        with scenario(m,tape,fund):
            for pool, plans in [('base',base),('exclude4',drop)]:
                for name, period in product(ALL, MAIN):
                    v, y, j = run(m,plans,name,period,tape=tape,mode='full')
                    assert v['ruin']==0 and len(j)
                    h = audit(m,plans[name],1000,y,j,tape,fund,gate=name in NAMES)
                    row, coins, rates, path, largest = decompose(m,y,h,dict(name=name,period=period,pool=pool,fund=fund))
                    stats.append(row)
                    assets.append(coins)
                    bands.extend(rates)
                    if path is not None:
                        curves.append(path)
                        events.append(largest)
                print('reconciled',pool,fund,len(stats),flush=True)
    write('contribution.csv',stats)
    write('by_asset.csv.gz',pd.concat(assets,ignore_index=True))
    write('rate_bands.csv.gz',bands)
    write('daily_pnl.csv.gz',pd.concat(curves,ignore_index=True))
    write('tail_payments.csv.gz',pd.concat(events,ignore_index=True))


if __name__ == '__main__':
    main()
