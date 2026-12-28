"""Scheduled final-week wind-down. Use the round 8 settlement and capacity audit."""
from lab9 import *
from tape9 import hours
from accounts9 import product,MAIN_FUNDS
from ledger8 import prepare


def capacity_data(m):
    base=csv(ROOT/'research/data8/exit_capacity.csv.gz')
    h=csv(IN/'new_hours.csv.gz')
    rows=[]
    for symbol,u in h[h.complete].groupby('symbol'):
        index=u.set_index('time')
        for d in m.idx[-7:]:
            seconds=d.value//10**6
            bars=index.reindex(seconds+HOUR*np.arange(-1,24))
            vol=bars.volume.to_numpy()
            valid=np.isfinite(vol)
            price=np.divide(bars.quote.to_numpy(),vol,out=np.zeros(25),where=vol>0.)
            q=np.minimum(vol[:-1],vol[1:])*.0001
            r=dict(symbol=symbol,time=seconds,complete=int(valid.sum()),amount=bars.quote.iloc[1:].sum())
            for tag,values in [('q',q),('px',price[1:]),('high',bars.h.to_numpy()[1:]),('low',bars.l.to_numpy()[1:])]:
                r.update({tag+str(i):v for i,v in enumerate(values)})
            rows.append(r)
    panel=pd.concat([base,pd.DataFrame(rows)],ignore_index=True)
    assert not panel.duplicated(['symbol','time']).any()
    return panel


def capacity(m, tape, data, positions):
    """Same starting inventory. Compare daily and hourly liquidation, with signed funding."""
    d = pd.DataFrame(positions)
    accounts = d.account.to_numpy()
    j = d['id'].to_numpy()
    table = capacity_data(m)
    t = m.idx.get_indexer(pd.to_datetime(table.time,unit='ms'))-(m.t-7)
    idx = pd.Index(m.symbol).get_indexer('p.'+table.symbol)
    valid = (idx>=m.s)&(t>=0)&(t<7)
    def aligned(tag):
        field = np.zeros((7,m.n,24))
        field[t[valid],idx[valid]] = table.loc[valid,[tag+str(h) for h in range(24)]].values
        return field
    limits, prices, highs, lows = map(aligned, ('q','px','high','low'))
    seen = np.zeros((7,m.n),bool)
    prepare(m)
    recent = m.dates>=m.t-7
    where = (m.dates[recent].astype(int)-(m.t-7), m.s+m.contracts[recent].astype(int),
             m.hours[recent].astype(int))
    payments = np.zeros_like(limits)
    limits_paid = np.zeros_like(limits)
    payments[where] = m.fee[recent]*m.settle[recent]
    limits_paid[where] = .001*m.length[recent].astype(float)/8.*m.settle[recent]
    side = np.sign(d.start.to_numpy())
    modes = data['mode'].to_numpy()[accounts]
    cap_only = modes=='cap'
    free = modes=='none'
    seen[t[valid],idx[valid]] = table.complete.values[valid]==25
    lot = m.rules[j,1]
    result = data.copy()
    group = lambda v: np.bincount(accounts,weights=v,minlength=len(data))
    compare(group(abs(d.start)*m.buf[1,-8,j]),data.pre_exit,'initial unwind notional')
    compare(group(abs(d.finish)*m.buf[1,-1,j]),data.residual,'final unwind notional')
    for label in ('once','all'):
        # Synthetic cash plus marked inventory equals net asset value at start.
        cash = data.pre_nav.to_numpy() - group(d.start*m.buf[1,-8,j])
        proceeds = np.zeros(len(d))
        funding = np.zeros(len(d))
        costs = np.zeros(len(d))
        adverse = np.zeros(len(d))
        fills = np.zeros(len(d))
        inventory = abs(d.start.to_numpy()).copy()
        done = np.full(len(d),-1)
        gaps,forced = np.zeros(len(d),bool),np.zeros(len(d),bool)
        for day in range(7):
            p = m.buf[0,day-7,j]
            forced |= (inventory>0.) & (p<=0.)
            inventory[forced]=0.
            active = (inventory>0.) & (p>0.)
            gaps |= active & ~seen[day,j]
            if label=='once':
                compare(limits[day,j[active],1],tape[1,day-7,j[active]]*.0001,'one-hour quantity limit')
            assert not gaps.any() and not forced.any()
            liq = m.buf[2,day-7,j]
            remaining = np.minimum(.0002*liq/np.maximum(p,1.e-20),m.rules[j,2])
            for hr in range(24):
                # Account for the position just before each hour's reductions.
                signed = -side*payments[day,j,hr]
                signed = np.where(cap_only,np.minimum(signed,limits_paid[day,j,hr]),signed)
                funding += inventory*np.where(free,0.,signed)
                if label=='once' and hr!=1:
                    continue
                budget = np.minimum(inventory,remaining)
                allowed = np.minimum(budget,limits[day,j,hr])
                units = np.minimum(inventory,np.floor(allowed/lot+1.e-8)*lot)
                px = prices[day,j,hr]
                if label=='once':
                    compare(px[active],tape[0,day-7,j[active]],'one-hour execution price')
                # Match the order-size impact model before the hourly cap.
                cost = .0012*(1.+np.minimum(1.,45.*np.sqrt(budget*p/np.maximum(1.,liq))))
                worst = np.where(side>0,lows[day,j,hr],highs[day,j,hr])
                assert (px[units>0.]>0.).all()
                assert (((px-lows[day,j,hr]>=-1.e-7)&(px-highs[day,j,hr]<=1.e-7))|(units==0.)).all()
                proceeds += side*units*px
                costs += cost*units*px
                adverse += units*worst*(side-.0024)
                fills += (units>0.)
                inventory -= units
                inventory[inventory<lot*1.e-6]=0.
                remaining = np.maximum(0.,remaining-units)
                done[(inventory==0.)&(done<0)&~forced]=day*24+hr+1
        if label=='once':
            compare(inventory/lot,abs(d.finish)/lot,'one-hour exit units',.001)
        residual = inventory*m.buf[1,-1,j]
        mark = cash + group(residual*side+funding)
        nav = mark + group(proceeds-costs)
        worst_nav = mark + group(adverse)
        assert np.all(worst_nav<=nav+1.e-6) and (worst_nav>0).all()
        if label=='once':
            compare(nav,data.drain_final,'one-hour unwind account')
            compare(group(costs),data.unwind_fees,'one-hour unwind fees')
            compare(group(funding),data.unwind_funding,'one-hour unwind funding')
            compare(group(fills),data.unwind_fills,'one-hour unwind trades')
        result[label+'_nav'] = nav
        result[label+'_adverse'] = worst_nav
        result[label+'_fees'] = group(costs)
        result[label+'_funding'] = group(funding)
        result[label+'_trades'] = group(fills)
        result[label+'_cagr'] = (nav/data.cap)**(365./data.days)-1.
        result[label+'_adverse_cagr'] = (worst_nav/data.cap)**(365./data.days)-1.
        hours_used = np.zeros(len(data),dtype=int)
        np.maximum.at(hours_used,accounts,done)
        result[label+'_hours'] = np.where(group((done<0)*1.)>0,-1,hours_used)
        result[label+'_residual'] = group(residual)
        result[label+'_missing'] = group(gaps)
        result[label+'_forced'] = group(forced)
        d[label+'_left'] = residual
        d[label+'_hours'] = done
    assert (result.all_residual<=result.residual+1.e-6).all()
    d['symbol'] = np.array(m.symbol)[j]
    d = d.join(data[['name','cap','mode','period']],on='account')
    write('exit_inventory.csv.gz',d.drop(columns=['id','account']))
    return result



def main():
    m,r,pools,books=load_locked()
    tape=hours(m)
    rows,positions=[],[]
    for fund in MAIN_FUNDS:
        mode=fund
        # The horizon is known at inception. For this sensitivity test only,
        # withdraw all targets for the last seven trading days. No price
        # assumed for residual inventory other than the original mark.
        end = m.idx.get_loc(SPANS['whole'][1])
        stop = end-6-2
        flat = {}
        for k,(ids,w) in books.items():
            w2 = w.copy()
            w2[stop:] = 0.
            flat[k] = (ids,w2)
        with scenario(m,tape,fund):
            for name,cap,period in product(ALL,(CAP,),MAIN):
                v = run(m,books,name,period,cap,tape=tape,mode='array')
                stats, daily, j = run(m,flat,name,period,cap,tape=tape,mode='full')
                z = daily.to_numpy()
                if len(j):
                    old = j[j.time<=m.idx[end-7]].groupby('id').position.last()
                    final = j.groupby('id').position.last()
                    positions.extend(dict(account=len(rows),id=k,start=x,finish=final.loc[k])
                                     for k,x in old.items() if x!=0.)
                assert np.array_equal(v[:-7],z[:-7]) and (z[-7:,16]==0).all()
                assert not z[:,11].any()
                inventory = z[-7:,2:4].sum(axis=1)
                sold = np.flatnonzero(inventory<1.e-8)
                if len(sold):
                    assert (inventory[sold[0]:]<1.e-8).all()
                # Upper end of the ordinary fee range, applied to all marked
                # positions. No promise of capacity at the closing mark.
                est = v[-1,0]-.0024*(v[-1,2]+v[-1,3])
                cagr = lambda cash:(cash/cap)**(365./len(v))-1.
                rows.append(dict(mode=mode,name=name,cap=cap,period=period,final=v[-1,0],
                         cagr=cagr(v[-1,0]),exposure=v[-1,2]+v[-1,3],fee_only=cagr(est),
                         pre_exit=z[-8,2]+z[-8,3],pre_nav=z[-8,0],days=len(v),unwind_funding=z[-7:,5].sum(),
                         drain_final=z[-1,0],drain_cagr=cagr(z[-1,0]),
                         days_to_zero=0 if z[-8,2]+z[-8,3]<1.e-8 else int(sold[0]+1) if len(sold) else -1,
                         residual=inventory[-1],unwind_fees=z[-7:,4].sum(),unwind_miss=int(z[-7:,23].sum()),
                         unwind_fills=int(z[-7:,6].sum()),unwind_clips=int(z[-7:,24].sum())))
        print('checked scheduled exit',mode,flush=True)
    data = pd.DataFrame(rows)
    review=csv(OUT/'accounts.csv.gz').query('path=="hourly" and test=="ordinary"').set_index(['fund','name','period'])
    compare(data.cagr,review.loc[pd.MultiIndex.from_frame(data[['mode','name','period']]),'cagr'],'closing balance')
    data = capacity(m,tape,data,positions)
    write('closeout.csv.gz',data)


if __name__ == '__main__':
    main()
