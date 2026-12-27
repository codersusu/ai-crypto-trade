"""Read-only, offline stress replay on historic exposed positions. No portfolio optimization or trading."""

from pathlib import Path
import pandas as pd
import numpy as np

P = Path(__file__).resolve().parent


def read(n, **kw):
    return pd.read_csv(P / n, na_filter=False, **kw)


def minute_panel(x):
    y = {}
    for key, v in x.groupby(["date", "symbol"]):
        assert np.array_equal(v.minute, np.arange(1440)) and (v.l > 0).all()
        assert (v.l <= v[["o", "h", "c"]].min(axis=1)).all() and (
            v.h >= v[["o", "l", "c"]].max(axis=1)
        ).all()
        y[key] = v.reset_index(drop=True)
    return y


def clock(x):
    return "%02d:%02d" % divmod(x, 60) if 0 <= x < 1440 else ""


def replay():
    e = read("exposure.csv")
    fund = read("funding.csv")
    trade = minute_panel(read("klines.csv.gz"))
    mark = minute_panel(read("markPriceKlines.csv.gz"))
    book = read("depth.csv.gz", parse_dates=["timestamp"])
    ticks = read("unfi_ticks.csv.gz")
    assert len(e) == 137 and len(mark) == 125 and len(trade) == 16
    assert (ticks.id.diff().dropna() >= 1).all()
    tickaudit = []
    for i, w in ticks.groupby("minute"):
        a = trade["2022-06-07", "UNFI"].iloc[i]
        assert np.all((w.t - 1654560000000) // 60000 == i)
        n = (w["last"] - w["first"] + 1).sum()
        # Aggregate-trade archives can omit special prints. Measure rather than assume.
        v = (w.vol * w.price).sum()
        tickaudit.append(
            dict(
                minute=i,
                utc=clock(i),
                groups=len(w),
                trades=n,
                kline_trades=a.trades,
                vol=w.vol.sum(),
                kline_vol=a.volume,
                price_min=w.price.min(),
                price_max=w.price.max(),
                kline_low=a.l,
                kline_high=a.h,
                agg_vwap=v / w.vol.sum(),
                minute_vwap=a.quote / a.volume,
                vol_gap=w.vol.sum() / a.volume - 1,
                quote_gap=v / a.quote - 1,
                buy_qty=w.loc[~w.sell, "vol"].sum(),
                kline_buy_qty=a.buy_vol,
            )
        )
    # Compare minute VWAP proxy with the observed sequence of aggressive buys.
    # This reads public prints, not available quotes. It is not a fill simulator.
    tickpath = []
    base = e.query("pool=='UNFI_no_guard' and symbol=='UNFI'").iloc[0]
    trig = int(np.flatnonzero(mark[base.date, "UNFI"].h.values >= 1.2 * base.o)[0])
    for lag in (1, 5, 15, 60):
        start = trig + lag
        w = ticks[(ticks.minute == start) & (~ticks.sell)].copy()
        t0 = 1654560000000 + start * 60000
        assert w.t.is_monotonic_increasing and w.t.iloc[0] >= t0
        for scale in [1, 10, 100]:
            wanted = -scale * base.qty
            for part in [0.001, 0.0001]:
                available = (
                    np.floor(w.vol.cumsum().to_numpy() * part / base.step + 1e-8) * base.step
                )
                clip = np.diff(np.r_[0, np.minimum(available, wanted)])
                px = np.dot(clip, w.price) / clip.sum()
                last = int(np.flatnonzero(clip > 0)[-1])
                tickpath.append(
                    dict(
                        utc=clock(start),
                        delay=lag,
                        initial=100 * scale,
                        buy_participation=part,
                        units=wanted,
                        buy_vol=w.vol.sum(),
                        filled=clip.sum(),
                        fillpct=clip.sum() / wanted,
                        elapsed_ms_last=int(w.t.iloc[last] - t0),
                        buy_print_price=px,
                        buy_print_vs_open_12bp=px * 1.0012 / base.o - 1,
                    )
                )
    audit = []
    events = []
    fills = []
    book_checks = []
    allpaths = []
    summary = []
    for (pool, d, focus), x in e.groupby(["pool", "date", "focus"]):
        x = x.set_index("symbol")
        assert x.cash.nunique() == 1
        q = x.qty.values
        assert np.isclose(q[x.index.get_loc(focus)], x.loc[focus, "qty"]) and (q != 0).all()
        f = x.loc[focus]
        sizes = -f.qty
        assert sizes > 0 and np.isclose(sizes / f.step, round(sizes / f.step))
        base_ends = x.cash.iloc[0]
        prev = x.previous.iloc[0]
        net = np.full(1440, base_ends)
        worst, fav, close = [np.zeros(1440) for _ in range(3)]
        pay_focus = np.zeros(1440)
        mark_notional = np.zeros(1440)
        pressure_notional = np.zeros(1440)
        for ticker, z in zip(x.index, q):
            a = mark[d, ticker]
            low, high, c = a.l.values, a.h.values, a.c.values
            adverse = low if z > 0 else high
            best = high if z > 0 else low
            if ticker == focus:
                best = high
            worst += z * adverse
            fav += (z - 0.05 * abs(z)) * best
            close += z * c
            mark_notional += abs(z) * c
            pressure_notional += abs(z) * adverse
            # The input cash includes all intraday funding. Undo payments still in the future.
            fr = fund[(fund.date == d) & (fund.symbol == ticker)]
            for r in fr.itertuples():
                idx = r.ms // 60000
                net[:idx] += z * r.mark * r.rate
                if ticker == focus:
                    pay_focus[idx] += r.mark * r.rate
            audit.append(
                dict(
                    pool=pool,
                    symbol=ticker,
                    date=d,
                    minute_high=high.max(),
                    daily_high=x.loc[ticker, "h"],
                    minute_low=low.min(),
                    daily_low=x.loc[ticker, "l"],
                    minute_close=c[-1],
                    daily_close=x.loc[ticker, "c"],
                    fund_count=len(fr),
                    fund_fallback=fr.fallback.sum(),
                )
            )
        tw = trade[d, focus]
        ma = mark[d, focus]
        high = ma.h.values
        assert np.isclose(tw.o[0], f.o) and np.isclose(high.max(), f.h)
        minute = np.arange(1440)
        trigger = int(np.flatnonzero(high >= f.o * 1.20)[0])
        max_i = int(high.argmax())
        assert (net + close)[-1] > 0
        if f.close_equity > 0:
            np.testing.assert_allclose((net + close)[-1], f.close_equity, atol=1.0e-6)
        simultaneous = net + worst - 0.05 * pressure_notional
        optimistic = net + fav
        endtest = net + close - 0.05 * mark_notional
        assert (simultaneous <= optimistic + 1.0e-7).all()
        daily = f.adverse_equity - 0.05 * np.dot(abs(q), np.where(q < 0, x.h, x.l))
        data = dict(pool=pool, date=d, focus=focus)
        event = dict(
            **data,
            qty=sizes,
            previous=prev,
            open_px=f.o,
            peak=f.h,
            move=f.h / f.o - 1,
            weight=sizes * f.o / prev,
            peak_loss_share=sizes * (f.h - f.o) / prev,
            quote_gap=tw.quote.sum() / f.quote - 1,
            trigger_min=trigger,
            first20=clock(trigger),
            trigger_mark_high=high[trigger],
            trigger_mark_close=ma.c[trigger],
            peak_time=clock(max_i),
            eod_ignore_failure=(net + close)[-1],
            eod_ret_ignore_failure=(net + close)[-1] / prev - 1,
            daily_slack=daily,
            minute_slack=simultaneous.min(),
            best_slack_when_focus_peaks=optimistic[max_i],
            close_slack=endtest.min(),
            first_adverse_cross=clock(int(np.argmax(simultaneous <= 0)))
            if np.any(simultaneous <= 0)
            else "",
            first_close_cross=clock(int(np.argmax(endtest <= 0))) if np.any(endtest <= 0) else "",
            pressure_loss=1 - (net + worst).min() / prev,
            pressure_time=clock(int(simultaneous.argmin())),
            no_exit_fail=int((simultaneous <= 0).any()),
        )
        events.append(event)
        # Separate observability diagnostic. No future depth affects sizing or execution.
        depth = book[(book.symbol == focus) & (book.percentage == 1)].sort_values("timestamp")
        for lag in (1, 5, 15, 60):
            start = trigger + lag
            if start >= 1440:
                continue
            t0 = pd.Timestamp(d) + pd.Timedelta(minutes=start)
            obs = depth[(depth.timestamp < t0) & (depth.timestamp >= t0 - pd.Timedelta(seconds=60))]
            if obs.empty:
                continue
            v = obs.iloc[-1]
            book_checks.append(
                dict(
                    **data,
                    delay=lag,
                    snapshot=v.timestamp,
                    age_sec=(t0 - v.timestamp).seconds,
                    ask_band_1=v.depth,
                    notional=v.notional,
                    frac100=sizes / v.depth,
                    frac1k=sizes * 10 / v.depth,
                    frac10k=sizes * 100 / v.depth,
                )
            )
        for scale in [1, 10, 100]:
            cap0 = scale * 100
            for lag in (1, 5, 15, 60):
                start = trigger + lag
                end = min(1440, start + 30)
                for participation in (0.001, 0.0001):
                    qty = scale * sizes
                    vol = tw.volume.values
                    max_order = f.max_market_qty if f.max_market_qty > 0 else 1.0e15
                    eligible = np.where(
                        (minute >= start) & (minute < end), vol * participation, 0.0
                    )
                    capacity = np.floor(np.minimum(eligible, max_order) / f.step + 1.0e-8) * f.step
                    acc = np.minimum(qty, capacity.cumsum())
                    clip = np.diff(np.r_[0.0, acc])
                    clip[clip < 1.0e-9] = 0.0
                    acc = clip.cumsum()
                    assert (clip <= eligible + 1.0e-7).all() and acc.max() <= qty + 1.0e-7
                    trade_idx = np.flatnonzero(clip > 0)
                    before = acc - clip
                    extra_funding = (before * pay_focus).cumsum()
                    for method in ("vwap12", "high100"):
                        friction = 0.0012 if method == "vwap12" else 0.01
                        px = (
                            np.divide(tw.quote.values, vol, out=tw.o.values.copy(), where=vol > 0)
                            if method == "vwap12"
                            else tw.h.values
                        )
                        spent = clip * px * (1.0 + friction)
                        postcash = net * scale - spent.cumsum() - extra_funding
                        pre = (
                            postcash
                            + spent
                            + scale * (worst - 0.05 * pressure_notional)
                            + before * high * 1.05
                        )
                        post = (
                            postcash
                            + scale * (worst - 0.05 * pressure_notional)
                            + acc * high * 1.05
                        )
                        ea = postcash + scale * close + acc * ma.c.values
                        ec = ea - 0.05 * (scale * mark_notional - acc * ma.c.values)
                        slack = np.minimum(pre, post)
                        assert (slack <= ec + 1.0e-6).all()
                        if (slack <= 0).any():
                            fail = int(np.flatnonzero(slack <= 0)[0])
                        else:
                            fail = 1440
                        fillpct = acc[-1] / qty
                        done = fillpct >= 1 - 1.0e-8
                        execpx = spent.sum() / acc[-1] if acc[-1] > 0 else np.nan
                        metrics = dict(
                            **data,
                            initial=cap0,
                            delay=lag,
                            participation=participation,
                            pricing=method,
                        )
                        for j in trade_idx:
                            fills.append(
                                dict(
                                    **metrics,
                                    minute=j,
                                    units=clip[j],
                                    volume=vol[j],
                                    px=px[j],
                                    cost=spent[j] - clip[j] * px[j],
                                    remaining=qty - acc[j],
                                )
                            )
                        allpaths.append(
                            dict(
                                **metrics,
                                trigger=clock(trigger),
                                start=clock(start),
                                completed=clock(int(trade_idx[-1])) if done else "",
                                qty=qty,
                                filled=acc[-1],
                                fillpct=fillpct,
                                complete=int(done),
                                failed=int(fail < 1440),
                                fail_minute=clock(fail),
                                close_fail=int((ec <= 0).any()),
                                min_slack=slack.min() / scale / prev,
                                cash_return=ea[-1] / scale / prev - 1 if fail == 1440 else -1,
                                close_return_ignore_failure=ea[-1] / scale / prev - 1,
                                change_vs_holding=(ea[-1] / scale - (net + close)[-1]) / prev,
                                peak_loss_share=event["peak_loss_share"],
                                exit_px=execpx,
                                exit_vs_open=execpx / f.o - 1,
                                exit_vs_stop=execpx / (1.20 * f.o) - 1,
                                capital_limit=100 * capacity.sum() / sizes,
                                minutes_until_full=int(trade_idx[-1]) - trigger + 1
                                if done
                                else np.nan,
                                peak_pressure=1
                                - np.minimum(
                                    postcash + spent + scale * worst + before * high,
                                    postcash + scale * worst + acc * high,
                                ).min()
                                / scale
                                / prev,
                            )
                        )
    tv = pd.DataFrame(allpaths)
    for k, g in tv[~tv.pool.str.startswith("UNFI")].groupby(
        ["initial", "delay", "participation", "pricing"]
    ):
        summary.append(
            dict(
                initial=k[0],
                delay=k[1],
                participation=k[2],
                pricing=k[3],
                n=len(g),
                complete=g.complete.sum(),
                min_fill=g.fillpct.min(),
                fail=g.failed.sum(),
                worse_than_hold=(g.change_vs_holding < 0).sum(),
                median_change=g.change_vs_holding.median(),
                median_exit_vs_open=g.exit_vs_open.median(),
                max_exit_vs_open=g.exit_vs_open.max(),
                max_pressure=g.peak_pressure.max(),
                min_cap=g.capital_limit.min(),
                median_cap=g.capital_limit.median(),
            )
        )
    for name, obj in [
        ("events", events),
        ("fills", fills),
        ("paths", allpaths),
        ("summary", summary),
        ("book", book_checks),
        ("tick_check", tickaudit),
        ("tick_paths", tickpath),
        ("reconciliation", audit),
    ]:
        pd.DataFrame(obj).to_csv(P / (name + ".csv"), index=False)
    print(
        pd.DataFrame(events)[
            [
                "pool",
                "focus",
                "first20",
                "move",
                "pressure_loss",
                "eod_ret_ignore_failure",
                "daily_slack",
                "minute_slack",
                "best_slack_when_focus_peaks",
                "close_slack",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(pd.DataFrame(summary).query("pricing=='vwap12'").round(4).to_string(index=False))


if __name__ == "__main__":
    replay()
