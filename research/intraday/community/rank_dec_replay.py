"""Replay only the previously specified December rank decisions, no annualization."""

from datetime import timedelta
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd

from rank_decision import HOME, START, STOP, FUNDING, request
from rank_dec_signal import DAYS, HOLD, CUT, CLOSED, download
from rank_replay import evaluate
from rank_execution import FEEDS, schedule, book
from first_data import one, SEC, D0
from first_raw import one as raw_one
from legacy import new_floors
from panel import minute_to_five
from public_data import T, SRC, ROOT
from quotes import V1, sha, epoch_ms, compile_tool
from market import csv

LAG = 62
BEGIN = epoch_ms(START)
OFFSET = (START - D0).days
WEIGHTS = {5: (0.05, 0.40), 25: (0.25, 0.75)}
SUMMARY = "signals restricted busy capped no_quote no_grid too_small no_print thin entered days active_days profitable partial retries unresolved settled proxies gross charges receipts funding fees impact turnover pnl final stress peak_ratio outside_top5".split()
LABELS = "event symbol rank day side entry done prior_nav budget ref before minimum step requested units qty px out opening closing commission gross impact fees charges receipts funding settlements proxies pnl exit_fills residual overnight".split()
STORE = HOME / "seconds"


def amounts(pairs, days):
    rows = [
        (s, d, START + timedelta(days=d), i)
        for i, s in enumerate(pairs)
        for d in range(-1, DAYS)
    ]
    z = pd.DataFrame(rows, columns="symbol day date id".split())
    z["date"] = pd.to_datetime(z.date)
    at = dict(zip(zip(z.symbol, z.day), z.index))
    tasks = sorted(
        {
            (s + "USDT", START + timedelta(days=d), k)
            for s, d in days
            for k in ("m1", "mark")
        }
        | {(s + "USDT", START + timedelta(days=d - 1), "m1") for s, d in days}
    )
    data, files = download(tasks)
    n = len(z)
    info = z[["day", "id"]].to_numpy(dtype="i4")
    tape = np.full((n, 1440, 4), np.nan)
    mark = np.full((n, 288, 4), np.nan)
    fund = np.full((n, 24, 2), np.nan)
    direct = np.full((n, 24), np.nan)
    grid = np.full(n, np.nan)
    hours = np.full((n, 2), DAYS * 1440, dtype="i8")
    for (pair, day, kind), v in data.items():
        row = at[pair[:-4], (day - START).days]
        if kind == "mark":
            mark[row] = v[:, :4]
        else:
            tick, _, step = minute_to_five(v[None, :, :])
            grid[row] = step[0]
            tape[row] = tick[0]
    for s in pairs:
        pair = s + "USDT"
        events, _ = request(
            pair,
            "fundingRate",
            dict(startTime=epoch_ms(FUNDING), endTime=epoch_ms(STOP) - 1, limit=1000),
        )
        for r in events:
            stamp = int(r["fundingTime"]) - BEGIN
            if stamp < 0:
                continue
            h, ms = divmod(stamp, 3600000)
            i = at[s, h // 24]
            assert not np.isfinite(fund[i, h % 24, 0])
            fund[i, h % 24] = float(r["fundingRate"]), ms
            direct[i, h % 24] = float(r.get("markPrice") or np.nan)
        if pair in CLOSED:
            hours[z.symbol.eq(s)] = [
                (dt.value // 10**6 - BEGIN) // 60000
                for dt in (CUT, pd.Timestamp(CLOSED[pair], tz="UTC"))
            ]
    rules = np.column_stack([np.roll(grid, 1), new_floors(z), np.full(n, np.inf)])
    account = SimpleNamespace(
        z=z,
        info=info,
        tape=tape,
        mark=mark,
        fund=fund,
        direct=direct,
        rules=rules,
        hours=hours,
    )
    return account, at, files


def scope(x):
    days = set()
    for r in x.itertuples(index=False):
        start = r.anchor + LAG
        for t in (start, start + HOLD * 60, start + HOLD * 60 + 299):
            days.add((r.symbol, int(t // SEC)))
    assert all(0 <= j < DAYS for _, j in days)
    return sorted(days)


def tapes(a, at, days, is_raw):
    tool = "first_raw" if is_raw else "firstscan"
    folder = STORE / tool
    folder.mkdir(exist_ok=True, parents=True)
    binary = compile_tool(tool)
    code = sha(ROOT / (tool + ".cpp"))
    logs = []
    grid = {}
    for s, day in days:
        idx = np.arange(SEC, dtype="i8")
        receive = raw_one if is_raw else one
        record, _ = receive(
            s, int(day + OFFSET), idx, a, at[s, day], binary, code, folder=folder
        )
        print(tool, s, day, record["status"], record["rows"], flush=True)
        assert record["status"] == "ok"
        logs.append(record | dict(feed="raw" if is_raw else "aggregate"))
        f = folder / f"{s}_{START + timedelta(days=day)}.npz"
        with np.load(f, allow_pickle=False) as g:
            assert np.array_equal(g["idx"], idx) and record["data"] == sha(f)
            grid.setdefault(s, []).append((day * SEC + idx, g["x"]))
    return {
        s: tuple(np.concatenate(x) for x in zip(*seq)) for s, seq in grid.items()
    }, logs


def check_rules(a, at, days):
    # Later exchange metadata is used for diagnostics only, never for a decision.
    info = json.loads((V1 / "cache/catalog/info.json").read_bytes())
    filters = {
        s["symbol"]: {x["filterType"]: x for x in s["filters"]} for s in info["symbols"]
    }
    rows = []
    for s, d in days:
        row = at[s, d]
        lot, minimum, _ = a.rules[row]
        venue = filters.get(s + "USDT", {})
        step = float(venue.get("MARKET_LOT_SIZE", {}).get("stepSize") or np.nan)
        notional = float(venue.get("MIN_NOTIONAL", {}).get("notional") or np.nan)
        rows.append(
            dict(
                symbol=s,
                day=d,
                date=START + timedelta(days=d),
                prior_step=lot,
                floor=minimum,
                later_step=step,
                later_floor=notional,
                known_hours=np.isfinite(a.fund[row, :, 0]).sum(),
                reference_marks=np.isfinite(a.direct[row]).sum(),
                mark_count=np.isfinite(a.mark[row, :, 0]).sum(),
                trade_minutes=np.isfinite(a.tape[row, :, 0]).sum(),
            )
        )
    return pd.DataFrame(rows)


def run(a, events, feed, pct):
    label = dict(feed=feed, fraction=pct)
    # A quiet sample is a real result. No forward extrapolation is computed here.
    log, nav, counts, _ = book(a, events, 0, DAYS, "net", allocation=WEIGHTS[pct])
    if not len(log):
        row = {k: 0 for k in SUMMARY}
        row.update(**counts, signals=sum(counts.values()), final=1000.0, days=DAYS)
        daily = pd.DataFrame(
            dict(day=np.arange(DAYS), nav=nav, stress=0.0, ratio=0.0, entries=0)
        )
        orders = pd.DataFrame(columns=LABELS)
    else:
        z, y, d = evaluate(
            a, events, feed, LAG, "dec", 0, DAYS, "net", allocation=WEIGHTS[pct]
        )
        row = {k: z[k] for k in SUMMARY}
        daily = d[["day", "nav", "stress", "ratio", "entries"]]
        orders = y[LABELS]
        assert np.allclose(nav, daily.nav) and np.array_equal(log.event, y.event)
    return row | label, orders.assign(**label), daily.assign(**label)


def main():
    q = pd.read_csv(T / "rank_dec_inputs.csv.gz")
    x = q[q.action != 0].copy()
    x["symbol"] = x.symbol.str[:-4]
    x["signed"] = x.action
    targets = scope(x)
    a = None
    if len(x):
        a, at, files = amounts(sorted(x.symbol.unique()), targets)
        x["row"] = [at[s, d] for s, d in zip(x.symbol, x.day)]
        csv(files, SRC / "rank_dec_bars.csv.gz")
        csv(check_rules(a, at, targets), T / "rank_dec_rules.csv")
    logs, summary, orders, daily = [], [], [], []
    for feed in FEEDS:
        if len(x) and feed != "aggressor":
            grid, records = tapes(a, at, targets, feed == "raw")
            logs.extend(records)
        events = schedule(a, x, grid, feed, LAG) if len(x) else []
        for pct in WEIGHTS:
            info, ledger, path = run(a, events, feed, pct)
            summary.append(info)
            orders.append(ledger)
            daily.append(path)
    if logs:
        csv(pd.DataFrame(logs), SRC / "rank_dec_seconds.csv.gz")
    result = pd.DataFrame(summary)
    print(
        result[
            [
                "feed",
                "fraction",
                "signals",
                "entered",
                "unresolved",
                "funding",
                "final",
                "stress",
            ]
        ].to_string(index=False),
        flush=True,
    )
    csv(result, T / "rank_dec_performance.csv")
    csv(pd.concat(orders), T / "rank_dec_orders.csv.gz")
    csv(pd.concat(daily), T / "rank_dec_daily.csv.gz")


if __name__ == "__main__":
    main()
