"""Passive diagnostics, with immutable observations distinct from the main ledger."""

from datetime import datetime
from math import ceil, floor, fsum
from statistics import median

from . import BOOKS, DAY, HOUR, UTC, daystr
from .alpha import HORIZONS, carrying_costs, mature, summarize
from .bookfill import DEPTH_AT, MODEL, F
from .execution import diagnostics
from .ledger import Incomplete
from .market import active, hourly


def walk(order, quote):
    """Estimate a 1/4 aggressive child from an independent, observable snapshot."""
    q = order["delta"] / 4
    sign = 1 if q > 0 else -1
    mid = (quote["asks"][0][0] + quote["bids"][0][0]) / 2
    qty, cash = 0.0, 0.0
    for p, v in quote["asks" if q > 0 else "bids"]:
        n = min(v, abs(q) - qty)
        qty += n
        cash += n * p
        if qty >= abs(q):
            break
    price = cash / qty if qty else None
    return dict(
        symbol=order["symbol"],
        intended=abs(q),
        qty=qty,
        price=price,
        slip=sign * (price / mid - 1) * 10000 if price else None,
        mid=mid,
        exchange=quote["exchange"],
        received=quote["received"],
        seq=quote["seq"],
        side=sign,
    )


async def sample_depth(db, api, s):
    now = api.now()
    t = hourly(now)
    if s["last_ts"] != t or not s["pending"]:
        return
    for j, offset in enumerate(DEPTH_AT):
        if not t + offset <= now < t + offset + 100 or db.has("depth", t, str(j)):
            continue
        intents = s["pending"]
        keys = {o["symbol"] for rows in intents.values() for o in rows if not o["reason"]}

        async def sample(k):
            try:
                return await api.depth(k)
            except Incomplete:
                return None

        quotes = await api.many(keys, sample)
        data = {}
        for name, rows in intents.items():
            data[name] = [
                walk(o, quotes[o["symbol"]])
                for o in rows
                if not o["reason"] and quotes.get(o["symbol"])
            ]
        with db.atomic():
            db.add("depth", t, data, str(j), api.now())
            db.add("depth_source", t, quotes, str(j), api.now())


LOSS_NAMES = {
    "collateral": "可用额度",
    "capacity": "日容量与单笔上限",
    "rounded": "步长取整",
    "minimum": "提交前最小单",
    "contract": "合约状态变化",
    "risk_stop": "风险冻结",
    "hour_limit": "小时成交量上限",
    "short_limit": "新增空头限额",
    "book_depth": "盘口深度或价格限制",
    "book_gap": "盘口或标记价缺测",
    "post_min": "成交时最小单",
    "no_price": "无有效报价",
    "unknown": "无法复核",
}


def shortfall(order, fill, bar):
    """Attribute each missed reference dollar to exactly one execution stage."""
    px = order["ref"]
    left = abs(order["diff"]) * px
    result = {}

    def step(stage, permitted):
        nonlocal left
        remaining = min(max(0.0, permitted), left)
        if left - remaining > 1e-10:
            result[stage] = result.get(stage, 0.0) + left - remaining
        left = remaining

    reason = order["reason"]
    if reason in ("contract", "risk_stop"):
        return {reason: left}
    step("collateral", left * order["scale"])
    step("capacity", order["budget"])
    quantum = order["step"]
    if reason:
        stepped = floor(left / px / quantum + 1e-8) * quantum * px
        step("rounded", stepped)
        step("minimum", 0)
        return result
    step("rounded", abs(order["delta"]) * px)
    if fill is None:
        step("unknown", 0)
        return result
    if fill.get("model") == MODEL:
        for x in fill["children"]:
            for why, qty in x["missed"].items():
                step(why, left - qty * px)
        if abs(left - abs(fill["qty"]) * px) > max(1e-7, 1e-10 * left):
            raise Incomplete("Inconsistent depth child attribution")
        return result
    if fill["reason"] == "no_price":
        step("no_price", 0)
        return result
    if bar:
        lots = floor(0.0001 * bar["size"] / quantum + 1e-8)
        step("hour_limit", lots * quantum * px)
    elif fill["reason"] == "hour_limit":
        step("hour_limit", abs(fill["qty"]) * px)
    step("post_min" if fill["reason"] == "minimum" else "unknown", abs(fill["qty"]) * px)
    return result


def execution(db, day):
    intents = db.recent("intent", day + HOUR, day + 2 * HOUR)
    fills = db.recent("fills", day + HOUR, day + 2 * HOUR)
    depth = db.recent("depth", day + HOUR, day + 2 * HOUR)
    inputs = {t: raw["bars"] for t, _, raw in db.recent("hour_input", day + HOUR, day + 2 * HOUR)}
    result = {}
    for name in BOOKS:
        planned = [(t, o) for t, _, a in intents for o in a.get(name, [])]
        requests = [(t, o) for t, o in planned if not o["reason"]]
        actual = [(t, o) for t, _, a in fills for o in a.get(name, [])]
        seen = [(t, o) for t, _, a in depth for o in a.get(name, [])]
        prices = {
            (t, o["symbol"]): o.get("vwap", o["price"])
            for t, o in actual
            if o.get("vwap", o["price"])
        }
        slippage = sorted(o["slip"] for t, o in seen if o["slip"] is not None)
        vs = [
            o["side"] * (o["price"] / prices[t, o["symbol"]] - 1) * 10000
            for t, o in seen
            if (t, o["symbol"]) in prices and o["qty"]
        ]
        desired = fsum(abs(o["diff"] * o["ref"]) for t, o in planned)
        filled = fsum(abs(o["qty"] * o["ref"]) for t, o in actual)
        quoted = fsum(abs(o["delta"] * o["ref"]) for t, o in requests)
        refs = {(t, o["symbol"]): o["ref"] for t, o in requests}
        got = fsum(o["qty"] * refs[t, o["symbol"]] for t, o in seen)
        done = {(t, x["symbol"]): x for t, x in actual}
        missed = {}
        for t, o in planned:
            k = o["symbol"]
            reasons = shortfall(o, done.get((t, k)), inputs.get(t, {}).get(k))
            for stage, cash in reasons.items():
                missed[stage] = missed.get(stage, 0.0) + cash
        result[name] = dict(
            count=len(planned),
            missed=missed,
            submitted=len(requests),
            filled=sum(1 for t, o in actual if o["qty"]),
            skipped=sum(1 for t, o in actual if not o["qty"]),
            partial=sum(
                1 for t, o in actual if o["qty"] and abs(o["qty"] - o["committed"]) > 1e-10
            ),
            desired=desired,
            notional=filled,
            quote=quoted,
            seen=len(seen),
            ratio=filled / desired if desired else None,
            depth=got / quoted if quoted else None,
            coverage=len(seen) / (4 * len(requests)) if requests else None,
            p50=median(slippage) if slippage else None,
            p95=slippage[ceil(0.95 * len(slippage)) - 1] if slippage else None,
            vs=median(vs) if vs else None,
        )
        if any(o.get("model") == MODEL for _, o in planned):
            children = [x for _, o in actual for x in o.get("children", [])]
            slip = fsum(x.get("slip_cash", 0.0) for x in children)
            base = fsum(x.get("mid", 0.0) * x["qty"] for x in children)
            result[name].update(
                model=MODEL,
                paid=fsum(o["fee"] for _, o in actual),
                slip=slip / base * 10000 if base else None,
                children=len(children),
                unseen=sum("book_gap" in x["missed"] for x in children),
            )
    return result


async def cohort(db, api, rules, day, reference):
    """Build entry and mature older 1/3/7d labels only after the 02–03 bar."""
    if api.now() < day + 3 * HOUR or db.has("entry", day):
        return
    origin = db.recent("origin", day, day)
    if not origin:
        return
    info = origin[0][2]
    prev = {t: z for t, _, z in db.recent("entry", day - 7 * DAY, day - DAY)}
    keys = set().union(*info["groups"].values())
    for h in HORIZONS:
        if prior := prev.get(day - h * DAY):
            keys.update(*prior["groups"].values())
    alive = active(rules, day + 2 * HOUR)
    # A missing/delisted name stays in the denominator. It is not replaced.
    keys = {
        k for k in keys if k in alive and info["listings"].get(k, alive[k]["id"]) == alive[k]["id"]
    }

    async def price(k):
        a = (await api.bars(k, day + 2 * HOUR, 1))[0]
        return a["vwap"]

    entry = await api.many(keys, price)
    data = dict(
        groups=info["groups"],
        closes=info["closes"],
        entry=entry,
        listings={k: alive[k]["id"] for k in keys},
    )
    now = api.now()
    with db.atomic():
        db.add("entry", day, data, now=now)
        for row in mature(day, data, prev):
            db.add("alpha", day, row, f"{row['pool']}/{row['h']}", now)
        recent = [r for t, k, r in db.recent("alpha", day - 90 * DAY, day)]
        charts = summarize(recent, reference, day)
        db.show("alpha", dict(end=day, series=charts), now)
        first = db.first_slot("origin")
        for g in "CEF":
            z = charts[f"{g}/1/30"]
            if first is not None and day >= first + 30 * DAY:
                db.issue(
                    "coverage-" + g,
                    not z["ready"],
                    f"{g} · 30 日配对或样本天数不足，暂停预测力判定",
                    now,
                    "orange",
                )
            if not z["ready"]:
                continue  # Missing observations never resolve an existing weakness alert.
            db.issue(
                "crowded-" + g,
                z["crowding"],
                f"{g} · 30 日提前交易迹象，检查入场前后价差",
                now,
                "orange",
            )
            db.issue(
                "watch-" + g,
                z["weak"],
                f"{g} · 30 日预测力及强弱差同落历史低位，先排查执行和数据",
                now,
                "orange",
            )
        if datetime.fromtimestamp(day + DAY, UTC).day == 1:
            old = db.recent("monthly", day - 32 * DAY, day - 27 * DAY)
            last = old[-1][2] if old else {}
            review = {}
            for g in "CEF":
                z = charts[f"{g}/1/90"]
                review[g] = z["weak"]
                if z["ready"]:
                    db.issue(
                        "review-" + g,
                        z["weak"] and last.get(g, False),
                        f"{g} · 连续两次月度复核 90 日双弱，请人工复核，未自动改参",
                        now,
                        "orange",
                    )
            db.add("monthly", day, review, now=now)


SCENARIOS = {
    "single": "最大空头上涨 500%",
    "pair": "前两大空头各上涨 500%",
    "broad": "全部空头上涨 200%",
    "joint": "多头跌 50% 且空头涨 100%",
}


def risk_checks(db, cards, now):
    for name, z in cards.items():
        r = z["risk"]
        label = BOOKS[name][0]
        db.issue(
            "current-" + name,
            r["room10"] <= 0 or z["nav"] <= 0,
            f"{label} · 当前持仓与待成交压力触及 10% 保证金线",
            now,
        )
        worst = min(SCENARIOS, key=r.__getitem__)
        basis = "含待成交意向" if z["awaiting"] else "按已成交持仓"
        detail = f"{label} · 四项压力情景的最低余量 {r[worst]:+.2f} USDT（{basis}）"
        if r[worst] <= 0:
            detail = (
                f"{label} · 假设{SCENARIOS[worst]}，压力余量 {r[worst]:+.2f} USDT"
                f"（{basis}）。这是压力测试，当前模拟净值 {z['nav']:.2f} USDT。"
            )
        db.issue("squeeze-" + name, r[worst] <= 0, detail, now, "orange")
        db.issue(
            "weight-" + name,
            max((abs(i["value"]) for i in z["pos"].values()), default=0.0)
            > 0.20 * max(0.0, z["nav"]),
            f"{label} · 单币敞口超过净值 20%",
            now,
            "orange",
        )


def report(db, day, state, now):
    """Daily and Monday UTC summaries. Delayed reports are sent once, after reconciliation."""
    if (
        now < day + 3 * HOUR + 600
        or db.has("report", day)
        or day < state["start"]
        or state["last_ts"] < day + 3 * HOUR
    ):
        return
    closed = db.recent("daily", day - 30 * DAY, day - DAY)
    rows = closed[-7:]
    prior_windows = db.recent("summary", day - 30 * DAY, day - 1)
    intact = len(prior_windows) == 60 and all(row["committed"] for _, _, row in prior_windows)
    carry = carrying_costs(closed, day, intact)
    y = rows[-1][2] if rows and rows[-1][0] == day - DAY else {}
    exe = execution(db, day)
    if state["work"].get("day") == day:
        if state["work"].get("depth_model") == MODEL:
            for summary in exe.values():
                summary.setdefault("model", MODEL)
        elif state["work"].get("f_model") == MODEL:
            exe[F].setdefault("model", MODEL)
    observed = diagnostics(db, day)
    for key in BOOKS:
        exe[key]["probe"] = observed[key]
    window = db.recent("summary", day + HOUR, day + 2 * HOUR)
    ok = len(window) == 2 and all(r["committed"] for _, _, r in window)
    alpha = db.view("alpha")

    def alpha_line():
        if not alpha or alpha["end"] != day:
            return "Alpha 监控待核"
        lines = []
        for g in "CEF":
            r = alpha["series"][f"{g}/1/30"]
            if r["ready"]:
                lines.append(
                    f"{g} IC {r['ic']:+.3f} · 强弱差 {r['spread']:+.2%}"
                    + (" · 疑似拥挤" if r["crowding"] else "")
                )
            else:
                lines.append(f"{g} {r['valid']}/30")
        return "Alpha · " + " ｜ ".join(lines)

    text = [
        f"日报 · {daystr(day)} 调仓" + ("已核对" if ok else "有漏窗"),
        f"截至 {daystr(day - DAY)} UTC 日末" if y else "首日空仓起跑，尚无完整日收益",
    ]
    for name, (label, _, _) in BOOKS.items():
        e = exe[name]
        r = y.get(name)
        line = f"{label}  {r['nav']:.2f} ({r['change']:+.2f}) · " if r else f"{label}  "
        line += f"有成交 {e['filled']}/{e['count']} · 部分 {e['partial']}"
        if e["ratio"] is not None:
            line += f" · 名义执行 {e['ratio']:.1%}"
            if e["ratio"] < 0.95 and e["missed"]:
                top = max(e["missed"], key=e["missed"].get)
                line += f" · {LOSS_NAMES[top]}受限 {e['missed'][top]:.2f}"
        text.append(line)
    text.append(alpha_line())
    with db.atomic():
        db.add(
            "report",
            day,
            dict(execution=exe, carry=carry, complete=ok, summary=text),
            now=now,
        )
        if day - state["start"] >= 30 * DAY:
            ready = all(x["ready"] for x in carry.values())
            db.issue(
                "carry-data",
                not ready,
                "30 日窗口存在漏窗或账本不完整，成本与资金费判定待核",
                now,
                "orange",
            )
            if ready:
                for kind, msg in (
                    ("poor", "资金费贡献低于历史 P10"),
                    ("expensive", "摩擦成本高于历史 P90"),
                ):
                    affected = [BOOKS[name][0] for name, v in carry.items() if v[kind]]
                    label = " · " + " / ".join(affected) if affected else ""
                    db.issue(
                        "carry-" + kind,
                        bool(affected),
                        "30 日" + msg + label,
                        now,
                        "orange",
                    )
        db.notify(f"daily-{day}", "\n".join(text), now)
        poor = [
            BOOKS[name][0]
            for name, v in observed.items()
            if v["count"] and min(v["coverage"], v["passive_coverage"]) < 0.90
        ]
        db.issue(
            "probe-coverage",
            bool(poor),
            "拆单盘口或成交证据覆盖不足 90%" + (" · " + " / ".join(poor) if poor else ""),
            now,
            "orange",
        )
        for name, e in exe.items():
            db.issue(
                "execution-" + name,
                e["desired"] >= 50.0 and (e["ratio"] or 0.0) < 0.50,
                f"{BOOKS[name][0]} · 目标调仓超过 50 USDT 且名义执行率低于一半，请核查容量",
                now,
                "orange",
            )
            db.issue(
                "depth-" + name,
                e["coverage"] is not None and e["coverage"] < 0.90,
                f"{BOOKS[name][0]} · 盘口快照覆盖低于 90%",
                now,
                "orange",
            )
        if len(rows) == 7 and datetime.fromtimestamp(day, UTC).weekday() == 0:
            weekly = [f"周报 · {daystr(day - 7 * DAY)} 至 {daystr(day - DAY)} UTC，单位 USDT"]
            reports = db.recent("report", day - 7 * DAY, day - DAY)
            for name, (label, _, _) in BOOKS.items():

                def total(k, name=name):
                    return fsum(r[name][k] for _, _, r in rows)

                rates = [
                    r["execution"][name]["ratio"]
                    for _, _, r in reports
                    if r["execution"][name]["ratio"] is not None
                ]
                weekly.append(
                    f"{label} {total('change'):+.2f} · 价格 {total('price'):+.2f} · "
                    f"资金费 {total('funding'):+.2f} · 成本 {total('fees') + total('terminal'):.2f}"
                    + (f" · 日均名义执行率 {sum(rates) / len(rates):.0%}" if rates else "")
                )
            weekly.append(alpha_line())
            db.notify(f"weekly-{day}", "\n".join(weekly), now)


def exit_estimates(state, bars):
    """Use only the last *completed* reduction window. Hold capacities constant."""
    result = {}
    w = state["work"]
    for name, b in state["books"].items():
        by_symbol = {}
        for k, u in b["qty"].items():
            rule = w.get("rules", {}).get(k)
            price = w.get("opens", {}).get(k)
            sample = bars.get(k)
            if not rule or not price or not sample or rule["id"] != b["listing"][k]:
                by_symbol[k] = {"windows": None, "status": "missing"}
                continue
            step = rule["step"]
            qty = min(
                0.0002 * w["adv"].get(k, 0.0) / price,
                rule["max"],
                0.0001 * sample["size"],
            )
            permitted = floor(qty / step + 1e-8) * step
            windows = max(1, ceil(abs(u) / permitted - 1e-8)) if permitted else None
            by_symbol[k] = {
                "windows": windows,
                "qty": permitted,
                "status": "ok" if permitted else "blocked",
            }
        result[name] = by_symbol
    return result


async def liquidity(db, api, s, day):
    # No reduction window means no valid exit estimate. Preserve the previous
    # dated check instead of issuing new capacity alarms for every open symbol.
    if s["work"].get("day") != day or not s["work"].get("cut") or db.has("exit", day):
        return
    symbols = set().union(*(b["qty"] for b in s["books"].values()))
    bars = await api.candles(symbols, day + HOUR)
    result = exit_estimates(s, bars)
    with db.atomic():
        db.add("exit", day, dict(data=result, bars=bars), now=api.now())
        db.show("exit", dict(day=day, books=result), api.now())
        for name, est in result.items():
            slow = [k for k, x in est.items() if not x["windows"] or x["windows"] > 3]
            db.issue(
                "exit-" + name,
                bool(slow),
                f"{BOOKS[name][0]} · "
                + (
                    "旧容量压力测试，"
                    if s["work"].get("depth_model") == MODEL
                    or (name == F and s["work"].get("f_model") == MODEL)
                    else ""
                )
                + "预计减仓超过三个窗口或容量无法确认",
                api.now(),
                "orange",
            )
