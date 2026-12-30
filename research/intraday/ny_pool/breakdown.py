"""Path-dependent attribution, counterfactual skips and synchronized restart windows."""

import numpy as np
import pandas as pd

from account import BASE, IDX, Book
from base import CAL, HOURS, OUT, PERIODS, save
from choose import RULES


def result(b, ids, h, period, case=BASE):
    v = b.path(ids, h, case)
    m = b.summary(ids, v, period)
    return {
        k: m[k]
        for k in [
            "signals",
            "trades",
            "ending",
            "net",
            "cagr",
            "dd",
            "margin",
            "gross",
            "funding",
            "commission",
            "friction",
            "forced",
            "bankrupt",
            "mean_size",
        ]
    }


def study(b):
    skips, groups, sub, rolling, per_coin = [], [], [], [], []
    dates = CAL.strftime("%Y-%m-%d").to_numpy()
    months = CAL.strftime("%Y-%m").to_numpy()
    years = CAL.year.to_numpy().astype(str)
    xnys = b.x.xnys.to_numpy()
    event = b.x.event.to_numpy()
    fee = b.x.prev_rate.to_numpy()
    ret = b.x.ret.to_numpy()
    rank = b.x["rank"].to_numpy()
    for period, (lo, hi) in PERIODS.items():
        for h in HOURS:
            core = b.select("B2", period)
            cv = b.path(core, h)
            base_log = b.daily(core, cv, period)
            for k in RULES:
                ids = b.select(k, period)
                v = b.path(ids, h)
                d = b.days[ids]
                a = b.symbols[ids]
                pref = dict(period=period, hours=h, rule=k)
                rlog = b.daily(ids, v, period)
                log = rlog[d - lo]
                observed = v[:, IDX["status"]] == 0
                pnl = v[:, IDX["net"]]
                assert np.allclose(log.sum(), np.log(v[-1, IDX["after"]] / 1000))
                coin = np.select(
                    [a == "ETH", a == "BTC"], ["ETH", "BTC"], default="other"
                )
                age = b.feat.scale.to_numpy()[ids]
                roles = {
                    "coin": coin,
                    "side": np.where(ret[ids] > 0, "long", "short"),
                    "xnys": np.where(xnys[ids], "open", "holiday"),
                    "macro": event[ids],
                    "funding": np.where(
                        ret[ids] * fee[ids] <= 0, "receive_or_zero", "pay"
                    ),
                    "history": np.where(np.isfinite(age), "seasoned", "insufficient"),
                    "rank": np.select(
                        [rank[ids] <= 6, rank[ids] <= 12],
                        ["01-06", "07-12"],
                        default="13-36",
                    ),
                    "year": years[d],
                }
                for typ, labels in roles.items():
                    for label in np.unique(labels):
                        ix = labels == label
                        z = observed & ix
                        groups.append(
                            dict(
                                **pref,
                                group=typ,
                                bucket=label,
                                signals=ix.sum(),
                                trades=z.sum(),
                                wins=(pnl[z] > 0).sum(),
                                pnl=pnl[ix].sum(),
                                log_sum=log[ix].sum(),
                                ann_log=log[ix].sum() * 365 / (hi - lo),
                                gross=v[ix, IDX["gross"]].sum(),
                                fund=v[ix, IDX["funding"]].sum(),
                                turnover=v[ix, IDX["turnover"]].sum(),
                                max_day=log[ix].max(),
                                min_day=log[ix].min(),
                            )
                        )
                # Replaced B2, retained B2, extra risk, or an intentional skip.
                sig = np.full(hi - lo, -1)
                base = np.full(hi - lo, -1)
                sig[d - lo] = ids
                base[b.days[core] - lo] = core
                for role, ix in {
                    "retained": (sig == base) & (sig >= 0),
                    "switched": (sig != base) & (sig >= 0) & (base >= 0),
                    "added": (sig >= 0) & (base < 0),
                    "skipped": (sig < 0) & (base >= 0),
                }.items():
                    sub.append(
                        dict(
                            **pref,
                            role=role,
                            days=ix.sum(),
                            rule_log=rlog[ix].sum(),
                            core_log=base_log[ix].sum(),
                            delta_log=(rlog[ix] - base_log[ix]).sum(),
                            delta_ann_log=(rlog[ix] - base_log[ix]).sum()
                            * 365
                            / (hi - lo),
                        )
                    )

                def sums(labels):
                    unique, idx = np.unique(labels, return_inverse=True)
                    return unique, np.bincount(idx, weights=log)

                def extreme(labels):
                    z, g = sums(labels)
                    return z[np.argmax(g)]

                sym, con = sums(a)
                winners = sym[np.argsort(-con, kind="stable")]
                by_month = extreme(months[d])
                best_year = extreme(years[d])
                pos = np.flatnonzero(log > 0)
                top = pos[np.argsort(-log[pos], kind="stable")]
                trim = {}
                for n in (1, 5, 10):
                    cut = top[:n]
                    trim[f"top{n}"] = np.isin(d, d[cut]), "|".join(dates[d[cut]])
                trim.update(
                    {
                        "month": (months[d] == by_month, by_month),
                        "year": (years[d] == best_year, best_year),
                        "best_coin": (a == winners[0], winners[0]),
                        "top3_coins": (np.isin(a, winners[:3]), "|".join(winners[:3])),
                        "ETH": (a == "ETH", "ETH"),
                        "BTC": (a == "BTC", "BTC"),
                        "LUNA": (a == "LUNA@", "LUNA@"),
                        "delist_day": (dates[d] == "2022-05-12", "2022-05-12"),
                        "all_old": (np.char.endswith(a.astype(str), "@"), "@"),
                        "no_short": (ret[ids] < 0, "short"),
                        "no_long": (ret[ids] > 0, "long"),
                        "no_conflict": (v[:, IDX["conflict"]] > 0, "m5"),
                        "holiday": (~xnys[ids], "no XNYS"),
                    }
                )
                for why, (exclude, label) in trim.items():
                    keep = ids[~exclude]
                    skips.append(
                        dict(
                            **pref,
                            skip=why,
                            removed=label,
                            removed_log=log[exclude].sum(),
                            **result(b, keep, h, period),
                        )
                    )
                if period in ("all", "late"):
                    for asset, g in zip(sym, con):
                        match = a == asset
                        exclude = result(b, ids[~match], h, period)
                        per_coin.append(
                            dict(
                                **pref,
                                symbol=asset,
                                signals=int(match.sum()),
                                trades=int(observed[match].sum()),
                                pnl=pnl[match].sum(),
                                log_sum=g,
                                without_cagr=exclude["cagr"],
                                without_net=exclude["net"],
                                without_dd=exclude["dd"],
                            )
                        )
                if period == "all":
                    for begin in np.flatnonzero(CAL.day == 1):
                        for size in (365, 730):
                            if begin + size > len(CAL):
                                continue
                            span = (begin, begin + size)
                            rids = b.select(ids, span)
                            rolling.append(
                                dict(
                                    rule=k,
                                    hours=h,
                                    start=dates[begin],
                                    end=dates[begin + size - 1],
                                    days=size,
                                    **result(b, rids, h, span),
                                )
                            )
        print("checked", period, len(skips), len(per_coin), len(rolling), flush=True)
    for name, obj in [
        ("skips", skips),
        ("contribution", groups),
        ("roles", sub),
        ("jackknife", per_coin),
        ("restarts", rolling),
    ]:
        save(pd.DataFrame(obj), OUT / (name + ".csv.gz"))


if __name__ == "__main__":
    study(Book())
