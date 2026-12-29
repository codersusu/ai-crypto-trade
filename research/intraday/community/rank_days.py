"""First-of-month book sample versus the same ranks on continuous dates."""

from datetime import date
import numpy as np
import pandas as pd
from legacy import Account, Scenario, signal, HORIZONS, measure, reconstruct, new_floors
from public_data import D0, D1, T
from market import csv

CAL = pd.date_range(D0, D1, inclusive="left")
N = len(CAL)
V = CAL.get_loc("2024-01-01")
L = CAL.get_loc("2025-01-01")
PERIODS = {"whole": (0, N), "early": (0, V), "validation": (V, L), "late": (L, N)}
CASES = {
    "standard": Scenario(delay=1, bps=8, vwap_only=True),
    "gross": Scenario(delay=1, bps=0, vwap_only=True),
    "fee_only": Scenario(delay=1, bps=5, vwap_only=True),
    "stress": Scenario(delay=1, bps=12, vwap_only=True),
    "prior": Scenario(delay=2, bps=12),
    "skip_disputed": Scenario(delay=1, bps=8, vwap_only=True, blackout=True),
}


def groups(a):
    mask = ~a.z.symbol.isin(["BTC", "ETH"]).to_numpy()[a.ranks]
    assert mask.shape == (N, 36)
    rank = np.broadcast_to(np.arange(1, 37), mask.shape)
    primary = mask & np.isin(rank, (6, 18, 36))
    near = mask & np.isin(rank, (5, 7, 17, 19, 35))
    others = mask & ~primary & ~near
    assert np.array_equal(primary.astype(int) + near + others, mask.astype(int))
    return dict(sample=primary, neighbors=near, other=others)


def books(a, q):
    ranks = groups(a)
    for name, v in ranks.items():
        subset = q.reshape(N, 96, 36) * v[:, None, :]
        for scope, dates in (
            ("all", np.ones(N, bool)),
            ("first", CAL.day == 1),
            ("rest", CAL.day != 1),
        ):
            s = subset * dates[:, None, None]
            yield name, scope, np.ascontiguousarray(s.reshape(-1, 36), dtype="i1")


def main():
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    result = []
    checks = []
    daily = []
    orders = []
    for rule in ("BUILD", "BASIS", "DROP", "OI_CTRL"):
        h = HORIZONS[rule]
        q = signal(rule)
        assert q.shape == (N * 96, 36)
        if rule != "BASIS":
            assert not q[: (date(2021, 12, 1) - D0).days * 96].any()
        for cohort, scope, s in books(a, q):
            for period, (start, end) in PERIODS.items():
                signals = int(np.count_nonzero(s[start * 96 : end * 96]))
                for scene, case in CASES.items():
                    keep = scene == "standard"
                    meta = dict(
                        rule=rule,
                        cohort=cohort,
                        scope=scope,
                        period=period,
                        scenario=scene,
                    )
                    d, log = a.run(s, h, start, end, case, log=keep)
                    stats = measure(d)
                    if len(d) < 365:
                        stats["cagr"] = np.nan
                    if keep:
                        f, check = reconstruct(a, s, h, start, end, case, d, log)
                        checks.append(dict(**meta, **check))
                        daily.append(
                            d[["nav", "stress_dd", "opened"]]
                            .rename(
                                columns={"stress_dd": "stress", "opened": "entries"}
                            )
                            .assign(day=np.arange(start, end), **meta)
                        )
                        net = f.net if len(f) else pd.Series(dtype=float)
                        by_day = np.diff(d.nav.to_numpy(), prepend=1000.0)
                        stats.update(
                            outside_top5=net.sum() - net.nlargest(5).sum(),
                            outside_top1=net.sum() - net.nlargest(1).sum(),
                            active=int((d.opened > 0).sum()),
                            outside_best_day=net.sum() - by_day.max(),
                            total_symbols=f.symbol.nunique() if len(f) else 0,
                        )
                        if len(f):
                            orders.append(
                                f[["symbol", "start", "end", "net", "net_bp"]].assign(
                                    **meta
                                )
                            )
                    result.append(dict(**meta, intended=signals, **stats))
            print(rule, cohort, scope, len(result), flush=True)
    assert len(result) == 864 and len(checks) == 144
    for name, x in (
        ("performance", pd.DataFrame(result)),
        ("accounting", pd.DataFrame(checks)),
        ("daily", pd.concat(daily, ignore_index=True)),
        ("orders", pd.concat(orders, ignore_index=True)),
    ):
        csv(x, T / f"rank_{name}.csv.gz")


if __name__ == "__main__":
    main()
