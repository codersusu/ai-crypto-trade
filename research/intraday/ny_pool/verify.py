"""Verify release hashes (standard library) and independent account identities."""

import argparse
import hashlib
from pathlib import Path
from urllib.parse import unquote

HOME = Path(__file__).resolve().parent


def files():
    lines = (HOME / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        want, rel = line.split("  ", 1)
        p = HOME / rel
        assert p.resolve().is_relative_to(HOME)
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                raise ValueError(f"{rel}: SHA256 mismatch")
    print("Release hashes", len(lines))


def evidence():
    import numpy as np
    import pandas as pd
    from base import SRC, START_CASH, TRADE_DAYS, read, opens

    def close(x, y):
        np.testing.assert_allclose(x, y, atol=1.0e-6, rtol=0)

    opening = opens()
    assert opening.symbol.nunique() == 285 and len(opening) == 55512
    assert (opening.groupby("date").symbol.nunique() == 36).all()
    assert np.array_equal(opening.date.unique(), TRADE_DAYS.strftime("%Y-%m-%d"))
    assert opening.loc[opening.ret.notna(), "bars"].eq(35).all()
    assert opening.loc[opening.prev_rate.notna(), "age_min"].between(15, 1440).all()
    p = read("decisions")
    for col in p.columns[1:]:
        hit = p[col] >= 0
        order = opening.iloc[p.loc[hit, col].to_numpy()]
        assert np.array_equal(order.date, p.loc[hit, "date"])
        assert (order.ret.abs() >= 0.006).all()
    for key, n in [
        ("expanded", 2048),
        ("sample", 224),
        ("short_tape", 28),
        ("short_core", 9),
    ]:
        m = read(key + "_archives", SRC)
        assert len(m) == n and m.error.isna().all()
        assert m.oid.is_unique and set(m.oid) == set(read(key, SRC).oid)
        for r in m.itertuples():
            text = f"{r.sha256}  {unquote(r.url.split('/')[-1])}\n".encode()
            assert hashlib.sha256(text).hexdigest() == r.check_sha
    m = read("reconcile")
    assert len(m) == 12 and m.n.sum() == 4959
    close(m.old, m.replay)
    close(m.loc[:, "qty":"after"], 0)
    assert read("minute_risk").error.max() < 1e-6
    assert read("ticket_risk").max_error.max() < 1e-6
    risk = read("paired_risk")
    assert len(risk) == 15 and risk.max_error.max() < 1e-6
    archives = read("native_archives", SRC)
    assert len(archives) == 312 and archives.oid.is_unique
    core_archives = read("core_bbo_archives", SRC)
    assert len(core_archives) == 60 and core_archives.error.isna().all()
    assert core_archives.oid.is_unique and not set(archives.oid) & set(
        core_archives.oid
    )
    assert core_archives.symbol.isin(["BTC", "ETH"]).all()
    q = read("paired_bbo")
    assert len(q) == 189 and "cagr" not in q.columns
    assert (
        q.signals == q.rule.map({"B2": 60, "U_ADD_range": 161, "U_KEEP_range": 221})
    ).all()
    routed = read("paired_bbo_ledger")
    assert len(routed) == 9282
    for _, g in routed.groupby(["model", "hours", "lag"]):
        ids = g[g.rule != "U_KEEP_range"].sort_values("date").oid
        assert np.array_equal(ids, g[g.rule == "U_KEEP_range"].oid)
    totals = {}
    for name in (
        "performance",
        "paired_accounts",
        "paired_capped",
        "paired_sensitivity",
        "costs",
        "short_core",
        "single",
        "add",
        "later",
        "add_later",
        "controls",
        "capacity",
        "half",
        "half_later",
        "tape_accounts",
        "wide_accounts",
        "direction_accounts",
        "short_tape",
        "tape_sensitivity",
        "bbo",
        "paired_bbo",
        "rolling",
    ):
        x = read(name)
        close(x.ending - START_CASH, x.net)
        close(x.trades + x.reject, x.signals)
        close(x.funding, x.received - x.paid)
        ok = x.bankrupt == 0
        close(
            x.net[ok], (x.gross + x.funding - x.commission - x.friction - x.penalty)[ok]
        )
        assert (x.loc[~ok, "ending"] == 0).all() and (x.ending >= 0).all()
        if "cagr" in x:
            close(x.cagr, (x.ending / START_CASH) ** (365 / x.days) - 1)
        assert (x.dd + 1e-10 >= x.close_dd).all()
        totals[name] = x
    count = 0
    for name, source, keys in [
        ("ledger", "performance", "rule hours"),
        ("add_ledger", "add", "rule hours"),
        ("later_ledger", "later", "rule hours case"),
        ("short_ledger", "short_tape", "mode rule hours case lag"),
        ("short_core_ledger", "short_core", "mode rule hours case lag"),
        ("tape_ledger", "tape_accounts", "rule hours lag"),
        ("wide_ledger", "wide_accounts", "rule hours lag"),
        ("direction_ledger", "direction_accounts", "rule hours lag"),
        ("bbo_ledger", "bbo", "model rule hours lag"),
        ("paired_bbo_ledger", "paired_bbo", "model rule hours lag"),
    ]:
        frame = read(name)
        count += len(frame)
        close(frame.before + frame.net, frame.after)
        if "gross" in frame:
            close(
                frame.net,
                frame.gross
                + frame.funding
                - frame.commission
                - frame.friction
                - frame.penalty,
            )
        target = totals[source]
        if "period" in target:
            target = target.loc[target.period.eq("all")]
        if "case" not in keys:
            target = target.loc[target.case.eq("base")]
        target = target.set_index(keys.split(), verify_integrity=True)
        partitions = frame.groupby(keys.split())
        assert len(partitions) == len(target)
        for labels, z in partitions:
            ref = target.loc[labels]
            assert z.date.is_monotonic_increasing and z.date.is_unique
            assert len(z) == ref.signals
            close(z.before, np.r_[START_CASH, z.after.to_numpy()[:-1]])
            close(z.after.iloc[-1], ref.ending)
            if "status" in z:
                assert z.status.eq(0).sum() == ref.trades
    from rolling import check

    check(totals["rolling"])
    assert len(totals["rolling"]) == 10368
    losses = totals["rolling"].query("bankrupt>0")
    assert len(losses) == 4 and losses.dd_day.eq("2026-10-26").all()
    loss = read("rolling_tail")
    compare = losses.merge(loss, on=["start", "case"], validate="one_to_one")
    assert len(compare) == 4 and (compare.before_exit_fee_value < 0).all()
    assert (compare.after == 0).all() and (compare.symbol == "Q").all()
    assert compare.first_bad_close.str.startswith("2026-10-26T21:34:").all()
    assert loss.loc[loss.start == "2021-01-01", "adverse_value"].item() > 0
    assert (read("q_minutes", SRC).offset.to_numpy() == np.arange(-35, 482)).all()
    daily = read("daily")
    assert np.array_equal(daily["决策日_纽约"], TRADE_DAYS.strftime("%Y-%m-%d"))
    for prefix, ref, mode in [
        ("同向1%", "paired_accounts", "direction"),
        ("分钟0.1%", "add", None),
    ]:
        row = totals[ref].query(
            "rule=='U_KEEP_range' & hours==8 & case=='base' & period=='all'"
        )
        if mode:
            row = row[row["mode"] == mode]
        assert len(row) == 1
        close(
            daily[prefix + "_期末权益"], daily[prefix + "_净损益"].cumsum() + START_CASH
        )
        close(daily[prefix + "_期末权益"].iloc[-1], row.ending.iloc[0])
    close(
        daily["同向1%_净损益"],
        (
            daily["同向1%_毛损益"]
            + daily["同向1%_净资金费收入"]
            - daily["同向1%_佣金支出"]
            - daily["同向1%_其他摩擦支出"]
        ).fillna(0),
    )
    assert daily["分钟0.1%_入场"].eq("未成交").sum() == 10
    assert daily["分钟0.1%_入场"].eq("无信号").sum() == 33
    ci = read("combined")
    assert len(ci) == 261 * 8 and ci.n_tests.eq(261).all() and ci.draws.eq(10000).all()
    rows = ci.loc[ci.kind == "standalone"]
    assert rows.groupby(["period", "block"]).size().eq(132).all()
    selection = pd.concat([totals["performance"], totals["add"]], ignore_index=True)
    for mode, c in rows.groupby("mode"):
        acc = (
            selection.assign(lag=0) if mode == "minute" else totals[mode + "_accounts"]
        )
        lookup = acc.loc[acc.case == "base", ["rule", "period", "hours", "lag", "cagr"]]
        z = c.merge(lookup, validate="many_to_one")
        assert len(z) == len(c)
        close(z.annual_mean, z.cagr)
    family = read("family")
    assert len(family) == 369 * 8 and family.n_tests.eq(369).all()
    assert (
        family.groupby(["period", "block", "kind"])
        .size()
        .unstack()
        .eq({"matched": 63, "relative": 129, "standalone": 177})
        .all()
        .all()
    )
    keys = ["mode", "rule", "hours", "period"]
    table = totals["paired_accounts"]
    for name in ("paired_accounts", "paired_sensitivity", "costs"):
        assert totals[name][["cap_in", "cap_out"]].to_numpy().sum() == 0
    detail = read("paired_detail")
    close(detail.before + detail.net, detail.after)
    close(
        detail.net,
        detail.gross
        + detail.funding
        - detail.penalty
        - 0.0008 * detail.qty * (detail.entry + detail.exit),
    )
    count += len(detail)
    test = table[
        (table["mode"] == "direction")
        & (table.period == "all")
        & (table.case == "base")
    ].set_index(["rule", "hours"])
    for key, group in detail.groupby(["rule", "hours"]):
        assert group.date.is_unique and group.date.is_monotonic_increasing
        close(group.before, np.r_[START_CASH, group.after.to_numpy()[:-1]])
        close(group.after.iloc[-1], test.loc[key, "ending"])
        assert len(group) == test.loc[key, "trades"]
    capped = totals["paired_capped"]
    limited = (capped.cap_in + capped.cap_out) > 0
    assert limited.sum() == 8
    close(table.ending[~limited], capped.ending[~limited])
    assert len(read("extended_windows", SRC)) == 116 * 4
    assert read("core_archives", SRC).oid.nunique() == 634
    acc = table[table.case == "base"]
    assert len(acc) == 288
    added = family.query("block==90 and lag==500 and kind=='standalone'")
    paired = added.merge(acc, on=keys, validate="one_to_one")
    assert len(paired) == len(acc)
    close(paired.annual_mean, paired.cagr)
    ref = acc[acc.rule == "B2"].set_index(["mode", "hours", "period"]).cagr
    contrasts = family.query("block==90 and kind=='matched'").merge(
        acc, on=keys, validate="one_to_one"
    )
    assert len(contrasts) == 252
    expected = [
        (1 + r.cagr) / (1 + ref[r.mode, r.hours, r.period]) - 1
        for r in contrasts.itertuples()
    ]
    close(contrasts.annual_mean, expected)
    assert read("native_first", SRC).late_fresh.eq(0).all()
    first = read("bbo_boundary")
    missing = first[first.state == "open"]
    assert len(missing) == 4 and missing.net.isna().all() and missing.hours.eq(8).all()
    print(
        "Reconciled",
        sum(len(x) for x in totals.values()),
        "accounts,",
        count,
        "ledger rows,",
        len(family),
        "expanded inference rows",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--files-only", action="store_true")
    group.add_argument("--numbers-only", action="store_true")
    a = parser.parse_args()
    if not a.numbers_only:
        files()
    if not a.files_only:
        evidence()
