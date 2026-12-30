"""Audit open-interest timestamps using *only* free first-of-month captures.

The vendor's receipt clock is a real observation by a different subscriber,
not an assertion that the model user had the same latency or data product.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import hashlib
import pandas as pd
import numpy as np
from common import T, SRC, CACHE, get, cache_bytes, csv
from features import M2, F
from ridge import load, bounds, fit
from sim import when
from opportunities import raw

DAILY = "https://datasets.tardis.dev/v1/{}/derivative_ticker/{}/{}.csv.gz"
MARKETS = {
    "binance": ("binance-futures", "{}USDT"),
    "okx": ("okex-swap", "{}-USDT-SWAP"),
    "gate": ("gate-io-futures", "{}_USDT"),
    "bitget": ("bitget-futures", "{}USDT"),
}


@dataclass(frozen=True)
class Sample:
    venue: str
    date: str
    asset: str
    t: int


def inspect(s):
    market, pattern = MARKETS[s.venue]
    pair = pattern.format(s.asset)
    url = DAILY.format(market, s.date.replace("-", "/"), pair)
    path = CACHE / "arrivals" / (market + "_" + s.date + "_" + pair + ".csv.gz")
    if path.exists():
        data = path.read_bytes()
    else:
        data = get(url, timeout=90)
        cache_bytes(path, data)
    w = pd.read_csv(
        io.BytesIO(data),
        compression="gzip",
        usecols=["symbol", "timestamp", "local_timestamp", "open_interest"],
    )
    assert w.symbol.eq(pair).all()
    z = w[w.open_interest > 0].sort_values("local_timestamp", kind="stable")
    receipt = dict(
        venue=s.venue,
        date=s.date,
        asset=s.asset,
        records=len(w),
        positive=len(z),
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        url=url,
    )
    trace = []
    for label, t in [("entry", s.t), ("four", s.t + 241)]:
        cutoff = (t - 15) // 5 * 5
        for lag in (30, 0):
            stamp = when(cutoff - lag) * 1000
            valid = z[(z.local_timestamp <= stamp) & (z.timestamp <= stamp)]
            q = dict(
                venue=s.venue,
                date=s.date,
                asset=s.asset,
                decision=label,
                lag=lag,
                asof_us=stamp,
                decision_us=when(t) * 1000,
            )
            if len(valid):
                e = valid.iloc[-1]
                changed = valid.open_interest.ne(valid.open_interest.shift())
                last = valid.loc[changed, "local_timestamp"].iloc[-1]
                q.update(
                    oi=e.open_interest,
                    received_us=int(e.local_timestamp),
                    exchange_us=int(e.timestamp),
                    last_change_us=int(last),
                    recv_age_ms=(stamp - e.local_timestamp) / 1e3,
                    change_age_ms=(stamp - last) / 1e3,
                )
            trace.append(q)
    print(s, len(z), flush=True)
    return receipt, trace


def forecast(frame, x, y, venue):
    month = x.date.iloc[0][:7]
    left, right = bounds(month)
    f, g = load()
    take = (f.date >= left) & (f.date < month + "-01") & (g.exit_ms_8 < right)
    assert take.sum() >= 100
    a = fit("M2", f.loc[take, M2], g.loc[take, "net_bp_4"], names=M2)
    b = fit("F", f.loc[take, F], g.loc[take, "inc_bp"], names=F)
    before = x.copy()
    record = dict(
        venue=venue,
        asset=x.asset.iloc[0],
        date=x.date.iloc[0],
        oi=x.at_oi.iloc[0],
        four=x.four_oi.iloc[0],
        score=a.predict(x[M2])[0],
        F=b.predict(x[F])[0],
    )
    np.testing.assert_allclose(
        [record["score"], record["F"]], y[["M2_bp", "F_bp"]].values[0], atol=1e-8
    )
    for section, col in [("entry", "at_oi"), ("four", "four_oi")]:
        r = frame[frame.decision == section].set_index("lag")
        valid = (
            r.oi.notna().all()
            and (r.recv_age_ms <= 300000).all()
            and (r.change_age_ms <= 300000).all()
        )
        observed = r.at[0, "oi"] / r.at[30, "oi"] - 1 if valid else np.nan
        record[col + "_received"] = observed
        if valid:
            x[col] = observed
            if section == "entry":
                x["oi_change"] = observed
    record.update(score_received=a.predict(x[M2])[0], F_received=b.predict(x[F])[0])
    record["flip_M2"] = (record["score"] > 0) != (record["score_received"] > 0)
    record["flip_F"] = (record["F"] > 0) != (record["F_received"] > 0)
    assert np.allclose(
        before.drop(columns=["at_oi", "four_oi", "oi_change"]).select_dtypes("number"),
        x.drop(columns=["at_oi", "four_oi", "oi_change"]).select_dtypes("number"),
        equal_nan=True,
    )
    return record


def limits(m, data, term):
    """A clipped linear score's exact range for one unknown field."""
    k = m.names.index(term)
    assert m.sd[k] > 0 and m.coef[k] < 0
    score = m.predict(data[m.names].assign(**{term: m.mean[k]}))
    radius = m.cutoff * abs(m.coef[k])
    threshold = m.mean[k] - score * m.sd[k] / m.coef[k]
    return {
        f"{term}_zero": np.where(abs(score) < radius, threshold, np.nan),
        f"{term}_low": score - radius,
        f"{term}_high": score + radius,
    }


def check_okx(receipt):
    from december import model
    from venue_market import Venue
    from transfer import summarize

    m = Venue("okx")
    a, b, *_ = model()
    x = pd.read_csv(T / "dec_okx_features.csv.gz", float_precision="round_trip")
    d = pd.read_csv(T / "dec_okx_scores.csv", float_precision="round_trip")
    assert x.date.equals(d.date)
    s = d[["date", "asset", "side", "oi", "M2_bp", "F_bp", "given"]].copy()
    for model_fit, key in [(a, "oi_change"), (b, "at_oi"), (b, "four_oi")]:
        for col, val in limits(model_fit, x, key).items():
            s[col] = val
    r = receipt[receipt.venue == "okx"].iloc[0]
    assert r.date == "2026-12-01"
    t = x.date.eq(r.date)
    for stage in ("at", "four", "both"):
        z = x.copy()
        if stage in ("at", "both"):
            z.loc[t, ["oi_change", "at_oi"]] = r.at_oi_received
        if stage in ("four", "both"):
            z.loc[t, "four_oi"] = r.four_oi_received
        s["M2_" + stage] = a.predict(z[M2])
        s["F_" + stage] = b.predict(z[F])
    csv(s, "okx_oi_bounds.csv")
    output = []
    for how in ["own", "listed"]:
        w = d.assign(
            accept=(d.given if how == "listed" else (s.M2_both > 0)), F=s.F_both > 0
        )
        for rule in ("M2_8", "M2_dual", "M2_F"):
            output.append(summarize(m, w, rule, how, note="oi_dec01"))
    csv(output, "okx_oi_receipt.csv")


def main():
    z = raw()
    samples = [
        Sample("binance", r.date, r.asset, int(r.t))
        for r in z[z.date.str.endswith("-01")].itertuples()
    ]
    for venue in ("okx", "gate", "bitget"):
        z = pd.read_csv(T / f"dec_{venue}_scores.csv")
        r = z[z.date == "2026-12-01"].iloc[0]
        samples.append(Sample(venue, r.date, r.asset, int(r.t)))
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(inspect, samples))
    raw_data = pd.DataFrame([x for _, events in results for x in events])
    csv([item for item, _ in results], "oi_arrivals.csv", SRC)
    csv(raw_data, "oi_arrivals.csv")
    comparison = []
    for s in samples:
        if s.date < "2023-01-01":
            continue
        z = raw_data[(raw_data.venue == s.venue) & (raw_data.date == s.date)]
        features, scores = (
            ("features_gaps.csv.gz", "predictions_gaps.csv.gz")
            if s.venue == "binance"
            else (f"dec_{s.venue}_features.csv.gz", f"dec_{s.venue}_scores.csv")
        )
        x = pd.read_csv(T / features, float_precision="round_trip")
        y = pd.read_csv(T / scores, float_precision="round_trip")
        comparison.append(
            forecast(z, x[x.date == s.date].copy(), y[y.date == s.date], s.venue)
        )
    csv(comparison, "oi_comparison.csv")
    check_okx(pd.DataFrame(comparison))


if __name__ == "__main__":
    main()
