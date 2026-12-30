"""Monthly walk-forward fits. No tuning on this path. Coefficients in bp."""

from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from common import NY, ms, T, csv
from features import F, M2


@dataclass
class Fit:
    method: str
    names: list
    fill: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    intercept: float
    penalty: float
    cutoff: float
    indicators: bool

    def transform(self, z):
        x = np.asarray(z, dtype=float)
        miss = ~np.isfinite(x)
        x = np.where(miss, self.fill, x)
        if self.indicators:
            x = np.column_stack([x, miss.astype(float)])
        standardized = (x - self.mean) / np.where(self.sd > 1e-14, self.sd, 1)
        return standardized.clip(-self.cutoff, self.cutoff)

    def predict(self, z):
        return self.intercept + self.transform(z) @ self.coef

    def coefficients(self):
        names = self.names + (
            ["missing_" + c for c in self.names] if self.indicators else []
        )
        return pd.DataFrame(
            dict(
                feature=names,
                fill=np.r_[self.fill, np.zeros(len(names) - len(self.fill))],
                mean=self.mean,
                sd=self.sd,
                beta=self.coef,
                intercept=self.intercept,
                penalty=self.penalty,
                clip=self.cutoff,
            )
        )


def fit(
    method,
    x,
    y,
    names=None,
    *,
    alpha=None,
    sd_after=False,
    indicators=None,
    clip_y=500,
    clip_z=None,
):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert (
        method in ("M2", "F")
        and x.ndim == 2
        and len(x) == len(y)
        and np.isfinite(y).all()
    )
    assert not np.isinf(x).any()
    if names is None:
        names = [str(i) for i in range(x.shape[1])]
    if indicators is None:
        indicators = method == "F"
    lam = (50.0 if method == "M2" else float(len(x))) if alpha is None else float(alpha)
    cutoff = (3 if method == "M2" else 4) if clip_z is None else clip_z
    missing = np.isnan(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fill = np.nanmedian(x, axis=0) if method == "F" else np.nanmean(x, axis=0)
        fill = np.nan_to_num(fill)
        k = np.where(missing, fill, x)
        if indicators:
            k = np.column_stack([k, missing.astype(float)])
        mean = k.mean(0)
        sd = k.std(0, ddof=0)
        if method == "M2" and not sd_after:
            # Standardize observed values by the training non-missing population.
            sd[: x.shape[1]] = np.nan_to_num(np.nanstd(x, axis=0, ddof=0))
    sd = np.where(sd > 1e-14, sd, 0.0)
    z = Fit(
        method,
        list(names),
        fill,
        mean,
        sd,
        np.zeros_like(sd),
        0.0,
        lam,
        cutoff,
        indicators,
    )
    X = z.transform(x)
    y = np.clip(y, -clip_y, clip_y)
    # Center again AFTER clipping. This implements the unpenalized intercept.
    use = sd > 0
    design = X[:, use] - X[:, use].mean(0)
    beta = np.linalg.solve(
        design.T @ design + lam * np.eye(use.sum()), design.T @ (y - y.mean())
    )
    z.coef[use] = beta
    z.intercept = y.mean() - X.mean(axis=0) @ z.coef
    return z


def load(mode="gaps"):
    x = pd.read_csv(T / f"features_{mode}.csv.gz", float_precision="round_trip")
    y = pd.read_csv(T / f"labels_{mode}.csv.gz", float_precision="round_trip")
    assert (x[["asset", "date", "t"]] == y[["asset", "date", "t"]]).all().all()
    return x, y


def bounds(month, days=730):
    t = pd.Timestamp(month + "-01", tz=NY)
    start = max((t - pd.DateOffset(days=days)).strftime("%Y-%m-%d"), "2021-01-01")
    return start, ms(t)


def walk(
    x,
    lab,
    method,
    *,
    days=730,
    features=None,
    detail=False,
    first="2023-01",
    last="2026-12",
    **kw,
):
    if features is None:
        features = M2 if method == "M2" else F
    target = "net_bp_4" if method == "M2" else "inc_bp"
    end = "exit_ms_4" if method == "M2" else "exit_ms_8"
    dates = x.date.to_numpy()
    months = x.date.str.slice(0, 7).to_numpy()
    values = x[features].to_numpy(dtype=float)
    train_y = lab[target].to_numpy(dtype=float)
    ends = lab[end].to_numpy()
    assert np.all(dates[1:] > dates[:-1])
    assert np.array_equal(dates, lab.date.to_numpy())
    decisions = np.full(len(x), np.nan)
    records = []
    params = []
    for period in pd.period_range(first, last, freq="M"):
        month = str(period)
        start, asof = bounds(month, days)
        take = (
            (dates >= start) & (months < month) & (ends < asof) & np.isfinite(train_y)
        )
        index = np.flatnonzero(take)
        assert np.all(ends[take] < asof)
        test = months == month
        if take.sum() < 100:
            continue
        model = fit(method, values[take], train_y[take], names=features, **kw)
        scores = model.predict(values[test])
        decisions[test] = scores
        if detail:
            tag = dict(month=month, model=method)
            records.append(
                dict(
                    **tag,
                    asof_ms=asof,
                    cutoff=start,
                    n=len(index),
                    first=dates[index[0]],
                    last=dates[index[-1]],
                    last_label_ms=int(ends[take].max()),
                    n_out=test.sum(),
                    positives=(scores > 0).sum(),
                    raw_mean=train_y[take].mean(),
                    flat=(model.sd == 0).sum(),
                    y_clipped=(abs(train_y[take]) > 500).sum(),
                    features=len(features),
                    used=(model.sd > 0).sum(),
                )
            )
            params.append(model.coefficients().assign(**tag))
    return (
        decisions,
        pd.DataFrame(records),
        pd.concat(params, ignore_index=True) if detail else None,
    )


def forecasts(mode):
    x, y = load(mode)
    z = x[["date", "asset", "side", "t", "decision_ms", "judge_ms"]].copy()
    z["dual"] = y.dual
    logs = []
    estimates = []
    for model in ["M2", "F"]:
        scores, logs_m, params = walk(x, y, model, detail=True)
        z[model + "_bp"] = scores
        z["accept" if model == "M2" else "F"] = scores > 0
        logs.append(logs_m)
        estimates.append(params)
    assert z.loc[z.date >= "2023-01-01", ["M2_bp", "F_bp"]].notna().all().all()
    csv(z, f"predictions_{mode}.csv.gz")
    csv(pd.concat(logs), f"windows_{mode}.csv")
    csv(pd.concat(estimates), f"coefficients_{mode}.csv.gz")
    main = z[(z.date >= "2023-01-01") & (z.date < "2026-12-01")]
    print(
        mode,
        main.accept.sum(),
        main[main.date < "2025-01-01"].accept.sum(),
        main[main.date >= "2025-01-01"].accept.sum(),
        flush=True,
    )
    print(
        z[z.date >= "2026-12-01"][
            ["date", "asset", "side", "M2_bp", "F_bp", "accept", "dual"]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for kind in ["gaps", "archive"]:
        forecasts(kind)
